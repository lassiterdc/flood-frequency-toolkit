"""Exposure of mapped features (buildings, parcels, roads, Census units) to modeled peak depth (G96 Q3, G98 Q1).

A feature is a polygon or a line, clipped to the study area. Its exact many-to-many intersection with the depth
grid is an incidence table (feature, cell, weight), where the weight is the area (polygon) or length (line) of the
feature inside the cell square. Nothing is rasterized: no feature-id raster, no centroid for a line, and two
features that share a cell each keep their own row.

Measures and denominators. ``measure_clipped`` (square meters or meters) is the denominator of every share. A share
is a ratio of sums over the features of a unit, never a mean of per-feature shares and never a sum of per-cell
covered fractions. A line that lies along a cell boundary is assigned to one cell by a half-open rule (the cell
that holds the segment midpoint under floor division), so a shared boundary segment is not counted twice and the
weights of a line sum to its length.

Missingness. A cell with a non-finite depth is never dry and never exposed: the feature's ``valid_measure`` excludes
it, ``missing_measure`` carries it, and a feature whose covered cells are all non-finite has status ``unknown``.

Depth populations. Exposure reads the depth on every cell a clipped feature covers, whether or not the cell centre
is inside the study polygon (the cell-based chunk masks to centre-in-polygon; ``centre_outside_weight_share`` reports
how much incidence weight lies on centre-outside cells). Only the coupled family is read.

Meaning. Exposed means a modeled peak depth at or above a threshold on a covered cell. It is a statement about the
present stock under the modeled events, not about damage, impact or hazard, and a member-minus-full difference is a
model-fidelity difference.
"""

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
import xarray as xr

from .bootstrap import EventRecord, bootstrap_columns
from .bundle import file_digest

TARGET_CRS = "EPSG:32147"
DECLARED_SERVICE_CRS = "EPSG:3857"
COUPLED_FAMILY = "tritonswmm"
THRESHOLDS_M = (0.01, 0.03, 0.1, 0.3)
COVERS = (0.0, 0.5, "centre")
POINT_TARGETS = (1.0, 2.0, 5.0, 10.0)
CI_TARGETS = (1.0, 2.0)
SEED = 42
N_SAMPLES = 500
CI_ALPHA = 0.1
SUM_RTOL = 1e-9
MIN_UNIT_CELLS = 10
NOT_REACHED = "not reached"  # the last ordinal class of feature_first_target
POINT_ONLY = "point only"
PAIRED_BOOTSTRAP = "paired bootstrap"
CENTRE = "centre"
LICENCE_STATEMENT = (
    "VGIN download items state CC0 1.0 (items 994d0afa..., 29627d7c..., cd9bed71...); the download files were "
    "unreadable here (Esri compressed tables), so identity with the staged live-service layers is by description "
    "only; Census TIGER is federal."
)
UNCERTAINTY_NOTES = (
    "Licence: a published input data product would carry a licence this EDA does not settle; the reading above "
    "rests on item descriptions and the download files were unreadable.",
    "Vintage: the layers are live-service reads (footprints product date 2026-08-11, parcels 2026-08-18, road "
    "centerlines retrieved 2026-12-08 with no per-feature date), not construction or event-era dates.",
    "Population: exposure of the present stock to modeled depth (events 2001 to 2023), not of the stock at the time "
    "of each event.",
    "Denominators: footprints are model-derived and parcels are legal boundaries; their denominators are separate.",
    "Edges: all-touched against centre-in-polygon and f_min 0 against 0.5 (and the intersect against centroid "
    "counts) are reported as bounds, and the threshold is a sensitivity axis.",
    "Lines: a centerline has no width in the data, so a line exposure is the covered cell length and depends on the "
    "grid spacing.",
)


# ----------------------------------------------------------------------------------------------------------------
# Layers: load, reproject, clip
# ----------------------------------------------------------------------------------------------------------------


def _operation_at(source_crs: str, target_crs: str, x: float, y: float):
    """Resolve PROJ's coordinate-dependent operation at a point in the source CRS."""
    import pyproj

    transformer = pyproj.Transformer.from_crs(source_crs, target_crs, always_xy=True)
    if transformer.definition == "unavailable until proj_trans is called":
        transformer.transform(x, y, errcheck=True)
        transformer = transformer.get_last_used_operation()
    return transformer


def _operation_record(transformer, source_crs: str, target_crs: str) -> dict:
    import pyproj

    # Record the resolved operation, not the dynamic dispatcher which selected it.
    return {
        "pyproj_version": pyproj.__version__,
        "proj_version": pyproj.proj_version_str,
        "pipeline_definition": transformer.definition,
        "pipeline_name": transformer.description,
        "pipeline_accuracy_m": float(transformer.accuracy),
        "from_crs": source_crs,
        "to_crs": target_crs,
    }


def transformation_record(source_crs: str, target_crs: str = TARGET_CRS) -> dict:
    """Reference operation for the Norfolk study, not evidence of a historical transform."""
    import pyproj

    lon, lat = -76.2859, 36.8508
    x, y = pyproj.Transformer.from_crs("EPSG:4326", source_crs, always_xy=True).transform(lon, lat, errcheck=True)
    return {
        **_operation_record(_operation_at(source_crs, target_crs, x, y), source_crs, target_crs),
        "reference_lonlat": [lon, lat],
    }


def reproject_xy(x, y, source_crs: str, target_crs: str = TARGET_CRS) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Reproject scalar pairs to scalar pairs; array inputs retain their array shape."""
    import pyproj

    transformer = pyproj.Transformer.from_crs(source_crs, target_crs, always_xy=True)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim == y.ndim == 0:
        return transformer.transform(x.item(), y.item(), errcheck=True)
    out_x, out_y = transformer.transform(x, y, errcheck=True)
    return np.asarray(out_x), np.asarray(out_y)


def load_layer(path: str | Path, expected_sha256: str, expected_crs: str, target_crs: str = TARGET_CRS):
    """Read a staged layer in ``target_crs``, refusing a sha256 or stored-CRS mismatch.

    ``expected_crs`` is the CRS the file is stored in. Attributes distinguish the declared service operation
    (a reference pipeline, not proof of its application) from any projection performed by this loader.
    """
    import geopandas
    import pyproj

    path = Path(path)
    digest = file_digest(path)
    if digest != expected_sha256:
        raise ValueError(f"{path}: sha256 {digest} does not match the expected {expected_sha256}")
    frame = geopandas.read_file(path)
    if frame.crs is None or pyproj.CRS.from_user_input(frame.crs) != pyproj.CRS.from_user_input(expected_crs):
        raise ValueError(f"{path}: stored CRS {frame.crs} is not the expected {expected_crs}")
    applied = None
    if pyproj.CRS.from_user_input(target_crs) != frame.crs:
        # The staged layer spans the Norfolk study, so select one operation at its
        # bounding-box midpoint and apply that very operation to every vertex.
        # This also makes the recorded pipeline precise when PROJ has multiple
        # available datum operations. A failed grid operation is not silently replaced.
        xmin, ymin, xmax, ymax = frame.total_bounds
        source = frame.crs.to_string()
        transformer = _operation_at(source, target_crs, (xmin + xmax) / 2, (ymin + ymax) / 2)
        geometry = shapely.transform(
            frame.geometry.to_numpy(), lambda *xy: transformer.transform(*xy, errcheck=True),
            interleaved=False, include_z=None,
        )
        frame = frame.set_geometry(geometry, crs=target_crs)
        applied = _operation_record(transformer, source, target_crs)
    frame.attrs.update(
        sha256=digest, stored_crs=pyproj.CRS.from_user_input(expected_crs).to_string(), crs=target_crs,
        declared_service_transformation=transformation_record(DECLARED_SERVICE_CRS, target_crs),
        applied_transformation=applied,
    )
    return frame


def _kind(geometry: np.ndarray) -> str:
    dims = set(np.unique(shapely.get_dimensions(geometry)).tolist())
    if dims == {2}:
        return "polygon"
    if dims == {1}:
        return "line"
    raise ValueError(f"a layer must be all polygons or all lines, got geometry dimensions {sorted(dims)}")


def _measure(geometry: np.ndarray, kind: str) -> np.ndarray:
    return shapely.area(geometry) if kind == "polygon" else shapely.length(geometry)


def _keep_dimension(geometry: np.ndarray, kind: str) -> np.ndarray:
    """Drop the lower-dimension parts (points, a shared edge) an intersection can return."""
    want = 2 if kind == "polygon" else 1
    empty = shapely.Polygon() if kind == "polygon" else shapely.LineString()
    out = geometry.copy()
    for k in np.flatnonzero(shapely.get_type_id(geometry) == 7):
        parts = [part for part in shapely.get_parts(geometry[k]) if shapely.get_dimensions(part) == want]
        if not parts:
            out[k] = empty
        elif len(parts) == 1:
            out[k] = parts[0]
        else:
            out[k] = (shapely.multipolygons if kind == "polygon" else shapely.multilinestrings)(parts)
    return out


def clip_to_study(gdf, study_polygon, id_column: str | None = None):
    """Clip a layer to the study polygon and measure it.

    Columns: feature_id (int64; the source id in ``id_column``, else the row position), measure_full and
    measure_clipped (square meters for polygons, meters for lines) and the clipped geometry. A feature whose
    clipped measure is zero is dropped. Overlapping features stay separate rows. ``attrs['counts']`` reports
    n_total, n_empty, n_repaired, n_intersect (geometric intersection with the study polygon), n_zero_measure_dropped,
    n_kept, n_centroid_inside (polygons only) and equivalent_count (sum of clipped over full measure).
    """
    import geopandas

    geometry = np.asarray(gdf.geometry.values, dtype=object)
    n_total = len(geometry)
    empty = shapely.is_missing(geometry) | shapely.is_empty(geometry)
    if empty.all():
        raise ValueError("the layer has no geometry")
    ids = np.arange(n_total, dtype=np.int64) if id_column is None else gdf[id_column].to_numpy(dtype=np.int64)
    if len(np.unique(ids)) != n_total:
        raise ValueError("feature ids must be unique")
    geometry, ids = geometry[~empty], ids[~empty]
    kind = _kind(geometry)
    repaired = ~shapely.is_valid(geometry)
    if repaired.any():
        geometry[repaired] = shapely.make_valid(geometry[repaired])
        geometry = _keep_dimension(geometry, kind)
    full = _measure(geometry, kind)
    study = study_polygon
    shapely.prepare(study)
    touches = shapely.intersects(geometry, study)
    clipped = _keep_dimension(shapely.intersection(geometry[touches], study), kind)
    measure_clipped = _measure(clipped, kind)
    positive = measure_clipped > 0
    centroid_inside = int(shapely.contains(study, shapely.centroid(geometry[touches]))[positive].sum()) if kind == "polygon" else None
    ids_kept = ids[touches][positive]
    frame = geopandas.GeoDataFrame(
        {
            "feature_id": ids_kept,
            "measure_full": full[touches][positive],
            "measure_clipped": measure_clipped[positive],
        },
        geometry=clipped[positive],
        crs=gdf.crs,
    )
    frame.attrs.update(kind=kind, source_sha256=gdf.attrs.get("sha256"))
    frame.attrs["provenance"] = {
        key: gdf.attrs[key]
        for key in ("stored_crs", "declared_service_transformation", "applied_transformation")
        if key in gdf.attrs
    }
    if "crs" in gdf.attrs:
        frame.attrs["provenance"]["target_crs"] = gdf.attrs["crs"]
    frame.attrs["counts"] = {
        "n_total": n_total,
        "n_empty": int(empty.sum()),
        "n_repaired": int(repaired.sum()),
        "n_intersect": int(touches.sum()),
        "n_zero_measure_dropped": int((~positive).sum()),
        "n_kept": int(positive.sum()),
        "n_centroid_inside": centroid_inside,
        "equivalent_count": float((frame["measure_clipped"] / frame["measure_full"]).sum()),
    }
    return frame


def content_digest(clipped) -> str:
    """sha256 over the ids, measures and geometry bytes of a clipped layer."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(clipped["feature_id"].to_numpy(np.int64)).tobytes())
    digest.update(np.ascontiguousarray(clipped["measure_clipped"].to_numpy(np.float64)).tobytes())
    for wkb in shapely.to_wkb(np.asarray(clipped.geometry.values, dtype=object)):
        digest.update(wkb)
    if "_local_geometry" in clipped:
        digest.update(np.ascontiguousarray(clipped[["_origin_x", "_origin_y"]].to_numpy(np.float64)).tobytes())
        for wkb in shapely.to_wkb(clipped["_local_geometry"].to_numpy()):
            digest.update(wkb)
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# Grid and incidence
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """Cell centres of a fixed regular grid: x ascending, y descending, cell edges at centre plus or minus d/2."""

    x: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        x, y = np.asarray(self.x, dtype=np.float64), np.asarray(self.y, dtype=np.float64)
        if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
            raise ValueError("grid x and y must be 1-D with at least two cells")
        if not (np.diff(x) > 0).all() or not (np.diff(y) < 0).all():
            raise ValueError("grid x must ascend and y must descend")
        for name, axis in (("x", x), ("y", y)):
            step = np.abs(np.diff(axis))
            if not np.allclose(step, step[0], rtol=1e-9, atol=0):
                raise ValueError(f"grid {name} spacing is not regular")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)

    @property
    def dx(self) -> float:
        return float(self.x[1] - self.x[0])

    @property
    def dy(self) -> float:
        return float(self.y[0] - self.y[1])

    @property
    def x_edge0(self) -> float:
        return float(self.x[0] - self.dx / 2)

    @property
    def y_edge0(self) -> float:
        return float(self.y[0] + self.dy / 2)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.y), len(self.x)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        ny, nx = self.shape
        return self.x_edge0, self.y_edge0 - ny * self.dy, self.x_edge0 + nx * self.dx, self.y_edge0

    @property
    def cell_area(self) -> float:
        return self.dx * self.dy

    @cached_property
    def digest(self) -> str:
        return hashlib.sha256(self.x.astype("<f8").tobytes() + b"|" + self.y.astype("<f8").tobytes()).hexdigest()

    def centres(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.x[cols], self.y[rows]


def grid_of(depth: xr.DataArray) -> Grid:
    return Grid(depth.coords["x"].to_numpy(), depth.coords["y"].to_numpy())


def _line_weights(parts: Iterable[np.ndarray], grid: Grid, origin=(0.0, 0.0)) -> dict[tuple[int, int], float]:
    """Exact length of a line per cell; each piece between grid-line crossings goes to the cell of its midpoint."""
    weights: dict[tuple[int, int], float] = defaultdict(float)
    x_edge0, y_edge0 = grid.x_edge0 - origin[0], grid.y_edge0 - origin[1]
    for xy in parts:
        for p, q in zip(xy[:-1], xy[1:], strict=True):
            d = q - p
            length = float(np.hypot(*d))
            if length == 0.0:
                continue
            ts = [0.0, 1.0]
            for axis, edge0, step in ((0, grid.x_edge0, grid.dx), (1, grid.y_edge0, -grid.dy)):
                local_edge0 = edge0 - origin[axis]
                lo, hi = sorted(((p[axis] - local_edge0) / step, (q[axis] - local_edge0) / step))
                first, last = int(np.floor(lo)) + 1, int(np.ceil(hi)) - 1
                if last >= first:
                    edges = (edge0 + step * np.arange(first, last + 1)) - origin[axis]
                    ts.extend(((edges - p[axis]) / d[axis]).tolist())
            ts = np.unique(np.clip(ts, 0.0, 1.0))
            mid = p + np.outer((ts[:-1] + ts[1:]) / 2, d)
            ny, nx = grid.shape
            # The grid is closed at its exterior; interior shared edges still have one half-open owner.
            cols = np.clip(np.floor((mid[:, 0] - x_edge0) / grid.dx).astype(np.int64), 0, nx - 1)
            rows = np.clip(np.floor((y_edge0 - mid[:, 1]) / grid.dy).astype(np.int64), 0, ny - 1)
            for row, col, piece in zip(rows, cols, np.diff(ts) * length, strict=True):
                weights[int(row), int(col)] += float(piece)
    return weights


def _polygon_weights(geometry, grid: Grid, origin=(0.0, 0.0)):
    """Exact area per touched cell, and whether each cell centre is inside the polygon."""
    ny, nx = grid.shape
    minx, miny, maxx, maxy = geometry.bounds
    x_edge0, y_edge0 = grid.x_edge0 - origin[0], grid.y_edge0 - origin[1]
    j0 = max(0, int(np.floor((minx - x_edge0) / grid.dx)))
    j1 = min(nx - 1, int(np.floor((maxx - x_edge0) / grid.dx)))
    i0 = max(0, int(np.floor((y_edge0 - maxy) / grid.dy)))
    i1 = min(ny - 1, int(np.floor((y_edge0 - miny) / grid.dy)))
    if j0 > j1 or i0 > i1:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), np.empty(0, bool)
    rows, cols = (a.ravel() for a in np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij"))
    # Intersections at the projected CRS's large absolute coordinates can round a sliver's cuts
    # by a substantial fraction of its width. Translate both operands to feature-local coordinates.
    geometry = shapely.transform(geometry, lambda xy: xy - (minx, miny))
    left = (grid.x_edge0 + grid.dx * cols) - origin[0] - minx
    right = (grid.x_edge0 + grid.dx * (cols + 1)) - origin[0] - minx
    top = (grid.y_edge0 - grid.dy * rows) - origin[1] - miny
    bottom = (grid.y_edge0 - grid.dy * (rows + 1)) - origin[1] - miny
    boxes = shapely.box(left, bottom, right, top)
    shapely.prepare(geometry)
    touch = shapely.intersects(geometry, boxes)
    rows, cols, boxes = rows[touch], cols[touch], boxes[touch]
    inside = shapely.contains(geometry, boxes)
    weight = shapely.area(boxes)
    partial = ~inside
    if partial.any():
        weight[partial] = shapely.area(shapely.intersection(geometry, boxes[partial]))
    centre = shapely.contains_xy(geometry, grid.x[cols] - origin[0] - minx, grid.y[rows] - origin[1] - miny)
    keep = weight > 0
    return rows[keep], cols[keep], weight[keep], centre[keep]


@dataclass(frozen=True)
class Incidence:
    """Sparse many-to-many feature-to-cell weights for one clipped layer on one fixed grid.

    ``table`` has feature_id (int64), cell_i (row, y), cell_j (column, x) (int32) and weight (float64, area in
    square meters or length in meters); polygons add ``centre_inside`` (the cell centre lies in the feature).
    ``features`` has feature_id, measure_full and measure_clipped in the table's feature order. ``pin`` binds the
    layer content, its source file digest and the grid arrays; a different grid or layer has a different pin.
    ``cell_measure`` converts a weight to a covered fraction (cell area; the cell width for a line).
    """

    table: pd.DataFrame
    features: pd.DataFrame
    kind: str
    grid: Grid
    pin: str
    cell_measure: float
    _matrices: dict = field(default_factory=dict, repr=False, compare=False)

    @cached_property
    def _compact(self):
        flat = self.table["cell_i"].to_numpy(np.int64) * self.grid.shape[1] + self.table["cell_j"].to_numpy(np.int64)
        used, columns = np.unique(flat, return_inverse=True)
        rows = pd.Index(self.features["feature_id"]).get_indexer(self.table["feature_id"])
        return used, columns, rows

    @property
    def used_cells(self) -> np.ndarray:
        """Flat (y * nx + x) indices of the cells any feature touches, ascending."""
        return self._compact[0]

    def matrix(self, cover=None) -> sp.csr_matrix:
        """features x used cells; weights for ``cover=None``, else 1 where the cover rule holds.

        ``cover`` is a minimum covered fraction (0 is every touched cell) or "centre" (polygons only).
        """
        key = "weight" if cover is None else cover
        if key not in self._matrices:
            used, columns, rows = self._compact
            weight = self.table["weight"].to_numpy()
            if cover is None:
                data = weight
            elif cover == CENTRE:
                if self.kind != "polygon":
                    raise ValueError("the centre-in-polygon rule exists for polygons only; a line has no centre")
                data = self.table["centre_inside"].to_numpy(np.float64)
            else:
                data = (np.minimum(1.0, weight / self.cell_measure) >= cover).astype(np.float64)
            matrix = sp.csr_matrix((data, (rows, columns)), shape=(len(self.features), len(used)))
            matrix.eliminate_zeros()
            self._matrices[key] = matrix
        return self._matrices[key]


def expected_pin(clipped, grid: Grid) -> str:
    digest = hashlib.sha256()
    for part in (clipped.attrs.get("source_sha256") or "", content_digest(clipped), grid.digest):
        digest.update(part.encode() + b"|")
    return digest.hexdigest()


def build_incidence(clipped, grid: Grid) -> Incidence:
    """Exact feature-to-cell weights; refuses a feature whose weights do not sum to its clipped measure."""
    kind = clipped.attrs.get("kind") or _kind(np.asarray(clipped.geometry.values, dtype=object))
    if clipped["feature_id"].duplicated().any():
        raise ValueError("feature_id must be unique in the incidence")
    ids, rows, cols, weights, centres = [], [], [], [], []
    grid_minx, grid_miny, grid_maxx, grid_maxy = grid.bounds
    # Unit cuts retain local coordinates because projecting their vertices back to large
    # absolute coordinates can lose more than the allowed relative measure of a thin piece.
    if "_local_geometry" in clipped:
        geometry_values = clipped["_local_geometry"].to_numpy()
        origins = clipped[["_origin_x", "_origin_y"]].itertuples(index=False, name=None)
    else:
        geometry_values = clipped.geometry.values
        origins = ((0.0, 0.0) for _ in geometry_values)
    for feature_id, geometry, measure, origin in zip(
        clipped["feature_id"].to_numpy(np.int64), geometry_values, clipped["measure_clipped"], origins, strict=True
    ):
        minx, miny, maxx, maxy = geometry.bounds
        if (minx < grid_minx - origin[0] or miny < grid_miny - origin[1]
                or maxx > grid_maxx - origin[0] or maxy > grid_maxy - origin[1]):
            raise ValueError(f"feature {feature_id} lies outside the grid; cannot conserve its clipped measure")
        if kind == "polygon":
            r, c, w, centre = _polygon_weights(geometry, grid, origin)
            # The cell cuts are computed in feature-local coordinates. Rounding each cut by a few
            # ulps of the local span perturbs area by at most that displacement times the perimeter.
            # Only reconcile a residual within this bound, and only after proving full grid coverage.
            span = max(maxx - minx, maxy - miny, grid.dx, grid.dy)
            roundoff = 16 * np.spacing(span) * geometry.length
            total = w.sum()
            if total > 0 and abs(total - measure) <= max(roundoff, SUM_RTOL * measure):
                w *= measure / total
        else:
            lines = [np.asarray(part.coords) for part in shapely.get_parts(geometry)]
            found = _line_weights(lines, grid, origin)
            r = np.fromiter((k[0] for k in found), np.int64, len(found))
            c = np.fromiter((k[1] for k in found), np.int64, len(found))
            w = np.fromiter(found.values(), np.float64, len(found))
            centre = np.zeros(len(w), dtype=bool)
        ids.append(np.full(len(w), feature_id, dtype=np.int64))
        rows.append(r)
        cols.append(c)
        weights.append(w)
        centres.append(centre)
    table = pd.DataFrame(
        {
            "feature_id": np.concatenate(ids) if ids else np.empty(0, np.int64),
            "cell_i": np.concatenate(rows).astype(np.int32),
            "cell_j": np.concatenate(cols).astype(np.int32),
            "weight": np.concatenate(weights).astype(np.float64),
        }
    )
    if kind == "polygon":
        table["centre_inside"] = np.concatenate(centres)
    features = pd.DataFrame(clipped[["feature_id", "measure_full", "measure_clipped"]]).reset_index(drop=True)
    position = pd.Index(features["feature_id"]).get_indexer(table["feature_id"])
    row_sum = np.bincount(position, weights=table["weight"].to_numpy(), minlength=len(features))
    measure = features["measure_clipped"].to_numpy()
    bad = np.abs(row_sum - measure) > SUM_RTOL * measure
    if bad.any():
        sample = features["feature_id"].to_numpy()[bad][:5].tolist()
        raise ValueError(
            f"{int(bad.sum())} feature(s) have incidence weights that differ from their clipped measure by more than "
            f"{SUM_RTOL} relative (a feature outside the grid?); first ids {sample}"
        )
    cell_measure = grid.cell_area if kind == "polygon" else grid.dx
    return Incidence(table, features, kind, grid, expected_pin(clipped, grid), cell_measure)


def verify_pin(incidence: Incidence, clipped, grid: Grid) -> None:
    if incidence.pin != expected_pin(clipped, grid):
        raise ValueError("the incidence table is not pinned to this layer and grid (sha256 or grid hash differs)")


def centre_outside_weight_share(incidence: Incidence, study_polygon) -> np.ndarray:
    """Per feature, the share of incidence weight on cells whose centre is outside the study polygon."""
    table = incidence.table
    x, y = incidence.grid.centres(table["cell_i"].to_numpy(), table["cell_j"].to_numpy())
    outside = ~shapely.contains_xy(study_polygon, x, y)
    _, _, rows = incidence._compact
    weight = table["weight"].to_numpy()
    total = np.bincount(rows, weights=weight, minlength=len(incidence.features))
    return np.bincount(rows, weights=weight * outside, minlength=len(incidence.features)) / total


# ----------------------------------------------------------------------------------------------------------------
# Exposure
# ----------------------------------------------------------------------------------------------------------------


def _cover_label(cover) -> str:
    return CENTRE if cover == CENTRE else f"f_min={cover:g}"


def _default_covers(incidence: Incidence, covers: Sequence | None) -> Sequence:
    if covers is not None:
        return covers
    return COVERS if incidence.kind == "polygon" else COVERS[:2]


def _require_depth(incidence: Incidence, depth: xr.DataArray, family: str, dims: tuple[str, ...]) -> np.ndarray:
    if family != COUPLED_FAMILY:
        raise ValueError(f"exposure reads the coupled family {COUPLED_FAMILY!r} only, not {family!r}")
    if not isinstance(depth, xr.DataArray) or tuple(depth.dims) != dims:
        raise ValueError(f"depth must be an xarray DataArray with dims {dims}, got {getattr(depth, 'dims', type(depth))}")
    if grid_of(depth).digest != incidence.grid.digest:
        raise ValueError("the depth grid differs from the grid the incidence is pinned to")
    values = np.asarray(depth.values, dtype=np.float64).reshape(-1, incidence.grid.shape[0] * incidence.grid.shape[1])
    return values[:, incidence.used_cells]


def _measures(incidence: Incidence, values: np.ndarray, thresholds: Sequence[float], covers: Sequence):
    """Yield ((threshold, cover), arrays) of shape (features, events) for the (events, used cells) depth values."""
    weight = incidence.matrix()
    finite = np.isfinite(values)
    valid_measure = weight @ finite.T.astype(np.float64)
    clipped = incidence.features["measure_clipped"].to_numpy()[:, None]
    common = {"valid_measure": valid_measure, "missing_measure": np.maximum(clipped - valid_measure, 0.0)}
    n_covered = {cover: np.asarray(incidence.matrix(cover).sum(axis=1)).ravel() for cover in covers}
    valid_covered = {cover: incidence.matrix(cover) @ finite.T.astype(np.float64) for cover in covers}
    for threshold in thresholds:
        with np.errstate(invalid="ignore"):
            hit = (finite & (values >= threshold)).T.astype(np.float64)
        weighted = weight @ hit
        for cover in covers:
            exposed = (incidence.matrix(cover) @ hit) > 0
            unknown = (n_covered[cover][:, None] > 0) & (valid_covered[cover] == 0)
            yield (threshold, cover), {"exposed": exposed, "unknown": unknown, "exposed_measure": weighted, **common}


def _check_edges(depth_edges: Sequence[float]) -> np.ndarray:
    edges = np.asarray(depth_edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 1 or not np.isfinite(edges).all() or (np.diff(edges) <= 0).any():
        raise ValueError(f"depth_edges must be one or more finite, strictly increasing depths, got {depth_edges!r}")
    return edges


def _target_values(incidence: Incidence, xyear_depth: xr.DataArray, targets: Sequence[float]):
    """The (targets, used cells) depth values of cellwise X-year maps, with the targets in ascending order."""
    if not isinstance(xyear_depth, xr.DataArray) or tuple(xyear_depth.dims) != ("target", "y", "x"):
        found = getattr(xyear_depth, "dims", type(xyear_depth))
        raise ValueError(f"xyear_depth must be a DataArray with dims ('target', 'y', 'x'), got {found}")
    if grid_of(xyear_depth).digest != incidence.grid.digest:
        raise ValueError("the depth grid differs from the grid the incidence is pinned to")
    available = np.asarray(xyear_depth.coords["target"].to_numpy(), dtype=np.float64)
    wanted = np.asarray(sorted(float(t) for t in targets), dtype=np.float64)
    if len(wanted) == 0 or len(set(wanted)) != len(wanted):
        raise ValueError(f"targets must be one or more distinct targets, got {targets!r}")
    if missing := [t for t in wanted if t not in available]:
        raise ValueError(f"targets {missing} are not among the depth maps' targets {available.tolist()}")
    order = [int(np.flatnonzero(available == t)[0]) for t in wanted]
    values = np.asarray(xyear_depth.values, dtype=np.float64)[order]
    ny, nx = incidence.grid.shape
    return wanted, values.reshape(len(wanted), ny * nx)[:, incidence.used_cells]


def first_target_labels(targets: Sequence[float]) -> tuple[str, ...]:
    """The ordinal classes of ``feature_first_target``: one per target, ascending, then ``NOT_REACHED``."""
    return (*(f"{t:g}-year" for t in sorted(float(t) for t in targets)), NOT_REACHED)


def feature_first_target(
    incidence: Incidence,
    xyear_depth: xr.DataArray,
    targets: Sequence[float],
    depth_edges: Sequence[float],
    *,
    cover=0.0,
) -> pd.DataFrame:
    """Per feature and depth range, the first computed target whose cellwise X-year depth reaches the range.

    ``depth_edges`` is any number k >= 1 of strictly increasing depths; range i starts at ``depth_edges[i]`` (it
    runs to the next edge, the last to infinity). A feature reaches range i at target X when any cell it covers
    (``cover``: every touched cell by default) has a finite X-year depth of at least the range's lower edge. The
    result is indexed by feature_id with one column per edge (the range's lower edge) of integer ordinal classes:
    the position of the smallest such target among the ascending targets, or ``len(targets)``, the class
    ``NOT_REACHED``, when none reaches it. ``first_target_labels`` names the classes.
    """
    edges = _check_edges(depth_edges)
    wanted, values = _target_values(incidence, xyear_depth, targets)
    covered = incidence.matrix(cover)
    codes = np.full((len(incidence.features), len(edges)), len(wanted), dtype=np.int64)
    finite = np.isfinite(values)
    for position in range(len(wanted) - 1, -1, -1):  # descending, so the smallest reaching target is written last
        with np.errstate(invalid="ignore"):
            reached = np.column_stack(
                [(covered @ (finite[position] & (values[position] >= edge)).astype(np.float64)) > 0 for edge in edges]
            )
        codes[reached] = position
    return pd.DataFrame(codes, index=pd.Index(incidence.features["feature_id"].to_numpy(), name="feature_id"), columns=edges)


def unit_flood_area(
    incidence: Incidence,
    xyear_depth: xr.DataArray,
    targets: Sequence[float],
    depth_edges: Sequence[float],
) -> pd.DataFrame:
    """Per census unit, target and depth range, the clipped area of the unit's cells whose X-year depth is in range.

    ``incidence`` is the polygon incidence of the units. Range i is ``[depth_edges[i], depth_edges[i + 1])`` and the
    last range is ``[depth_edges[-1], inf)``, for any number k >= 1 of strictly increasing edges. A cell without a
    finite depth lies in no range. Long format, one row per unit, target and range: feature_id, target,
    depth_lower_m, depth_upper_m (inf for the last range) and area_m2.
    """
    if incidence.kind != "polygon":
        raise ValueError("a flood area needs a polygon incidence")
    edges = _check_edges(depth_edges)
    wanted, values = _target_values(incidence, xyear_depth, targets)
    weight = incidence.matrix()
    uppers = np.append(edges[1:], np.inf)
    ids = incidence.features["feature_id"].to_numpy()
    frames = []
    for position, target in enumerate(wanted):
        depth = values[position]
        finite = np.isfinite(depth)
        for lower, upper in zip(edges, uppers, strict=True):
            with np.errstate(invalid="ignore"):
                inside = (finite & (depth >= lower) & (depth < upper)).astype(np.float64)
            frames.append(
                pd.DataFrame(
                    {
                        "feature_id": ids,
                        "target": target,
                        "depth_lower_m": lower,
                        "depth_upper_m": upper,
                        "area_m2": weight @ inside,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def exposure_by_feature(
    incidence: Incidence,
    depth: xr.DataArray,
    *,
    family: str,
    thresholds: Sequence[float] = THRESHOLDS_M,
    covers: Sequence | None = None,
) -> pd.DataFrame:
    """Exposure of every feature to a 2-D (y, x) depth map such as the X-year point map.

    One row per feature, threshold and cover rule. ``exposed`` (the any-cell rule: some covered finite cell is at or
    above the threshold) and ``max_depth_m`` (the largest finite covered depth, NaN when none) are two forms of one
    rule: ``max_depth_m >= threshold`` equals ``exposed``. ``exposed_measure`` is the weighted rule, the measure on
    finite cells at or above the threshold; it does not depend on the cover rule. ``status`` is exposed,
    not_exposed or unknown (covered cells exist and none has a finite depth). ``equivalent_weight`` is ``exposed``
    times measure_clipped over measure_full.
    """
    values = _require_depth(incidence, depth, family, ("y", "x"))
    covers = _default_covers(incidence, covers)
    features = incidence.features
    frames = []
    max_depth = {}
    for cover in covers:
        matrix = incidence.matrix(cover)
        row = np.where(np.isfinite(values[0]), values[0], -np.inf)[matrix.indices]
        out = np.full(matrix.shape[0], -np.inf)
        occupied = np.flatnonzero(np.diff(matrix.indptr) > 0)
        if len(occupied):
            out[occupied] = np.maximum.reduceat(row, matrix.indptr[:-1][occupied])
        max_depth[cover] = np.where(np.isneginf(out), np.nan, out)
    equivalent = (features["measure_clipped"] / features["measure_full"]).to_numpy()
    for (threshold, cover), found in _measures(incidence, values, thresholds, covers):
        exposed = found["exposed"][:, 0]
        unknown = found["unknown"][:, 0]
        frames.append(
            pd.DataFrame(
                {
                    "feature_id": features["feature_id"].to_numpy(),
                    "threshold_m": threshold,
                    "cover": _cover_label(cover),
                    "status": np.where(exposed, "exposed", np.where(unknown, "unknown", "not_exposed")),
                    "exposed": exposed,
                    "max_depth_m": max_depth[cover],
                    "exposed_measure": found["exposed_measure"][:, 0],
                    "valid_measure": found["valid_measure"][:, 0],
                    "missing_measure": found["missing_measure"][:, 0],
                    "measure_clipped": features["measure_clipped"].to_numpy(),
                    "measure_full": features["measure_full"].to_numpy(),
                    "equivalent_weight": exposed * equivalent,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def event_exposure(
    incidence: Incidence,
    depth: xr.DataArray,
    *,
    family: str,
    thresholds: Sequence[float] = THRESHOLDS_M,
    covers: Sequence | None = None,
    groups: Sequence | None = None,
) -> pd.DataFrame:
    """Per-event exposure totals of an (event, y, x) peak-depth stack, by group (default one group "all").

    One row per event position, group, threshold and cover rule. Counts: n_features, n_exposed, n_unknown (the other
    features are not exposed) and equivalent_count (exposed features weighted by measure_clipped over measure_full).
    Measures: measure_clipped, exposed_measure_any_cell (measure_clipped of the exposed features), exposed_measure
    (weighted rule) and valid_measure. These are totals of an event's peak depths, a different quantity from the
    exposure of a cellwise X-year depth map.
    """
    values = _require_depth(incidence, depth, family, ("event", "y", "x"))
    covers = _default_covers(incidence, covers)
    features = incidence.features
    labels = np.full(len(features), "all", dtype=object) if groups is None else np.asarray(groups, dtype=object)
    if len(labels) != len(features):
        raise ValueError("groups must hold one label per feature")
    names, codes = np.unique(labels.astype(str), return_inverse=True)
    grouping = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(names), len(codes)))
    clipped = features["measure_clipped"].to_numpy()[:, None]
    equivalent = clipped / features["measure_full"].to_numpy()[:, None]
    n_events = values.shape[0]
    frames = []
    for (threshold, cover), found in _measures(incidence, values, thresholds, covers):
        exposed = found["exposed"].astype(np.float64)
        columns = {
            "n_features": np.broadcast_to(grouping @ np.ones((len(features), 1)), (len(names), n_events)),
            "n_exposed": grouping @ exposed,
            "n_unknown": grouping @ found["unknown"].astype(np.float64),
            "equivalent_count": grouping @ (exposed * equivalent),
            "measure_clipped": np.broadcast_to(grouping @ clipped, (len(names), n_events)),
            "exposed_measure_any_cell": grouping @ (exposed * clipped),
            "exposed_measure": grouping @ found["exposed_measure"],
            "valid_measure": grouping @ found["valid_measure"],
        }
        frames.append(
            pd.DataFrame(
                {
                    "event_position": np.tile(np.arange(n_events), len(names)),
                    "group": np.repeat(names, n_events),
                    "threshold_m": threshold,
                    "cover": _cover_label(cover),
                    **{name: np.asarray(array).reshape(-1) for name, array in columns.items()},
                }
            )
        )
    result = pd.concat(frames, ignore_index=True)
    for name in ("n_features", "n_exposed", "n_unknown"):
        result[name] = np.rint(result[name]).astype(np.int64)
    return result


# ----------------------------------------------------------------------------------------------------------------
# Units and ratios of sums
# ----------------------------------------------------------------------------------------------------------------


def split_by_units(clipped, units, unit_column: str):
    """Split each clipped feature by the units it crosses (the deterministic rule); a piece is a new feature.

    The result has a new unique ``feature_id``, ``source_id`` (the original id), ``unit`` and the piece's
    ``measure_clipped``; ``measure_full`` stays the whole feature's, so the equivalent weight of a piece is its share
    of the feature. The pieces plus the genuinely unassigned remainder conserve the clipped measure. Shared
    boundaries and overlaps belong to the first incident unit in input row order; other source features remain
    independent. Unassigned measure is reported in ``attrs['unassigned_measure']``.
    The active geometry is in the input CRS for mapping. The local geometry and its translation
    origin are retained alongside it for measure and incidence calculations: translating the cut
    vertices back to absolute coordinates can round away a significant fraction of a thin piece.
    """
    import geopandas

    kind = clipped.attrs["kind"]
    geometry = np.asarray(clipped.geometry.values, dtype=object)
    unit_geometry = np.asarray(units.geometry.values, dtype=object)
    tree = shapely.STRtree(unit_geometry)
    feature_index, unit_index = tree.query(geometry, predicate="intersects")
    order = np.lexsort((unit_index, feature_index))
    feature_index, unit_index = feature_index[order], unit_index[order]
    source_rows, unit_rows, pieces, local_pieces, origins, measures = [], [], [], [], [], []
    unassigned = clipped["measure_clipped"].to_numpy().copy()
    for source, candidates in pd.Series(unit_index, index=feature_index).groupby(level=0, sort=False):
        original = geometry[source]
        origin = np.asarray(original.bounds[:2])
        local = lambda geom: shapely.transform(geom, lambda xy: xy - origin)
        remaining = local(original)
        start = len(measures)
        for unit in candidates:
            boundary = local(unit_geometry[unit])
            piece = _keep_dimension(np.array([shapely.intersection(remaining, boundary)]), kind)[0]
            measure = float(_measure(piece, kind))
            if measure <= 0:
                continue
            # Subtract the unit polygon, not the rounded intersection geometry.
            remaining = _keep_dimension(np.array([shapely.difference(remaining, boundary)]), kind)[0]
            source_rows.append(source)
            unit_rows.append(unit)
            local_pieces.append(piece)
            origins.append(origin)
            pieces.append(shapely.transform(piece, lambda xy: xy + origin))
            measures.append(measure)
            if remaining.is_empty:
                break
        remainder = float(_measure(remaining, kind))
        assigned = sum(measures[start:])
        expected = unassigned[source]
        if not np.isclose(assigned + remainder, expected, rtol=SUM_RTOL, atol=0):
            raise ValueError(f"unit split does not conserve clipped measure for feature {clipped['feature_id'].iloc[source]}")
        unassigned[source] = remainder
    feature_index = np.asarray(source_rows, dtype=np.intp)
    unit_index = np.asarray(unit_rows, dtype=np.intp)
    measure = np.asarray(measures, dtype=np.float64)
    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 2)
    out = geopandas.GeoDataFrame(
        {
            "feature_id": np.arange(len(pieces), dtype=np.int64),
            "source_id": clipped["feature_id"].to_numpy()[feature_index],
            "unit": units[unit_column].to_numpy()[unit_index],
            "measure_full": clipped["measure_full"].to_numpy()[feature_index],
            "measure_clipped": measure,
            "_local_geometry": local_pieces,
            "_origin_x": origins[:, 0],
            "_origin_y": origins[:, 1],
        },
        geometry=pieces,
        crs=clipped.crs,
    )
    out.attrs.update(kind=kind, source_sha256=clipped.attrs.get("source_sha256"))
    out.attrs["unassigned_measure"] = float(unassigned.sum())
    return out


def largest_overlap_units(clipped, units, unit_column: str) -> pd.Series:
    """The labeled alternative: each feature goes whole to the unit that overlaps it most (ties to the first)."""
    geometry = np.asarray(clipped.geometry.values, dtype=object)
    unit_geometry = np.asarray(units.geometry.values, dtype=object)
    feature_index, unit_index = shapely.STRtree(unit_geometry).query(geometry, predicate="intersects")
    measure = _measure(shapely.intersection(geometry[feature_index], unit_geometry[unit_index]), clipped.attrs["kind"])
    keep = measure > 0
    feature_index, unit_index, measure = feature_index[keep], unit_index[keep], measure[keep]
    order = np.lexsort((unit_index, -measure, feature_index))
    feature_index, unit_index = feature_index[order], unit_index[order]
    _, first = np.unique(feature_index, return_index=True)
    return pd.Series(
        units[unit_column].to_numpy()[unit_index[first]],
        index=pd.Index(clipped["feature_id"].to_numpy()[feature_index[first]], name="feature_id"),
    )


def aggregate(
    exposure: pd.DataFrame,
    unit_labels: pd.Series,
    *,
    unit_clipped_area_m2: Mapping | None = None,
    min_unit_area_m2: float | None = None,
) -> pd.DataFrame:
    """Unit-level exposure as ratios of sums of clipped measure over the features of each unit.

    ``unit_labels`` is indexed by feature_id. Shares: share_any_cell (measure_clipped of exposed features over the
    unit's measure_clipped), share_weighted (the weighted rule) and valid_share (the measure on finite cells), each
    in [0, 1]. n_exposed + n_not_exposed + n_unknown equals n_features. ``interpret`` is False for a unit whose
    clipped area (``unit_clipped_area_m2``) is under ``min_unit_area_m2`` (ten cells), shown with its n and not read.
    """
    labelled = exposure.assign(unit=exposure["feature_id"].map(unit_labels))
    if labelled["unit"].isna().any():
        raise ValueError("every feature needs a unit label")
    labelled = labelled.assign(
        exposed_clipped=labelled["exposed"] * labelled["measure_clipped"],
        unknown=(labelled["status"] == "unknown").astype(np.int64),
        not_exposed=(labelled["status"] == "not_exposed").astype(np.int64),
        equivalent=labelled["measure_clipped"] / labelled["measure_full"],
        exposed_n=labelled["exposed"].astype(np.int64),
    )
    labelled["equivalent_exposed"] = labelled["exposed"] * labelled["equivalent"]
    by = labelled.groupby(["unit", "threshold_m", "cover"], sort=True)
    out = by.agg(
        n_features=("feature_id", "size"),
        n_exposed=("exposed_n", "sum"),
        n_not_exposed=("not_exposed", "sum"),
        n_unknown=("unknown", "sum"),
        equivalent_count=("equivalent", "sum"),
        equivalent_exposed_count=("equivalent_exposed", "sum"),
        measure_clipped=("measure_clipped", "sum"),
        exposed_measure_any_cell=("exposed_clipped", "sum"),
        exposed_measure=("exposed_measure", "sum"),
        valid_measure=("valid_measure", "sum"),
    ).reset_index()
    total = out["measure_clipped"]
    out["share_any_cell"] = (out["exposed_measure_any_cell"] / total).clip(0, 1)
    out["share_weighted"] = (out["exposed_measure"] / total).clip(0, 1)
    out["valid_share"] = (out["valid_measure"] / total).clip(0, 1)
    if unit_clipped_area_m2 is not None:
        if min_unit_area_m2 is None:
            raise ValueError("min_unit_area_m2 is required with unit_clipped_area_m2")
        out["interpret"] = out["unit"].map(unit_clipped_area_m2).ge(min_unit_area_m2)
    else:
        out["interpret"] = True
    return out


# ----------------------------------------------------------------------------------------------------------------
# Members against the full model
# ----------------------------------------------------------------------------------------------------------------

TOTAL_COLUMNS = (
    "n_exposed",
    "n_unknown",
    "equivalent_count",
    "exposed_measure_any_cell",
    "exposed_measure",
    "valid_measure",
)
KEYS = ["event_position", "group", "threshold_m", "cover"]


def member_event_exposure(
    incidence: Incidence,
    stacks: Mapping[str, xr.DataArray],
    event_ids: Mapping[str, Sequence[str]],
    *,
    full: str,
    family: str,
    thresholds: Sequence[float] = THRESHOLDS_M,
    covers: Sequence | None = None,
    groups: Sequence | None = None,
) -> pd.DataFrame:
    """Per-member event totals and the member-minus-full difference (a model-fidelity difference).

    The incidence table is built once and shared; every member's stack must be in the same event order as ``full``
    (``bundle.pair_events`` aligns a bundle, and the event ids it returns are the ``event_ids`` here) or the call is
    refused. ``<column>_diff`` is member minus full at the same event, group, threshold and cover rule; the full
    member's difference is zero.
    """
    if full not in stacks:
        raise ValueError(f"the full member {full!r} is not among the stacks")
    reference = list(event_ids[full])
    if pd.Index(reference).has_duplicates or pd.isna(reference).any():
        raise ValueError("event ids must be unique and nonmissing")
    frames = {}
    for name, stack in stacks.items():
        if list(event_ids[name]) != reference or stack.sizes["event"] != len(reference):
            raise ValueError(f"member {name!r} event order differs from the full member's")
        frames[name] = event_exposure(
            incidence, stack, family=family, thresholds=thresholds, covers=covers, groups=groups
        )
    base = frames[full].set_index(KEYS)
    out = []
    for name, frame in frames.items():
        indexed = frame.set_index(KEYS)
        diff = indexed[list(TOTAL_COLUMNS)] - base[list(TOTAL_COLUMNS)]
        combined = indexed.join(diff.add_suffix("_diff")).reset_index()
        combined.insert(0, "member", name)
        combined["event_id"] = combined["event_position"].map(dict(enumerate(reference)))
        out.append(combined)
    return pd.concat(out, ignore_index=True)


def event_totals_frequency(
    totals: pd.DataFrame,
    record: EventRecord,
    *,
    full: str,
    measure: str = "equivalent_count",
    targets: Sequence[float] = POINT_TARGETS,
    ci_targets: Sequence[float] = CI_TARGETS,
    seed: int = SEED,
    n_samples: int = N_SAMPLES,
    ci_alpha: float = CI_ALPHA,
) -> pd.DataFrame:
    """Return-period labelling of per-event totals with the paired member-against-full contrast.

    Each member's 71 (here, as many as ``record`` has) per-event totals of ``measure`` are ranked and resampled
    with ``bootstrap.bootstrap_columns`` on the shared year draws. Intervals exist only at ``ci_targets``; every other
    target is a point with NaN bounds and the label "point only". The totals' event order is ``record``'s order.
    """
    axes = ["group", "threshold_m", "cover"]
    columns = pd.MultiIndex.from_frame(totals[axes].drop_duplicates())
    members = list(dict.fromkeys(totals["member"]))
    reference = pd.Index(record.events["event_id"])
    if reference.has_duplicates or reference.hasnans:
        raise ValueError("record event ids must be unique and nonmissing")
    positions = pd.RangeIndex(len(reference), name="event_position")
    keys = ["member", *KEYS]
    if full not in members or totals[[*keys, "event_id"]].isna().any().any() or totals.duplicated(keys).any():
        raise ValueError("totals must have unique, complete member/event/group/threshold/cover keys including full")
    if not totals["event_position"].isin(positions).all():
        raise ValueError("the totals' event positions do not match the record's events")
    expected_ids = totals["event_position"].map(dict(enumerate(reference)))
    if not totals["event_id"].eq(expected_ids).all():
        raise ValueError("the totals' event ids do not match the record's event order")
    values = {}
    for member in members:
        part = totals[totals["member"] == member]
        if len(part) != len(positions) * len(columns):
            raise ValueError("the totals must have every event for every group, threshold and cover")
        matrix = part.pivot(index="event_position", columns=axes, values=measure)
        values[member] = matrix.reindex(index=positions, columns=columns).to_numpy(np.float64)
    contrasts = [(("exposure", member), ("exposure", full)) for member in members if member != full]
    families, intervals = bootstrap_columns(
        values, record, contrasts=contrasts, targets=targets, seed=seed, n_samples=n_samples, ci_alpha=ci_alpha
    )
    rows = []

    def emit(member, kind, interval):
        for t_index, target in enumerate(targets):
            has_ci = target in tuple(ci_targets)
            for c_index, (group, threshold, cover) in enumerate(columns):
                rows.append(
                    {
                        "member": member,
                        "kind": kind,
                        "group": group,
                        "threshold_m": threshold,
                        "cover": cover,
                        "return_period_years": target,
                        "point": float(interval.point[t_index, c_index]),
                        "lower": float(interval.lower[t_index, c_index]) if has_ci else np.nan,
                        "upper": float(interval.upper[t_index, c_index]) if has_ci else np.nan,
                        "interval": PAIRED_BOOTSTRAP if has_ci else POINT_ONLY,
                    }
                )

    for member in members:
        emit(member, "member", families[member])
    for (left, right), interval in intervals.items():
        emit(left[1], f"minus {right[1]}", interval)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------------------------------------------


def layer_manifest_entry(
    staged: Mapping, clipped, *, product_date: str | None, layer_id: str | None = None
) -> dict:
    """One layer's manifest record from the staged manifest entry and the clip counts; no feature data."""
    keys = ("url", "service_name", "pages_sha256", "raw_geojson_sha256", "gpkg_sha256", "source_crs_wkid", "crs")
    entry = {key: staged.get(key) for key in keys}
    # The staging manifest describes the as-served CRS separately from the service's
    # advertised WKID. Reconstruct a reference pipeline without claiming the historical
    # exact operation (its PROJ version and selected operation were not persisted).
    stored, marker, served = (staged.get("crs") or "").partition(" (reprojected from ")
    if marker and served.endswith(" as served)"):
        served = served.removesuffix(" as served)")
        entry["as_served_crs"] = served
        entry["staging_transformation"] = {
            **transformation_record(served, stored),
            "provenance": "reconstructed from staged CRS description; historical operation not recorded",
        }
    entry.update(clipped.attrs.get("provenance", {}))
    entry.update(
        service_layer_id=layer_id or str(staged["url"]).rstrip("/").rsplit("/", 1)[-1],
        retrieved_utc=staged.get("retrieved_utc"),
        product_date=product_date,
        counts=clipped.attrs["counts"],
        n_zero_measure_dropped=clipped.attrs["counts"]["n_zero_measure_dropped"],
    )
    return entry


def build_manifest(
    layers: Mapping[str, dict],
    grid: Grid,
    study_polygon_sha256: str,
    *,
    retrieved_utc: str,
    transformation: Mapping | None = None,
) -> dict:
    """The exposure inputs manifest: layers, grid hashes, study polygon, licence statement and uncertainty notes."""
    return {
        "retrieved_utc": retrieved_utc,
        "layers": {
            name: {**layer, "retrieved_utc": layer.get("retrieved_utc") or retrieved_utc}
            for name, layer in layers.items()
        },
        "grid": {
            "digest": grid.digest,
            "x_sha256": hashlib.sha256(grid.x.astype("<f8").tobytes()).hexdigest(),
            "y_sha256": hashlib.sha256(grid.y.astype("<f8").tobytes()).hexdigest(),
            "shape": list(grid.shape),
            "spacing_m": [grid.dx, grid.dy],
            "edge_convention": "cell centre plus or minus half spacing",
        },
        "study_polygon_sha256": study_polygon_sha256,
        "transformation": dict(transformation or transformation_record(DECLARED_SERVICE_CRS)),
        "transformation_provenance": "reference pipeline for the declared service CRS; not proof of application",
        "licence_statement": LICENCE_STATEMENT,
        "uncertainty_notes": list(UNCERTAINTY_NOTES),
    }


def write_manifest(manifest: Mapping, path: str | Path) -> None:
    Path(path).write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
