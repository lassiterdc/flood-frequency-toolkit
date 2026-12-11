"""Cell-based conditional EDA of a pruned SWMM member against the full member (G96 Q3, G97 Q1).

The member-minus-full X-year depth difference is stratified by two conditions that are never read from
the member itself: the reference depth class (from the full member's point X-year map) and the distance
from the cell to the nearest link that the full network has and the member lacks. Both are conditions,
not regions, and no external layer is used.

Population and denominators. A cell takes part when it is inside the study area. It is valid for a target
when the full and the member X-year depths are both finite; any other study cell is counted in ``n_invalid``
of its stratum (a cell whose full depth is not finite falls in reference class -1, "unknown reference") and
is never read as dry or as zero. Per stratum, ``n_valid + n_invalid`` over all strata of a target equals the
number of study cells. Shares are ratios of counts (``n_shallower / n_valid``), so strata pool by summing
counts, never by averaging shares.

Uncertainty. Reference classes and distance bands are fixed from the point map and are not re-classified per
bootstrap draw, so an interval conditions on that classification and excludes classification uncertainty.
Intervals come from the same shared-year draw plan and rank schedule as ``resolution.compare_depth`` and
exist only at ``ci_targets``; every other target is reported as a point only, and its bounds are NaN.

Every number is a screening description of where a pruned network differs from the full one. A difference
of member minus full is a model-fidelity difference, not an exposure, a hazard or a consequence.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
import xarray as xr

from .bootstrap import (
    EventRecord,
    MemoryEnvelope,
    VenueDecisionRequired,
    _sample_depths,
    _sample_ranks,
    draw_event_indices,
    shared_year_draws,
)
from .bundle import load_bundle, pair_events
from .config import ProjectConfig
from .resolution import _FLOAT, NetworkComparison, _events, _measured, _shape, _targets, _tile, _tile_rows, _xyear

# Depth class = number of edges at or below the depth: 0 dry, 1 shallow, 2 moderate, 3 deep. A depth exactly
# on an edge goes to the higher class. The edges are the deck's flooding threshold and depth bands (metres).
DEPTH_EDGES = (0.01, 0.1, 0.3)
# Band k = number of edges at or below the distance to the nearest removed link (metres). The second set is
# the sensitivity run; the default edges are a preference, not a finding.
DISTANCE_EDGES_M = (10.0, 25.0, 50.0, 100.0)
SENSITIVITY_DISTANCE_EDGES_M = (5.0, 15.0, 30.0, 60.0)
MATERIAL_DIFFERENCE_M = 0.1
MIN_STRATUM_CELLS = 100
UNKNOWN_CLASS = -1
POINT_ONLY = "point only"
PAIRED_BOOTSTRAP = "paired bootstrap"

TABLE_COLUMNS = (
    "member",
    "reference",
    "target",
    "ref_class",
    "band",
    "n_valid",
    "n_invalid",
    "area_m2",
    "median_diff_m",
    "mean_diff_m",
    "n_shallower",
    "n_deeper",
    "n_false_dry",
    "n_false_wet",
    "share_shallower",
    "share_deeper",
    "share_shallower_lower",
    "share_shallower_upper",
    "share_deeper_lower",
    "share_deeper_upper",
    "false_dry",
    "false_wet",
    "interval",
    "interpreted",
)

_FIXTURE_CELLS = 64


def _classify(values: np.ndarray, edges: Sequence[float], none: int) -> np.ndarray:
    """Number of edges at or below each value, as int8; ``none`` where the value is not finite."""
    values = np.asarray(values)
    # Edges take the dtype of the values, so a float32 depth of 0.01 sits on the 0.01 edge.
    boundary = np.asarray(edges, dtype=values.dtype if values.dtype.kind == "f" else np.float64)
    if np.any(np.diff(boundary) <= 0):
        raise ValueError("edges must increase strictly")
    result = np.searchsorted(boundary, values, side="right").astype(np.int8)
    result[~np.isfinite(values)] = none
    return result


def depth_class(depth: np.ndarray, edges: Sequence[float] = DEPTH_EDGES) -> np.ndarray:
    """Depth class of each cell as int8: the number of ``edges`` at or below the depth, -1 where not finite."""
    return _classify(depth, edges, UNKNOWN_CLASS)


def distance_band(distance: np.ndarray, edges: Sequence[float] = DISTANCE_EDGES_M) -> np.ndarray:
    """Distance band of each cell as int8: the number of ``edges`` at or below the distance, -1 where not finite."""
    return _classify(distance, edges, UNKNOWN_CLASS)


def removed_links(full: xr.Dataset, member: xr.Dataset) -> tuple[str, ...]:
    """Sorted ids of the links the full geometry holds and the member lacks.

    A member that holds a link the full network lacks, or a geometry that repeats a link id, is refused: a
    removal is defined only for a member that is a subset of the full network.
    """
    ids = {}
    for label, geometry in (("full", full), ("member", member)):
        values = np.asarray(geometry["link_id"].values).astype(str).tolist()
        if len(set(values)) != len(values):
            repeated = next(value for value in values if values.count(value) > 1)
            raise ValueError(f"{label}: duplicate link id {repeated!r}")
        ids[label] = set(values)
    if extra := sorted(ids["member"] - ids["full"]):
        raise ValueError(f"member: link {extra[0]!r} is not a link of full ({len(extra)} in all)")
    return tuple(sorted(ids["full"] - ids["member"]))


def link_lines(geometry: xr.Dataset, link_ids: Sequence[str]) -> tuple[shapely.LineString, ...]:
    """The polyline of each link: its from-node, its stored vertices in order, its to-node.

    Nothing is constructed for a link whose geometry is missing: an unknown link or a link endpoint without
    a node coordinate raises ``ValueError`` naming it, and so does a non-finite node or vertex coordinate, which
    would otherwise make the line silently drop out of a nearest-link search.
    """
    node = {
        str(name): (float(x), float(y))
        for name, x, y in zip(
            geometry["node_id"].values, geometry["node_x"].values, geometry["node_y"].values, strict=True
        )
    }
    link = {
        str(name): (str(a), str(b))
        for name, a, b in zip(
            geometry["link_id"].values, geometry["link_from"].values, geometry["link_to"].values, strict=True
        )
    }
    vertices: dict[str, list[tuple[float, float]]] = {}
    for name, x, y in zip(
        geometry["vertex_link"].values, geometry["vertex_x"].values, geometry["vertex_y"].values, strict=True
    ):
        vertices.setdefault(str(name), []).append((float(x), float(y)))
    lines = []
    for name in link_ids:
        if name not in link:
            raise ValueError(f"link {name!r} is not in the geometry")
        start, end = link[name]
        for endpoint in (start, end):
            if endpoint not in node:
                raise ValueError(f"link {name!r}: node {endpoint!r} has no coordinate")
        points = [node[start], *vertices.get(name, []), node[end]]
        if not np.isfinite(points).all():
            raise ValueError(f"link {name!r}: a node or vertex coordinate is not finite")
        lines.append(shapely.LineString(points))
    return tuple(lines)


def check_geometry_extent(geometry: xr.Dataset, x: np.ndarray, y: np.ndarray) -> None:
    """Refuse a geometry with a node or link vertex outside the depth grid's extent, or not finite.

    The network geometry carries no CRS, so this containment is the assertion that its coordinates are in
    the grid's projected CRS.
    """
    for kind, ids, xs, ys in (
        ("node", "node_id", "node_x", "node_y"),
        ("vertex", "vertex_link", "vertex_x", "vertex_y"),
    ):
        px, py = geometry[xs].values, geometry[ys].values
        outside = ~((px >= np.min(x)) & (px <= np.max(x)) & (py >= np.min(y)) & (py <= np.max(y)))
        if outside.any():
            first = int(np.flatnonzero(outside)[0])
            raise ValueError(
                f"{kind} of {str(geometry[ids].values[first])!r} at ({px[first]}, {py[first]}) is outside the "
                f"depth grid extent or not finite; {int(outside.sum())} of {outside.size} {kind}s are, "
                "so the CRS is not the grid's"
            )


def removed_link_distance(
    x: np.ndarray, y: np.ndarray, lines: Sequence[shapely.LineString], study_area: np.ndarray
) -> np.ndarray:
    """Metres from each study cell centre to the nearest of ``lines``; NaN outside the study area.

    Returned as float64 (ny, nx) in the units of the coordinates; ``y`` may be in any order. No lines is
    refused, because the full member has no removed links and a distance to nothing is not a number.
    """
    x, y, study_area = np.asarray(x), np.asarray(y), np.asarray(study_area, dtype=bool)
    if study_area.shape != (y.size, x.size):
        raise ValueError(f"study_area has shape {study_area.shape} for a {y.size} by {x.size} grid")
    if not len(lines):
        raise ValueError("no removed links: the distance to nothing is undefined")
    rows, columns = np.nonzero(study_area)
    tree = shapely.STRtree(list(lines))
    found, distance = tree.query_nearest(shapely.points(x[columns], y[rows]), return_distance=True, all_matches=False)
    result = np.full(study_area.shape, np.nan)
    result[rows[found[0]], columns[found[0]]] = distance
    return result


@dataclass(frozen=True)
class BinnedDifference:
    """Member minus reference X-year depth per target, summarised by reference class and distance band.

    ``table`` is tidy, one row per (target, reference class, band) with the columns of ``TABLE_COLUMNS``;
    reference class -1 is the unknown-reference population. The arrays are on the bundle grid: ``point``
    is the member minus reference difference, and the two class arrays are the classes the strata used.
    """

    member: str
    reference: str
    targets: tuple[float, ...]
    ci_targets: tuple[float, ...]
    table: pd.DataFrame
    reference_class: np.ndarray
    member_class: np.ndarray
    point: np.ndarray
    band: np.ndarray
    cell_area_m2: float


@dataclass
class _Counts:
    """Per (target, stratum) counts, and per (draw, interval target, stratum) shallower and deeper counts."""

    n_valid: np.ndarray
    n_invalid: np.ndarray
    shallower: np.ndarray
    deeper: np.ndarray
    false_dry: np.ndarray
    false_wet: np.ndarray
    total: np.ndarray
    draws: np.ndarray

    @classmethod
    def empty(cls, n_targets: int, n_strata: int, n_samples: int, n_intervals: int) -> "_Counts":
        grid = (n_targets, n_strata)
        return cls(
            *(np.zeros(grid, dtype=np.int64) for _ in range(6)),
            np.zeros(grid, dtype=np.float64),
            np.zeros((n_samples if n_intervals else 0, n_intervals, n_strata, 2), dtype=np.int64),
        )


def _grid_spacing(x: np.ndarray, y: np.ndarray) -> float:
    """Cell area of a regular grid; a grid that is not regular, or has an axis of one cell, is refused."""
    steps = []
    for axis in (x, y):
        if axis.size < 2:
            raise ValueError("the grid needs at least two cells along each axis to give a cell area")
        step = np.abs(np.diff(axis))
        if not np.allclose(step, step[0], rtol=1e-9, atol=0):
            raise ValueError("the grid spacing is not regular")
        steps.append(float(step[0]))
    return steps[0] * steps[1]


def _tile_statistics(
    reference: np.ndarray,
    member: np.ndarray,
    study: np.ndarray,
    band: np.ndarray,
    counts: _Counts,
    *,
    plan: tuple,
    n_years: int,
    targets: tuple[float, ...],
    ci_index: Sequence[int],
    n_bands: int,
    depth_edges: Sequence[float],
    material_m: float,
):
    """Accumulate one (event, cell) tile into ``counts``; return its point difference and the two classes."""
    n_strata = counts.n_valid.shape[1]
    reference_depth = _xyear(reference, n_years, targets)
    member_depth = _xyear(member, n_years, targets)
    difference = member_depth - reference_depth
    reference_class = depth_class(reference_depth, depth_edges)
    member_class = depth_class(member_depth, depth_edges)
    valid = study & np.isfinite(reference_depth) & np.isfinite(member_depth)
    invalid = study & ~valid
    stratum = (reference_class.astype(np.int64) + 1) * n_bands + band
    for index in range(len(targets)):
        at = stratum[index]
        flags = {
            "n_valid": valid[index],
            "n_invalid": invalid[index],
            "shallower": valid[index] & (difference[index] < -material_m),
            "deeper": valid[index] & (difference[index] > material_m),
            "false_dry": valid[index] & (reference_class[index] >= 1) & (member_class[index] == 0),
            "false_wet": valid[index] & (reference_class[index] == 0) & (member_class[index] >= 1),
        }
        for name, flag in flags.items():
            getattr(counts, name)[index] += np.bincount(at[flag], minlength=n_strata)
        counts.total[index] += np.bincount(
            at[valid[index]], weights=difference[index][valid[index]].astype(np.float64), minlength=n_strata
        )
    if plan:
        cells = {}
        for name, values in (("reference", reference), ("member", member)):
            block = np.array(values.T, order="C")
            block[~np.isfinite(block).all(axis=1)] = 0
            cells[name] = block
        sampled = {name: np.empty((len(ci_index), reference.shape[1]), dtype=_FLOAT) for name in cells}
        for draw, (indices, ranks) in enumerate(plan):
            for name, block in cells.items():
                _sample_depths(block, indices, ranks, sampled[name])
            delta = sampled["member"] - sampled["reference"]
            for position, index in enumerate(ci_index):
                at, ok = stratum[index], valid[index]
                for slot, flag in enumerate((delta[position] < -material_m, delta[position] > material_m)):
                    counts.draws[draw, position, :, slot] += np.bincount(at[ok & flag], minlength=n_strata)
    return difference, reference_class, member_class


def binned_difference(
    reference: ProjectConfig,
    member: ProjectConfig,
    *,
    band: np.ndarray,
    study_area: np.ndarray,
    family: str = "tritonswmm",
    targets: Sequence[float],
    ci_targets: Sequence[float],
    seed: int,
    n_samples: int,
    ci_alpha: float,
    tile_cells: int,
    memory_budget_bytes: int,
    depth_edges: Sequence[float] = DEPTH_EDGES,
    material_m: float = MATERIAL_DIFFERENCE_M,
    n_bands: int | None = None,
) -> BinnedDifference:
    """Member minus reference X-year depth by reference depth class and distance band, per target.

    ``band`` is a (y, x) int array from ``distance_band`` and must be nonnegative on every study cell;
    ``n_bands`` defaults to the band count ``DISTANCE_EDGES_M`` gives, so every member's table holds the same bands
    whether or not a far band is populated; a band at or above it is refused. Reference classes come from the
    reference's own point map (see the module docstring for the denominator, validity and interval rules). The two
    bundles are paired as ``resolution.compare_depth`` pairs them, and an interval at a ci target comes from
    the same draw plan: ``shared_year_draws`` over the coverage roster, ``draw_event_indices`` and the rank
    schedule, with the share of each stratum shallower or deeper than ``material_m`` recomputed on every
    draw's cellwise X-year depths. Depth is read in blocks of whole grid rows and priced first: a total over
    ``memory_budget_bytes`` raises ``VenueDecisionRequired``, which names the budget.
    """
    targets, ci_targets = _targets(targets, ci_targets)
    if n_samples < 1 or not 0 < ci_alpha < 1 or material_m <= 0:
        raise ValueError("n_samples must be positive, ci_alpha between zero and one, and material_m positive")
    n_events, ny, nx = _shape(reference, family)
    other_events, *other_grid = _shape(member, family)
    if (n_events, ny, nx) != (other_events, *other_grid):
        raise ValueError(f"{reference.project} and {member.project}: depth shapes differ")
    band, study_area = np.asarray(band), np.asarray(study_area, dtype=bool)
    if band.shape != (ny, nx) or study_area.shape != (ny, nx):
        raise ValueError(f"band and study_area must have the grid shape {(ny, nx)}")
    if not study_area.any() or (band[study_area] < 0).any():
        raise ValueError("band must be nonnegative on every cell of a nonempty study area")
    n_bands = len(DISTANCE_EDGES_M) + 1 if n_bands is None else n_bands
    if int(band[study_area].max()) >= n_bands:
        raise ValueError(f"band holds a value of {int(band[study_area].max())}, not below n_bands={n_bands}")
    n_strata = (len(depth_edges) + 2) * n_bands

    record = EventRecord(reference.project, reference.coverage_years, _events(reference))
    other = EventRecord(member.project, member.coverage_years, _events(member))
    shared_year_draws(seed, 1, record, other)
    n_years = len(record.coverage_years)
    ci_index = tuple(targets.index(target) for target in ci_targets)
    plan = _sample_ranks(draw_event_indices(record, seed, n_samples), n_years, ci_targets) if ci_targets else ()

    width = min(
        _tile_rows(nx, tile_cells) * nx, ny * nx
    )  # the read takes whole rows, so a tile is never narrower than nx
    fixture = min(width, _FIXTURE_CELLS)
    settings = {
        "plan": plan,
        "n_years": n_years,
        "targets": targets,
        "ci_index": ci_index,
        "n_bands": n_bands,
        "depth_edges": depth_edges,
        "material_m": material_m,
    }
    zeros = np.zeros((n_events, fixture), dtype=_FLOAT)
    trial = _Counts.empty(len(targets), n_strata, n_samples, len(ci_targets))
    scratch = _measured(
        lambda: _tile_statistics(
            zeros, zeros, np.ones(fixture, dtype=bool), np.zeros(fixture, dtype=np.int64), trial, **settings
        ),
        width,
        fixture,
    )
    schedules = sum(indices.nbytes + ranks.nbytes for indices, ranks in plan)
    cells = ny * nx
    retained = (
        cells * (_FLOAT.itemsize + 2) * len(targets)
        + trial.draws.nbytes
        + sum(array.nbytes for array in vars(trial).values() if array is not trial.draws)
        + schedules
    )
    envelope = MemoryEnvelope(2 * n_events * width * _FLOAT.itemsize, retained, scratch)
    if envelope.total > memory_budget_bytes:
        raise VenueDecisionRequired(envelope, memory_budget_bytes)

    counts = _Counts.empty(len(targets), n_strata, n_samples, len(ci_targets))
    shape = (len(targets), ny, nx)
    point = np.empty(shape, dtype=_FLOAT)
    reference_class = np.empty(shape, dtype=np.int8)
    member_class = np.empty(shape, dtype=np.int8)
    rows = _tile_rows(nx, tile_cells)
    with load_bundle(reference) as left, load_bundle(member) as right:
        positions = pair_events(left, right)
        cell_area = _grid_spacing(left.x, left.y)
        for start in range(0, ny, rows):
            block = slice(start, min(start + rows, ny))
            n_rows = block.stop - block.start
            difference, ref_class, mem_class = _tile_statistics(
                _tile(left, family, block, None),
                _tile(right, family, block, positions),
                study_area[block].reshape(-1),
                band[block].reshape(-1).astype(np.int64),
                counts,
                **settings,
            )
            for destination, source in ((point, difference), (reference_class, ref_class), (member_class, mem_class)):
                destination[:, block] = source.reshape(len(targets), n_rows, nx)

    stratum = (reference_class.astype(np.int64) + 1) * n_bands + band.astype(np.int64)
    study_valid = study_area & np.isfinite(point)
    medians = np.full((len(targets), n_strata), np.nan)
    for index in range(len(targets)):
        ok = study_valid[index]
        grouped = pd.Series(point[index][ok].astype(np.float64)).groupby(stratum[index][ok]).median()
        medians[index, grouped.index.to_numpy()] = grouped.to_numpy()
    table = _table(
        counts,
        medians,
        reference.project,
        member.project,
        targets,
        ci_targets,
        ci_alpha,
        cell_area,
        n_bands,
        depth_edges,
    )
    return BinnedDifference(
        member.project,
        reference.project,
        targets,
        ci_targets,
        table,
        reference_class,
        member_class,
        point,
        band.astype(np.int8),
        cell_area,
    )


def _table(counts, medians, reference, member, targets, ci_targets, ci_alpha, cell_area, n_bands, depth_edges):
    n_targets, n_strata = counts.n_valid.shape
    n_valid = counts.n_valid.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        # An empty stratum has no share and no mean, not zero.
        mean = counts.total / n_valid
        shares = {"shallower": counts.shallower / n_valid, "deeper": counts.deeper / n_valid}
        bounds = {name: np.full((2, n_targets, n_strata), np.nan) for name in ("shallower", "deeper")}
        for position, target in enumerate(ci_targets):
            index = targets.index(target)
            for slot, name in enumerate(("shallower", "deeper")):
                draw_shares = counts.draws[:, position, :, slot] / n_valid[index]
                bounds[name][:, index] = np.quantile(draw_shares, (ci_alpha / 2, 1 - ci_alpha / 2), axis=0)
        false_dry = counts.false_dry / n_valid
        false_wet = counts.false_wet / n_valid
    class_of = np.repeat(np.arange(-1, len(depth_edges) + 1), n_bands)
    band_of = np.tile(np.arange(n_bands), len(depth_edges) + 2)
    frames = []
    for index, target in enumerate(targets):
        frames.append(
            pd.DataFrame(
                {
                    "member": member,
                    "reference": reference,
                    "target": target,
                    "ref_class": class_of,
                    "band": band_of,
                    "n_valid": counts.n_valid[index],
                    "n_invalid": counts.n_invalid[index],
                    "area_m2": counts.n_valid[index] * cell_area,
                    "median_diff_m": medians[index],
                    "mean_diff_m": mean[index],
                    "n_shallower": counts.shallower[index],
                    "n_deeper": counts.deeper[index],
                    "n_false_dry": counts.false_dry[index],
                    "n_false_wet": counts.false_wet[index],
                    "share_shallower": shares["shallower"][index],
                    "share_deeper": shares["deeper"][index],
                    "share_shallower_lower": bounds["shallower"][0, index],
                    "share_shallower_upper": bounds["shallower"][1, index],
                    "share_deeper_lower": bounds["deeper"][0, index],
                    "share_deeper_upper": bounds["deeper"][1, index],
                    # A dry reference has no false-dry cells and a wet reference no false-wet cells: not applicable.
                    "false_dry": np.where(class_of >= 1, false_dry[index], np.nan),
                    "false_wet": np.where(class_of == 0, false_wet[index], np.nan),
                    "interval": PAIRED_BOOTSTRAP if target in ci_targets else POINT_ONLY,
                    "interpreted": counts.n_valid[index] >= MIN_STRATUM_CELLS,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[list(TABLE_COLUMNS)]


def class_confusion(
    full_class: np.ndarray, member_class: np.ndarray, study_area: np.ndarray, n_classes: int = len(DEPTH_EDGES) + 1
) -> np.ndarray:
    """Counts of study cells by full class (rows) and member class (columns), over cells with both classes known.

    Row r, column c is the number of cells the full member puts in class r and the member in class c; the
    off-diagonal entries are the transitions, and column 0 below the first row is the false-dry count, row 0
    right of column 0 the false-wet count. Divide a row by its sum for the share of full's class that the
    member keeps. ``study_area`` broadcasts against the class arrays, which may carry a leading target axis.
    """
    full_class, member_class = np.asarray(full_class), np.asarray(member_class)
    if full_class.shape != member_class.shape:
        raise ValueError("the two class arrays must have the same shape")
    keep = (
        np.broadcast_to(np.asarray(study_area, dtype=bool), full_class.shape) & (full_class >= 0) & (member_class >= 0)
    )
    if (full_class[keep] >= n_classes).any() or (member_class[keep] >= n_classes).any():
        raise ValueError(f"a class is not below n_classes={n_classes}")
    flat = full_class[keep].astype(np.int64) * n_classes + member_class[keep]
    return np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def rank_summary(comparisons: Mapping | Iterable[NetworkComparison]) -> pd.DataFrame:
    """Spearman rank agreement of every comparison, tidy, with the reason a value is unavailable.

    One row per (family, statistic, member, target) with ``rho`` (NaN when unavailable), the ``shared``
    element count and the ``reason`` (None when available). The family, statistic, member and targets are
    read from each ``NetworkComparison``, so the mapping keys are only labels. The table is data, not a
    figure; it states no threshold.
    """
    items = comparisons.values() if isinstance(comparisons, Mapping) else comparisons
    rows = [
        {
            "family": comparison.family,
            "statistic": comparison.statistic.variable,
            "member": comparison.member,
            "target": target,
            "rho": np.nan if agreement.rho is None else agreement.rho,
            "shared": agreement.shared,
            "reason": agreement.reason,
        }
        for comparison in items
        for target, agreement in zip(comparison.panels, comparison.rank, strict=True)
    ]
    return pd.DataFrame(rows, columns=["family", "statistic", "member", "target", "rho", "shared", "reason"])


__all__ = [
    "DEPTH_EDGES",
    "DISTANCE_EDGES_M",
    "MATERIAL_DIFFERENCE_M",
    "MIN_STRATUM_CELLS",
    "SENSITIVITY_DISTANCE_EDGES_M",
    "BinnedDifference",
    "binned_difference",
    "check_geometry_extent",
    "class_confusion",
    "depth_class",
    "distance_band",
    "link_lines",
    "rank_summary",
    "removed_link_distance",
    "removed_links",
]
