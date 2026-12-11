"""Flood-depth time-lapses: one self-contained HTML player per event (DR-59, over the receipts of DR-32).

The player shows the three models (TRITON only, loosely coupled, coupled) side by side on one draggable
time bar. ``read_event_series`` reads one event of the combined role's local tree after ``check_receipt`` and
digests every array it reads; ``peak_step`` finds each model's step of peak surface flood volume;
``quantize`` turns a depth plane into 8-bit codes; ``render_player`` writes the HTML string and the static PNG
of its opening frame, and ``display_player`` emits both as one notebook output (DR-71).
``AttributionReader`` instead aligns the three receipt-bound forcing roles for one TRITON-SWMM family;
``render_attribution_player`` displays the combined depth and the three simultaneous fractions on the same
timeline and graph.
"""

import base64
import hashlib
import html
import json
import re
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import matplotlib.image
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure

from .attribution import fractions
from .bundle import Bundle, MANIFEST_FILE, file_digest, pair_events
from .figures import GREY_NO_VALUE, GREY_OUTSIDE, fraction_scale, scale_range
from .raw_tree import array_digest, array_dimensions, check_receipt, read_receipt

FAMILIES = ("triton_only", "triton_loose", "tritonswmm")
FAMILY_LABELS = {
    "triton_only": "TRITON",
    "triton_loose": "TRITON-loose",
    "tritonswmm": "TRITON-SWMM",
}
TIMESERIES = "triton/timeseries"
SUMMARY = "triton/summary"
DEPTH_ARRAY = "flood_depth"
PEAK_DEPTH_ARRAY = "max_flood_depth"
CELL_AREA = 3.5 * 3.5  # m2; the 3.5 m TRITON grid (DR-58)
CODE_TRANSPARENT = 0  # below the flooding threshold, or no value
CODE_OUTSIDE = 255  # outside the study area (dark grey)
LEVELS = 253  # codes 1 to 254 carry depth from 0 to the colour range's top in LEVELS steps
OPENING_FAMILY = "triton_only"  # the player opens on this model's peak frame (DR-71)
FRAME_STEP = 3  # time steps between frames: 6 minutes of the 120 s step (the developer's 5 to 10 minutes per frame)
KEYFRAME_INTERVAL = 32  # frames per payload segment: the first of a segment is stored whole, the rest as differences
TEXT_PX = 14  # px: the one text size of the page, its buttons, its colour bar and its graph (G96 Q1 measured compromise)
TEXT_PT = TEXT_PX * 72 / 100  # pt: TEXT_PX on the 100 dpi figures of the PNG forms (one text size in both)
ATTRIBUTION_LEGEND_PX = 106  # px: the attribution PNG's legend strip: four 14 px text bands, 8 or more clear px apart
LEGEND_TICK_PAD_PT = 9  # pt: the clear space between a legend colour bar and its labels, about 10 clear px at 100 dpi
FAMILY_COLORS = {"triton_only": "#b2182b", "triton_loose": "#2166ac", "tritonswmm": "#1b7837"}  # peak mark and button
WEATHER_STEP_S = 120  # s; the prescribed forcing's time step
RAIN_VARIABLE, LEVEL_VARIABLE = (
    "mm_per_hr",
    "waterlevel_m",
)  # the analysis config's weather variables (mm/h; m on the DEM datum)
GRAPH_MARGIN, GRAPH_HEIGHT, THUMB = 90, 138, 14  # px: side margins for the axes, graph height, range-input thumb width
GRAPH_TOP, GRAPH_FOOT = 10, 38  # px: the plot's top inset, and the foot holding its hour ticks and axis label (G96 Q1)
GRAPH_PNG_FOOT = 48  # px: the foot of the PNG's graph strip, which matplotlib pads wider than the page's canvas text
RAIN_COLOR, LEVEL_COLOR = "#2171b5", "#b35806"  # 5.13:1 and 4.87:1 against the white graph (WCAG AA text is 4.5:1)
MIN_STRIP_WIDTH = 480  # px; the PNG's colour-bar strip is at least this wide, whatever the grid
COLORMAP = "Blues"  # the continuous depth map of figures.continuous_hazard_map
MAX_PLAYER_BYTES = 32 * 1024 * 1024  # notebook_check's limit on one text/html output (DR-59, G89 Q1)

ATTRIBUTION_FAMILY = "tritonswmm"
ATTRIBUTION_ROLES = ("combined", "pluvial-only", "coastal-only")
ATTRIBUTION_COMPONENTS = ("pluvial", "coastal", "compound")
ATTRIBUTION_LABELS = dict(zip(ATTRIBUTION_COMPONENTS, ("Pluvial", "Coastal", "Compound"), strict=True))
DEPTH_MAP = "depth"  # the attribution player's first map: the combined run's flood depth, as the other three are drawn from it
ATTRIBUTION_MAPS = (DEPTH_MAP, *ATTRIBUTION_COMPONENTS)  # the four maps of the player, left to right
DEPTH_MAP_LABEL = "Combined depth"
DEPTH_LABEL = "Flood depth (m)"
ROLE_LABELS = {"combined": "Combined", "pluvial-only": "Pluvial-only", "coastal-only": "Coastal-only"}
ROLE_COLORS = dict(zip(ATTRIBUTION_ROLES, FAMILY_COLORS.values(), strict=True))
FRACTION_LABEL = "Fraction of combined depth (unitless)"
FRACTION_BIN_LABELS = ("<0", ">0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1", ">1")
ZERO_LABEL = "0% attribution"  # the legend entry of the in-domain no-value gray, in which a zero fraction is drawn
ZERO_CODE = 6  # the class code of that gray: a fraction of exactly zero, or none, inside the domain
LEGEND_LABELS = (ZERO_LABEL, *FRACTION_BIN_LABELS)  # the fraction colour bar, left to right
ATTRIBUTION_THRESHOLD = 0.01
ATTRIBUTION_ARRAYS = tuple(
    f"{ATTRIBUTION_FAMILY}/{TIMESERIES}/{name}"
    for name in (DEPTH_ARRAY, "event_id", "event_iloc", "elapsed_s", "y", "x")
)


@dataclass(frozen=True)
class AttributionSeries:
    """Aligned instantaneous display codes, in native grid order, with role-volume peaks.

    ``frames`` holds the three fraction code planes (``ATTRIBUTION_COMPONENTS``); ``depth`` holds the combined run's
    flood depth at the same steps as depth codes (``quantize``, up to ``depth_top`` m).
    """

    event_id: str
    steps: np.ndarray
    elapsed_s: np.ndarray
    frames: dict[str, np.ndarray]
    volumes: dict[str, np.ndarray]
    peak_steps: dict[str, int]
    x: np.ndarray
    y: np.ndarray
    frame_step: int
    depth: np.ndarray
    depth_top: float


VOLUME_LINES = ("pluvial", "coastal", "combined", "compound")  # the four histories of one event, in drawing order


@dataclass(frozen=True)
class VolumeSeries:
    """The four total surface flood volume histories (m3) of one event on the native axis of its valid window.

    ``volumes`` holds ``VOLUME_LINES``: the pluvial-only, coastal-only and combined runs' total over every finite
    cell (the histories ``AttributionReader.read`` derives), and the compound interaction, the signed sum over the
    attribution domain's eligible cells of the combined depth minus the larger single-driver depth, times the cell
    area. ``elapsed_s`` is the tree's clock, seconds since the event window start; ``first_step`` is the position of
    its first sample on the stored time axis.
    """

    event_id: str
    elapsed_s: np.ndarray
    volumes: dict[str, np.ndarray]
    first_step: int


def compound_volumes(
    combined: np.ndarray,
    pluvial: np.ndarray,
    coastal: np.ndarray,
    domain: np.ndarray,
    *,
    threshold: float = ATTRIBUTION_THRESHOLD,
) -> np.ndarray:
    """Per (step, y, x) block, the signed compound volume in m3 at each step.

    The numerator of the compound fraction (``attribution.fractions``): combined minus the larger of the two
    single-driver depths over the cells where all three depths are finite and the combined depth reaches
    ``threshold``, restricted to ``domain`` (the cells the attribution maps draw). A cell where the single-driver
    runs together exceed the combined run contributes a negative term, and is neither clipped nor dropped.
    """
    c, p, k = (np.asarray(plane, dtype=np.float32) for plane in (combined, pluvial, coastal))
    if not c.shape == p.shape == k.shape or c.ndim != 3 or np.shape(domain) != c.shape[1:]:
        raise ValueError("compound volume needs three (step, y, x) blocks and a domain on their grid")
    eligible = np.isfinite(c) & np.isfinite(p) & np.isfinite(k) & (c >= threshold) & np.asarray(domain, dtype=bool)
    numerator = np.subtract(c, np.maximum(p, k), out=np.zeros(c.shape, dtype=np.float32), where=eligible)
    return numerator.sum(axis=(1, 2), dtype=np.float64) * CELL_AREA


def fraction_codes(values: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Six exact fraction-scale classes (0–5), none in-domain (``ZERO_CODE``, 6), outside domain (7).

    A fraction that is exactly zero is not colored: it takes the in-domain no-value class (6) with the missing
    fractions, so that the first bin, above zero up to 0.25, holds only cells with something to show. A negative
    fraction is not zero and keeps the class below zero (0).
    """
    values = np.asarray(values)
    domain = np.asarray(domain, dtype=bool)
    if values.shape != domain.shape:
        raise ValueError("fraction values and domain must have the same shape")
    visible = domain & np.isfinite(values) & (values != 0)
    scale = fraction_scale("binned")
    # BoundaryNorm uses -1 and N for the extension bins; the cmap uses its first
    # and last entries for those classes. Exact 1 belongs to class 4.
    codes = np.full(values.shape, 7, dtype=np.uint8)
    codes[domain] = ZERO_CODE
    codes[visible] = np.clip(scale.norm(values[visible]), 0, scale.cmap.N - 1)
    return codes


def fraction_palette() -> list[list[int]]:
    """The shared six-bin palette followed by the two distinct domain greys."""
    cmap = fraction_scale("binned").cmap
    greys = [mpl.colors.to_rgba(GREY_NO_VALUE), mpl.colors.to_rgba(GREY_OUTSIDE)]
    return cmap(range(cmap.N), bytes=True).tolist() + np.rint(np.asarray(greys) * 255).astype(np.uint8).tolist()


def attribution_domain(bundles: Mapping[str, Bundle], study_area: np.ndarray) -> np.ndarray:
    """Notebook 02's fixed family domain, using every peak plane in each verified bundle."""
    if set(bundles) != set(ATTRIBUTION_ROLES):
        raise ValueError(f"bundles must name exactly {ATTRIBUTION_ROLES}")
    combined = bundles["combined"]
    domain = np.asarray(study_area)
    if domain.dtype != np.bool_ or domain.shape != (len(combined.y), len(combined.x)):
        raise ValueError("study_area must be a boolean mask on the combined bundle grid")
    domain = domain.copy()
    for role in ATTRIBUTION_ROLES:
        bundle = bundles[role]
        try:
            pair_events(combined, bundle)
            depth = bundle.peak_depth.sel(family=ATTRIBUTION_FAMILY)
            for event in range(len(bundle.events)):
                domain &= np.isfinite(depth.isel(event=event).values)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{role}: {exc}") from exc
    return domain


def _codes_of_depths(planes, domain, top):
    """The depth codes of the combined plane (first of ``planes``), then the three fraction codes of the planes."""
    combined = quantize(planes[0], domain, threshold=ATTRIBUTION_THRESHOLD, top=top)
    return (combined, *(fraction_codes(values, domain) for values in fractions(*planes, threshold=ATTRIBUTION_THRESHOLD)))


class AttributionReader:
    """Receipt-bound reader of one TRITON-SWMM family across three forcing roles.

    Construct once per notebook run, with bundles opened by ``load_bundle``. The
    expensive consumed-array digests and fixed domain are computed once, not per event.
    """

    def __init__(self, receipts: Mapping[str, str | Path], bundles: Mapping[str, Bundle], study_area: np.ndarray):
        if set(receipts) != set(ATTRIBUTION_ROLES) or set(bundles) != set(ATTRIBUTION_ROLES):
            raise ValueError(f"receipts and bundles must name exactly {ATTRIBUTION_ROLES}")
        self.domain = attribution_domain(bundles, study_area)
        self._peak_depth = bundles["combined"].peak_depth.sel(family=ATTRIBUTION_FAMILY)
        self._event_ids = bundles["combined"].events["event_id"].to_numpy()
        self.trees, self.groups, self.depths, self.role_witnesses = {}, {}, {}, {}
        reference = bundles["combined"]
        axes = {}
        for role in ATTRIBUTION_ROLES:
            receipt = Path(receipts[role])
            bundle = bundles[role]
            try:
                data = read_receipt(receipt)
                if data["role"] != role:
                    raise ValueError(f"{receipt} belongs to {data['role']}")
                tree = Path(data["local_path"])
                check_receipt(receipt, tree)
                digest = file_digest(bundle.path / MANIFEST_FILE)
                if digest != data["manifest_sha256"]:
                    raise ValueError("bundle manifest does not match the receipt")
                group = zarr.open_group(str(tree), mode="r", use_consolidated=False)[f"{ATTRIBUTION_FAMILY}/{TIMESERIES}"]
                depth = group[DEPTH_ARRAY]
                dims = array_dimensions(depth)
                if dims and (dims[0] not in ("event_iloc", "event") or dims[1:] != ("elapsed_s", "y", "x")):
                    raise ValueError(f"flood_depth dimensions differ: {dims}")
                if depth.dtype != np.dtype("float32"):
                    raise ValueError("flood_depth must be float32")
                coords = {name: np.asarray(group[name][:]) for name in ("event_id", "event_iloc", "elapsed_s", "y", "x")}
                if any(axis.ndim != 1 or axis.size == 0 for axis in coords.values()):
                    raise ValueError("all event and spatial/time coordinates must be nonempty vectors")
                if depth.shape != tuple(len(coords[name]) for name in ("event_id", "elapsed_s", "y", "x")):
                    raise ValueError("flood_depth shape does not match event_id, elapsed_s, y, x")
                if depth.ndim != 4 or depth.chunks[0] != 1 or depth.chunks[2:] != depth.shape[2:]:
                    raise ValueError("flood_depth must have one event and full spatial planes per chunk")
                if not np.array_equal(coords["event_iloc"], np.arange(depth.shape[0])):
                    raise ValueError("event_iloc is not a consecutive index")
                if not np.array_equal(coords["event_id"].astype(str), bundle.events["event_id"].to_numpy()):
                    raise ValueError("event_id axis differs from the receipt-bound bundle")
                for name in ("x", "y"):
                    if not np.array_equal(coords[name], getattr(reference, name)):
                        raise ValueError(f"{name} axis differs from the combined bundle")
                elapsed = coords["elapsed_s"]
                if elapsed[0] != 0 or not np.all(np.diff(elapsed) == WEATHER_STEP_S):
                    raise ValueError(f"elapsed_s must increase from zero in {WEATHER_STEP_S} s steps")
                if axes:
                    for name in ("elapsed_s", "event_iloc"):
                        if not np.array_equal(coords[name], axes[name]):
                            raise ValueError(f"{name} axis differs from combined")
                    if depth.chunks != self.depths["combined"].chunks:
                        raise ValueError("flood_depth chunk layout differs from combined")
                else:
                    axes = coords
            except (ValueError, KeyError, OSError) as exc:
                raise ValueError(f"{role}: {exc}") from exc
            self.trees[role], self.groups[role], self.depths[role] = tree, group, depth
            self.role_witnesses[role] = {
                "tree_receipt_sha256": file_digest(receipt),
                "manifest_sha256": digest,
                "bundle_path": str(bundle.path.resolve()),
                "tree_path": str(tree.resolve()),
                "analysis_id": data["analysis_id"],
                "hhemt_producing_sha": data["hhemt_producing_sha"],
                "hhemt_producing_version": data["hhemt_producing_version"],
            }
        self.x, self.y, self.elapsed_s = axes["x"], axes["y"], axes["elapsed_s"]
        for name, axis in (("x", self.x), ("y", self.y)):
            delta = np.diff(axis)
            if delta.size and not (
                np.allclose(delta, 3.5, rtol=0, atol=1e-8) or np.allclose(delta, -3.5, rtol=0, atol=1e-8)
            ):
                raise ValueError(f"combined: {name} must be a monotone regular 3.5 m TRITON grid")
        for role in ATTRIBUTION_ROLES:
            self.role_witnesses[role]["array_digests"] = {
                path: array_digest(self.trees[role], path) for path in ATTRIBUTION_ARRAYS
            }

    @property
    def provenance(self) -> dict:
        """Source witnesses for notebook 07; the checker recomputes these from the receipt-bound inputs."""
        return {
            "roles": self.role_witnesses,
            "domain_sha256": hashlib.sha256(self.domain.tobytes()).hexdigest(),
            "grid": {"x": self.x.tolist(), "y": self.y.tolist(), "elapsed_s": self.elapsed_s.tolist()},
        }

    def _stored_chunks(self, role: str, event: int) -> list[int]:
        depth = self.depths[role]
        directory = self.trees[role] / ATTRIBUTION_ARRAYS[0]
        count = (depth.shape[1] + depth.chunks[1] - 1) // depth.chunks[1]
        present = [
            k for k in range(count)
            if (directory / depth.metadata.encode_chunk_key((event, k, 0, 0))).is_file()
        ]
        if not present or present != list(range(present[-1] + 1)):
            raise ValueError(f"{role}: absent or noncontiguous flood_depth chunks for event position {event}")
        return present

    def depth_range_top(self, event_id: str) -> float:
        """The top of an event's depth colour scale: ``depth_top`` of the combined run's peak depth plane.

        The same rule as notebook 04's depth players (the 99th percentile of the peak depth at flooded cells), applied
        to the one plane the fractions divide by, over the cells the maps draw.
        """
        found = np.flatnonzero(self._event_ids == event_id)
        if found.size != 1:
            raise ValueError(f"{event_id}: event_id occurs {found.size} times in the combined bundle, expected once")
        return depth_top([self._peak_depth.isel(event=int(found[0])).values], self.domain, ATTRIBUTION_THRESHOLD)

    def read(self, event_id: str, *, boundary: "BoundarySeries", frame_step: int = FRAME_STEP) -> AttributionSeries:
        """Stream aligned chunks, immediately reducing selected planes to depth codes and eight fraction classes."""
        if type(frame_step) is not int or frame_step < 1:
            raise ValueError("frame_step must be a positive integer")
        if boundary.event_id != event_id:
            raise ValueError(f"{event_id}: boundary belongs to {boundary.event_id}")
        events, inventory = self._aligned_inventory(event_id)
        top = self.depth_range_top(event_id)
        n = len(self.elapsed_s)
        block = self.depths["combined"].chunks[1]
        volumes, valid = self._empty_histories()
        frames = {}
        first = None
        for chunk in inventory:
            start, stop = chunk * block, min((chunk + 1) * block, n)
            planes = [np.asarray(self.depths[r][events[r], start:stop]) for r in ATTRIBUTION_ROLES]
            for role, values in zip(ATTRIBUTION_ROLES, planes, strict=True):
                finite = np.isfinite(values)
                valid[role][start:stop] = finite.any(axis=(1, 2))
                volumes[role][start:stop] = np.sum(values, where=finite, axis=(1, 2), dtype=np.float64) * CELL_AREA
                volumes[role][start:stop][~valid[role][start:stop]] = np.nan
            for offset in range(stop - start):
                step = start + offset
                if not all(valid[r][step] for r in ATTRIBUTION_ROLES):
                    continue
                if first is None:
                    first = step
                if (step - first) % frame_step == 0:
                    frames[step] = _codes_of_depths([values[offset] for values in planes], self.domain, top)
            del planes, values
        begin, end = self._valid_window(event_id, valid)
        if (
            self.elapsed_s[begin] != WEATHER_STEP_S or self.elapsed_s[end] != boundary.elapsed_s[-1]
            or not np.isin(self.elapsed_s[begin:end + 1], boundary.elapsed_s).all()
        ):
            raise ValueError(f"{event_id}: valid-edge window does not match the prescribed forcing window")
        peaks = {r: begin + peak_step(volumes[r][begin:end + 1]) for r in ATTRIBUTION_ROLES}
        steps = frame_steps(begin, end, frame_step, peaks.values())
        for step in steps:
            if step not in frames:
                frames[step] = _codes_of_depths(
                    [np.asarray(self.depths[r][events[r], int(step)]) for r in ATTRIBUTION_ROLES], self.domain, top
                )
        codes = {name: np.stack([frames[step][i + 1] for step in steps]) for i, name in enumerate(ATTRIBUTION_COMPONENTS)}
        depth = np.stack([frames[step][0] for step in steps])
        return AttributionSeries(
            event_id, steps, self.elapsed_s[steps], codes, volumes, peaks, self.x, self.y, frame_step, depth, top
        )

    def read_volumes(self, event_id: str) -> VolumeSeries:
        """Stream the three role trees once, reducing each block to the four volume histories (no frames kept)."""
        events, inventory = self._aligned_inventory(event_id)
        n = len(self.elapsed_s)
        block = self.depths["combined"].chunks[1]
        volumes, valid = self._empty_histories()
        compound = np.full(n, np.nan, dtype=np.float64)
        for chunk in inventory:
            start, stop = chunk * block, min((chunk + 1) * block, n)
            planes = [np.asarray(self.depths[r][events[r], start:stop]) for r in ATTRIBUTION_ROLES]
            for role, values in zip(ATTRIBUTION_ROLES, planes, strict=True):
                finite = np.isfinite(values)
                valid[role][start:stop] = finite.any(axis=(1, 2))
                volumes[role][start:stop] = np.sum(values, where=finite, axis=(1, 2), dtype=np.float64) * CELL_AREA
                volumes[role][start:stop][~valid[role][start:stop]] = np.nan
            compound[start:stop] = compound_volumes(*planes, self.domain)
            del planes, values
        begin, end = self._valid_window(event_id, valid)
        window = slice(begin, end + 1)
        lines = dict(zip(VOLUME_LINES, (*(volumes[role] for role in ATTRIBUTION_ROLES[1:]), volumes["combined"], compound)))
        return VolumeSeries(event_id, self.elapsed_s[window], {name: line[window].copy() for name, line in lines.items()}, begin)

    def _aligned_inventory(self, event_id: str) -> tuple[dict[str, int], list[int]]:
        """The event's position in each role tree and the stored time chunks, which the three roles must share."""
        events = {r: _event_index(self.groups[r], event_id, r) for r in ATTRIBUTION_ROLES}
        inventories = {r: self._stored_chunks(r, events[r]) for r in ATTRIBUTION_ROLES}
        for role in ATTRIBUTION_ROLES[1:]:
            if inventories[role] != inventories["combined"]:
                raise ValueError(f"{event_id}: {role} stored chunk window differs from combined")
        return events, inventories["combined"]

    def _empty_histories(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        n = len(self.elapsed_s)
        return (
            {r: np.full(n, np.nan, dtype=np.float64) for r in ATTRIBUTION_ROLES},
            {r: np.zeros(n, dtype=bool) for r in ATTRIBUTION_ROLES},
        )

    @staticmethod
    def _valid_window(event_id: str, valid: Mapping[str, np.ndarray]) -> tuple[int, int]:
        """First and last valid step, after checking that each role's valid steps are one run equal to combined's."""
        for role in ATTRIBUTION_ROLES:
            run = np.flatnonzero(valid[role])
            if not run.size or run.size != run[-1] - run[0] + 1:
                raise ValueError(f"{event_id}: {role} has no valid steps or an interior invalid step")
            if not np.array_equal(valid[role], valid["combined"]):
                raise ValueError(f"{event_id}: {role} valid-edge window differs from combined")
        run = np.flatnonzero(valid["combined"])
        return int(run[0]), int(run[-1])


@dataclass(frozen=True)
class EventSeries:
    """One event of the three models, as read from the local tree.

    ``steps`` are the time-step indices of the frames (every ``frame_step``-th step from the first to the last step
    valid in all three models, the last step and the three peak steps); ``frames[family]`` holds the depth planes at
    those steps on (step, y, x) and ``volumes[family]`` the surface flood volume (m3) at every step. ``digests`` maps
    each array path read to its sha256.
    """

    event_id: str
    steps: np.ndarray
    elapsed_s: np.ndarray
    frames: dict[str, np.ndarray]
    volumes: dict[str, np.ndarray]
    peak_steps: dict[str, int]
    peak_depth: dict[str, np.ndarray]
    y: np.ndarray
    digests: dict[str, str]


def peak_step(volumes: np.ndarray) -> int:
    """The step of the largest finite surface flood volume (the first, on a tie)."""
    values = np.asarray(volumes, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).any():
        raise ValueError("a volume series needs one finite value on at least one step")
    return int(np.nanargmax(values))


def frame_steps(first: int, last: int, frame_step: int, peaks) -> np.ndarray:
    """Every ``frame_step``-th step from ``first``, plus ``last`` and the peak steps, sorted and unique."""
    if frame_step < 1:
        raise ValueError(f"frame_step must be a positive integer, got {frame_step!r}")
    peaks = [int(peak) for peak in peaks]
    if not 0 <= first <= last or any(not first <= peak <= last for peak in peaks):
        raise ValueError(f"peak steps {peaks} are outside the steps {first} to {last}")
    return np.unique(np.concatenate([np.arange(first, last + 1, frame_step), [last], peaks])).astype(np.int64)


def _event_index(group: zarr.Group, event_id: str, where: str) -> int:
    ids = np.asarray(group["event_id"][:]).astype(str)
    found = np.flatnonzero(ids == event_id)
    if found.size != 1:
        raise ValueError(f"{where}: event_id {event_id!r} occurs {found.size} times, expected once")
    return int(found[0])


def _read_family(group: zarr.Group, family: str, event_id: str, frame_step: int, cell_area: float):
    """Stream one event of one family: the volume and validity of every step and the planes on the frame_step grid.

    A step is valid when its plane holds a finite value; the steps after a shorter event's end are padding without one.
    """
    series = group[f"{family}/{TIMESERIES}"]
    depth = series[DEPTH_ARRAY]
    elapsed = series["elapsed_s"]
    where = f"{family}/{TIMESERIES}"
    if depth.ndim != 4 or elapsed.ndim != 1 or elapsed.shape[0] != depth.shape[1]:
        raise ValueError(f"{where}: flood_depth must be (event, elapsed_s, y, x) with one shared elapsed_s")
    event = _event_index(series, event_id, where)
    n_steps = depth.shape[1]
    block = max(1, depth.chunks[1])
    volumes = np.empty(n_steps, dtype=np.float64)
    valid = np.empty(n_steps, dtype=bool)
    planes = {}
    for start in range(0, n_steps, block):
        stop = min(start + block, n_steps)
        values = np.asarray(depth[event, start:stop])
        volumes[start:stop] = np.nansum(values, axis=(1, 2), dtype=np.float64) * cell_area
        valid[start:stop] = np.isfinite(values).any(axis=(1, 2))
        for step in range(-start % frame_step + start, stop, frame_step):
            if valid[step]:
                planes[step] = values[step - start].copy()
    return event, volumes, valid, planes


def read_event_series(
    tree: str | Path,
    receipt: str | Path,
    event_id: str,
    *,
    frame_step: int = FRAME_STEP,
    families=FAMILIES,
    cell_area: float = CELL_AREA,
    boundary: "BoundarySeries | None" = None,
) -> EventSeries:
    """Read one event's flood-depth series of every family, after the receipt check (DR-32).

    ``check_receipt`` runs first, so a tree that fails it raises ValueError before any array is opened. Every
    array read is digested with ``raw_tree.array_digest`` at read time and returned in ``digests``.

    The event runs from the first to the last step whose plane holds a value in every family (the steps after a
    shorter event's end are padding, never a frame), and, given ``boundary``, no later than the end of its forcing
    window. The frames are every ``frame_step``-th step of that range (6 minutes at the default), the last step and
    each family's peak step.
    """
    if not isinstance(frame_step, int) or frame_step < 1:
        raise ValueError(f"frame_step must be a positive integer, got {frame_step!r}")
    if boundary is not None and boundary.event_id != event_id:
        raise ValueError(f"boundary series of {boundary.event_id} given for the event {event_id}")
    check_receipt(receipt, tree)
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    volumes, valid, grid_planes, events = {}, {}, {}, {}
    for family in families:
        events[family], volumes[family], valid[family], grid_planes[family] = _read_family(
            root, family, event_id, frame_step, cell_area
        )
    n_steps = len(next(iter(volumes.values())))
    if any(len(series) != n_steps for series in volumes.values()):
        raise ValueError("the families hold different numbers of time steps")
    runs = {family: np.flatnonzero(valid[family]) for family in families}
    if any(run.size == 0 for run in runs.values()):
        raise ValueError(f"{event_id}: a family holds no valid step")
    begin, end = max(int(run[0]) for run in runs.values()), min(int(run[-1]) for run in runs.values())
    first = f"{families[0]}/{TIMESERIES}"
    shared_elapsed = np.asarray(root[f"{first}/elapsed_s"][:])
    if boundary is not None:
        end = min(end, int(np.searchsorted(shared_elapsed, boundary.elapsed_s[-1], side="right")) - 1)
    if begin > end:
        raise ValueError(f"{event_id}: the families share no valid step inside the event's forcing window")
    peaks = {family: begin + peak_step(volumes[family][begin : end + 1]) for family in families}
    steps = frame_steps(begin, end, frame_step, peaks.values())
    frames = {}
    for family in families:
        depth = root[f"{family}/{TIMESERIES}/{DEPTH_ARRAY}"]
        frames[family] = np.stack(
            [
                grid_planes[family][step] if step in grid_planes[family] else np.asarray(depth[events[family], step])
                for step in steps
            ]
        )
    digested_y = {
        f"{family}/{TIMESERIES}/y": np.asarray(root[f"{family}/{TIMESERIES}/y"][:])
        for family in families
        if "y" in root[f"{family}/{TIMESERIES}"]
    }
    if any(not np.array_equal(values, next(iter(digested_y.values()))) for values in digested_y.values()):
        raise ValueError("the families hold different y coordinates")
    y = next(iter(digested_y.values()), np.arange(frames[families[0]].shape[1]))
    elapsed = shared_elapsed[steps]
    peak_depth = {}
    for family in families:
        summary = root[f"{family}/{SUMMARY}"]
        peak_depth[family] = np.asarray(
            summary[PEAK_DEPTH_ARRAY][_event_index(summary, event_id, f"{family}/{SUMMARY}")]
        )
    paths = []
    for family in families:
        paths += [f"{family}/{TIMESERIES}/{name}" for name in (DEPTH_ARRAY, "elapsed_s", "event_id")]
        paths += [f"{family}/{SUMMARY}/{name}" for name in (PEAK_DEPTH_ARRAY, "event_id")]
        if f"{family}/{TIMESERIES}/y" in digested_y:
            paths.append(f"{family}/{TIMESERIES}/y")
    digests = {path: array_digest(tree, path) for path in paths}
    return EventSeries(
        event_id=event_id,
        steps=steps,
        elapsed_s=elapsed,
        frames=frames,
        volumes=volumes,
        peak_steps=peaks,
        peak_depth=peak_depth,
        y=y,
        digests=digests,
    )


def depth_top(peak_depths, inside: np.ndarray, threshold: float) -> float:
    """The top of the colour range: the 99th percentile of the models' peak depth at flooded cells (T57's rule)."""
    pooled = []
    for peak in peak_depths:
        peak = np.asarray(peak)
        pooled.append(np.ma.array(peak, mask=~(inside & np.isfinite(peak) & (peak >= threshold))))
    return float(scale_range("depth", pooled, floor=threshold, default=threshold).high)


def quantize(depth: np.ndarray, inside: np.ndarray, *, threshold: float, top: float) -> np.ndarray:
    """One depth plane as 8-bit codes.

    Outside the study area is ``CODE_OUTSIDE``; below the threshold (or no value) is ``CODE_TRANSPARENT``;
    otherwise code 1 + round(depth / top * LEVELS) with depth clipped to ``top``, so ``dequantize`` returns it
    within one step of ``top / LEVELS``.
    """
    if not np.isfinite(threshold) or threshold <= 0 or not np.isfinite(top) or top <= 0:
        raise ValueError("threshold and top must be positive and finite")
    depth = np.asarray(depth, dtype=np.float64)
    visible = np.isfinite(depth) & (depth >= threshold)
    levels = np.rint(np.clip(np.where(visible, depth, 0.0), 0.0, top) / top * LEVELS)
    codes = np.where(visible, levels + 1, CODE_TRANSPARENT).astype(np.uint8)
    codes[~np.asarray(inside, dtype=bool)] = CODE_OUTSIDE
    return codes


def dequantize(codes: np.ndarray, *, top: float) -> np.ndarray:
    """The depths of the depth codes (NaN for transparent and outside cells)."""
    codes = np.asarray(codes)
    depth = (codes.astype(np.float64) - 1) / LEVELS * top
    return np.where((codes == CODE_TRANSPARENT) | (codes == CODE_OUTSIDE), np.nan, depth)


def palette() -> list[list[int]]:
    """The 256 RGBA entries the page paints with: code 0 clear, 1 to 254 the continuous depth map, 255 dark grey."""
    ramp = mpl.colormaps[COLORMAP](np.linspace(0.0, 1.0, LEVELS + 1))
    entries = [[0, 0, 0, 0]]
    entries += [[int(round(255 * channel)) for channel in rgb[:3]] + [255] for rgb in ramp]
    outside = [int(GREY_OUTSIDE[i : i + 2], 16) for i in (1, 3, 5)]
    entries.append(outside + [255])
    return entries


@dataclass(frozen=True)
class BoundarySeries:
    """The prescribed rainfall and water-level forcing of one event, as the simulations were given it.

    ``elapsed_s`` runs from the start of the event window in ``WEATHER_STEP_S`` steps over the whole window (both
    ends included); ``rain_mm_per_hr`` and ``waterlevel_m`` (metres on the DEM datum, offset 0) hold one value per
    step. ``digests`` maps each source file's name to its sha256.
    """

    event_id: str
    window_start: str
    window_end: str
    elapsed_s: np.ndarray
    rain_mm_per_hr: np.ndarray
    waterlevel_m: np.ndarray
    digests: dict[str, str]


_EVENT_KEY = re.compile(r"^year\.(\d+)_event_type\.([a-z_]+)_event_id\.(\d+)$")


def read_boundary_series(
    weather: str | Path,
    windows: str | Path,
    event_id: str,
    *,
    expected_digests: Mapping[str, str] | None = None,
) -> BoundarySeries:
    """Read one event's prescribed forcing from the weather file and the event-windows file the simulations used.

    The window is the event's row of ``windows`` (start and end columns); the series is the weather file's
    ``mm_per_hr`` and ``waterlevel_m`` for the event's (year, event_type, event_id) on its 120 s time axis, which must
    start at the window start. Both variables must hold a finite value at every step of the window, end included, and
    nothing after it. ``expected_digests`` maps a file name to the sha256 the caller recorded, and a file that no
    longer hashes to it is refused. Each file's sha256 is returned in ``digests``.
    """
    match = _EVENT_KEY.match(event_id)
    if match is None:
        raise ValueError(f"event id {event_id!r} is not year.N_event_type.T_event_id.N")
    year, event_type, number = int(match[1]), match[2], int(match[3])
    weather, windows = Path(weather), Path(windows)
    digests = {weather.name: file_digest(weather), windows.name: file_digest(windows)}
    for name, expected in (expected_digests or {}).items():
        if digests.get(name) != expected:
            raise ValueError(f"{name}: sha256 {digests.get(name)} differs from the recorded {expected}")
    table = pd.read_csv(windows)
    rows = table[(table["year"] == year) & (table["event_type"] == event_type) & (table["event_id"] == number)]
    if len(rows) != 1:
        raise ValueError(f"{windows.name}: expected one window for {event_id}, found {len(rows)}")
    start, end = pd.Timestamp(rows.iloc[0]["event_start"]), pd.Timestamp(rows.iloc[0]["event_end"])
    step = pd.Timedelta(seconds=WEATHER_STEP_S)
    if (end - start) % step or end <= start:
        raise ValueError(
            f"{event_id}: window {start} to {end} is not a positive whole number of {WEATHER_STEP_S} s steps"
        )
    count = (end - start) // step + 1
    with xr.open_dataset(weather) as dataset:
        axis = pd.DatetimeIndex(dataset["timestep"].values)
        if axis[0] != start or not (np.diff(axis.values) == np.timedelta64(WEATHER_STEP_S, "s")).all():
            raise ValueError(f"{weather.name}: timestep must start at {start} and advance {WEATHER_STEP_S} s per step")
        picked = dataset[[RAIN_VARIABLE, LEVEL_VARIABLE]].sel(year=year, event_type=event_type, event_id=number).load()
    rain, level = picked[RAIN_VARIABLE].values.astype(np.float64), picked[LEVEL_VARIABLE].values.astype(np.float64)
    for name, values in ((RAIN_VARIABLE, rain), (LEVEL_VARIABLE, level)):
        finite = np.isfinite(values)
        if not finite[:count].all() or finite[count:].any():
            raise ValueError(f"{event_id}: {name} must be finite on the {count} window steps and absent after them")
    return BoundarySeries(
        event_id=event_id,
        window_start=str(start),
        window_end=str(end),
        elapsed_s=np.arange(count, dtype=np.int64) * WEATHER_STEP_S,
        rain_mm_per_hr=rain[:count],
        waterlevel_m=level[:count],
        digests=digests,
    )


def cumulative_rain_mm(boundary: BoundarySeries) -> np.ndarray:
    """The rain depth (mm) fallen by each sample's time, counted from the start of the event window.

    The simulations hand the rain to SWMM as an INTENSITY gauge of ``WEATHER_STEP_S`` intervals whose time stamps start
    each interval (``swmm_utils`` writes ``RAINGAGES`` format INTENSITY; SWMM's ``gage_setState`` applies a gauge value
    from its time stamp for one interval). So sample k, in mm/h, rains for ``WEATHER_STEP_S`` s from ``elapsed_s[k]``:
    the depth by sample k is the sum over the samples before it of rate times duration, zero at the window start, and
    the last sample's interval lies after the window, which the simulation does not run.
    """
    depth = boundary.rain_mm_per_hr * (WEATHER_STEP_S / 3600.0)
    return np.concatenate([[0.0], np.cumsum(depth[:-1])])


def boundary_readout(layout: dict, seconds: float) -> tuple[float, float]:
    """The cumulative rain (mm) and prescribed water level (m) of the graph's sample at the slider value ``seconds``."""
    k = int(np.clip(round((seconds - layout["first_s"]) / layout["step_s"]), 0, len(layout["cum"]) - 1))
    return layout["cum"][k], layout["level"][k]


def _readout_text(rain_mm: float, level_m: float) -> tuple[str, str]:
    """The two readout strings, as the page's script writes them."""
    return f"{rain_mm:.1f} mm", f"{level_m:.2f} m"


def _nice_axis(low: float, high: float, target: int = 4) -> tuple[float, float, list[float]]:
    """A round axis range around ``low`` to ``high`` with about ``target`` ticks."""
    span = max(high - low, 1e-9)
    raw = span / target
    magnitude = 10 ** np.floor(np.log10(raw))
    step = next(factor * magnitude for factor in (1, 2, 2.5, 5, 10) if factor * magnitude >= raw)
    start, stop = np.floor(low / step) * step, np.ceil(high / step) * step
    ticks = np.arange(start, stop + step / 2, step)
    return float(start), float(stop), [round(float(tick), 6) for tick in ticks]


def _frame_times(series: EventSeries) -> np.ndarray:
    """The frames' elapsed seconds: increasing whole ``WEATHER_STEP_S`` steps, the slider's own axis."""
    times = np.asarray(series.elapsed_s, dtype=np.float64)
    if times.size == 0 or (times % WEATHER_STEP_S).any() or (np.diff(times) <= 0).any():
        raise ValueError(f"{series.event_id}: frame times must increase in whole {WEATHER_STEP_S} s steps")
    return times


def _along(seconds, times: np.ndarray):
    """The position (0 to 1) of ``seconds`` along the slider, which spans the first frame's time to the last's."""
    return (np.asarray(seconds, dtype=np.float64) - times[0]) / max(float(times[-1] - times[0]), 1.0)


def _graph_layout(series: EventSeries, boundary: BoundarySeries) -> dict:
    """The boundary graph's data on the slider's own axis.

    The range input counts the event's elapsed seconds, from the first frame's to the last frame's, so a sample at
    time t stands ``(t - first) / (last - first)`` along the bar, as the thumb does at the value t, and the cursor
    at the slider's value stands where the thumb stands. Samples outside the frames' times are not drawn, because the
    slider cannot reach them.
    """
    if boundary.event_id != series.event_id:
        raise ValueError(f"boundary series of {boundary.event_id} given to the player of {series.event_id}")
    times = _frame_times(series)
    keep = (boundary.elapsed_s >= times[0]) & (boundary.elapsed_s <= times[-1])
    if not keep.any():
        raise ValueError(f"{series.event_id}: the forcing has no sample within the frames' times")
    x = _along(boundary.elapsed_s[keep], times)
    rain, level = boundary.rain_mm_per_hr[keep], boundary.waterlevel_m[keep]
    cumulative = cumulative_rain_mm(boundary)[keep]  # counted from the event's start, not from the first frame
    hours = times[-1] / 3600
    step = next((candidate for candidate in (1, 2, 3, 6, 12, 24) if hours / candidate <= 8), 24)
    ticks = [
        (float(_along(h * 3600, times)), f"{h:g}") for h in np.arange(0, hours + 1e-9, step) if h * 3600 >= times[0]
    ]
    return {
        "x": [round(float(value), 5) for value in x],
        "rain": [round(float(value), 3) for value in rain],
        "level": [round(float(value), 3) for value in level],
        "cum": [round(float(value), 3) for value in cumulative],
        "first_s": float(boundary.elapsed_s[keep][0]),
        "step_s": WEATHER_STEP_S,
        "rain_axis": _nice_axis(0.0, float(rain.max())),
        "level_axis": _nice_axis(float(level.min()), float(level.max())),
        "hour_ticks": ticks,
        "margin": GRAPH_MARGIN,
        "thumb": THUMB,
        "height": GRAPH_HEIGHT,
        "top": GRAPH_TOP,
        "foot": GRAPH_FOOT,
        "font": TEXT_PX,
        "colors": [RAIN_COLOR, LEVEL_COLOR],
        "labels": ["Rain (mm/h)", "Level (m)", "Hours from the event window start"],
    }


def _boundary_strip(width: int, layout: dict, cursor: float) -> np.ndarray:
    """The boundary graph as an opaque RGBA strip ``width`` px wide, its cursor ``cursor`` (0 to 1) along the bar."""
    figure = Figure(figsize=(width / 100, GRAPH_HEIGHT / 100), dpi=100, facecolor="white")
    FigureCanvasAgg(figure)
    inset = (GRAPH_MARGIN + THUMB / 2) / width
    foot, top = GRAPH_PNG_FOOT / GRAPH_HEIGHT, GRAPH_TOP / GRAPH_HEIGHT
    axes = figure.add_axes((inset, foot, 1 - 2 * inset, 1 - foot - top))
    x = np.asarray(layout["x"])
    rain_low, rain_high, rain_ticks = layout["rain_axis"]
    level_low, level_high, level_ticks = layout["level_axis"]
    axes.fill_between(x, 0, layout["rain"], step="post", color=RAIN_COLOR, linewidth=0)
    axes.set_ylim(rain_high, rain_low)  # rain hangs from the top, as a hyetograph does
    axes.set_yticks(rain_ticks)
    axes.set_xlim(0, 1)
    axes.set_xticks([position for position, _ in layout["hour_ticks"]], [name for _, name in layout["hour_ticks"]])
    axes.set_ylabel(layout["labels"][0], fontsize=TEXT_PT, color=RAIN_COLOR)
    axes.set_xlabel(layout["labels"][2], fontsize=TEXT_PT)
    axes.tick_params(labelsize=TEXT_PT)
    twin = axes.twinx()
    twin.plot(x, layout["level"], color=LEVEL_COLOR, linewidth=2)
    twin.set_ylim(level_low, level_high)
    twin.set_yticks(level_ticks)
    twin.set_ylabel(layout["labels"][1], fontsize=TEXT_PT, color=LEVEL_COLOR)
    twin.tick_params(labelsize=TEXT_PT)
    twin.axvline(cursor, color="#222", linewidth=2)
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba()).copy()


def encode_frames(codes: np.ndarray) -> list[str]:
    """One model's (frame, y, x) codes as base64 deflate segments of ``KEYFRAME_INTERVAL`` frames, losslessly.

    The first frame of a segment is stored whole and each later frame as its difference from the frame before it
    (modulo 256), which is zero wherever a cell did not change, so a segment decodes without any other segment.
    """
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    segments = []
    for start in range(0, len(codes), KEYFRAME_INTERVAL):
        block = codes[start : start + KEYFRAME_INTERVAL]
        delta = block.copy()
        delta[1:] = block[1:] - block[:-1]
        segments.append(base64.b64encode(zlib.compress(delta.tobytes(), 6)).decode("ascii"))
    return segments


def decode_frames(segments: list[str], height: int, width: int) -> np.ndarray:
    """The (frame, y, x) codes of ``encode_frames``' segments."""
    blocks = []
    for segment in segments:
        delta = np.frombuffer(zlib.decompress(base64.b64decode(segment)), dtype=np.uint8).reshape(-1, height, width)
        blocks.append(np.cumsum(delta, axis=0, dtype=np.uint8))
    return np.concatenate(blocks)


_STYLE = """
.tl{font:__TEXT__px sans-serif;color:#000;width:100%;
container-type:inline-size}.tl .maps{display:flex;gap:6px;width:100%}
.tl .pane{flex:1;min-width:0;text-align:center}
.tl canvas{box-sizing:border-box;display:block;width:100%;
height:auto;image-rendering:pixelated;background:#fff;border:1px solid #888}
.tl .scale{margin:4px auto 0;max-width:520px;text-align:center}.tl .ramp{height:10px;border:1px solid #888}
.tl .ticks{display:flex;justify-content:space-between;gap:8px;line-height:1.15}
.tl .timeline{margin:0 __MARGIN__px}.tl .bar{position:relative;margin:8px 0 0}
.tl .bar input{width:100%;margin:0;height:24px;background:transparent;-webkit-appearance:none;appearance:none}
.tl .bar input::-webkit-slider-runnable-track{height:6px;background:#bbb;border-radius:3px}
.tl .bar input::-moz-range-track{height:6px;background:#bbb;border-radius:3px}
.tl .bar input::-webkit-slider-thumb{-webkit-appearance:none;width:__THUMB__px;height:24px;margin-top:-9px;
background:#444;border-radius:3px}
.tl .bar input::-moz-range-thumb{width:__THUMB__px;height:24px;background:#444;border:0;border-radius:3px}
.tl canvas.boundary{display:block;border:0;image-rendering:auto;margin:0 -__MARGIN__px;
width:calc(100% + __DOUBLE__px);height:__HEIGHT__px}
.tl .mark{position:absolute;width:3px;height:12px;top:-6px;margin-left:-1.5px;background:var(--c)}
.tl .foot{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;margin-top:2px}
.tl .controls{display:flex;gap:8px;align-items:center;justify-content:center;grid-column:2}
.tl button{font:inherit;color:#000;background:#eee;border:1px solid #888;border-radius:4px;padding:2px 12px;
cursor:pointer}
.tl button.jump{background:var(--c);border-color:var(--c);color:#fff}
.tl .clock{min-width:4em;text-align:right;color:#000}
.tl .readout{grid-column:1;grid-row:1;padding-left:__MARGIN__px;color:#000;
white-space:nowrap}.tl .readout>span{display:block}
@container (max-width:1099px){.tl .foot{display:block}.tl .readout{display:flex;gap:24px;margin:0 0 4px}}
"""

# The page's script reads one JSON payload: per model, the frames' segments (decoded at first view and kept for the
# few most recent), the palette, the frames' elapsed seconds (the slider's own axis) and the graph's data.
_SCRIPT = """
(async()=>{
const root=document.getElementById(%(uid)s);
const D=JSON.parse(document.getElementById(%(uid)s+"-data").textContent);
const inflate=async b=>{const s=atob(b),u=new Uint8Array(s.length);
for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);
const r=new Blob([u]).stream().pipeThrough(new DecompressionStream("deflate"));
return new Uint8Array(await new Response(r).arrayBuffer());};
const N=D.width*D.height,E=D.elapsed_s,last=E.length-1,K=D.keyframe,T0=E[0],SPAN=Math.max(E[last]-T0,1);
const cache=new Map();
const segment=(f,k)=>{const key=f+":"+k;let p=cache.get(key);
if(p)cache.delete(key);
else p=inflate(D.frames[f][k]).then(a=>{for(let q=N;q<a.length;q++)a[q]+=a[q-N];return a;});
cache.set(key,p);
while(cache.size>3*D.families.length)cache.delete(cache.keys().next().value);
return p;};
const pal=new Uint32Array(256),pb=new Uint8Array(pal.buffer);
D.palette.forEach((e,i)=>pb.set(e,4*i));
const dpal=new Uint32Array(256),db=new Uint8Array(dpal.buffer);
if(D.depth_palette)D.depth_palette.forEach((e,i)=>db.set(e,4*i));
const ctx={},img={};
for(const f of D.families){ctx[f]=root.querySelector('canvas[data-family="'+f+'"]').getContext("2d");
img[f]=ctx[f].createImageData(D.width,D.height);}
const B=D.boundary,gc=B?root.querySelector("canvas.boundary"):null;
const rc=B?root.querySelector('[data-role="cumulative-rain"]'):null,sl=B?root.querySelector('[data-role="sea-level"]'):null;
const readout=v=>{if(!B)return;const k=Math.min(Math.max(Math.round((v-B.first_s)/B.step_s),0),B.cum.length-1);
rc.textContent=B.cum[k].toFixed(1)+" mm";sl.textContent=B.level[k].toFixed(2)+" m";};
const drawGraph=v=>{if(!B)return;const dpr=window.devicePixelRatio||1,w=gc.clientWidth,h=B.height;
if(!w)return;gc.width=Math.round(w*dpr);gc.height=Math.round(h*dpr);
const g=gc.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h);
const L=B.margin+B.thumb/2,R=w-B.margin-B.thumb/2,T=B.top,Bt=h-B.foot,X=f=>L+f*(R-L);
const ra=B.rain_axis,la=B.level_axis;
const YR=y=>T+(y-ra[0])/(ra[1]-ra[0])*(Bt-T),YL=y=>Bt-(y-la[0])/(la[1]-la[0])*(Bt-T);
g.font=B.font+"px sans-serif";g.fillStyle="#fff";g.fillRect(L,T,R-L,Bt-T);
g.fillStyle=B.colors[0];
for(let k=0;k<B.x.length;k++){const x0=X(B.x[k]),x1=X(k+1<B.x.length?B.x[k+1]:B.x[k]);
g.fillRect(x0,T,Math.max(x1-x0,1),YR(B.rain[k])-T);}
g.strokeStyle=B.colors[1];g.lineWidth=2;g.beginPath();
for(let k=0;k<B.x.length;k++){const x=X(B.x[k]),y=YL(B.level[k]);if(k)g.lineTo(x,y);else g.moveTo(x,y);}
g.stroke();g.strokeStyle="#888";g.lineWidth=1;g.strokeRect(L,T,R-L,Bt-T);
g.fillStyle=B.colors[0];g.textAlign="right";g.textBaseline="middle";
for(const t of ra[2])g.fillText(String(t),L-8,YR(t));
g.fillStyle=B.colors[1];g.textAlign="left";
for(const t of la[2])g.fillText(String(t),R+8,YL(t));
g.fillStyle="#000";g.textAlign="center";g.textBaseline="top";
for(const [f,name] of B.hour_ticks){g.fillText(name,X(f),Bt+3);}
g.fillText(B.labels[2],(L+R)/2,Bt+B.font+6);
g.save();g.textBaseline="top";g.fillStyle=B.colors[0];g.translate(6,(T+Bt)/2);g.rotate(-Math.PI/2);g.fillText(B.labels[0],0,0);g.restore();
g.save();g.textBaseline="bottom";g.fillStyle=B.colors[1];g.translate(w-6,(T+Bt)/2);g.rotate(-Math.PI/2);g.fillText(B.labels[1],0,0);g.restore();
const cx=X((v-T0)/SPAN);g.strokeStyle="#222";g.lineWidth=2;g.beginPath();g.moveTo(cx,T);g.lineTo(cx,Bt);g.stroke();};
const bar=root.querySelector(".bar input"),clock=root.querySelector(".clock"),toggle=root.querySelector(".toggle");
let cur=D.opening,token=0,timer=null,started=false;
const frameAt=v=>{let lo=0,hi=last;while(lo<hi){const m=(lo+hi+1)>>1;if(E[m]<=v)lo=m;else hi=m-1;}return lo;};
const draw=async(i,at)=>{cur=i;const t=++token,v=at===undefined?E[i]:at;
bar.value=v;clock.textContent=(E[i]/3600).toFixed(1)+" h";drawGraph(v);readout(v);
const k=Math.floor(i/K),o=(i-k*K)*N;
const planes=await Promise.all(D.families.map(f=>segment(f,k)));
if(t!==token)return;
D.families.forEach((f,j)=>{const u=new Uint32Array(img[f].data.buffer),b=planes[j];
const P=f===D.depth_family?dpal:pal;
for(let p=0;p<N;p++)u[p]=P[b[o+p]];ctx[f].putImageData(img[f],0,0);});
if(i-k*K>=K-4&&(k+1)*K<=last)for(const f of D.families)segment(f,k+1);};
const label=()=>{toggle.textContent=timer?"Pause":"Play";};
const pause=()=>{if(timer){clearInterval(timer);timer=null;}label();};
const play=()=>{pause();if(cur>=last)draw(0);
timer=setInterval(()=>{if(cur>=last){pause();return;}draw(cur+1);},100);label();};
%(seek)s
toggle.addEventListener("click",()=>{if(timer)pause();else play();});
for(const b of root.querySelectorAll(".jump"))
b.addEventListener("click",()=>{pause();draw(D.peak_index[b.dataset.family]);});
const start=()=>{if(!started){started=true;draw(D.opening);}};
if("IntersectionObserver" in window)
new IntersectionObserver(es=>{for(const e of es){if(e.isIntersecting)start();else pause();}}).observe(root);
else start();
if(B&&"ResizeObserver" in window)new ResizeObserver(()=>{if(started)drawGraph(+bar.value);}).observe(root);
})();
"""


@dataclass(frozen=True)
class PlayerOutput:
    """The two forms of one player cell's output (DR-71): the HTML player and its static PNG.

    ``opening_index`` is the one index both are taken from: the range input's value, and the frame the PNG draws.
    """

    html: str
    png: bytes
    opening_index: int


def opening_index(series: EventSeries) -> int:
    """The position among the frames of the TRITON-only peak step, the frame the player opens on (DR-71)."""
    steps = [int(step) for step in series.steps]
    family = OPENING_FAMILY if OPENING_FAMILY in series.peak_steps else next(iter(series.peak_steps))
    return steps.index(int(series.peak_steps[family]))


class _Frames(NamedTuple):
    codes: dict[str, np.ndarray]  # family -> (frame, y, x) uint8, drawn north up
    top: float
    mask: np.ndarray


def _quantized_frames(series: EventSeries, inside: np.ndarray, threshold: float) -> _Frames:
    families = tuple(series.frames)
    top = depth_top([series.peak_depth[family] for family in families], inside, threshold)
    flip = len(series.y) > 1 and series.y[0] < series.y[-1]
    orient = (lambda plane: plane[::-1]) if flip else (lambda plane: plane)
    mask = orient(np.asarray(inside, dtype=bool))
    codes = {
        family: np.stack(
            [quantize(orient(plane), mask, threshold=threshold, top=top) for plane in series.frames[family]]
        )
        for family in families
    }
    return _Frames(codes, top, mask)


def frame_image(codes: np.ndarray) -> np.ndarray:
    """One quantized plane as the RGBA image the page paints from it: the player's palette applied to the codes."""
    return np.asarray(palette(), dtype=np.uint8)[np.asarray(codes)]


def _legend_strip(width: int, threshold: float, top: float, label: str) -> np.ndarray:
    """An opaque RGBA strip ``width`` pixels wide: the depth colour bar from the threshold to the top, and ``label``."""
    figure = Figure(figsize=(width / 100, 1.2), dpi=100, facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.04, 0.62, 0.92, 0.16))
    ramp = ListedColormap(mpl.colormaps[COLORMAP](np.linspace(0.0, 1.0, LEVELS + 1)))
    bar = figure.colorbar(
        ScalarMappable(Normalize(threshold, top), ramp), cax=axes, orientation="horizontal", extend="max"
    )
    bar.set_label("Flood depth (m)", fontsize=TEXT_PT)
    bar.ax.tick_params(labelsize=TEXT_PT)
    figure.text(0.5, 0.06, label, ha="center", fontsize=TEXT_PT)
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba()).copy()


def _opening_png(
    series: EventSeries, frames: _Frames, threshold: float, index: int, layout: dict | None = None
) -> bytes:
    """The PNG form: the TRITON-only peak frame at the player's colour scale and top, and its depth colour bar below."""
    family = OPENING_FAMILY if OPENING_FAMILY in frames.codes else next(iter(frames.codes))
    image = frame_image(frames.codes[family][index])
    hours = float(series.elapsed_s[index]) / 3600
    label = f"{FAMILY_LABELS.get(family, family)}, step of peak surface flood volume, {hours:.1f} h"
    strip = _legend_strip(max(image.shape[1], MIN_STRIP_WIDTH), threshold, frames.top, label)
    padded = np.full((image.shape[0], strip.shape[1], 4), 255, dtype=np.uint8)
    padded[:, : image.shape[1]] = image  # a map narrower than the strip sits at its top left
    parts = [padded, strip]
    if layout is not None:  # the boundary graph, its cursor where the player opens
        cursor = float(_along(series.elapsed_s[index], _frame_times(series)))
        parts.append(_boundary_strip(strip.shape[1], layout, cursor))
    with BytesIO() as out:
        mpl.image.imsave(out, np.vstack(parts), format="png")
        return out.getvalue()


def _gradient_stops() -> str:
    """CSS colour stops of the depth ramp, from the threshold (left) to the top of scale (right)."""
    entries = palette()[1 : LEVELS + 2]
    count = len(entries) - 1
    picks = sorted({*range(0, count, max(1, count // 12)), count})
    return ",".join(f"rgb({entries[i][0]},{entries[i][1]},{entries[i][2]}) {100 * i / count:.1f}%" for i in picks)


def _fraction_legend() -> str:
    palette_entries = fraction_palette()
    bars = "".join(
        f'<span style="background:rgb({r},{g},{b})"></span>'
        for r, g, b, _ in (palette_entries[code] for code in (ZERO_CODE, *range(6)))
    )
    ticks = "".join(f"<span>{html.escape(label)}</span>" for label in LEGEND_LABELS)
    return (
        f'<div class="scale"><span class="caption">{FRACTION_LABEL}</span>'
        f'<div class="fraction-ramp">{bars}</div><div class="fraction-ticks">{ticks}</div>'
        '</div>'
    )


def _depth_scale(top: float) -> str:
    """The depth colour bar of the attribution player: the notebook 04 ramp, from the threshold to ``top`` m."""
    return (
        f'<div class="scale"><span class="caption">{DEPTH_LABEL}</span>'
        f'<div class="ramp" style="background:linear-gradient(to right,{_gradient_stops()})"></div>'
        f'<div class="ticks"><span data-role="scale-min">{ATTRIBUTION_THRESHOLD:g} m</span>'
        f'<span data-role="scale-max">{top:.2f} m or deeper</span></div></div>'
    )


def _attribution_scales(top: float) -> str:
    """Both colour bars of the attribution player: the depth bar under the first map, the fraction bar under the rest."""
    return f'<div class="scales">{_depth_scale(top)}{_fraction_legend()}</div>'


def attribution_png_layout(width: int) -> tuple[int, list[int]]:
    """The attribution PNG's strip width and the left edge of each of its four maps, each centred in a quarter strip.

    Whole inches at 100 dpi avoid a fractional-pixel Agg canvas; the strip is at least 800 px so that the depth bar's two
    labels fit under the first quarter even for a tiny synthetic grid.
    """
    strip = max(((4 * width + 99) // 100) * 100, 800)
    quarter = strip // 4
    return strip, [i * quarter + (quarter - width) // 2 for i in range(4)]


def map_image(name: str, codes: np.ndarray) -> np.ndarray:
    """One plane of codes of the map ``name`` as the RGBA pixels the page and its PNG show (code 0 of depth is white)."""
    if name == DEPTH_MAP:
        return depth_map_image(codes)
    if name not in ATTRIBUTION_COMPONENTS:
        raise ValueError(f"unknown attribution map {name!r}")
    return np.asarray(fraction_palette(), dtype=np.uint8)[np.asarray(codes)]


def depth_map_image(codes: np.ndarray) -> np.ndarray:
    """One plane of depth codes as opaque RGBA on white, as the page's canvas shows it (code 0 is clear)."""
    image = frame_image(codes)
    image[np.asarray(codes) == CODE_TRANSPARENT] = 255
    return image


def _attribution_png(series, codes, index, layout, title):
    """The four opening code planes, both colour bars, context graph and opening readouts."""
    height, width = codes[DEPTH_MAP].shape[1:]
    strip_width, lefts = attribution_png_layout(width)
    images = np.full((height, strip_width, 4), 255, dtype=np.uint8)
    colors = np.asarray(fraction_palette(), dtype=np.uint8)
    head = Figure(figsize=(strip_width / 100, .46), dpi=100, facecolor="white")
    FigureCanvasAgg(head)
    head.text(.5, .77, title, ha="center", va="center", fontsize=TEXT_PT)
    names = (DEPTH_MAP_LABEL, *ATTRIBUTION_LABELS.values())
    for i, (key, name) in enumerate(zip(ATTRIBUTION_MAPS, names, strict=True)):
        images[:, lefts[i]:lefts[i] + width] = map_image(key, codes[key][index])
        # Each heading is centred over its quarter of the strip, where its map is centred.
        head.text((i + .5) / 4, .23, name, ha="center", va="center", fontsize=TEXT_PT)
    head.canvas.draw()
    # Pixel layout, top down: caption, bar, bin labels, combined-peak line; every text line gets its own band and
    # a positive gap to the bar, to the next line and to the graph frame below. The depth bar sits under the first
    # quarter of the strip, the fraction bar under the other three.
    legend_px = ATTRIBUTION_LEGEND_PX
    legend = Figure(figsize=(strip_width / 100, legend_px / 100), dpi=100, facecolor="white")
    FigureCanvasAgg(legend)
    legend.text(.125, 1 - 10 / legend_px, DEPTH_LABEL, ha="center", va="top", fontsize=TEXT_PT)
    depth_bar = legend.add_axes((.25 * .08, 1 - 50 / legend_px, .25 * .84, 14 / legend_px))
    ramp = np.asarray(palette(), dtype=np.uint8)[1:LEVELS + 2, :3]
    depth_bar.imshow(ramp[None], aspect="auto", interpolation="nearest")
    depth_bar.set_xticks([-.5, LEVELS + .5], [f"{ATTRIBUTION_THRESHOLD:g} m", f"{series.depth_top:.2f} m or deeper"],
                         fontsize=TEXT_PT)
    for tick_label, align in zip(depth_bar.get_xticklabels(), ("left", "right"), strict=True):
        tick_label.set_ha(align)
    depth_bar.set_yticks([])
    depth_bar.tick_params(length=0, pad=LEGEND_TICK_PAD_PT)
    legend.text(.625, 1 - 10 / legend_px, FRACTION_LABEL, ha="center", va="top", fontsize=TEXT_PT)
    bar = legend.add_axes((.25 + .75 * .15, 1 - 50 / legend_px, .75 * .70, 14 / legend_px))
    bar.imshow(colors[[ZERO_CODE, *range(6)]][None], aspect="auto", interpolation="nearest")
    bar.set_xticks(np.arange(7), LEGEND_LABELS, fontsize=TEXT_PT)
    bar.set_yticks([])
    bar.tick_params(length=0, pad=LEGEND_TICK_PAD_PT)
    hours = series.elapsed_s[index] / 3600
    rain, level = _readout_text(*boundary_readout(layout, series.elapsed_s[index]))
    legend.text(.5, 1 - 86 / legend_px, f"Combined peak flood volume, {hours:.1f} h",
                ha="center", va="top", fontsize=TEXT_PT)
    legend.canvas.draw()
    foot = Figure(figsize=(strip_width / 100, .28), dpi=100, facecolor="white")
    FigureCanvasAgg(foot)
    foot.text(.5, .5, f"Cumulative rainfall: {rain}    Sea level, DEM datum: {level}",
              ha="center", va="center", fontsize=TEXT_PT)
    foot.canvas.draw()
    cursor = float(_along(series.elapsed_s[index], _frame_times(series)))
    parts = [np.asarray(head.canvas.buffer_rgba()), images, np.asarray(legend.canvas.buffer_rgba()),
             _boundary_strip(strip_width, layout, cursor), np.asarray(foot.canvas.buffer_rgba())]
    with BytesIO() as out:
        mpl.image.imsave(out, np.vstack(parts), format="png")
        return out.getvalue()


def render_attribution_player(
    series: AttributionSeries, *, boundary: BoundarySeries, event_label: str
) -> PlayerOutput:
    """One simultaneous player of the combined depth and the three driver fractions, opening on combined peak volume."""
    if not event_label or "surge" in event_label.lower():
        raise ValueError("event_label must use a plain named-event label (use sea level)")
    # Source axes are regular square cells. Reorient both axes to east/right, north/up.
    flip_y = len(series.y) > 1 and series.y[0] < series.y[-1]
    flip_x = len(series.x) > 1 and series.x[0] > series.x[-1]
    codes = {
        name: plane[:, ::-1 if flip_y else 1, ::-1 if flip_x else 1]
        for name, plane in ((DEPTH_MAP, series.depth), *((n, series.frames[n]) for n in ATTRIBUTION_COMPONENTS))
    }
    times = _frame_times(series)
    layout = _graph_layout(series, boundary)
    layout["labels"][1] = "Sea level (m)"
    index = {int(step): i for i, step in enumerate(series.steps)}
    peak_index = {r: index[series.peak_steps[r]] for r in ATTRIBUTION_ROLES}
    opening = peak_index["combined"]
    title = f"{event_label} — TRITON-SWMM"
    page = _render_coded_page(
        series.event_id, codes, times, layout, peak_index, opening, fraction_palette(),
        _attribution_scales(series.depth_top), {DEPTH_MAP: DEPTH_MAP_LABEL, **ATTRIBUTION_LABELS}, ROLE_LABELS,
        ROLE_COLORS, top=series.depth_top,
        attribution={
            "title": title, "frame_step": series.frame_step,
            "grid": {"x": series.x.tolist(), "y": series.y.tolist()},
            "window": [boundary.window_start, boundary.window_end],
        },
    )
    return PlayerOutput(page, _attribution_png(series, codes, opening, layout, title), opening)


def display_attribution_player(
    series: AttributionSeries, *, boundary: BoundarySeries, event_label: str
) -> PlayerOutput:
    """Emit the HTML and the matching four-map opening PNG in a single mixed notebook output."""
    from IPython.display import display

    output = render_attribution_player(series, boundary=boundary, event_label=event_label)
    display({"text/html": output.html, "image/png": base64.b64encode(output.png).decode("ascii")}, raw=True)
    return output


def render_player(
    series: EventSeries, inside: np.ndarray, *, threshold: float, boundary: BoundarySeries | None = None
) -> PlayerOutput:
    """One event's player (DR-59, DR-71, G89 Q1): the self-contained HTML string, its static PNG and opening index.

    The graph, colour bar and rows are kept short (a 130 px graph, the readouts stacked at the left of the controls' row
    above 1100 px of width) so a slide can give the maps nearly its whole width (G89 Q1).

    The HTML holds three canvases (one per model) across the page's width, a depth colour bar below them, one range
    input as the shared time bar counting the event's elapsed seconds, with a mark in the model's colour at each
    model's peak-volume step, and one row of controls: a clock in hours, one Play/Pause button and a jump button per
    model in the model's colour. All its text is ``TEXT_PX``. It draws no title (the slide carries it) and opens on the
    TRITON-only peak frame. The frames are stored as lossless differences in segments of ``KEYFRAME_INTERVAL`` and
    decoded when the player is first seen; Play at the last frame restarts from the first, and playing stops when the
    player leaves the viewport. ``inside`` is the study-area mask on the planes' (y, x) grid; planes are drawn north
    up, so a grid whose y ascends is flipped.

    With ``boundary`` (the event's prescribed forcing), a second row under the time bar draws the rainfall and the
    water level on two axes against the same elapsed time, with a cursor at the slider's value, in the page and in the
    PNG. Below the graph, at the left, two numbers follow the slider's value on initialization, drag, play and peak
    jumps: the rain depth fallen since the event window began (``cumulative_rain_mm``) in mm and the prescribed water
    level in m on the DEM datum.
    """
    frames = _quantized_frames(series, inside, threshold)
    times = _frame_times(series)
    layout = None if boundary is None else _graph_layout(series, boundary)
    families = tuple(series.frames)
    opening = opening_index(series)
    labels = {family: FAMILY_LABELS.get(family, family) for family in families}
    steps = [int(step) for step in series.steps]
    index = {step: i for i, step in enumerate(steps)}
    peak_index = {family: index[int(series.peak_steps[family])] for family in families}
    scale = (
        f'<div class="scale"><div class="ramp" '
        f'style="background:linear-gradient(to right,{_gradient_stops()})"></div>'
        f'<div class="ticks"><span data-role="scale-min">{threshold:g} m</span>'
        f'<span class="caption">Flood depth (m)</span>'
        f'<span data-role="scale-max">{frames.top:.2f} m or deeper</span></div></div>'
    )
    page = _render_coded_page(
        series.event_id, frames.codes, times, layout, peak_index, opening, palette(),
        scale, labels, labels, FAMILY_COLORS, top=frames.top,
    )
    return PlayerOutput(page, _opening_png(series, frames, threshold, opening, layout), opening)


def _render_coded_page(
    event_id, codes, times, layout, peak_index, opening, colors, scale,
    map_labels, peak_labels, peak_colors, *, top=None, attribution=None,
) -> str:
    """Shared frame transport, controls and forcing graph; only labels and display scale differ."""
    families = tuple(codes)
    height, width = next(iter(codes.values())).shape[1:]
    event_sha256 = hashlib.sha256(event_id.encode("utf-8")).hexdigest()
    uid = ("atl-" if attribution else "tl-") + event_sha256[:10]
    data = {
        "families": list(families),
        "width": width,
        "height": height,
        "keyframe": KEYFRAME_INTERVAL,
        "frames": {family: encode_frames(codes[family]) for family in families},
        "elapsed_s": [float(value) for value in times],
        "peak_index": peak_index,
        "opening": opening,
        "palette": colors,
        "top": top,
        "boundary": layout,
    }
    if attribution:
        # Keep the internal event key (including legacy forcing terminology) out
        # of the page while binding this payload to that exact event and window.
        data.update(kind="attribution", event_sha256=event_sha256, window=attribution["window"],
                    frame_step=attribution["frame_step"], grid=attribution["grid"],
                    threshold=ATTRIBUTION_THRESHOLD, depth_family=DEPTH_MAP, depth_palette=palette())
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    label = {family: html.escape(map_labels[family]) for family in families}
    panes = "".join(
        f'<div class="pane"><div>{label[family]}</div>'
        f'<canvas data-family="{html.escape(family)}" width="{width}" height="{height}"></canvas></div>'
        for family in families
    )
    peak_label = {role: html.escape(name) for role, name in peak_labels.items()}
    marks = "".join(
        f'<span class="mark" data-family="{html.escape(family)}" data-index="{peak_index[family]}" '
        f'title="{peak_label[family]}: peak flood volume" '
        f'style="--c:{peak_colors[family]};left:calc({THUMB / 2:g}px + (100% - {THUMB}px) * '
        f'{float(_along(times[peak_index[family]], times)):.5f})"></span>'
        for family in peak_index
    )
    jumps = "".join(
        f'<button type="button" class="jump" data-family="{html.escape(family)}" style="--c:{peak_colors[family]}">'
        f"Peak: {peak_label[family]}</button>"
        for family in peak_index
    )
    style = (
        _STYLE.replace("__TEXT__", str(TEXT_PX))
        .replace("__MARGIN__", str(GRAPH_MARGIN))
        .replace("__DOUBLE__", str(2 * GRAPH_MARGIN))
        .replace("__THUMB__", str(THUMB))
        .replace("__HEIGHT__", str(GRAPH_HEIGHT))
    )
    title = ""
    root_class = "tl"
    seek = 'bar.addEventListener("input",()=>{pause();draw(frameAt(+bar.value),+bar.value);});'
    if attribution:
        root_class += " attribution"
        title = f'<div class="player-title">{html.escape(attribution["title"])}</div>'
        style += """
.tl.attribution .scales{display:grid;grid-template-columns:calc((100% - 18px)/4) 1fr;gap:6px;align-items:start}
.tl.attribution .scales .scale{margin:4px auto 0;width:100%;max-width:none}
.tl.attribution .scales .ticks{flex-wrap:wrap}
.tl.attribution .player-title{text-align:center}
.tl.attribution .fraction-ramp,.tl.attribution .fraction-ticks{display:grid;grid-template-columns:repeat(7,1fr)}
.tl.attribution .fraction-ramp{height:10px;border:1px solid #888}
.tl.attribution .fraction-ticks{line-height:1.15}
.tl.attribution .readout{flex-wrap:wrap;padding-left:0}
.tl.attribution .controls{flex-wrap:wrap}
"""
        # Keep notebook 04's interpolated forcing readout contract; attribution's
        # graph, slider and maps instead all snap to the displayed frame time.
        seek = """bar.addEventListener("input",()=>{pause();draw(frameAt(+bar.value));});
bar.addEventListener("keydown",e=>{const d={ArrowLeft:-1,ArrowDown:-1,ArrowRight:1,ArrowUp:1}[e.key];
if(d){e.preventDefault();pause();draw(Math.max(0,Math.min(last,cur+d)));}});"""
    slider = (
        f'<input type="range" min="{times[0]:.0f}" max="{times[-1]:.0f}" step="{WEATHER_STEP_S}" '
        f'value="{times[opening]:.0f}">'
    )
    graph = readout = ""
    if layout is not None:
        rain_text, level_text = _readout_text(*boundary_readout(layout, times[opening]))
        graph = '<canvas class="boundary" aria-label="rain and sea level"></canvas>'
        readout = (
            '<div class="readout"><span>Cumulative rainfall: '
            f'<span data-role="cumulative-rain">{rain_text}</span></span>'
            f'<span>Sea level, DEM datum: <span data-role="sea-level">{level_text}</span></span></div>'
        )
    page = (
        f'<div class="{root_class}" id="{uid}"><style>{style}</style>{title}'
        f'<div class="maps">{panes}</div>{scale}'
        f'<div class="timeline"><div class="bar">{slider}{marks}</div>{graph}</div>'
        f'<div class="foot">{readout}<div class="controls"><span class="clock">{times[opening] / 3600:.1f} h</span>'
        f'<button type="button" class="toggle">Play</button>{jumps}</div></div>'
        f'<script type="application/json" id="{uid}-data">{payload}</script>'
        f"<script>{_SCRIPT % {'uid': json.dumps(uid), 'seek': seek}}</script></div>"
    )
    size = len(page.encode("utf-8"))
    if size > MAX_PLAYER_BYTES:
        raise ValueError(
            f"{event_id}: the player is {size} bytes, over the {MAX_PLAYER_BYTES} limit; raise frame_step"
        )
    return page


def build_player(
    series: EventSeries, inside: np.ndarray, *, threshold: float, boundary: BoundarySeries | None = None
) -> str:
    """The HTML string of ``render_player``."""
    return render_player(series, inside, threshold=threshold, boundary=boundary).html


def display_player(
    series: EventSeries, inside: np.ndarray, *, threshold: float, boundary: BoundarySeries | None = None
) -> PlayerOutput:
    """Emit one display_data output holding the text/html player and the image/png of its opening frame (DR-71).

    The PNG is the static form for every consumer that does not run the page's script; the shared embed checks
    count the output as one figure.
    """
    from IPython.display import display

    output = render_player(series, inside, threshold=threshold, boundary=boundary)
    display({"text/html": output.html, "image/png": base64.b64encode(output.png).decode("ascii")}, raw=True)
    return output
