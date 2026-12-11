"""Why the loosely coupled model floods like or more than plain TRITON (DR-58).

Five products, each computed on plain arrays from data already held:

1. the X-year flood volume inside the watershed per model (``xyear_flood_volumes``);
2. the peak and final surface flood volume per event and model (``read_surface_volumes``), read one event and
   one block of time steps at a time from the combined role's local tree;
3. the sewer-only node flooding against lateral inflow per event (``node_volume_totals``), from the combined bundle;
4. the sewer-only outfall volume and routing-continuity terms per event (``read_sewer_outfall``), from the tree;
5. the loosely coupled minus plain TRITON peak-depth map averaged over the events of each event type
   (``type_mean_difference``), from the combined bundle.

Every read of the local tree follows DR-32: ``raw_tree.check_receipt`` runs first, before any array is opened, and
every array a reader reads is digested with ``raw_tree.array_digest`` at read time. The digests come back in the
result's ``digests`` field for the notebook's provenance output. A final volume read from the series that differs
from ``final_surface_flood_volume`` by more than one percent of the latter stops the read (``check_final_volume``),
because the two would then not measure one quantity.

Figure functions take plain arrays, draw no caption or title (DR-48) and return the figure.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import zarr
from matplotlib.figure import Figure
from shapely.geometry.base import BaseGeometry

from . import raw_tree
from .attribution import _event_positions, _Source
from .bundle import NetworkBundle
from .figures import (
    FIGURE_STYLE,
    MODEL_COLORS,
    MODEL_LABELS,
    MapScale,
    difference_scale,
    event_type_label,
    grouped_bars,
    legend_columns,
    map_panels,
    panel_heading,
    seat_legend_gap,
    study_mask,
    wrapped_legend_labels,
)
from .hazard import HazardResult, ProjectGrid
from .network import Statistic, _read_variable
from .network_figures import plain_label

MODELS = ("triton_only", "triton_loose", "tritonswmm")
SEWER_FAMILY = "swmm_only"
CELL_SIZE_M = 3.5
CELL_AREA_M2 = CELL_SIZE_M * CELL_SIZE_M
MILLION_LITRES_TO_M3 = 1000.0
VOLUME_TOLERANCE = 0.01  # the share of final_surface_flood_volume the series' final volume may differ by

_SURFACE_GROUP = "{family}/triton"
_FLOOD_DEPTH_DIMS = ("event_iloc", "elapsed_s", "y", "x")
_SEWER_SUMMARY = f"{SEWER_FAMILY}/swmm_node/summary"
_OUTFALL = "outfall_total_vol"
_CONTINUITY_PREFIX = "routing_continuity_"
_SEWER_UNITS = "10^6 L"


def _open_group(tree: str | Path) -> zarr.Group:
    return zarr.open_group(str(tree), mode="r", use_consolidated=False)


def _array(root: zarr.Group, path: str) -> zarr.Array:
    node = root[path] if path in root else None
    if not isinstance(node, zarr.Array):
        raise ValueError(f"array {path} is absent")
    return node


def _digests(tree: str | Path, paths: Sequence[str]) -> dict[str, str]:
    return {path: raw_tree.array_digest(tree, path) for path in paths}


def _positions(stored: np.ndarray, expected: Sequence[str], where: str) -> np.ndarray:
    """Positions that put the stored event ids in the expected order; the two must hold the same ids."""
    stored = np.asarray(stored).astype(str)
    expected = np.asarray(expected).astype(str)
    if len(set(stored)) != len(stored) or len(set(expected)) != len(expected):
        raise ValueError(f"{where}: event ids hold a duplicate")
    order = {event: position for position, event in enumerate(stored)}
    if missing := [event for event in expected if event not in order]:
        raise ValueError(f"{where}: no data for event {missing[0]!r} ({len(missing)} missing)")
    if len(stored) != len(expected):
        extra = sorted(set(stored) - set(expected))
        raise ValueError(f"{where}: holds {len(extra)} events the expected order lacks, first {extra[0]!r}")
    return np.array([order[event] for event in expected], dtype=np.intp)


# 1. The X-year flood volume inside the watershed.


def flood_volume(depth: np.ndarray, inside: np.ndarray, cell_area: float = CELL_AREA_M2) -> float:
    """Cubic metres of water over the cells of ``inside``: their depth times the cell area.

    A cell with no value contributes no water, as a light grey cell of a map shows none.
    """
    depth = np.asarray(depth)
    inside = np.asarray(inside)
    if inside.dtype != np.bool_ or inside.shape != depth.shape:
        raise ValueError(f"inside must be a boolean array of shape {depth.shape}, got {inside.dtype} {inside.shape}")
    return float(np.nansum(depth[inside], dtype=np.float64)) * cell_area


def xyear_flood_volumes(
    result: HazardResult, project: str, study_area: np.ndarray, *, cell_area: float = CELL_AREA_M2
) -> dict[str, np.ndarray]:
    """Per model, the X-year flood volume in cubic metres at each of ``result.targets``, in target order.

    The volume is the X-year depth of each cell inside the study area times the cell area (DR-58 (1)).
    """
    inside = study_mask(result.projects[project], study_area)
    volumes = {}
    for model in MODELS:
        if (project, model) not in result.families:
            raise ValueError(f"{project}: the hazard result holds no family {model!r}")
        points = result.families[project, model].point
        volumes[model] = np.array([flood_volume(plane, inside, cell_area) for plane in points])
    return volumes


# 2. The peak and final surface flood volume per event and model.


@dataclass(frozen=True)
class SurfaceVolumes:
    """One model's surface flood volume per event, in the expected event order.

    ``peak`` is the largest of the series, ``peak_step`` its position on the time axis and ``peak_elapsed_s`` the
    elapsed seconds there. ``final`` is the tree's final_surface_flood_volume, which the series' last valid step
    (the last step that is not padding) matches within ``VOLUME_TOLERANCE``. ``digests`` maps each array read, as a
    path relative to the tree, to its digest.
    """

    family: str
    event_ids: np.ndarray
    peak: np.ndarray
    peak_step: np.ndarray
    peak_elapsed_s: np.ndarray
    final: np.ndarray
    digests: dict[str, str]


def volume_series(depth_block: np.ndarray, cell_area: float = CELL_AREA_M2) -> np.ndarray:
    """Surface flood volume in cubic metres at each step of a (step, y, x) block: grid depth times cell area.

    A step whose plane holds no finite cell is padding after the event's last reported step and is NaN.
    """
    depth_block = np.asarray(depth_block)
    if depth_block.ndim != 3:
        raise ValueError(f"expected a (step, y, x) block, got {depth_block.ndim} dimensions")
    total = np.nansum(depth_block, axis=(1, 2), dtype=np.float64) * cell_area
    return np.where(np.isfinite(depth_block).any(axis=(1, 2)), total, np.nan)


def last_valid_volume(series: np.ndarray, event_ids: Sequence[str], family: str) -> np.ndarray:
    """Each event's volume at its last step that is not padding; an event with no such step stops, named."""
    series = np.asarray(series, dtype=np.float64)
    valid = np.isfinite(series)
    if (empty := np.flatnonzero(~valid.any(axis=1))).size:
        raise ValueError(f"{family}: event {str(event_ids[empty[0]])!r} has no step with a finite depth")
    last = series.shape[1] - 1 - np.argmax(valid[:, ::-1], axis=1)
    return series[np.arange(len(series)), last]


def peak_volume(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The largest volume of each (event, step) series and the step it occurs at (the first, on a tie).

    Padding steps (NaN) never take part; an event with no finite step raises ValueError.
    """
    series = np.asarray(series, dtype=np.float64)
    if series.ndim != 2 or series.shape[1] == 0:
        raise ValueError(f"expected an (event, step) array with at least one step, got shape {series.shape}")
    if not np.isfinite(series).any(axis=1).all():
        raise ValueError("an event holds no step with a finite volume")
    step = np.nanargmax(series, axis=1)
    return series[np.arange(len(series)), step], step


def check_final_volume(
    final_from_series: np.ndarray,
    final_summary: np.ndarray,
    event_ids: Sequence[str],
    family: str,
    tolerance: float = VOLUME_TOLERANCE,
) -> None:
    """Stop, naming the event and family, where the series' final volume differs from the summary's by too much.

    The limit is ``tolerance`` of the summary's final_surface_flood_volume. A summary value that is not finite
    stops as well, since nothing can be compared with it.
    """
    series = np.asarray(final_from_series, dtype=np.float64)
    summary = np.asarray(final_summary, dtype=np.float64)
    if series.shape != summary.shape or series.shape != (len(event_ids),):
        raise ValueError(
            f"{family}: final volumes of shapes {series.shape} and {summary.shape} for {len(event_ids)} events"
        )
    with np.errstate(invalid="ignore"):
        agrees = np.abs(series - summary) <= tolerance * np.abs(summary)
    if (bad := np.flatnonzero(~agrees)).size:
        event = bad[0]
        raise ValueError(
            f"{family}: event {str(event_ids[event])!r}: the final volume of the series ({series[event]:.6g} m3)"
            " differs"
            f" from final_surface_flood_volume ({summary[event]:.6g} m3) by more than {tolerance:.0%} of the latter;"
            f" the two do not measure one quantity ({len(bad)} events differ)"
        )


def read_surface_volumes(
    receipt: str | Path,
    tree: str | Path,
    family: str,
    event_ids: Sequence[str],
    *,
    cell_area: float = CELL_AREA_M2,
    tolerance: float = VOLUME_TOLERANCE,
) -> SurfaceVolumes:
    """One model's peak and final surface flood volume per event, read from the combined role's local tree.

    ``raw_tree.check_receipt`` runs before any array is opened. The flood_depth series is read one event at a
    time, in blocks of the array's chunk length along time, and summed over the grid; the arrays read are
    digested. ``event_ids`` is the order of the result (the bundle's events.csv order) and must hold exactly the
    tree's events. A final volume that fails ``check_final_volume`` raises ValueError.
    """
    raw_tree.check_receipt(receipt, tree)
    if family not in MODELS:
        raise ValueError(f"family {family!r}: expected one of {MODELS}")
    root = _open_group(tree)
    group = _SURFACE_GROUP.format(family=family)
    paths = {
        "depth": f"{group}/timeseries/flood_depth",
        "elapsed": f"{group}/timeseries/elapsed_s",
        "series_events": f"{group}/timeseries/event_id",
        "final": f"{group}/summary/final_surface_flood_volume",
        "summary_events": f"{group}/summary/event_id",
    }
    arrays = {name: _array(root, path) for name, path in paths.items()}
    depth = arrays["depth"]
    if raw_tree.array_dimensions(depth) != _FLOOD_DEPTH_DIMS:
        raise ValueError(
            f"{paths['depth']}: dimensions {raw_tree.array_dimensions(depth)}, expected {_FLOOD_DEPTH_DIMS}"
        )
    if (units := arrays["final"].attrs.get("units")) is not None and str(units) != "m3":
        raise ValueError(f"{paths['final']}: units {units!r}, expected 'm3'")
    series_at = _positions(np.asarray(arrays["series_events"][:]), event_ids, paths["series_events"])
    summary_at = _positions(np.asarray(arrays["summary_events"][:]), event_ids, paths["summary_events"])
    n_time = depth.shape[1]
    block = max(int(depth.chunks[1]), 1)
    series = np.empty((len(event_ids), n_time), dtype=np.float64)
    for row, event in enumerate(series_at):
        for start in range(0, n_time, block):
            series[row, start : start + block] = volume_series(
                np.asarray(depth[event, start : start + block]), cell_area
            )
    final = np.asarray(arrays["final"][:], dtype=np.float64)[summary_at]
    check_final_volume(last_valid_volume(series, event_ids, family), final, event_ids, family, tolerance)
    peak, step = peak_volume(series)
    elapsed = np.asarray(arrays["elapsed"][:], dtype=np.float64)
    return SurfaceVolumes(
        family,
        np.asarray(event_ids).astype(str),
        peak,
        step,
        elapsed[step],
        final,
        _digests(tree, tuple(paths.values())),
    )


# 3. The sewer-only node flooding against lateral inflow.


def node_volume_totals(bundle: NetworkBundle, group: str, statistic: Statistic, event_ids: Sequence[str]) -> np.ndarray:
    """Per-event sum over the nodes of ``group`` of one node variable, in cubic metres, in ``event_ids`` order.

    The variable is read through ``network._read_variable``, so the landed absent-row rules apply as they do in
    ``exchange.domain_exchange_totals`` (T8): a node with no ``tot_flooded_vol`` row counts zero, while a node with
    no ``lateral_inflow_vol`` row is missing and stops the total, naming the event and node. The bundle's values
    are million litres; events are joined by event id, whatever the group's stored event order.
    """
    if group not in bundle.groups or statistic.variable not in bundle.groups[group]:
        raise ValueError(f"{group} lacks {statistic.variable}")
    dataset = bundle.groups[group]
    node_ids = dataset[f"{statistic.kind}_id"].to_numpy()
    events = np.asarray(event_ids).astype(str)
    at = _event_positions(dataset["event_id"].to_numpy().astype(str), events, group)
    values = _read_variable(bundle, _Source(group), statistic, None)[at]
    if (missing := np.argwhere(np.isnan(values))).size:
        event, node = missing[0]
        raise ValueError(
            f"{statistic.variable}: no value for event {str(events[event])!r}, node {str(node_ids[node])!r}"
            " after the absent-row rule"
        )
    return values.sum(axis=1, dtype=np.float64) * MILLION_LITRES_TO_M3


# 4. The sewer-only outfall volume and routing-continuity terms.


@dataclass(frozen=True)
class SewerOutfall:
    """The sewer-only outfall volume and routing-continuity terms per event, in cubic metres.

    ``outfall`` sums outfall_total_vol over nodes (NaN for an event whose nodes hold no value: no outfall). ``terms``
    maps each routing_continuity_* name, without its prefix, to its per-event volume. ``digests`` maps each array
    read to its digest.
    """

    event_ids: np.ndarray
    outfall: np.ndarray
    terms: dict[str, np.ndarray]
    digests: dict[str, str]


def outfall_total(values: np.ndarray) -> np.ndarray:
    """Per-event sum of an (event, node) array over the nodes that hold a value; NaN where no node does."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"expected an (event, node) array, got {values.ndim} dimensions")
    total = np.nansum(values, axis=1, dtype=np.float64)
    return np.where(np.isfinite(values).any(axis=1), total, np.nan)


def read_sewer_outfall(receipt: str | Path, tree: str | Path, event_ids: Sequence[str]) -> SewerOutfall:
    """The sewer-only outfall volume per event and every routing-continuity term, from the combined local tree.

    ``raw_tree.check_receipt`` runs before any array is opened; the arrays read are digested. The values are in
    million litres in the tree and in cubic metres here. ``event_ids`` is the order of the result.
    """
    raw_tree.check_receipt(receipt, tree)
    root = _open_group(tree)
    summary = root[_SEWER_SUMMARY] if _SEWER_SUMMARY in root else None
    if not isinstance(summary, zarr.Group):
        raise ValueError(f"group {_SEWER_SUMMARY} is absent")
    names = sorted(name for name in summary.array_keys() if name.startswith(_CONTINUITY_PREFIX))
    if not names:
        raise ValueError(f"{_SEWER_SUMMARY}: no {_CONTINUITY_PREFIX}* array")
    paths = [f"{_SEWER_SUMMARY}/{name}" for name in ("event_id", _OUTFALL, *names)]
    arrays = {path: _array(root, path) for path in paths}
    for path in paths[1:]:
        if (units := arrays[path].attrs.get("units")) != _SEWER_UNITS:
            raise ValueError(f"{path}: units {units!r}, expected {_SEWER_UNITS!r}")
    at = _positions(np.asarray(arrays[paths[0]][:]), event_ids, paths[0])
    outfall = outfall_total(np.asarray(arrays[paths[1]][:]))[at] * MILLION_LITRES_TO_M3
    terms = {
        name.removeprefix(_CONTINUITY_PREFIX): np.asarray(arrays[path][:], dtype=np.float64)[at] * MILLION_LITRES_TO_M3
        for name, path in zip(names, paths[2:], strict=True)
    }
    return SewerOutfall(np.asarray(event_ids).astype(str), outfall, terms, _digests(tree, paths))


# 5. The loosely coupled minus plain TRITON peak-depth map averaged over the events of each event type.


def by_event_type(values: np.ndarray, event_types: Sequence[str]) -> dict[str, np.ndarray]:
    """The entries of a per-event array that belong to each event type, types in order of first appearance."""
    values = np.asarray(values)
    types = np.asarray(event_types).astype(str)
    if values.shape[:1] != types.shape:
        raise ValueError(f"{len(types)} event types for {values.shape[:1]} events")
    return {event_type: values[types == event_type] for event_type in dict.fromkeys(types)}


def type_mean_difference(loose: np.ndarray, plain: np.ndarray, event_types: Sequence[str]) -> dict[str, np.ndarray]:
    """Per event type, the mean over its events of loose minus plain peak depth, as a (y, x) float64 plane.

    ``loose`` and ``plain`` are (event, y, x) peak depths in the same event order. A cell not finite in any
    event of a type stays NaN for that type.
    """
    loose, plain = np.asarray(loose), np.asarray(plain)
    if loose.shape != plain.shape or loose.ndim != 3:
        raise ValueError(f"expected two (event, y, x) arrays of one shape, got {loose.shape} and {plain.shape}")
    types = np.asarray(event_types).astype(str)
    if types.shape != loose.shape[:1]:
        raise ValueError(f"{len(types)} event types for {loose.shape[0]} events")
    planes = {}
    for event_type in dict.fromkeys(types):
        total = np.zeros(loose.shape[1:], dtype=np.float64)
        members = np.flatnonzero(types == event_type)
        for event in members:
            total += loose[event].astype(np.float64) - plain[event].astype(np.float64)
        planes[event_type] = total / len(members)
    return planes


# Figures.


def _type_colors(event_types: Sequence[str]) -> dict[str, tuple]:
    palette = mpl.colormaps["tab10"]
    return {event_type: palette(position) for position, event_type in enumerate(sorted(set(event_types)))}


def flood_volume_figure(volumes: Mapping[str, Sequence[float]], targets: Sequence[float]) -> Figure:
    """The X-year flood volume inside the watershed by return period as grouped bars, one bar per model (DR-58 (1)).

    The bars start at zero and carry the model's name and colour of ``figures.MODEL_LABELS``.
    """
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label("X-year flood volume inside the watershed")
        ax = fig.subplots()
        grouped_bars(
            ax,
            [f"{t:g}" for t in targets],
            {model: np.asarray(values) / 1e6 for model, values in volumes.items()},
            colors=MODEL_COLORS,
            labels=MODEL_LABELS,
        )
        fig.supxlabel("Return period (years)")
        fig.supylabel("Flood volume (million m³)")
        handles, names = ax.get_legend_handles_labels()
        fig.legend(
            handles, wrapped_legend_labels(names), loc="outside upper center", ncols=legend_columns(len(names))
        )
        seat_legend_gap(fig, ax)
        return fig


def _one_to_one(ax, *series) -> None:
    finite = np.concatenate([np.asarray(s, dtype=np.float64)[np.isfinite(s)] for s in series])
    if finite.size:
        low, high = float(finite.min()), float(finite.max())
        ax.plot([low, high], [low, high], color="0.5", linewidth=1, zorder=0)


def peak_final_volume_figure(plain: SurfaceVolumes, loose: SurfaceVolumes, event_types: Sequence[str]) -> Figure:
    """Loosely coupled against plain TRITON, peak and final surface flood volume per event, coloured by event type.

    The grey line marks equal volumes; points above it are events where the loosely coupled model holds more water.
    """
    if not np.array_equal(plain.event_ids, loose.event_ids) or len(event_types) != len(plain.event_ids):
        raise ValueError("the two models and the event types must follow one event order")
    types = np.asarray(event_types).astype(str)
    colors = _type_colors(types)
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label("Peak and final surface flood volume, loosely coupled against TRITON-only")
        axes = fig.subplots(1, 2, squeeze=False)[0]
        for ax, label, x, y in (
            (axes[0], "Peak volume", plain.peak, loose.peak),
            (axes[1], "Final volume", plain.final, loose.final),
        ):
            for event_type, color in colors.items():
                chosen = types == event_type
                ax.scatter(x[chosen] / 1e6, y[chosen] / 1e6, color=color, label=event_type_label(event_type), s=18)
            _one_to_one(ax, x / 1e6, y / 1e6)
            panel_heading(ax, label)
        fig.supxlabel(f"{MODEL_LABELS['triton_only']} volume (million m³)")
        fig.supylabel(f"{MODEL_LABELS['triton_loose']} volume (million m³)")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncols=len(names))
        seat_legend_gap(fig, axes[0])
        return fig


def flooding_inflow_figure(inflow: np.ndarray, flooding: np.ndarray, event_types: Sequence[str]) -> Figure:
    """The sewer-only model's node flooding against its lateral inflow per event, coloured by event type (DR-58 (3)).

    Both are cubic metres summed over nodes; the grey line marks flooding equal to inflow.
    """
    inflow, flooding = np.asarray(inflow, dtype=np.float64), np.asarray(flooding, dtype=np.float64)
    types = np.asarray(event_types).astype(str)
    if not inflow.shape == flooding.shape == types.shape:
        raise ValueError("inflow, flooding and event types must hold one value per event")
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label("Sewer-only node flooding against lateral inflow")
        ax = fig.subplots()
        for event_type, color in _type_colors(types).items():
            chosen = types == event_type
            ax.scatter(
                inflow[chosen] / 1e6, flooding[chosen] / 1e6, color=color, label=event_type_label(event_type), s=18
            )
        _one_to_one(ax, inflow / 1e6, flooding / 1e6)
        fig.supxlabel("Lateral inflow, all nodes (million m³)")
        fig.supylabel("Node flooding, all nodes (million m³)")
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncols=len(names))
        seat_legend_gap(fig, ax)
        return fig


def outfall_continuity_figure(outfall: SewerOutfall, event_types: Sequence[str]) -> Figure:
    """Mean per event type of the sewer-only outfall volume and each routing-continuity term (DR-58 (4)).

    The outfall volume is water leaving the sewer through its outfalls; a mean of NaN events (no outfall) is
    omitted from the bar.
    """
    types = np.asarray(event_types).astype(str)
    if types.shape != outfall.event_ids.shape:
        raise ValueError(f"{len(types)} event types for {len(outfall.event_ids)} events")
    series = {
        "Outfall total volume": outfall.outfall,
        **outfall.terms,
    }
    colors = _type_colors(types)
    height = 0.8 / max(len(colors), 1)
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label("Sewer-only outfall volume and routing-continuity terms")
        ax = fig.subplots()
        positions = np.arange(len(series))
        for offset, (event_type, color) in enumerate(colors.items()):
            chosen = types == event_type
            means = [
                np.nanmean(values[chosen]) / 1e6 if np.isfinite(values[chosen]).any() else 0.0
                for values in series.values()
            ]
            ax.barh(positions + offset * height, means, height=height, color=color, label=event_type_label(event_type))
        ax.set(yticks=positions + 0.4 - height / 2, yticklabels=[plain_label(name) for name in series])
        ax.invert_yaxis()
        fig.supxlabel("Mean volume per event (million m³)")
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncols=len(names))
        seat_legend_gap(fig, ax)
        return fig


def loose_minus_plain_map_figure(
    planes: Mapping[str, np.ndarray], grid: ProjectGrid, *, outline: BaseGeometry, study_area: np.ndarray
) -> Figure:
    """One panel per event type: mean peak depth of the loosely coupled model minus plain TRITON (DR-58 (5)).

    The panels share one symmetric continuous scale in metres.
    """
    if not planes:
        raise ValueError("no event type to draw")
    shown = list(planes.values())
    scale: MapScale = difference_scale("continuous", shown)
    return map_panels(
        "Loosely coupled minus TRITON-only peak depth, mean over the events of each type",
        grid,
        shown,
        [event_type_label(name) for name in planes],
        [scale] * len(shown),
        outline=outline,
        study_area=study_area,
        plain_names=True,
    )
