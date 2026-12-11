"""Stormwater-network maps and their stable executed-notebook cell inventory."""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from textwrap import fill
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry.base import BaseGeometry

from .figures import (
    FIGURE_STYLE,
    MODEL_COLORS,
    MODEL_LABELS,
    ScaleRange,
    draw_outline,
    draw_scale_bar,
    figure_cell_id,
    figure_legend,
    grouped_bars,
    legend_above,
    panel_heading,
    scale_range,
    seat_legend_gap,
    shared_colorbar,
    wrapped_legend_labels,
)
from .figures import (
    PLAIN_LABELS as PLAIN_LABELS,
)
from .figures import map_axes as _map_axes
from .figures import (
    plain_label as plain_label,
)
from .hazard import ProjectGrid
from .network import AGREEMENT_CLASSES, NetworkResult, Threshold, ThresholdPair

LABEL_TEXT_PT = 12  # no drawn text of these figures is smaller (DR-73)
LABEL_WRAP = 28  # characters per line of an axis name that carries a statistic's plain name and unit
_GREY = "#969696"
_CLASSES = (_GREY, "#d95f02", "#1b9e77", "#7570b3")


class _Map(NamedTuple):
    kind: str
    key: tuple
    target: float | None = None

    @property
    def cell_id(self) -> str:
        return figure_cell_id(self.kind, self.key, self.target)

    @property
    def needs_caption(self) -> bool:
        """Whether the executed notebook's record-length check (``notebook_check``) expects the 10-year statement."""
        return self.target in (None, 10)


def _contrast_row(key):
    ((project, left), (_, right)), item = key
    return project, left, right, item


def _network_inventory(result: NetworkResult) -> dict:
    selected = {project: set(items) for project, items in result.statistics.items()}
    return {
        "families": [(project, family) for project, data in result.projects.items() for family in data.families],
        "statistics": [key for key in result.frequency if key[2] in selected[key[0]]],
        "thresholds": list(result.thresholds),
        "contrasts": [_contrast_row(key) for key in result.contrasts if key[1] in selected[key[0][0][0]]],
        "threshold_contrasts": [_contrast_row(key) for key in result.threshold_contrasts],
        "paired_comparisons": list(result.paired_comparisons),
        "threshold_pairs": [(project, pair.family, pair) for project, pair in result.threshold_pairs],
        "coverage_lengths": {project: len(data.coverage_years) for project, data in result.projects.items()},
        "targets": list(result.targets),
        "absent": [vars(item) for item in result.absent],
    }


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, tuple | list) else value


def _network_maps(inventory: dict) -> Iterator[_Map]:
    for collection, kinds in (
        ("statistics", ("network-value", "network-ci-width")),
        ("contrasts", ("network-contrast",)),
        ("paired_comparisons", ("network-paired-comparison",)),
        ("thresholds", ("network-minimum-exceedance", "network-bounds")),
        ("threshold_contrasts", ("network-threshold-comparison",)),
        ("threshold_pairs", ("network-threshold-agreement",)),
    ):
        targets = inventory["targets"] if collection in ("statistics", "contrasts", "paired_comparisons") else (None,)
        for row in inventory[collection]:
            key = _tuples(row)
            for target in targets:
                for kind in kinds:
                    yield _Map(kind, key, target)


def _points(geometry, group, owner):
    points = defaultdict(list)
    for element, x, y in zip(
        geometry[owner].values, geometry[f"{group}_x"].values, geometry[f"{group}_y"].values, strict=True
    ):
        points[element].append((x, y))
    return points


class _Geometry:
    def __init__(self, geometry):
        self.source = geometry
        self.nodes = dict(
            zip(
                geometry["node_id"].values,
                zip(geometry["node_x"].values, geometry["node_y"].values, strict=True),
                strict=True,
            )
        )
        self.links = None
        self.polygons = None

    def for_elements(self, kind, ids):
        if kind == "link":
            if self.links is None:
                vertices = _points(self.source, "vertex", "vertex_link")
                self.links = {
                    element: np.asarray([self.nodes[start], *vertices[element], self.nodes[end]])
                    for element, start, end in zip(
                        self.source["link_id"].values,
                        self.source["link_from"].values,
                        self.source["link_to"].values,
                        strict=True,
                    )
                }
            return [self.links[element] for element in ids]
        if kind == "subcatchment":
            if self.polygons is None:
                self.polygons = _points(self.source, "polygon", "polygon_subcatchment")
            return [np.asarray(self.polygons[element]) for element in ids]
        return np.asarray([self.nodes[element] for element in ids]).reshape(-1, 2)


def _bar(fig, axes, artists, norm, cmap, label: str, limits: ScaleRange):
    """The one colourbar of the axes, below them, on the range of ``limits``; the first drawn artist carries it."""
    mappable = next((artist for artist in artists if artist is not None), None) or mpl.cm.ScalarMappable(norm, cmap)
    return shared_colorbar(fig, axes, mappable, label, limits.extend, ticks=limits.ticks or None)


def _draw(ax, kind, shapes, mask, *, values=None, cmap=None, norm=None, color=None):
    if not mask.any():
        return None
    data = None if values is None else values[mask]
    if kind not in ("link", "subcatchment"):
        x, y = shapes[mask].T
        return ax.scatter(x, y, c=data, color=color, cmap=cmap, norm=norm, s=12, linewidths=0)
    visible = [shapes[i] for i in np.flatnonzero(mask)]
    if kind == "link":
        artist = LineCollection(visible, colors=color, linewidths=1.3, cmap=cmap, norm=norm)
    else:
        artist = PolyCollection(visible, facecolors=color, edgecolors="none", cmap=cmap, norm=norm)
    artist.set_array(data)
    ax.add_collection(artist, autolim=False)
    return artist


def _mark(ax, kind, shapes, mask, symbol, label):
    selected = np.flatnonzero(mask)
    if kind == "link":
        xy = np.array(
            [(shapes[i][(len(shapes[i]) - 1) // 2] + shapes[i][len(shapes[i]) // 2]) / 2 for i in selected]
        ).reshape(-1, 2)
    elif kind == "subcatchment":
        xy = np.array([shapes[i].mean(axis=0) for i in selected]).reshape(-1, 2)
    else:
        xy = shapes[selected]
    ax.scatter(*xy.T, s=16, color="black", marker=symbol, label=label, zorder=3)
    return Line2D([], [], marker=symbol, color="black", linestyle="none", label=label)


def _threshold_label(item: Threshold) -> str:
    label = f"{item.variable} {item.operator} {item.value:g}"
    return f"{label} (sewer-to-surface proxy)" if item.variable == "smallest_depth_below_rim" else label


def _render(result, spec, grid, geometry, shape_cache, outline):
    project, *parts = spec.key
    target = spec.target
    kind = spec.kind
    classes = None
    markers = None
    never = None
    signed = False
    quantity = None
    if kind in ("network-value", "network-ci-width"):
        family, item = parts
        element, variable = item
        index = result.targets.index(target)
        interval = result.frequency[project, family, item]
        if kind == "network-value":
            values, scale, quantity = interval.point[index], plain_label(variable), variable
        else:
            values, scale = interval.upper[index] - interval.lower[index], f"CI width of {plain_label(variable)}"
            quantity = f"{variable} CI width"
        title = f"{family} — {target:g}-year {variable}" + (" CI width" if kind == "network-ci-width" else "")
    elif kind in ("network-contrast", "network-paired-comparison"):
        if kind == "network-contrast":
            family, right, item = parts
            element, variable = item
            interval = result.contrasts[((project, family), (project, right)), item]
            detail = variable
        else:
            (item,) = parts
            family, element = "tritonswmm", "node"
            variable, loose, _ = item
            interval = result.paired_comparisons[project, item]
            detail = f"{variable} − {loose}"
        index = result.targets.index(target)
        values, scale = interval.point[index], f"Difference in {plain_label(variable)}"
        title = f"{target:g}-year {interval.label}\n{detail}"
        signed, quantity = True, variable
    elif kind in ("network-minimum-exceedance", "network-bounds"):
        family, row = parts
        item = Threshold(*row)
        element = item.kind
        interval = result.thresholds[project, family, item]
        if kind == "network-minimum-exceedance":
            values, scale = interval.point, "Minimum exceedance return period (years)"
            quantity = "minimum exceedance return period"
        else:
            values, scale = interval.lower, "Lower bound (years)"
            quantity = "lower bound"
            markers = np.isposinf(interval.upper), "x", "Upper bound beyond the record (+∞)"
        never = np.isposinf(values)
        title = f"{family} — {scale}\n{_threshold_label(item)}"
    elif kind == "network-threshold-comparison":
        family, right, row = parts
        item = Threshold(*row)
        element = item.kind
        agreement = result.threshold_contrasts[((project, family), (project, right)), item]
        values, classes = agreement.classes, tuple(agreement.counts)
        title = f"TRITON-SWMM versus SWMM threshold exceedance\n{_threshold_label(item)}"
    else:
        family, row = parts
        _, first, second = row
        pair = ThresholdPair(family, Threshold(*first), Threshold(*second))
        element = pair.first.kind
        agreement = result.threshold_pairs[project, pair]
        values, classes = agreement.classes, tuple(agreement.counts)
        title = (
            f"{family} — threshold-pair agreement\n{_threshold_label(pair.first)} vs {_threshold_label(pair.second)}"
        )

    cache_key = family, element
    if cache_key not in shape_cache:
        shape_cache[cache_key] = geometry.for_elements(element, result.element_ids[project, family, element])
    shapes = shape_cache[cache_key]
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="compressed")
        fig.set_label(f"{project} — {title}. {grid.crs}")
        (ax,) = _map_axes(fig, grid, 1)
        handles = []
        if classes is not None:
            _draw(
                ax,
                element,
                shapes,
                values >= 0,
                values=values,
                cmap=ListedColormap(_CLASSES),
                norm=BoundaryNorm(np.arange(len(AGREEMENT_CLASSES) + 1) - 0.5, len(_CLASSES)),
            )
            present = set(np.unique(values[values >= 0]).tolist())
            handles.extend(
                Patch(color=color, label=plain_label(label))
                for code, (color, label) in enumerate(zip(_CLASSES, classes, strict=True))
                if code in present
            )
        else:
            finite = np.isfinite(values)
            limits = scale_range(quantity, [values], signed=signed)
            norm, cmap = Normalize(limits.low, limits.high), mpl.colormaps["RdBu_r" if signed else "viridis"]
            if (artist := _draw(ax, element, shapes, finite, values=values, cmap=cmap, norm=norm)) is not None:
                _bar(fig, [ax], [artist], norm, cmap, scale, limits)
            if never is not None and never.any():
                _draw(ax, element, shapes, never, color=_GREY)
                label = (
                    "Not exceeded in the record"
                    if kind == "network-minimum-exceedance"
                    else "Lower bound beyond the record (+∞)"
                )
                handles.append(Patch(color=_GREY, label=label))
            if markers is not None:
                handles.append(_mark(ax, element, shapes, *markers))
        draw_outline(ax, outline)
        draw_scale_bar(ax)
        if handles:
            figure_legend(fig, handles)
            seat_legend_gap(fig, ax)
        return fig


def network_figures(
    result: NetworkResult, grids: Mapping[str, ProjectGrid], *, outline: BaseGeometry
) -> Iterator[tuple[str, Figure]]:
    """Yield (cell ID, figure) for the selected network maps, in inventory order.

    Pass the hazard result's projects as grids and use figures.display_figure to
    emit each figure. Agreement class counts are in result.threshold_pairs. Every
    map draws ``outline`` (see figures.draw_outline); a difference map is plain.
    """
    geometry_cache = {}
    for spec in _network_maps(_network_inventory(result)):
        project = spec.key[0]
        if project not in geometry_cache:
            geometry_cache[project] = _Geometry(result.projects[project].geometry), {}
        geometry, shapes = geometry_cache[project]
        yield spec.cell_id, _render(result, spec, grids[project], geometry, shapes, outline)


TIGHT_MINUS_LOOSE = "TRITON-SWMM minus SWMM (coupling plus engine)"
CROSS_QUANTITY = "cross-quantity: coupled exchange flow versus SWMM flooding"
HEAD_CAVEAT = "The maximum signed head difference is not a direction-aware loss and not proof of a restriction."
PROXY_CAVEAT = (
    "The duration proxy uses event totals (hours at full flow at both ends, surcharge at the upstream end only); "
    "it is not a head metric."
)
NET_EXCHANGE_CAVEAT = "Net exchange is signed, positive toward the network; its X-year value is the upper tail."


def _note(fig: Figure, note: str) -> None:
    """Print ``note`` under the image: only a caller that passes one gets one (DR-48), to explain a reading."""
    if note:
        fig.get_layout_engine().set(rect=(0, 0.11, 1, 0.89))
        fig.text(0.5, 0.055, plain_label(note), ha="center", va="bottom", fontsize=LABEL_TEXT_PT)


def network_small_multiples(
    grid: ProjectGrid,
    geometry,
    kind: str,
    ids: Sequence[str],
    values: np.ndarray,
    targets: Sequence[float],
    *,
    variable: str,
    label: str,
    outline: BaseGeometry,
    signed: bool = False,
    note: str = "",
) -> Figure:
    """One panel per return period of a per-element value, one scale across the panels and one colourbar below.

    ``geometry`` is the network's geometry dataset, ``ids`` the elements of ``values`` (targets, elements)
    in order, and ``signed`` draws a plain difference on a range symmetric about zero. The range is the one
    of ``figures.scale_range`` for ``variable`` (DR-47 (2)): pipe fullness on 0 to 2, any other quantity
    on the 99th percentile pooled over the panels.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(targets), len(ids)):
        raise ValueError(
            f"{label}: values have shape {values.shape} for {len(targets)} targets and {len(ids)} elements"
        )
    shapes = _Geometry(geometry).for_elements(kind, ids)
    limits = scale_range(variable, [values], signed=signed)
    norm, cmap = Normalize(limits.low, limits.high), mpl.colormaps["RdBu_r" if signed else "viridis"]
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="compressed")
        fig.set_label(f"{label}. {grid.crs}")
        axes = _map_axes(fig, grid, len(targets))
        artists = []
        for ax, target, row in zip(axes, targets, values, strict=True):
            panel_heading(ax, f"{target:g}-year")
            artists.append(_draw(ax, kind, shapes, np.isfinite(row), values=row, cmap=cmap, norm=norm))
            draw_outline(ax, outline)
        _bar(
            fig,
            axes,
            artists,
            norm,
            cmap,
            f"Difference in {plain_label(variable)}" if signed else plain_label(variable),
            limits,
        )
        draw_scale_bar(axes[0])
        _note(fig, note)
        return fig


def network_value_small_multiples(
    grid: ProjectGrid,
    geometry,
    kind: str,
    ids: Sequence[str],
    values: np.ndarray,
    targets: Sequence[float],
    *,
    variable: str,
    family: str,
    outline: BaseGeometry,
    note: str = "",
) -> Figure:
    """The X-year value of one statistic of one family at every return period on one scale (DR-25, DR-27).

    Pass ``note=NET_EXCHANGE_CAVEAT`` for net exchange, the one figure whose sign convention the plot does not show.
    """
    return network_small_multiples(
        grid,
        geometry,
        kind,
        ids,
        values,
        targets,
        variable=variable,
        label=f"{family} — {variable} by return period",
        outline=outline,
        note=note,
    )


def network_difference_small_multiples(
    grid: ProjectGrid,
    geometry,
    kind: str,
    ids: Sequence[str],
    difference: np.ndarray,
    targets: Sequence[float],
    *,
    variable: str,
    outline: BaseGeometry,
    label: str = TIGHT_MINUS_LOOSE,
) -> Figure:
    """The plain same-variable difference tight minus loose at every return period (DR-25).

    Pass ``label=CROSS_QUANTITY`` for the paired exchange comparison, which compares different quantities.
    """
    return network_small_multiples(
        grid,
        geometry,
        kind,
        ids,
        difference,
        targets,
        variable=variable,
        label=f"{variable} — {label}",
        outline=outline,
        signed=True,
    )


def head_difference_small_multiples(
    grid: ProjectGrid,
    geometry,
    link_ids: Sequence[str],
    values: np.ndarray,
    targets: Sequence[float],
    *,
    family: str,
    outline: BaseGeometry,
    difference: bool = False,
) -> Figure:
    """The maximum signed head difference per link at every return period; ``difference`` draws tight minus loose."""
    return network_small_multiples(
        grid,
        geometry,
        "link",
        link_ids,
        values,
        targets,
        variable="head_difference",
        label=(
            f"head_difference — {TIGHT_MINUS_LOOSE}"
            if difference
            else f"{family} — maximum signed head difference per link by return period"
        ),
        outline=outline,
        signed=difference,
    )


def _network_panel(label, grid, geometry, kind, ids, outline, draw) -> Figure:
    shapes = _Geometry(geometry).for_elements(kind, ids)
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="compressed")
        fig.set_label(f"{label}. {grid.crs}")
        (ax,) = _map_axes(fig, grid, 1)
        draw(fig, ax, shapes)
        draw_outline(ax, outline)
        draw_scale_bar(ax)
        if fig.legends:
            seat_legend_gap(fig, ax)
        return fig


def duration_proxy_map(
    grid: ProjectGrid,
    geometry,
    link_ids: Sequence[str],
    minimum_return_period: np.ndarray,
    *,
    family: str,
    outline: BaseGeometry,
) -> Figure:
    """The minimum return period of the duration proxy per link; a link never flagged is drawn grey (DR-26)."""
    values = np.asarray(minimum_return_period, dtype=np.float64)

    def draw(fig, ax, shapes):
        finite = np.isfinite(values)
        if finite.any():
            limits = scale_range("duration proxy minimum return period", [values])
            norm, cmap = Normalize(limits.low, limits.high), mpl.colormaps["viridis"]
            artist = _draw(ax, "link", shapes, finite, values=values, cmap=cmap, norm=norm)
            _bar(fig, [ax], [artist], norm, cmap, "Minimum return period of the duration proxy (years)", limits)
        if (never := np.isposinf(values)).any():
            _draw(ax, "link", shapes, never, color=_GREY)
            figure_legend(fig, [Patch(color=_GREY, label="Not flagged in the record")])

    label = f"{family} — duration proxy by link"
    return _network_panel(label, grid, geometry, "link", link_ids, outline, draw)


def network_class_map(
    grid: ProjectGrid,
    geometry,
    kind: str,
    ids: Sequence[str],
    codes: np.ndarray,
    class_names: Sequence[str],
    *,
    label: str,
    outline: BaseGeometry,
) -> Figure:
    """Categorical map of elements by class code; the legend lists present classes only and a negative code is blank."""
    if len(class_names) > len(_CLASSES):
        raise ValueError(f"At most {len(_CLASSES)} classes, got {len(class_names)}")
    codes = np.asarray(codes)

    def draw(fig, ax, shapes):
        _draw(
            ax,
            kind,
            shapes,
            codes >= 0,
            values=codes,
            cmap=ListedColormap(_CLASSES[: len(class_names)]),
            norm=BoundaryNorm(np.arange(len(class_names) + 1) - 0.5, len(class_names)),
        )
        present = set(np.unique(codes[codes >= 0]).tolist())
        handles = [
            Patch(color=_CLASSES[code], label=plain_label(name)) for code, name in enumerate(class_names) if code in present
        ]
        if handles:
            figure_legend(fig, handles)

    return _network_panel(label, grid, geometry, kind, ids, outline, draw)


def duration_proxy_agreement_map(
    grid: ProjectGrid,
    geometry,
    link_ids: Sequence[str],
    classes: np.ndarray,
    class_names: Sequence[str],
    *,
    outline: BaseGeometry,
) -> Figure:
    """Agreement classes (both, tight only, loose only, neither) of the duration proxy between two families."""
    return network_class_map(
        grid,
        geometry,
        "link",
        link_ids,
        classes,
        class_names,
        label="TRITON-SWMM versus SWMM duration proxy",
        outline=outline,
    )


def proxy_flooding_comparison_map(
    grid: ProjectGrid,
    geometry,
    link_ids: Sequence[str],
    classes: np.ndarray,
    class_names: Sequence[str],
    *,
    outline: BaseGeometry,
) -> Figure:
    """Descriptive comparison of the proxy with node flooding (hours_flooded > 0) at each link's end nodes."""
    return network_class_map(
        grid,
        geometry,
        "link",
        link_ids,
        classes,
        class_names,
        label="Duration proxy compared with node flooding at the end nodes (descriptive)",
        outline=outline,
    )


def exchange_return_period_figure(
    targets: Sequence[float],
    curves: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    unit: str = "m³",
) -> Figure:
    """Domain-total volumes by return period as grouped bars with their intervals (DR-27).

    ``curves`` maps each quantity's label to (point, lower, upper) at ``targets``: the exchange totals and the
    volumes at coupling nodes, the sewer-only flooding proxy and the two all-network hydrology totals are
    different quantities. Actual routed volumes in the loose and plain models are unavailable.
    """
    count = len(curves)
    width = 0.8 / max(count, 1)
    positions = np.arange(len(targets))
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label("Domain-total volume by return period: the bars are different quantities")
        ax = fig.subplots()
        for index, (name, (point, lower, upper)) in enumerate(curves.items()):
            point = np.asarray(point, dtype=np.float64)
            error = np.vstack(
                [point - np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64) - point]
            )
            ax.bar(
                positions + (index - (count - 1) / 2) * width,
                point,
                width,
                yerr=np.clip(error, 0, None),
                capsize=3,
                error_kw={"linewidth": 1},
                label=name,
            )
        ax.set_xticks(positions, [f"{t:g}" for t in targets])
        fig.supxlabel("Return period (years)")
        fig.supylabel(f"Volume ({plain_label(unit)})")
        legend_above(ax)
        return fig


# --- companion plots of DR-25: the two families compared as plain arrays, not maps ----------------------

TIGHT_FAMILY, LOOSE_FAMILY = "tritonswmm", "swmm_only"
SCATTER_MARGIN = 0.05  # the share of the largest value left beyond the data on each axis


def _companion_pair(tight: np.ndarray, loose: np.ndarray, targets: Sequence[float], variable: str):
    tight, loose = np.asarray(tight, dtype=np.float64), np.asarray(loose, dtype=np.float64)
    if tight.ndim != 2 or tight.shape != loose.shape or tight.shape[0] != len(targets):
        raise ValueError(
            f"{variable}: tight {tight.shape} and loose {loose.shape} values must be (targets, elements) "
            f"with {len(targets)} targets"
        )
    return tight, loose


def network_companion_scatter(
    tight: np.ndarray, loose: np.ndarray, targets: Sequence[float], *, variable: str
) -> Figure:
    """Per-element scatter of the tight against the loose X-year value: a panel per target on shared axes.

    ``tight`` and ``loose`` are (targets, elements) over the same elements in the same order. An element
    finite in both families at a target is a point of that target's panel; an element absent from either is
    not drawn. Each panel has the 1:1 line (DR-25, DR-47 (6)).
    """
    tight, loose = _companion_pair(tight, loose, targets, variable)
    both = np.isfinite(tight) & np.isfinite(loose)
    top = float(max(np.max(tight, where=both, initial=0.0), np.max(loose, where=both, initial=0.0))) or 1.0
    margin = SCATTER_MARGIN * top  # room beyond the data, so the largest and a zero element are whole markers
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="compressed")
        fig.set_label(f"{variable} — {TIGHT_FAMILY} against {LOOSE_FAMILY}")
        axes = fig.subplots(1, len(targets), sharex=True, sharey=True, squeeze=False)[0]
        for ax, target, shown, x, y in zip(axes, targets, both, loose, tight, strict=True):
            ax.scatter(x[shown], y[shown], s=12, linewidths=0, color="#3182bd")
            ax.plot([0, top], [0, top], color="black", linewidth=1)
            ax.set(xlim=(-margin, top + margin), ylim=(-margin, top + margin), aspect="equal")
            panel_heading(ax, f"{target:g}-year")
        fig.supxlabel(f"{plain_label(LOOSE_FAMILY)}: {plain_label(variable)}")
        fig.supylabel(f"{plain_label(TIGHT_FAMILY)}: {plain_label(variable)}")
        return fig


def network_companion_summary(
    tight: np.ndarray, loose: np.ndarray, targets: Sequence[float], *, variable: str
) -> Figure:
    """The median and the 90th percentile over elements by return period, as grouped bars in a panel each.

    ``tight`` and ``loose`` are (targets, elements); each family's summary is over its own finite elements
    (DR-25, DR-47 (6)). A panel holds one cluster of bars per return period and one bar per family, from a zero
    baseline; a return period with no finite element leaves a gap and not a zero. The two panels keep their own scales,
    since a 90th percentile is not a median's size.
    """
    tight, loose = _companion_pair(tight, loose, targets, variable)

    def over_elements(values: np.ndarray, percentile: float) -> list[float]:
        return [
            float(np.percentile(row[np.isfinite(row)], percentile)) if np.isfinite(row).any() else np.nan
            for row in values
        ]

    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(f"{variable} — median and 90th percentile over elements, {TIGHT_FAMILY} and {LOOSE_FAMILY}")
        axes = fig.subplots(1, 2, squeeze=False)[0]
        for ax, percentile, name in zip(axes, (50, 90), ("Median", "90th percentile"), strict=True):
            grouped_bars(
                ax,
                [f"{t:g}" for t in targets],
                {
                    family: over_elements(values, percentile)
                    for family, values in ((TIGHT_FAMILY, tight), (LOOSE_FAMILY, loose))
                },
                colors=MODEL_COLORS,
                labels=MODEL_LABELS,
            )
            panel_heading(ax, name)
            ax.set_ylabel(fill(plain_label(variable), LABEL_WRAP))
        fig.supxlabel("Return period (years)")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, wrapped_legend_labels(names), loc="outside upper center", ncols=len(names))
        seat_legend_gap(fig, axes[0])
        return fig
