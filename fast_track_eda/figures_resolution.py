"""Figures of the SWMM-resolution products (DR-43, DR-44), drawn from plain arrays, grids, labels and the outline.

The conventions of DR-23 and DR-47 hold: a difference is the plain difference with no significance marking,
depth bins and scales are shared across like panels, one colourbar serves the panels of a scale, a legend lists
only the classes present, cells inside the study area below the flooding threshold are light grey and cells
outside it dark grey, and every map draws the outline and takes the study area, which no function defaults.
A network element the reference holds and the member lacks is drawn as removed at this resolution,
in a colour apart from an element with no valid result, and neither is drawn with a value.
"""

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from shapely.geometry.base import BaseGeometry

from .figures import (
    BAR_GROUP_WIDTH,
    FIGURE_STYLE,
    LEGEND_COLUMNS,
    MapScale,
    Rendering,
    _hidden,
    class_scale,
    difference_scale,
    draw_outline,
    draw_scale_bar,
    flooded_area_plot,
    grouped_bars,
    legend_above,
    map_panels,
    panel_heading,
    present_legend,
    scale_range,
    seat_legend_gap,
    shared_colorbar,
    wrapped_legend_labels,
)
from .hazard import FamilyHazard, HazardResult, ProjectGrid, depth_visible
from .network_figures import (
    LABEL_TEXT_PT,
    _draw,
    _Geometry,
    _map_axes,
    duration_proxy_map,
    network_small_multiples,
    plain_label,
)
from .resolution import (
    COMPARED,
    HEAD,
    NO_VALID_CODE,
    REMOVED_CODE,
    STATUS_LABELS,
    ElementComparison,
    MetricValues,
    RankAgreement,
)

REMOVED_COLOR = "#7b3294"
NO_VALID_COLOR = "#bdbdbd"
CROSS_EXPERIMENT_CAVEAT = (
    "Cross-experiment: matching events and grid do not make the difference an infrastructure effect "
    "when the producer or the configuration differs."
)
_STATUS_COLORS = {REMOVED_CODE: REMOVED_COLOR, NO_VALID_CODE: NO_VALID_COLOR}


class DepthPanel(NamedTuple):
    """One panel of a depth difference: the plain difference and the two X-year depths it came from."""

    difference: np.ndarray
    reference_depth: np.ndarray
    other_depth: np.ndarray


# --- depth (DR-43) ----------------------------------------------------------------------------------


def member_depth_small_multiple(
    grid: ProjectGrid,
    depths: Mapping[str, np.ndarray],
    target: float,
    *,
    threshold: float,
    scale: Literal["linear", "log"],
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The X-year depth at one target, one panel per member on one extent, one depth scale and one colourbar."""
    planes = [_hidden(depth, depth_visible(depth, threshold)) for depth in depths.values()]
    limits = scale_range("depth", planes, floor=threshold, default=threshold)
    if scale == "log":
        norm = LogNorm(limits.low, limits.high)
    elif scale == "linear":
        norm = Normalize(limits.low, limits.high)
    else:
        raise ValueError(f"Unknown continuous depth scale: {scale!r}")
    return map_panels(
        f"{target:g}-year depth by resolution member",
        grid,
        planes,
        [plain_label(member) for member in depths],
        [MapScale(mpl.colormaps["Blues"], norm, "Depth (m)", limits.extend)] * len(planes),
        outline=outline,
        study_area=study_area,
    )


def depth_difference_small_multiple(
    grid: ProjectGrid,
    panels: Mapping[str, DepthPanel],
    *,
    label: str,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The plain difference of each panel on one fixed scale; light grey where no depth reaches the threshold."""
    planes = []
    for panel in panels.values():
        visible = np.isfinite(panel.difference) & (
            depth_visible(panel.reference_depth, threshold) | depth_visible(panel.other_depth, threshold)
        )
        planes.append(_hidden(panel.difference, visible))
    return map_panels(
        label,
        grid,
        planes,
        [plain_label(panel) for panel in panels],
        [difference_scale(rendering, planes)] * len(planes),
        outline=outline,
        study_area=study_area,
    )


def member_difference_small_multiple(
    grid: ProjectGrid,
    panels: Mapping[str, DepthPanel],
    target: float,
    *,
    reference: str,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Member minus reference X-year depth at one target, one panel per pruned member, binned or continuous."""
    return depth_difference_small_multiple(
        grid,
        panels,
        label=f"{target:g}-year depth difference by resolution member: member minus {reference} ({rendering})",
        threshold=threshold,
        rendering=rendering,
        outline=outline,
        study_area=study_area,
    )


def cross_experiment_small_multiple(
    grid: ProjectGrid,
    panels: Mapping[str, DepthPanel],
    *,
    label: str,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """A cross-experiment point difference, labelled as such; ``CROSS_EXPERIMENT_CAVEAT`` belongs in the markdown above.

    Used for member minus TRITON-only at one target (a panel per member) and for the control, the resolution
    store's full member minus the four-model store's tritonswmm, at every target (a panel per target).
    """
    return depth_difference_small_multiple(
        grid,
        panels,
        label=f"Cross-experiment: {label}",
        threshold=threshold,
        rendering="continuous",
        outline=outline,
        study_area=study_area,
    )


def interval_width_small_multiple(
    grid: ProjectGrid,
    widths: Mapping[str, np.ndarray],
    target: float,
    *,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The width of the paired interval of each member's difference at one CI target, on one scale."""
    planes = [_hidden(width, np.isfinite(width)) for width in widths.values()]
    limits = scale_range("interval width", planes)
    scale = MapScale(mpl.colormaps["Blues"], Normalize(limits.low, limits.high), "Interval width (m)", limits.extend)
    return map_panels(
        f"{target:g}-year paired interval width of the depth difference",
        grid,
        planes,
        [plain_label(member) for member in widths],
        [scale] * len(planes),
        outline=outline,
        study_area=study_area,
    )


def flooded_in_one_only_resolution_map(
    grid: ProjectGrid,
    reference_depth: np.ndarray,
    member_depth: np.ndarray,
    target: float,
    *,
    reference: str,
    member: str,
    thresholds: Sequence[float],
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Flooded in both, only in the reference, only in the member: one panel per flooding threshold."""
    planes = []
    for threshold in thresholds:
        in_reference, in_member = depth_visible(reference_depth, threshold), depth_visible(member_depth, threshold)
        planes.append(_hidden(np.where(in_reference, np.where(in_member, 0.0, 1.0), 2.0), in_reference | in_member))
    classes = (
        ("flooded in both", "#7b3294"),
        (f"flooded only in {plain_label(reference)}", "#d95f0e"),
        (f"flooded only in {plain_label(member)}", "#2c7fb8"),
    )
    return map_panels(
        f"{target:g}-year flooded in one only: {reference} versus {member}",
        grid,
        planes,
        [f"flooding threshold {t:g} m" for t in thresholds],
        [class_scale(classes)] * len(planes),
        outline=outline,
        study_area=study_area,
        decorate=lambda fig, _: present_legend(fig, classes, *planes),
    )


def flooded_area_by_bin_plot(
    grid: ProjectGrid,
    depths: Mapping[str, np.ndarray],
    targets: Sequence[float],
    *,
    threshold: float,
    study_area: np.ndarray,
) -> Figure:
    """Flooded area against return period, one line per member and one panel per depth bin of DR-23.

    Only cells inside ``study_area`` count (DR-49).

    ``depths`` maps each member to its (target, y, x) X-year depth. The areas are those of
    ``figures.flooded_area_plot``, which this reads through, so the bins cannot disagree with the maps.
    """
    members = list(depths)
    shape_check = {depth.shape for depth in depths.values()}
    if not members or len(shape_check) != 1 or next(iter(shape_check))[0] != len(targets):
        raise ValueError("Supply one (target, y, x) depth array per member, each with a plane for every target")
    empty = np.empty((len(targets), 0), dtype=np.float32)
    result = HazardResult(
        tuple(targets),
        0,
        0,
        0.05,
        {"members": grid},
        {("members", member): FamilyHazard(depth, depth, depth, empty, empty) for member, depth in depths.items()},
        {},
    )
    fig = flooded_area_plot(
        result, [("members", member) for member in members], threshold=threshold, study_area=study_area
    )
    fig.set_label("Flooded area by depth bin, one line per member")
    return fig


def unavailable_figure(label: str, failing_check: str) -> Figure:
    """The cell of a product that cannot run: its label and the check that failed (row R-f of table T43)."""
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(f"{label}: unavailable: {failing_check}")
        fig.text(0.5, 0.5, f"unavailable: {plain_label(failing_check)}", ha="center", va="center")
        return fig


# --- network (DR-44) --------------------------------------------------------------------------------


def member_value_small_multiples(
    grid: ProjectGrid,
    geometry,
    kind: str,
    ids: Sequence[str],
    values: np.ndarray,
    targets: Sequence[float],
    *,
    variable: str,
    member: str,
    family: str,
    outline: BaseGeometry,
) -> Figure:
    """One member's X-year value of one statistic in one family, on that member's own elements."""
    return network_small_multiples(
        grid,
        geometry,
        kind,
        ids,
        values,
        targets,
        variable=variable,
        label=f"{member} / {family} — {variable} by return period",
        outline=outline,
    )


def member_metric_map(
    grid: ProjectGrid,
    geometry,
    metric: MetricValues,
    *,
    member: str,
    family: str,
    outline: BaseGeometry,
) -> Figure:
    """One member's head difference by return period, or its duration proxy, in one family on its own links."""
    if metric.metric == HEAD:
        return network_small_multiples(
            grid,
            geometry,
            "link",
            metric.link_ids,
            metric.values,
            metric.panels,
            variable="head_difference",
            label=f"{member} / {family} — maximum signed head difference per link by return period",
            outline=outline,
        )
    return duration_proxy_map(
        grid,
        geometry,
        metric.link_ids,
        metric.values[0],
        family=f"{member} / {family}",
        outline=outline,
    )


def _panel_name(panel) -> str:
    return f"{panel:g}-year" if isinstance(panel, int | float | np.number) else plain_label(str(panel))


def network_comparison_map(
    grid: ProjectGrid,
    geometry,
    kind: str,
    comparison: ElementComparison,
    *,
    variable: str,
    label: str,
    outline: BaseGeometry,
) -> Figure:
    """Member minus reference per element, one panel per target (or the one panel of a proxy), on one signed scale.

    Elements finite in both are coloured by the plain difference. An element the reference holds and the
    member lacks is drawn in ``REMOVED_COLOR`` and labelled "removed at this resolution"; an element held by
    both without a valid value is drawn in ``NO_VALID_COLOR`` and labelled "no valid result". The legend lists
    the classes present, and no element is drawn with a zero it does not have.
    """
    shapes = _Geometry(geometry).for_elements(kind, comparison.element_ids)
    compared = comparison.status == COMPARED
    limits = scale_range(variable, [np.where(compared, comparison.difference, np.nan)], signed=True)
    norm, cmap = Normalize(limits.low, limits.high), mpl.colormaps["RdBu_r"]
    present = set(np.unique(comparison.status).tolist()) - {COMPARED}
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(f"{label}. {grid.crs}")
        axes = _map_axes(fig, grid, len(comparison.panels))
        for ax, panel, status, row in zip(
            axes, comparison.panels, comparison.status, comparison.difference, strict=True
        ):
            panel_heading(ax, _panel_name(panel))
            for code, color in _STATUS_COLORS.items():
                _draw(ax, kind, shapes, status == code, color=color)
            _draw(ax, kind, shapes, status == COMPARED, values=row, cmap=cmap, norm=norm)
            draw_outline(ax, outline)
        shared_colorbar(
            fig,
            axes,
            mpl.cm.ScalarMappable(norm, cmap),
            f"Difference in {plain_label(variable)}",
            limits.extend,
        )
        draw_scale_bar(axes[0])
        if handles := [Patch(color=_STATUS_COLORS[code], label=STATUS_LABELS[code]) for code in sorted(present)]:
            fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
            seat_legend_gap(fig, axes[0])
        return fig


RANK_STYLE = {
    **FIGURE_STYLE,
    "font.size": LABEL_TEXT_PT,
    "axes.labelsize": LABEL_TEXT_PT,
    "xtick.labelsize": LABEL_TEXT_PT,
    "ytick.labelsize": LABEL_TEXT_PT,
    "legend.fontsize": LABEL_TEXT_PT,
}
RANK_AXIS_PAD = 0.02  # the axis starts this far below the smallest finite rho, on a multiple of 0.01


def rank_axis_bottom(rho: Sequence[float]) -> float:
    """The largest multiple of 0.01 at or below the smallest finite rho minus 0.02, never below -1 (DR-73)."""
    finite = [value for value in rho if np.isfinite(value)]
    if not finite:
        return -1.0
    # Round away the binary noise of x - 0.02 before flooring, so 0.91 gives 0.89 and not 0.88.
    return max(-1.0, float(np.floor(round((min(finite) - RANK_AXIS_PAD) * 100, 6))) / 100)


def _shared_count_range(points: Sequence[RankAgreement]) -> str:
    counts = [point.shared for point in points]
    low, high = min(counts), max(counts)
    return f"{low} shared elements" if low == high else f"{low} to {high} shared elements"


def _rank_caption(series: Mapping[str, Sequence[RankAgreement]], panels: Sequence, label: str) -> str:
    reasons = [
        f"{member} at {_panel_name(panel)}: {point.reason}"
        for member, points in series.items()
        for panel, point in zip(panels, points, strict=True)
        if point.rho is None
    ]
    return f"{label}. Unavailable: {'; '.join(reasons)}" if reasons else label


def rank_agreement_figure(series: Mapping[str, Sequence[RankAgreement]], panels: Sequence, *, label: str) -> Figure:
    """Rank correlation by return period, one marker per pruned member, grouped side by side at each return period.

    Markers, not bars: a bar of a correlation near 1 would start at a baseline far below its data or hide the
    disagreement. The y axis runs from ``rank_axis_bottom`` of the plotted values to 1.0, with a dashed line at 1, so
    the markers use the whole height. Each legend entry carries its member's range of shared-element counts and no
    point is annotated. Every text artist is 12 pt or more. An unavailable point is a gap, and its reason is in the
    caption.
    """
    numeric = all(isinstance(panel, int | float | np.number) for panel in panels)
    positions = np.arange(len(panels))
    step = BAR_GROUP_WIDTH / max(len(series), 1)
    caption = _rank_caption(series, panels, label)
    every = [np.nan if point.rho is None else point.rho for points in series.values() for point in points]
    with mpl.rc_context(RANK_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(caption)
        ax = fig.subplots()
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
        for index, (member, points) in enumerate(series.items()):
            rho = [np.nan if point.rho is None else point.rho for point in points]
            ax.plot(
                positions + (index - (len(series) - 1) / 2) * step,
                rho,
                linestyle="none",
                marker="o",
                markersize=8,
                clip_on=False,
                label=f"{plain_label(member)} ({_shared_count_range(points)})",
            )
        ax.set(
            xlabel="Return period (years)" if numeric else "",
            ylabel="Spearman rank correlation with the full network",
            ylim=(rank_axis_bottom(every), 1.0),
            xticks=positions,
            xticklabels=[f"{p:g}" if numeric else plain_label(str(p)) for p in panels],
        )
        legend_above(ax)
        return fig


def rank_disagreement_figure(series: Mapping[str, Sequence[RankAgreement]], panels: Sequence, *, label: str) -> Figure:
    """The companion to rank_agreement_figure: grouped bars of 1 − rho from zero (perfect agreement).

    The same shared-element ranks and unavailable values are used in both views. Heights above one
    indicate negative correlation; a missing rank leaves a gap, not a zero-height bar. The transformed
    scale makes the distance from perfect rank agreement visible without a truncated bar baseline.
    Neither display measures the magnitude of the underlying differences or the value of mitigation.
    """
    caption = _rank_caption(series, panels, f"{label}: 1 − Spearman rank correlation (0 = perfect agreement)")
    numeric = all(isinstance(panel, int | float | np.number) for panel in panels)
    with mpl.rc_context(RANK_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(caption)
        ax = fig.subplots()
        grouped_bars(
            ax,
            [f"{p:g}" if numeric else plain_label(str(p)) for p in panels],
            {
                member: [np.nan if point.rho is None else 1.0 - point.rho for point in points]
                for member, points in series.items()
            },
            labels={
                member: f"{plain_label(member)} ({_shared_count_range(points)})" for member, points in series.items()
            },
        )
        ax.set(
            xlabel="Return period (years)" if numeric else "",
            ylabel="Rank disagreement (1 − Spearman ρ)",
            ylim=(0, None),
        )
        legend_above(ax)
        return fig


def member_exchange_figure(
    targets: Sequence[float],
    curves: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    quantity: str,
    unit: str = "m³",
) -> Figure:
    """One exchange quantity's domain-total volume by return period as grouped bars, one bar per member.

    ``curves`` maps each member to (point, lower, upper) at ``targets``, each over its own coupling set. The bars start
    at zero and the interval is the whisker on each bar.
    """
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(f"Domain-total {quantity} by return period, one bar per member over its own coupling nodes")
        ax = fig.subplots()
        grouped_bars(
            ax,
            [f"{t:g}" for t in targets],
            {member: point for member, (point, _, _) in curves.items()},
            intervals={member: (lower, upper) for member, (_, lower, upper) in curves.items()},
            labels={member: plain_label(member) for member in curves},
        )
        ax.set(xlabel="Return period (years)", ylabel=f"Volume ({plain_label(unit)})")
        handles, names = ax.get_legend_handles_labels()
        legend_above(ax, handles, ncols=min(len(names), LEGEND_COLUMNS), labels=wrapped_legend_labels(names))
        return fig
