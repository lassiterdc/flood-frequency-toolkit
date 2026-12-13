"""Resolution EDA figures, consuming spatial_eda and exposure_layers results, not model output directly.

Cell comparisons condition on the full member's point classes and on distance to the removed links.
Feature comparisons condition on the present clipped stock; they describe modeled depth, not consequences.
Only aggregate unit geometry is drawn, never the individual input buildings, parcels or roads.
"""

from collections.abc import Mapping, Sequence
from textwrap import fill

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_hex, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from shapely.geometry.base import BaseGeometry

from . import spatial_eda as spatial
from .exposure_layers import NOT_REACHED, first_target_labels
from .captions import (
    EXPOSURE_NOTE as EXPOSURE_NOTE,
)
from .captions import (
    SPATIAL_NOTE as SPATIAL_NOTE,
)
from .captions import (
    TECHNICAL_NOTE as TECHNICAL_NOTE,
)
from .captions import (
    class_labels,
    cover_label,
    layer_label,
    member_label,
    member_labels,
)
from .figures import (
    FIGURE_STYLE,
    GREY_NO_VALUE,
    GREY_OUTSIDE,
    TEXT_SIZE,
    class_scale,
    draw_outline,
    draw_scale_bar,
    figure_legend,
    grouped_bars,
    legend_columns,
    map_axes,
    map_panels,
    panel_heading,
    present_legend,
    seat_legend_gap,
    shared_colorbar,
    wrapped_legend_labels,
)
from .hazard import ProjectGrid

DEPTH_COLORS = ("#e7d8b1", "#deebf7", "#9ecae1", "#3182bd")
BAND_COLORS = ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725")


def _quantity_label(quantity: str, unit: str) -> str:
    # The notebook also supplies these quantities in prose. Distinguish
    # area and length using the actual measure unit, not the layer name.
    measure = "area" if unit == "m²" else "length"
    if quantity in ("equivalent_count", "exposed equivalent count"):
        return "Equivalent number of features exposed"
    if quantity in ("exposed_measure", "weighted exposed measure"):
        return f"Weighted exposed {measure} ({unit})"
    if quantity in ("valid_measure", "finite valid measure"):
        return f"Valid (finite-depth) {measure} ({unit})"
    return f"{quantity} ({unit})"


def _classes(edges: Sequence[float], colors: Sequence[str], unit: str) -> tuple[tuple[str, str], ...]:
    return tuple(zip(class_labels(edges, unit), colors, strict=True))


def depth_colors(n_classes: int) -> tuple[str, ...]:
    """The colours of ``n_classes`` depth classes: ``DEPTH_COLORS`` for the default edges, else one sequential ramp."""
    if n_classes == len(DEPTH_COLORS):
        return DEPTH_COLORS
    return tuple(to_hex(mpl.colormaps["Blues"](v)) for v in np.linspace(0.1, 0.95, n_classes))


def _depth_classes(edges: Sequence[float]) -> tuple[tuple[str, str], ...]:
    """The k + 1 depth classes below, between and above k edges, each with its colour."""
    return _classes(edges, depth_colors(len(edges) + 1), "m")


def depth_class_map(
    grid: ProjectGrid,
    result: spatial.BinnedDifference,
    target: float,
    *,
    outline: BaseGeometry,
    study_area: np.ndarray,
    depth_edges: Sequence[float] = spatial.DEPTH_EDGES,
) -> Figure:
    """Full and pruned depth classes at the same cellwise X-year target, with one categorical scale."""
    i = result.targets.index(target)
    classes = _depth_classes(depth_edges)
    planes = [np.where(study_area & (a >= 0), a, np.nan) for a in (result.reference_class[i], result.member_class[i])]
    scale = class_scale(classes)
    return map_panels(
        f"{target:g}-year depth classes: {result.member} against {result.reference}",
        grid,
        planes,
        [f"{member_label(result.reference)} (reference)", member_label(result.member)],
        [scale] * 2,
        outline=outline,
        study_area=study_area,
        decorate=lambda fig, axes: present_legend(fig, classes, *planes),
    )


def distance_band_map(
    grid: ProjectGrid,
    results: Mapping[str, spatial.BinnedDifference],
    *,
    outline: BaseGeometry,
    study_area: np.ndarray,
    edges_m: Sequence[float] = spatial.DISTANCE_EDGES_M,
) -> Figure:
    """Nearest removed-link bands, independently calculated for each pruned member, on a shared extent.

    At most three members per row, so the place remains readable; split larger cohorts into two figures.
    """
    if not 1 <= len(results) <= 3:
        raise ValueError("Supply one to three members per distance-band figure")
    classes = _classes(edges_m, BAND_COLORS, "m")
    planes = [np.where(study_area & (r.band >= 0), r.band, np.nan) for r in results.values()]
    scale = class_scale(classes)
    return map_panels(
        "Distance to nearest removed link",
        grid,
        planes,
        [member_label(member) for member in results],
        [scale] * len(planes),
        outline=outline,
        study_area=study_area,
        decorate=lambda fig, axes: present_legend(fig, classes, *planes),
    )


def _figure(label: str, *, size=(10, 5)) -> Figure:
    fig = Figure(figsize=size, layout="constrained")
    fig.set_label(label)
    return fig


def _legend(fig: Figure, ax, *, title: str | None = None) -> None:
    handles, labels = ax.get_legend_handles_labels()
    # A single layout artist for the header and legend; separate outer legends and suptitles overlap.
    fig.legend(
        handles,
        wrapped_legend_labels(labels),
        loc="outside upper center",
        ncols=legend_columns(len(labels)),
        title=title,
        title_fontsize=TEXT_SIZE,
    )
    seat_legend_gap(fig, ax, always=True, hold_panel=False)


def _intervals(ax, containers, bounds) -> None:
    """Draw actual interval endpoints, including when a point lies outside its bootstrap interval."""
    for container, (lower, upper) in zip(containers, bounds, strict=True):
        x = np.asarray([p.get_x() + p.get_width() / 2 for p in container.patches])
        lo, hi = np.asarray(lower), np.asarray(upper)
        valid = np.isfinite(lo) & np.isfinite(hi)
        ax.vlines(x[valid], lo[valid], hi[valid], color="black", linewidth=1)
        ax.plot(x[valid], lo[valid], "_", color="black", markersize=5)
        ax.plot(x[valid], hi[valid], "_", color="black", markersize=5)


def class_confusion_figure(
    result: spatial.BinnedDifference,
    target: float,
    *,
    study_area: np.ndarray,
    depth_edges: Sequence[float] = spatial.DEPTH_EDGES,
) -> Figure:
    """Counts of cells with both classes known, grouped by full-member class, not row-normalised."""
    i = result.targets.index(target)
    counts = spatial.class_confusion(result.reference_class[i], result.member_class[i], study_area)
    classes = _depth_classes(depth_edges)
    names = [c[0] for c in classes]
    invalid = int(np.count_nonzero(study_area) - counts.sum())
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{target:g}-year class agreement: {result.member} against {result.reference}")
        ax = fig.subplots()
        grouped_bars(ax, names, {name: counts[:, j] for j, name in enumerate(names)}, colors=dict(classes))
        ax.set(
            xlabel=f"{member_label(result.reference)} depth class",
            ylabel="Study cells with both classes known",
            ylim=(0, None),
        )
        ax.set_title(
            f"{target:g}-year depth: {member_label(result.member)} classes; {invalid:,} cells excluded (unknown)",
            fontsize=TEXT_SIZE,
        )
        _legend(fig, ax)
        return fig


# The spatial table has one row per reference class and distance band, including empty strata.
_STRATUM_METRICS = {
    "material": (
        ("share_shallower", "Member shallower (> {material:g} m)"),
        ("share_deeper", "Member deeper (> {material:g} m)"),
    ),
    "crossing": (("false_dry", "Member below {threshold:g} m"), ("false_wet", "Member at or above {threshold:g} m")),
    "depth": (("median_diff_m", "Median difference"), ("mean_diff_m", "Mean difference")),
    "coverage": (("n_valid", "Both depths finite"), ("n_invalid", "Either depth unknown")),
}


def stratum_statistics_figure(
    result: spatial.BinnedDifference,
    target: float,
    *,
    metric: str,
    edges_m: Sequence[float] = spatial.DISTANCE_EDGES_M,
    depth_edges: Sequence[float] = spatial.DEPTH_EDGES,
    material_m: float = spatial.MATERIAL_DIFFERENCE_M,
) -> Figure:
    """Grouped bars per distance band and reference depth class: material shares, crossing, depth or coverage.

    Noninterpretable strata are gaps in the statistics; the coverage product retains all cell counts including
    unknown-reference cells. Material-share intervals are exactly those of the fixed-stratum paired bootstrap.
    """
    fields = [
        (field, label.format(material=material_m, threshold=depth_edges[0]))
        for field, label in _STRATUM_METRICS[metric]
    ]
    bands = [
        f"<{edges_m[0]:g}",
        *(f"{a:g}–\n<{b:g}" for a, b in zip(edges_m[:-1], edges_m[1:], strict=True)),
        f"≥{edges_m[-1]:g}",
    ]
    depth_names = [a for a, _ in _depth_classes(depth_edges)]
    table = result.table.loc[result.table["target"] == target]
    classes = list(range(len(depth_names)))
    if metric == "coverage":
        classes.append(spatial.UNKNOWN_CLASS)
        depth_names.append("Unknown reference")
    interval = target in result.ci_targets and metric == "material"
    quantity = {
        "material": "Share of valid cells",
        "crossing": "Share of valid cells",
        "depth": "Member minus\nreference (m)",
        "coverage": "Study cells",
    }[metric]
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{target:g}-year {metric}: {result.member} against {result.reference}", size=(12, 7))
        columns = 3 if len(classes) > 4 else 2
        axes = fig.subplots(-(-len(classes) // columns), columns, sharey=True, squeeze=False).ravel()
        for ax, code, name in zip(axes[: len(classes)], classes, depth_names, strict=True):
            rows = table.loc[table["ref_class"] == code].set_index("band").reindex(range(len(bands)))
            if metric != "coverage":
                rows = rows.where(rows["interpreted"].eq(True), axis=0)
            containers = grouped_bars(ax, bands, {label: rows[field] for field, label in fields})
            if interval:
                _intervals(ax, containers, [(rows[f"{field}_lower"], rows[f"{field}_upper"]) for field, _ in fields])
            ax.set_title(f"Reference: {name}", fontsize=TEXT_SIZE)
            ax.set(xlabel="Distance band (m)", ylabel=quantity)
            if metric in ("material", "crossing"):
                ax.set_ylim(0, 1)
            elif metric == "depth":
                ax.axhline(0, color="black", linewidth=0.8)
        if metric == "coverage":
            axes[0].set_ylim(bottom=0)
        for ax in axes[len(classes) :]:
            ax.set_visible(False)
        _legend(
            fig,
            axes[0],
            title=f"{target:g}-year depth: {member_label(result.member)} against {member_label(result.reference)}\n"
            + ("Paired bootstrap; fixed strata" if interval else "Point values")
            + (
                f"\nGaps: fewer than {spatial.MIN_STRATUM_CELLS} valid cells or not applicable"
                if metric != "coverage"
                else ""
            ),
        )
        return fig


_SHARE_COLUMNS = (
    ("exposed_measure_any_cell", "Any-cell share"),
    ("exposed_measure", "Weighted share"),
    ("valid_measure", "Valid (finite-depth) share"),
)


def _ratios(rows: pd.DataFrame, group_by: str) -> pd.DataFrame:
    """Sum exclusive units/feature pieces before dividing, never average precomputed shares."""
    cols = ["measure_clipped", *(key for key, _ in _SHARE_COLUMNS)]
    totals = rows.groupby(group_by, sort=False)[cols].sum(min_count=1)
    denominator = totals["measure_clipped"].where(totals["measure_clipped"] > 0)
    return totals[[key for key, _ in _SHARE_COLUMNS]].div(denominator, axis=0).clip(0, 1)


def feature_exposure_figure(
    aggregates: Mapping[str, pd.DataFrame],
    target: float,
    *,
    layer: str,
    measure: str,
    cover: str,
) -> Figure:
    """Threshold groups of area (polygon) or length (line) shares for cellwise X-year depth maps.

    Supply aggregate() output for each member over the same clipped stock, with exclusive groups; use unpartitioned
    totals for whole-study summaries. The denominator includes missing measure, which is shown by the third panel.
    """
    selected = {
        member: _ratios(frame.loc[frame["cover"] == cover], "threshold_m") for member, frame in aggregates.items()
    }
    thresholds = sorted({t for frame in selected.values() for t in frame.index})
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{layer}: exposure of cellwise {target:g}-year depth maps ({cover_label(cover)})", size=(11, 5))
        axes = fig.subplots(1, 3, sharey=True)
        for ax, (field, label) in zip(axes, _SHARE_COLUMNS, strict=True):
            grouped_bars(
                ax,
                [f"{t:g}" for t in thresholds],
                {member: rows[field].reindex(thresholds) for member, rows in selected.items()},
                labels=member_labels(selected),
            )
            ax.set(title=label, xlabel="Depth threshold (m)", ylim=(0, 1))
            ax.title.set_fontsize(TEXT_SIZE)
        axes[0].set_ylabel(f"Share of clipped {measure}")
        _legend(
            fig,
            axes[0],
            title=f"{layer_label(layer)}: {target:g}-year depth maps\nAny-cell rule: {cover_label(cover)}",
        )
        return fig


_COUNT_COLUMNS = (
    ("n_exposed", "Number exposed"),
    ("n_not_exposed", "Number not exposed by rule"),
    ("n_unknown", "Number unknown"),
    ("equivalent_exposed_count", "Equivalent number exposed"),
)


def feature_count_figure(
    aggregates: Mapping[str, pd.DataFrame],
    target: float,
    *,
    layer: str,
    cover: str,
) -> Figure:
    """Clipped-stock feature counts, equivalent counts and missing counts, by threshold and member.

    Use unpartitioned layer aggregates: a split into geographic pieces would count pieces, not source features.
    Equivalent counts weight exposed features by the fraction of their original measure inside the study area.
    """
    selected = {
        member: frame.loc[frame["cover"] == cover].set_index("threshold_m") for member, frame in aggregates.items()
    }
    thresholds = sorted({t for frame in selected.values() for t in frame.index})
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{layer}: {target:g}-year depth, feature counts ({cover_label(cover)})", size=(11, 7))
        axes = fig.subplots(2, 2, sharey=True).ravel()
        for ax, (field, label) in zip(axes, _COUNT_COLUMNS, strict=True):
            grouped_bars(
                ax,
                [f"{t:g}" for t in thresholds],
                {member: rows[field].reindex(thresholds) for member, rows in selected.items()},
                labels=member_labels(selected),
            )
            ax.set_xlabel("Depth threshold (m)")
            ax.set_title(label, fontsize=TEXT_SIZE)
        axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel("Clipped features")
        totals = {member: int(rows["n_features"].iloc[0]) for member, rows in selected.items()}
        count_text = (
            f"{next(iter(totals.values())):,} clipped features per member"
            if len(set(totals.values())) == 1
            else fill(", ".join(f"{member_label(m)}: {n:,}" for m, n in totals.items()), 80)
        )
        _legend(
            fig, axes[0], title=f"{layer_label(layer)}: {target:g}-year depth maps; {cover_label(cover)}\n{count_text}"
        )
        return fig


def cover_sensitivity_figure(
    aggregates: pd.DataFrame, target: float, *, layer: str, member: str, measure: str
) -> Figure:
    """Cover choices compared on any-cell share; weighted and valid shares do not vary with cover."""
    selected = {
        cover_label(cover): _ratios(rows, "threshold_m") for cover, rows in aggregates.groupby("cover", sort=False)
    }
    thresholds = sorted({t for rows in selected.values() for t in rows.index})
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{layer}: any-cell cover sensitivity for {member}, {target:g}-year depth")
        ax = fig.subplots()
        grouped_bars(
            ax,
            [f"{t:g}" for t in thresholds],
            {cover: data["exposed_measure_any_cell"].reindex(thresholds) for cover, data in selected.items()},
        )
        ax.set(xlabel="Depth threshold (m)", ylabel=f"Any-cell share of clipped {measure}", ylim=(0, 1))
        _legend(
            fig,
            ax,
            title=f"{layer_label(layer)}: {member_label(member)}, {target:g}-year depth map\n"
            "Weighted rule is independent of cover",
        )
        return fig


def unit_exposure_map(
    grid: ProjectGrid,
    units,
    aggregates: pd.DataFrame,
    target: float,
    *,
    layer: str,
    member: str,
    measure: str,
    threshold: float,
    cover: str,
    outline: BaseGeometry,
    unit_column: str,
) -> Figure:
    """Clipped Census-unit aggregate maps, not individual input features or whole-unit estimates.

    ``units`` is the clipped unit GeoDataFrame, uniquely keyed by ``unit_column``. Small units flagged by aggregate()
    are grey in the exposure panels (coverage remains visible); absent units are grey, not zero. The companion
    aggregate table retains clipped measure, valid measure, unit feature counts and the interpretation flag.
    """
    selected = aggregates.loc[(aggregates["threshold_m"] == threshold) & (aggregates["cover"] == cover)]
    ratios = _ratios(selected, "unit").reindex(units[unit_column])
    interpreted = selected.groupby("unit")["interpret"].all().reindex(units[unit_column]).eq(True)
    cmap, norm = mpl.colormaps["viridis"], Normalize(0, 1)
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{layer}: {member}, {target:g}-year depth, {threshold:g} m, {cover_label(cover)}", size=(12, 6))
        axes = map_axes(fig, grid, 3)
        for i, (ax, (field, label)) in enumerate(zip(axes, _SHARE_COLUMNS, strict=True)):
            values = ratios[field].to_numpy()
            if i < 2:
                values = np.where(interpreted, values, np.nan)
            colors = cmap(norm(np.ma.masked_invalid(values)))
            colors[~np.isfinite(values)] = mpl.colors.to_rgba(GREY_NO_VALUE)
            ax.set_facecolor(GREY_OUTSIDE)
            units.plot(ax=ax, color=colors, edgecolor="white", linewidth=0.3, aspect=None, autolim=False)
            draw_outline(ax, outline)
            panel_heading(ax, label)
        draw_scale_bar(axes[0])
        shared_colorbar(
            fig,
            axes,
            ScalarMappable(norm=norm, cmap=cmap),
            f"Share of clipped {measure}",
            "neither",
            ticks=(0, 0.25, 0.5, 0.75, 1),
        )
        fig.suptitle(
            f"{layer_label(layer)}: {member_label(member)}, {target:g}-year depth ≥ {threshold:g} m\n"
            f"Any-cell rule: {cover_label(cover)}; light gray = absent or not interpreted",
            fontsize=TEXT_SIZE,
        )
        return fig


def exposure_frequency_figure(
    frequency: pd.DataFrame,
    *,
    layer: str,
    quantity: str,
    unit: str,
    threshold: float,
    cover: str,
    group: str = "all",
) -> Figure:
    """Return period of per-event exposure totals, distinct from exposure of a cellwise X-year map.

    Input is event_totals_frequency() for a single named quantity. Member-minus-full uses its paired difference
    rows, never a subtraction of unrelated bootstrap endpoints. Whiskers occur only where bounds exist.
    """
    part = frequency.loc[
        (frequency["group"] == group) & (frequency["threshold_m"] == threshold) & (frequency["cover"] == cover)
    ]
    targets = sorted(part["return_period_years"].unique())
    kinds = list(dict.fromkeys(part["kind"]))
    members = list(dict.fromkeys(part["member"]))
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {member: cycle[i % len(cycle)] for i, member in enumerate(members)}
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{layer}: return period of per-event {quantity}", size=(12, 5))
        axes = fig.subplots(1, len(kinds), squeeze=False).ravel()
        for ax, kind in zip(axes, kinds, strict=True):
            by_member = {
                member: rows.set_index("return_period_years").reindex(targets)
                for member, rows in part.loc[part["kind"] == kind].groupby("member", sort=False)
            }
            containers = grouped_bars(
                ax,
                [f"{t:g}" for t in targets],
                {member: rows["point"] for member, rows in by_member.items()},
                colors=colors,
                labels=member_labels(by_member),
            )
            _intervals(ax, containers, [(rows["lower"], rows["upper"]) for rows in by_member.values()])
            ax.set_title(
                "Member totals"
                if kind == "member"
                else f"Member minus {member_label(kind.removeprefix('minus '))}\n(fidelity difference)",
                fontsize=TEXT_SIZE,
            )
            ax.set(xlabel="Return period (years)", ylabel=fill(_quantity_label(quantity, unit), 25))
            if kind == "member":
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color="black", linewidth=0.8)
        _legend(
            fig,
            axes[0],
            title=f"{layer_label(layer)}: per-event totals, depth ≥ {threshold:g} m\n"
            f"{cover_label(cover)}; whiskers at paired-bootstrap targets only",
        )
        return fig


# --- per-feature and per-block maps of the cellwise X-year depth maps (DR-7, DR-8) -------------------------------------

UNFLOODED_ALPHA = 0.25  # a feature that floods under no representation, behind the coloured ones


def _range_label(depth_edges: Sequence[float], index: int) -> str:
    """The name of depth range ``index``, the one that starts at ``depth_edges[index]``."""
    return class_labels(depth_edges, "m")[index + 1]


def _check_range(depth_edges: Sequence[float], index: int) -> None:
    if not 0 <= index < len(depth_edges):
        raise ValueError(f"range_index {index} is outside the {len(depth_edges)} depth ranges")


def _draw_features(ax, features, colors: np.ndarray) -> None:
    """Draw ``features`` (a GeoDataFrame) in per-row RGBA ``colors``: lines as lines, polygons filled."""
    if features.empty:
        return
    lines = features.geom_type.isin(["LineString", "MultiLineString"]).to_numpy()
    for selected, width in ((~lines, 0.3), (lines, 1.6)):
        if selected.any():
            part = features.loc[selected]
            part.plot(ax=ax, color=list(colors[selected]), linewidth=width, aspect=None, autolim=False)


def _feature_panels(fig: Figure, grid: ProjectGrid, n: int, outline: BaseGeometry):
    axes = map_axes(fig, grid, n)
    for ax in axes:
        ax.set_facecolor(GREY_OUTSIDE)
        draw_outline(ax, outline)
    draw_scale_bar(axes[0])
    return axes


def _faded(color=GREY_NO_VALUE) -> tuple[float, float, float, float]:
    return to_rgba(color, UNFLOODED_ALPHA)


def feature_first_target_map(
    grid: ProjectGrid,
    features,
    first_target: pd.DataFrame,
    targets: Sequence[float],
    depth_edges: Sequence[float],
    range_index: int,
    *,
    member: str,
    layer: str,
    outline: BaseGeometry,
) -> Figure:
    """One representation's first-reached target per feature, for one depth range, features drawn as they lie.

    ``features`` is the clipped layer's GeoDataFrame indexed by feature_id and ``first_target`` is that
    representation's ``exposure_layers.feature_first_target`` result. The classes are ordinal, one per target
    from the most frequent (darkest) to the rarest, and a feature that reaches the range at no target is drawn
    faded, behind the coloured ones.
    """
    _check_range(depth_edges, range_index)
    labels = first_target_labels(targets)
    codes = first_target[depth_edges[range_index]].reindex(features.index).to_numpy()
    ramp = mpl.colormaps["Blues_r"](np.linspace(0.05, 0.6, len(labels) - 1))
    colors = np.vstack([ramp, [_faded()]])[codes]
    reached = codes < len(labels) - 1
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{layer}: first-reached target, {member_label(member)}, {_range_label(depth_edges, range_index)}", size=(8, 6))
        axes = _feature_panels(fig, grid, 1, outline)
        ax = axes[0]
        _draw_features(ax, features.loc[~reached], colors[~reached])
        _draw_features(ax, features.loc[reached], colors[reached])
        panel_heading(ax, f"{member_label(member)}: {_range_label(depth_edges, range_index)}")
        handles = [
            Patch(facecolor=to_rgba(color), edgecolor="black", linewidth=0.5, label=label)
            for label, color in zip(labels[:-1], ramp, strict=True)
            if (codes == labels.index(label)).any()
        ]
        if (~reached).any():
            handles.append(Patch(facecolor=_faded(), edgecolor="black", linewidth=0.5, label=NOT_REACHED))
        figure_legend(fig, handles)
        seat_legend_gap(fig, axes[0], always=True)
        return fig


def feature_class_change_map(
    grid: ProjectGrid,
    features,
    first_targets: Mapping[str, pd.DataFrame],
    reference: str,
    targets: Sequence[float],
    depth_edges: Sequence[float],
    range_index: int,
    *,
    layer: str,
    outline: BaseGeometry,
) -> Figure:
    """Per feature, the change in return-period class of each representation against ``reference``, one depth range.

    ``first_targets`` maps each representation to its ``feature_first_target`` result. A feature's change is its
    class in the representation minus its class in the reference, in steps of the ordinal first-reached classes:
    a negative step reaches the depth range at a smaller target (floods more often). A feature that reaches the
    range under no representation is drawn faded, behind the coloured ones. One panel per other representation.
    """
    _check_range(depth_edges, range_index)
    if reference not in first_targets or len(first_targets) < 2:
        raise ValueError("first_targets needs the reference and at least one other representation")
    edge = depth_edges[range_index]
    never = len(targets)  # the class NOT_REACHED
    classes = pd.DataFrame({member: frame[edge] for member, frame in first_targets.items()}).reindex(features.index)
    unflooded = (classes == never).all(axis=1).to_numpy()
    others = [member for member in first_targets if member != reference]
    ramp = mpl.colormaps["RdBu"]
    span = never  # the largest step a class can change by
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(
            f"{layer}: change in return-period class against {member_label(reference)}, {_range_label(depth_edges, range_index)}",
            size=(12, 6),
        )
        axes = _feature_panels(fig, grid, len(others), outline)
        present: set[int] = set()
        for ax, member in zip(axes, others, strict=True):
            step = (classes[member] - classes[reference]).to_numpy()
            colors = np.array([to_rgba(ramp((d + span) / (2 * span))) for d in step])
            colors[unflooded] = _faded()
            _draw_features(ax, features.loc[unflooded], colors[unflooded])
            _draw_features(ax, features.loc[~unflooded], colors[~unflooded])
            present.update(int(d) for d in step[~unflooded])
            panel_heading(ax, member_label(member))
        handles = [
            Patch(
                facecolor=to_rgba(ramp((d + span) / (2 * span))),
                edgecolor="black",
                linewidth=0.5,
                label="No change" if d == 0 else f"{abs(d)} class{'es' if abs(d) > 1 else ''} {'earlier' if d < 0 else 'later'}",
            )
            for d in sorted(present)
        ]
        if unflooded.any():
            handles.append(Patch(facecolor=_faded(), edgecolor="black", linewidth=0.5, label="Floods under no representation"))
        figure_legend(fig, handles)
        seat_legend_gap(fig, axes[0], always=True)
        return fig


def unit_flood_area_map(
    grid: ProjectGrid,
    units,
    flood_area: pd.DataFrame,
    targets: Sequence[float],
    depth_edges: Sequence[float],
    range_index: int,
    *,
    layer: str,
    member: str,
    unit_column: str,
    outline: BaseGeometry,
) -> Figure:
    """Flooded area of each census unit in one depth range, one panel per target on one colour scale.

    ``flood_area`` is ``exposure_layers.unit_flood_area`` output and ``units`` the clipped unit GeoDataFrame keyed by
    ``unit_column`` (the feature_id of that result). A unit absent from the result is light gray, not zero.
    """
    _check_range(depth_edges, range_index)
    rows = flood_area.loc[np.isclose(flood_area["depth_lower_m"], depth_edges[range_index])]
    by_target = {
        t: rows.loc[np.isclose(rows["target"], t)].set_index("feature_id")["area_m2"].reindex(units[unit_column])
        for t in targets
    }
    top = max((float(np.nanmax(v.to_numpy())) for v in by_target.values() if v.notna().any()), default=0.0)
    cmap, norm = mpl.colormaps["viridis"], Normalize(0, top or 1.0)
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(
            f"{layer}: {member}, flooded area by unit, {_range_label(depth_edges, range_index)}", size=(12, 6)
        )
        axes = map_axes(fig, grid, len(by_target))
        for ax, (target, values) in zip(axes, by_target.items(), strict=True):
            data = values.to_numpy(np.float64)
            colors = cmap(norm(np.ma.masked_invalid(data)))
            colors[~np.isfinite(data)] = to_rgba(GREY_NO_VALUE)
            ax.set_facecolor(GREY_OUTSIDE)
            units.plot(ax=ax, color=colors, edgecolor="white", linewidth=0.3, aspect=None, autolim=False)
            draw_outline(ax, outline)
            panel_heading(ax, f"{target:g}-year")
        draw_scale_bar(axes[0])
        shared_colorbar(fig, axes, ScalarMappable(norm=norm, cmap=cmap), f"Flooded area, {_range_label(depth_edges, range_index)} (m²)", "neither")
        return fig
