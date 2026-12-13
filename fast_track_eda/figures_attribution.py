"""Attribution maps, the formulation, sensitivity and negative-compound figures.

Every map follows the conventions of DR-23 and DR-47 (see ``figures``): fraction maps come binned and continuous
on one fixed scale across like panels; one colourbar serves each scale the panels share; a legend lists only the
coloured classes present in the plotted array; a cell with no value inside the attribution domain is light grey
and a cell outside the domain or the study area dark grey, neither in a legend (what each grey means is written
in the notebook text above the figure, with the T6 label of ``no_value_label``); every map draws the watershed
outline and takes the study area as a required argument. The figure functions that take plain arrays
(everything below the landed ``attribution_*_map`` family) read no result type, so a later chunk may change how
the arrays are produced without changing a figure.

Display a figure with ``display_figure`` (re-exported here) inside a cell whose id is an entry of
``products.attribution_notebook_products``.
"""

from collections.abc import Iterable, Mapping, Sequence
from textwrap import fill
from typing import Literal, NamedTuple

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from shapely.geometry.base import BaseGeometry

from .attribution import AttributionResult
from .figures import (
    COMPOUND_WORDING,
    FIGURE_STYLE,
    GREY_NO_VALUE,
    GREY_OUTSIDE,
    GREYS,
    TEXT_SIZE,
    MapScale,
    Rendering,
    class_scale,
    difference_scale,
    display_figure,
    draw_outline,
    draw_scale_bar,
    event_type_label,
    figure_legend,
    fraction_scale,
    legend_above,
    map_axes,
    map_panels,
    panel_heading,
    panel_legend,
    plain_event_id,
    scale_range,
    shared_colorbar,
    space_column_headings,
    study_mask,
)
from .hazard import ProjectGrid
from .network import NetworkResult, Statistic
from .network_figures import _draw, _Geometry, plain_label
from .products import DRIVERS, EVENT_RULES, variant_name

__all__ = [
    "EVENT_CLASS_COLORS",
    "EventScale",
    "NEGATIVE_BINS",
    "NEGATIVE_DEFICIT_RANGE",
    "NEGATIVE_JOINT_RANGE",
    "NON_VALUE_COLORS",
    "DRIVERS",
    "all_events_fraction_map",
    "attribution_any_map",
    "attribution_driver_map",
    "attribution_eligible_map",
    "attribution_fraction_panel",
    "attribution_median_map",
    "attribution_network_point_map",
    "attribution_point_map",
    "attribution_share_map",
    "attribution_spread_map",
    "counterfactual_fraction_map",
    "deeper_count_map",
    "depth_difference_map",
    "display_figure",
    "display_table",
    "event_class_map",
    "event_class_maps",
    "event_colour_scale",
    "event_fraction_map",
    "event_id_map",
    "event_keys",
    "event_lookup_table",
    "dominance_class_map",
    "exceedance_class_map",
    "exceedance_share_map",
    "multi_event_class_map",
    "multi_event_share_class_map",
    "negative_by_event_type_figure",
    "negative_count_map",
    "negative_deficit_histogram",
    "negative_joint_histogram",
    "negative_event_map",
    "negative_summary_table",
    "no_value_label",
    "sensitivity_figure",
    "t_scenario_figure",
    "unique_event_count_map",
]

NEGATIVE_BINS = 200
NEGATIVE_DEFICIT_RANGE = (-1.0, 0.0)
NEGATIVE_JOINT_RANGE = (0.0, 5.0)
NEGATIVE_VIEW_PERCENTILE = (
    99.9  # the histograms' axes stop where this percent of the cell-events lies, not at the full range
)


def _view_limit(marginal: np.ndarray, edges: np.ndarray) -> float:
    """The upper edge of the first bin at which ``NEGATIVE_VIEW_PERCENTILE`` percent of the counts lie below.

    ``marginal`` are the counts of the bins between consecutive ``edges``, ordered with the edges; the whole
    range is kept when there is no count.
    """
    total = marginal.sum()
    if total <= 0:
        return float(edges[-1])
    enough = np.cumsum(marginal) >= total * NEGATIVE_VIEW_PERCENTILE / 100
    return float(edges[1:][np.argmax(enough)])


# The three classes of a cell that carries no value (DR-47 (5)): inside the attribution domain with no value,
# the two kinds of which (ineligible point, unclassified CI) share the light grey, and outside the domain or
# the study area. No value colour and no categorical colour equals either grey, and neither is in a legend.
NON_VALUE_COLORS = {"ineligible": GREY_NO_VALUE, "unclassified": GREY_NO_VALUE, "outside domain": GREY_OUTSIDE}
_OUTSIDE = "outside domain"

# T6 labels of the light grey: a point map and a CI map alike have no value where the X-year combined depth is
# below t (every CI product is masked on it, attribution._Attribution). Each maps to the colour key of NON_VALUE_COLORS.
_EMPTY = {
    "point": ("ineligible", lambda t: f"X-year combined depth below {t:g} m"),
    "ci": ("unclassified", lambda t: f"X-year combined depth below {t:g} m"),
}
Kind = Literal["point", "ci"]


def no_value_label(kind: Kind, threshold: float) -> str:
    """The T6 label of the light grey on a point or CI map with flooding threshold ``threshold``, for the markdown."""
    return _EMPTY[kind][1](threshold)


_SLOT_NAMES = ("Pluvial P/C", "Coastal K/C", "Compound (C − max(P, K))/C")
_DEPTH_NAMES = ("C − P", "C − K", "C − max(P, K)")

# T6 reason codes of a network point; zero is an eligible point.
_REASON_CLASSES = {
    1: ("empty X-year id", "#fed976"),
    2: ("non-finite input", "#bdbdbd"),
    3: ("zero combined value", "#3f3f3f"),
}
# T6 exceedance and dominance classes for an eligible event, then the outside-domain class.
_EXCEEDANCE_NAMES = (
    "neither single-driver simulation below {t} m",
    "coastal-only simulation below {t} m",
    "pluvial-only simulation below {t} m",
    "both single-driver simulations below {t} m",
    "combined depth below {t} m (no class)",
)
_EXCEEDANCE_COLORS = ("#f7f7f7", "#d95f0e", "#2c7fb8", "#7b3294", NON_VALUE_COLORS["ineligible"])
_DOMINANCE_NAMES = ("pluvial", "coastal", "compound", "tie", "X-year combined depth below {t} m")
# The compound class is the Okabe-Ito yellow: against the coastal orange and the "both" purple it stays apart under
# normal vision and simulated deuteranopia, protanopia and tritanopia, where the red it replaced (#b2182b) merged
# with the orange for readers with red-green colour blindness. One colour for the class across the toolkit.
# The yellow is also the top of the viridis ramp the fraction maps use: a class map and a fraction map never share a
# legend, and the deck text must label each. A compound line drawn on white carries a black casing (figures_event_summary).
COMPOUND_COLOR = "#f0e442"
_DOMINANCE_COLORS = ("#2c7fb8", "#d95f0e", COMPOUND_COLOR, "#f7f7f7", NON_VALUE_COLORS["ineligible"])


def _mark_classes(t: float) -> tuple[tuple[str, str], ...]:
    """T6 codes of the any-map and the share-map."""
    return (
        ("not marked", "#f7f7f7"),
        ("marked", "#b2182b"),
        (_EMPTY["ci"][1](t), NON_VALUE_COLORS["unclassified"]),
        (_OUTSIDE, NON_VALUE_COLORS[_OUTSIDE]),
    )


def _driver_classes(t: float) -> tuple[tuple[str, str], ...]:
    """T6 codes of the driver map."""
    return (
        ("neither", "#f7f7f7"),
        ("pluvial only", "#2c7fb8"),
        ("coastal only", "#d95f0e"),
        ("both", "#7b3294"),
        (_EMPTY["ci"][1](t), NON_VALUE_COLORS["unclassified"]),
        (_OUTSIDE, NON_VALUE_COLORS[_OUTSIDE]),
    )


def _fraction_scales(rendering: Rendering) -> tuple[MapScale, MapScale, MapScale]:
    """The pluvial, coastal and compound scales: the binned bins are the same, so the three share one bar."""
    fraction = fraction_scale(rendering)
    return fraction, fraction, fraction if rendering == "binned" else fraction_scale(rendering, compound=True)


def _ci_arrays(result: AttributionResult, name: str):
    """The named CI product of every family at every CI target of the result, in result order."""
    return [
        result.ci_product(family, target, name) for family, target in result.families if target in result.ci_targets
    ]


def _eligible_name(result: AttributionResult) -> str:
    """The T27 key of the base flooding threshold's eligible count."""
    if result.sensitivity is None:
        raise ValueError("The result carries no sensitivity set, so its base eligible count has no name")
    return variant_name("eligible", "flooding_threshold_m", result.sensitivity.flooding_threshold_m)


def _spread_scale(result: AttributionResult) -> MapScale:
    limits = scale_range("spread", _ci_arrays(result, "spread"))
    return MapScale(
        mpl.colormaps["Purples"].copy(), Normalize(limits.low, limits.high), "Spread of the fraction", limits.extend
    )


def _eligible_scale(result: AttributionResult) -> MapScale:
    top = max((int(counts.max(initial=0)) for counts in _ci_arrays(result, _eligible_name(result))), default=0)
    return MapScale(mpl.colormaps["cividis"].copy(), Normalize(0, top or 1), "Eligible CI events", "neither")


def _label(label: str, grid: ProjectGrid) -> str:
    return f"{label}. {grid.crs}"


def _legends(
    fig: Figure,
    axes: Sequence,
    definitions: Sequence[Sequence[tuple[str, str]]],
    present: Sequence[Iterable[int]],
    *,
    skip_greys: bool = True,
) -> None:
    """Legends of the coloured classes present in the plotted arrays: one for the figure when every panel defines
    the same coloured classes, else one per panel, because a class label may carry that panel's own threshold.

    ``definitions[i]`` lists the (label, colour) classes of panel i and ``present[i]`` the indices occurring in it.
    The greys of DR-47 (5) have no entry unless ``skip_greys`` is false, for the element statuses of a network map.
    """

    def handles(classes, indices):
        return [
            Patch(facecolor=color, edgecolor="black", linewidth=0.5, label=label)
            for index, (label, color) in enumerate(classes)
            if index in indices and not (skip_greys and color in GREYS)
        ]

    def coloured(classes):
        return tuple(item for item in classes if not (skip_greys and item[1] in GREYS))

    present = [set(indices) for indices in present]
    if all(coloured(panel) == coloured(definitions[0]) for panel in definitions):
        if shown := handles(definitions[0], set().union(*present)):
            figure_legend(fig, shown)
        return
    for ax, classes, indices in zip(axes, definitions, present, strict=True):
        if shown := handles(classes, indices):
            panel_legend(ax, shown)


def _value_panels(
    label: str,
    grid: ProjectGrid,
    planes: Sequence[np.ndarray],
    domain: np.ndarray,
    scales: Sequence[MapScale],
    names: Sequence[str],
    outline: BaseGeometry,
    study_area: np.ndarray,
    *,
    rows: int = 1,
    row_labels: Sequence[str] | None = None,
) -> Figure:
    """Value panels on the cells of the domain inside the study area, the others in the two greys of DR-47 (5).

    A cell of that area with no finite value is light grey; a cell outside the domain or the study area is
    dark grey. Panels given one ``MapScale`` object share its colourbar.
    """
    inside = np.asarray(domain, dtype=bool) & study_mask(grid, study_area)
    return map_panels(
        _label(label, grid),
        grid,
        [np.ma.masked_where(~inside, values) for values in planes],
        names,
        scales,
        outline=outline,
        study_area=inside,
        rows=rows,
        row_labels=row_labels,
    )


def _categorical_panels(
    label: str,
    grid: ProjectGrid,
    codes: Sequence[np.ndarray],
    classes: Sequence[Sequence[tuple[str, str]]],
    names: Sequence[str],
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Categorical panels; each legend lists the coloured classes present in its own array.

    The grey classes are drawn from the class colours and never listed; a cell outside the study area is dark grey.
    """

    def decorate(fig: Figure, axes: Sequence) -> None:
        definitions = [tuple(panel) for panel in classes]
        present = [np.unique(array).tolist() for array in codes]
        _legends(fig, axes, definitions, present)

    return map_panels(
        _label(label, grid),
        grid,
        list(codes),
        names,
        [class_scale(panel) for panel in classes],
        outline=outline,
        study_area=study_mask(grid, study_area),
        decorate=decorate,
    )


def _positive(threshold: float) -> None:
    """Refuse a flooding threshold that is not positive and finite.

    A value map draws none of it: its T6 label is ``no_value_label``, for the markdown above the figure.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The flooding threshold must be positive and finite")


def _family(result: AttributionResult, key: tuple[str, str], target: float):
    project, family = key
    try:
        return project, family, result.families[family, target], result.domains[family]
    except KeyError:
        raise ValueError(f"No attribution for {key!r} at {target:g} years") from None


def attribution_point_map(
    result: AttributionResult,
    key: tuple[str, str],
    target: float,
    grid: ProjectGrid,
    *,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Three panels: the pluvial, coastal and compound fractions of the X-year event, one cell at a time."""
    _positive(threshold)
    project, family, data, domain = _family(result, key, target)
    label = f"{project} / {family} — {target:g}-year event: pluvial, coastal and compound fractions ({rendering})"
    return _value_panels(
        label, grid, tuple(data.point), domain, _fraction_scales(rendering), _SLOT_NAMES, outline, study_area
    )


def attribution_median_map(
    result: AttributionResult,
    key: tuple[str, str],
    target: float,
    grid: ProjectGrid,
    *,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Three panels: the median of each fraction over the eligible confidence-interval events."""
    _positive(threshold)
    project, family, _, domain = _family(result, key, target)
    label = (
        f"{project} / {family} — {target:g}-year median over eligible CI events: "
        f"pluvial, coastal, compound ({rendering})"
    )
    return _value_panels(
        label,
        grid,
        tuple(result.ci_product(family, target, "median")),
        domain,
        _fraction_scales(rendering),
        _SLOT_NAMES,
        outline,
        study_area,
    )


def attribution_spread_map(
    result: AttributionResult,
    key: tuple[str, str],
    target: float,
    grid: ProjectGrid,
    *,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Three panels: the spread of each fraction over the eligible confidence-interval events, drawn one way."""
    _positive(threshold)
    project, family, _, domain = _family(result, key, target)
    label = f"{project} / {family} — {target:g}-year spread over eligible CI events: pluvial, coastal, compound"
    scale = _spread_scale(result)
    return _value_panels(
        label,
        grid,
        tuple(result.ci_product(family, target, "spread")),
        domain,
        (scale, scale, scale),
        _SLOT_NAMES,
        outline,
        study_area,
    )


def attribution_eligible_map(
    result: AttributionResult,
    key: tuple[str, str],
    target: float,
    grid: ProjectGrid,
    *,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """One panel: the count of eligible confidence-interval events behind every cell's distribution."""
    _positive(threshold)
    project, family, _, domain = _family(result, key, target)
    label = f"{project} / {family} — {target:g}-year count of eligible CI events"
    counts = result.ci_product(family, target, _eligible_name(result)).astype(np.float64)
    counts[(counts == 0) & domain] = np.nan
    return _value_panels(
        label, grid, (counts,), domain, (_eligible_scale(result),), ("Eligible events",), outline, study_area
    )


def _categorical_map(label, grid, codes, classes, name, outline, study_area) -> Figure:
    return _categorical_panels(label, grid, [codes], [classes], [name], outline, study_area)


def attribution_any_map(
    result: AttributionResult,
    key: tuple[str, str],
    target: float,
    grid: ProjectGrid,
    *,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Cells where at least one eligible CI event reaches the compound threshold."""
    project, family, _, _ = _family(result, key, target)
    label = f"{project} / {family} — {target:g}-year {COMPOUND_WORDING['any_title']}"
    codes = result.ci_product(family, target, variant_name("any_map", None, None))
    return _categorical_map(
        label, grid, codes, _mark_classes(threshold), COMPOUND_WORDING["any_legend"], outline, study_area
    )


def attribution_share_map(
    result: AttributionResult,
    key: tuple[str, str],
    target: float,
    grid: ProjectGrid,
    *,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Cells where enough eligible CI events reach the compound threshold."""
    project, family, _, _ = _family(result, key, target)
    label = f"{project} / {family} — {target:g}-year {COMPOUND_WORDING['share_title']}"
    codes = result.ci_product(family, target, variant_name("share_map", None, None))
    classes = _mark_classes(threshold)
    return _categorical_map(label, grid, codes, classes, COMPOUND_WORDING["share_label"], outline, study_area)


def attribution_driver_map(
    result: AttributionResult,
    key: tuple[str, str],
    target: float,
    grid: ProjectGrid,
    *,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The dominant driver class of every cell: pluvial only, coastal only, both or neither."""
    project, family, _, _ = _family(result, key, target)
    label = f"{project} / {family} — {target:g}-year driver classes"
    codes = result.ci_product(family, target, variant_name("driver_map", None, None))
    return _categorical_map(label, grid, codes, _driver_classes(threshold), "Driver", outline, study_area)


def attribution_network_point_map(
    result: AttributionResult,
    network: NetworkResult,
    key: tuple[str, str, str, str],
    target: float,
    grid: ProjectGrid,
    *,
    outline: BaseGeometry,
) -> Figure:
    """Three panels: the fractions of one network statistic at its elements, on the combined grid's extent."""
    project, family, kind, variable = key
    statistic = Statistic(kind, variable)
    try:
        attribution = result.network[family, statistic, target]
        ids = network.element_ids[project, family, kind]
    except KeyError:
        raise ValueError(f"No network attribution for {key!r} at {target:g} years") from None
    if attribution.fractions.shape[1] != len(ids):
        raise ValueError(f"{key!r}: {attribution.fractions.shape[1]} fractions for {len(ids)} elements")
    shapes = _Geometry(network.projects[project].geometry).for_elements(kind, ids)
    scales = _fraction_scales("continuous")
    label = f"{project} / {family} — {target:g}-year {variable}: pluvial, coastal and compound fractions"
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="compressed")
        fig.set_label(_label(label, grid))
        axes = map_axes(fig, grid, 3)
        eligible = attribution.reasons == 0
        for ax, name, values, scale in zip(axes, _SLOT_NAMES, attribution.fractions, scales, strict=True):
            panel_heading(ax, name)
            for code, (_, color) in _REASON_CLASSES.items():
                _draw(ax, kind, shapes, attribution.reasons == code, color=color)
            _draw(ax, kind, shapes, eligible & np.isfinite(values), values=values, cmap=scale.cmap, norm=scale.norm)
            draw_outline(ax, outline)
        # The pluvial and coastal panels share one bar; the zero-centred compound fraction has its own.
        for scale, served in ((scales[0], axes[:2]), (scales[2], axes[2:])):
            shared_colorbar(fig, served, mpl.cm.ScalarMappable(scale.norm, scale.cmap), scale.label, scale.extend)
        draw_scale_bar(axes[0])
        reasons = tuple(_REASON_CLASSES.values())
        seen = [code - 1 for code in _REASON_CLASSES if (attribution.reasons == code).any()]
        _legends(fig, axes, [reasons] * 3, [seen] * 3, skip_greys=False)
        return fig


def attribution_fraction_panel(
    result: AttributionResult,
    key: tuple[str, str],
    targets: Sequence[float],
    grid: ProjectGrid,
    *,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The pluvial and coastal driver figure (DR-47 (4)): a row per event, a column per driver, one bar for all of them.

    Rows are the ``targets`` (the 1-year and the 10-year event) and columns the pluvial, coastal and compound
    fractions of the X-year event, each panel headed by its driver. Every panel is on the one 0 to 1 scale, the
    bar labelled fraction of combined depth, with a negative value in the under-colour and a value above 1
    in the over-colour; the continuous compound panel is on that scale too.
    """
    _positive(threshold)
    scale = fraction_scale(rendering)
    planes, names = [], []
    for target in targets:
        project, family, data, domain = _family(result, key, target)
        planes.extend(data.point)
        names.extend(_SLOT_NAMES)
    label = f"{project} / {family} — fraction panel at {', '.join(f'{t:g}' for t in targets)} years ({rendering})"
    return _value_panels(
        label,
        grid,
        planes,
        domain,
        [scale] * len(planes),
        names,
        outline,
        study_area,
        rows=len(targets),
        row_labels=[f"{t:g}-year" for t in targets],
    )


# --- Q3 formulations (DR-28), from plain arrays ---------------------------------------------------------


def counterfactual_fraction_map(
    grid: ProjectGrid,
    pluvial_fraction: np.ndarray,
    coastal_fraction: np.ndarray,
    domain: np.ndarray,
    *,
    label: str,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Two panels, (C − K)/C and (C − P)/C, drawn as 1 − K/C and 1 − P/C from the retained fractions P/C and K/C.

    The transform is exact for a point value, a CI median and a spread statistic. The figure is titled as a
    simulated contrast, not as a forecast of an intervention.
    """
    _positive(threshold)
    planes = (1.0 - np.asarray(coastal_fraction), 1.0 - np.asarray(pluvial_fraction))
    scale = fraction_scale(rendering)
    return _value_panels(
        f"{label} — simulated contrasts, not forecasts of an intervention ({rendering})",
        grid,
        planes,
        domain,
        (scale, scale),
        ("Counterfactual (C − K)/C", "Counterfactual (C − P)/C"),
        outline,
        study_area,
    )


def depth_difference_map(
    grid: ProjectGrid,
    combined_depth: np.ndarray,
    fractions: Sequence[np.ndarray],
    domain: np.ndarray,
    *,
    label: str,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Three panels in metres, C − P, C − K and C − max(P, K): C times (1 − P/C), (1 − K/C) and the compound fraction.

    ``fractions`` are the pluvial, coastal and compound fractions of the X-year event.
    """
    pluvial, coastal, compound = (np.asarray(f) for f in fractions)
    _positive(threshold)
    planes = (combined_depth * (1.0 - pluvial), combined_depth * (1.0 - coastal), combined_depth * compound)
    scale = difference_scale(rendering, planes)
    return _value_panels(
        f"{label} — depth differences in metres ({rendering})",
        grid,
        planes,
        domain,
        (scale, scale, scale),
        _DEPTH_NAMES,
        outline,
        study_area,
    )


def _class_labels(names: Sequence[str], colors: Sequence[str], t: float, domain: np.ndarray, classes: np.ndarray):
    codes = np.where(domain, classes, len(names)).astype(np.uint8)
    labelled = [(name.format(t=f"{t:g}"), color) for name, color in zip(names, colors, strict=True)]
    return codes, [*labelled, (_OUTSIDE, NON_VALUE_COLORS[_OUTSIDE])]


def exceedance_class_map(
    grid: ProjectGrid,
    classes: np.ndarray,
    domain: np.ndarray,
    *,
    label: str,
    target: float,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Exceedance classes of T6 for an eligible event; a class absent from the array is absent from the legend."""
    codes, legend = _class_labels(_EXCEEDANCE_NAMES, _EXCEEDANCE_COLORS, threshold, domain, classes)
    return _categorical_panels(f"{label} — exceedance classes", grid, [codes], [legend], [""], outline, study_area)


def dominance_class_map(
    grid: ProjectGrid,
    classes: np.ndarray,
    domain: np.ndarray,
    *,
    label: str,
    target: float,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Dominance classes of T6: the largest of P/C, K/C and (C − max(P, K))/C names the class; an exact tie is a tie."""
    codes, legend = _class_labels(_DOMINANCE_NAMES, _DOMINANCE_COLORS, threshold, domain, classes)
    return _categorical_panels(f"{label} — dominance classes", grid, [codes], [legend], [""], outline, study_area)


def exceedance_share_map(
    grid: ProjectGrid,
    class_counts: Sequence[np.ndarray],
    eligible: Sequence[np.ndarray],
    thresholds: Sequence[float],
    domain: np.ndarray,
    *,
    label: str,
    target: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """One panel per flooding threshold of one exceedance class: its count over the eligible count of CI events."""
    shares = []
    for counts, total in zip(class_counts, eligible, strict=True):
        total = np.asarray(total, dtype=np.float64)
        shares.append(np.divide(counts, total, out=np.full(total.shape, np.nan), where=total > 0))
    scale = MapScale(mpl.colormaps["viridis"], Normalize(0, 1), "Share of eligible CI events")
    return _value_panels(
        f"{label} — share of eligible CI events",
        grid,
        shares,
        domain,
        [scale] * len(shares),
        [f"flooding threshold {t:g} m" for t in thresholds],
        outline,
        study_area,
    )


# --- sensitivity figures (T5, T21), from plain arrays ---------------------------------------------------

_MAP_CLASSES = {"any": _mark_classes, "share": _mark_classes, "driver": _driver_classes}
_MAP_NAMES = {
    "any": COMPOUND_WORDING["any_name"],
    "share": COMPOUND_WORDING["share_name"],
    "driver": "driver classes",
}


def sensitivity_figure(
    grid: ProjectGrid,
    maps: Sequence[np.ndarray],
    values: Sequence[float],
    *,
    parameter: str,
    map_kind: Literal["any", "share", "driver"],
    label: str,
    target: float,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Three panels, one per value of one parameter, the others and ``threshold`` at base (T21)."""
    classes = _MAP_CLASSES[map_kind](threshold)
    return _categorical_panels(
        f"{label} — {_MAP_NAMES[map_kind]}, sensitivity to {parameter}",
        grid,
        list(maps),
        [classes] * len(maps),
        [f"{plain_label(parameter)} = {value:g}" for value in values],
        outline,
        study_area,
    )


def t_scenario_figure(
    grid: ProjectGrid,
    arrays: Sequence[np.ndarray],
    thresholds: Sequence[float],
    *,
    map_kind: Literal["eligible", "any", "share", "driver"],
    domain: np.ndarray,
    label: str,
    target: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Three panels, one per flooding threshold t: the eligible count or a classification recomputed at t."""
    names = [f"flooding threshold {t:g} m" for t in thresholds]
    if map_kind == "eligible":
        top = max((int(np.max(a, initial=0)) for a in arrays), default=0) or 1
        scale = MapScale(mpl.colormaps["cividis"].copy(), Normalize(0, top), "Eligible CI events", "neither")
        counts = [np.where(np.asarray(a) == 0, np.nan, a).astype(np.float64) for a in arrays]
        return _value_panels(
            f"{label} — eligible CI events by flooding threshold",
            grid,
            counts,
            domain,
            [scale] * len(counts),
            names,
            outline,
            study_area,
        )
    return _categorical_panels(
        f"{label} — {_MAP_NAMES[map_kind]} by flooding threshold",
        grid,
        list(arrays),
        [_MAP_CLASSES[map_kind](t) for t in thresholds],
        names,
        outline,
        study_area,
    )


# --- negative compound flooding (DR-30), from plain arrays ----------------------------------------------


def negative_count_map(
    grid: ProjectGrid,
    counts: Sequence[np.ndarray],
    cutoffs: Sequence[float],
    domain: np.ndarray,
    *,
    label: str,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """One panel per cutoff: the events whose deficit max(P, K) − C exceeds it, on one scale; 0 is the exact count."""
    planes = [np.asarray(c, dtype=np.float64) for c in counts]
    limits = scale_range("negative compound events", planes)
    scale = MapScale(
        mpl.colormaps["magma_r"].copy(),
        Normalize(limits.low, limits.high),
        "Events with negative compound depth",
        limits.extend,
    )
    return _value_panels(
        f"{label} — events with negative compound flood depth",
        grid,
        planes,
        domain,
        [scale] * len(planes),
        [f"deficit above {c:g} m" if c else "deficit above 0 (exact)" for c in cutoffs],
        outline,
        study_area,
    )


# Each cutoff line differs in colour and in dash, so two cutoffs are told apart without the colour alone (G94).
CUTOFF_STYLES = (("black", "--"), ("#7b3294", ":"), ("#e66101", "-."), ("#008837", (0, (5, 1))))
EVENT_TYPE_WRAP = 14  # characters per line of an event type under its bars


def negative_deficit_histogram(counts: np.ndarray, cutoffs: Sequence[float], *, label: str) -> Figure:
    """The histogram of C − max(P, K) over negative cases on ``NEGATIVE_BINS`` fixed bins, the cutoffs marked."""
    counts = np.asarray(counts)
    if counts.shape != (NEGATIVE_BINS,):
        raise ValueError(f"The deficit histogram has {NEGATIVE_BINS} bins, got shape {counts.shape}")
    edges = np.linspace(*NEGATIVE_DEFICIT_RANGE, NEGATIVE_BINS + 1)
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(f"{label} — deficit C − max(P, K) of the negative compound cases")
        ax = fig.subplots()
        ax.stairs(counts, edges, fill=True, color="#b2182b")
        for cutoff, (color, style) in zip(cutoffs, CUTOFF_STYLES, strict=False):
            ax.axvline(-cutoff, color=color, linestyle=style, linewidth=2, label=f"cutoff {cutoff:g} m")
        # The deficit is skewed toward 0: show down to the deficit that 99.9 percent of the cases are above.
        low = -_view_limit(counts[::-1], -edges[::-1])
        ax.set(xlabel="C − max(P, K) (m)", ylabel="Cell-events", xlim=(low, 0.0))
        legend_above(ax)
        return fig


def negative_joint_histogram(counts: np.ndarray, *, label: str) -> Figure:
    """The two-dimensional histogram of C (rows) against max(P, K) (columns), with the 1:1 line.

    Cells below the line are the negative compound cases.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape != (NEGATIVE_BINS, NEGATIVE_BINS):
        raise ValueError(f"The joint histogram is {NEGATIVE_BINS} by {NEGATIVE_BINS}, got shape {counts.shape}")
    edges = np.linspace(*NEGATIVE_JOINT_RANGE, NEGATIVE_BINS + 1)
    positive = counts[counts > 0]
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(f"{label} — combined depth against the larger single-driver depth")
        ax = fig.subplots()
        norm = mpl.colors.LogNorm(positive.min(), positive.max()) if positive.size else Normalize(0, 1)
        mesh = ax.pcolormesh(edges, edges, np.ma.masked_where(counts <= 0, counts), cmap="magma_r", norm=norm)
        ax.plot(NEGATIVE_JOINT_RANGE, NEGATIVE_JOINT_RANGE, color="black", linewidth=1, label="1:1")
        # Both depths are skewed toward 0: one square window, up to the larger of the two 99.9th percentiles.
        top = max(_view_limit(counts.sum(axis=0), edges), _view_limit(counts.sum(axis=1), edges))
        ax.set(xlabel="max(P, K) (m)", ylabel="C (m)", aspect="equal", xlim=(0.0, top), ylim=(0.0, top))
        legend_above(ax)
        fig.colorbar(mesh, ax=ax, label="Cell-events", fraction=0.05, pad=0.02)
        return fig


def negative_summary_table(summary: Mapping[str, Mapping[str, int]], *, cutoff: float) -> pd.DataFrame:
    """The one summary table of at most 4 by 4 counting headers: families by cell-events, cells and events.

    ``summary`` maps a family to ``cell_events``, ``cells``, ``events`` at the exact count and the same names
    suffixed ``_cutoff`` at the base cutoff. Each entry reads "exact / at cutoff".
    """
    measures = {"cell_events": "cell-events", "cells": "cells", "events": "events"}
    if len(summary) > 3:
        raise ValueError(f"The summary table holds at most 3 families, got {len(summary)}")
    rows = {
        plain_label(family): {
            f"{title} (exact / deficit above {cutoff:g} m)": f"{counts[name]:,} / {counts[f'{name}_cutoff']:,}"
            for name, title in measures.items()
        }
        for family, counts in summary.items()
    }
    # The corner label is the columns' name: a named index would render a second header row in HTML.
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(columns="family")


def display_table(frame: pd.DataFrame) -> None:
    """Emit a frame as one text/html output in a notebook cell."""
    from IPython.display import display

    def heading(name):
        return plain_label(name) if isinstance(name, str) else name

    shown = frame.rename(columns=heading, index=heading).rename_axis(index=heading, columns=heading)
    display({"text/html": shown.to_html()}, raw=True)


# --- event-based and multi-event attribution and classification (DR-53 to DR-57), from plain arrays ----------

DEPTH_COLUMN = "Combined depth"  # the heading of the combined depth maps of the all-events figure
DEPTH_BAR_LABEL = "Peak flood depth (m)"
ZERO_LABEL = "0% attribution"  # the swatch at the head of the fraction colourbar: the gray a zero fraction is drawn in
# One colour per driver class, the same in every map of the groups; the greys of DR-47 (5) are added by position.
EVENT_CLASS_COLORS = {
    "pluvial": "#2c7fb8",
    "coastal": "#d95f0e",
    "compound": COMPOUND_COLOR,
    "both": "#7b3294",
    "tie": "#f7f7f7",
}
_NO_CLASS = "no class: combined depth below the threshold"
_EVENT_FOUR = (
    ("pluvial", EVENT_CLASS_COLORS["pluvial"]),
    ("coastal", EVENT_CLASS_COLORS["coastal"]),
    ("compound", EVENT_CLASS_COLORS["compound"]),
    ("each alone", EVENT_CLASS_COLORS["both"]),
)
_EVENT_THREE = _EVENT_FOUR[:3]
_EVENT_DOMINANCE = (*_EVENT_THREE, ("tie", EVENT_CLASS_COLORS["tie"]))
_POPULATION = (
    ("pluvial", EVENT_CLASS_COLORS["pluvial"]),
    ("coastal", EVENT_CLASS_COLORS["coastal"]),
    ("combined", EVENT_CLASS_COLORS["both"]),
)
# One entry per rule of products.EVENT_RULES: the rule's classes in code order and the panel header.
_RULE_PANELS = {
    "threshold-four": (_EVENT_FOUR, "Four classes (threshold)"),
    "threshold-three": (_EVENT_THREE, "Three classes (threshold)"),
    "dominance": (_EVENT_DOMINANCE, "Dominance"),
}
assert tuple(_RULE_PANELS) == EVENT_RULES


def _with_greys(codes: np.ndarray, classes: Sequence[tuple[str, str]], domain: np.ndarray):
    """The class array and its (label, colour) list with the light grey after the classes and the dark grey last.

    A cell outside ``domain`` takes the dark grey; the light grey is the class code just above the last class and
    is what the caller gives a cell with no class. Neither grey is listed in a legend.
    """
    codes = np.asarray(codes)
    if (too_high := codes[np.asarray(domain, dtype=bool)] > len(classes)).any():
        raise ValueError(
            f"Class code {int(codes[np.asarray(domain, dtype=bool)][too_high].max())} is above the "
            f"{len(classes)} classes and the no-class code {len(classes)} of this array"
        )
    codes = np.where(domain, codes, len(classes) + 1).astype(np.uint8)
    return codes, [*classes, (_NO_CLASS, GREY_NO_VALUE), (_OUTSIDE, GREY_OUTSIDE)]


def event_fraction_map(
    grid: ProjectGrid,
    fractions: Sequence[np.ndarray],
    domain: np.ndarray,
    *,
    label: str,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Three panels, P/C, K/C and (C − max(P, K))/C, of one event or of one population's summed depths (DR-54, DR-55).

    ``fractions`` are the pluvial, coastal and compound planes, NaN where the combined depth is below the
    flooding threshold (light grey); ``label`` names the event or the population and its method.
    """
    _positive(threshold)
    return _value_panels(
        f"{label} — pluvial, coastal and compound fractions ({rendering})",
        grid,
        tuple(np.asarray(f) for f in fractions),
        domain,
        _fraction_scales(rendering),
        _SLOT_NAMES,
        outline,
        study_area,
    )


SWATCH_WIDTH_PX, SWATCH_GAP_PX = 36, 6  # px: the zero swatch's width, and its distance from the colourbar
BAR_PAD = 0.025  # a colourbar's distance from what lies above it, as a share of the grid's height (shared_colorbar: 0.02)


def _zero_swatch(fig: Figure, bar) -> None:
    """The gray swatch labelled "0% attribution" at the left end of the fraction colourbar ``bar``, its first entry.

    It is the gray of the maps' no-value cells (``GREY_NO_VALUE``), in which a fraction of exactly zero is drawn, one box
    of the bar's height; the label stands to its left, clear of the bar's tick labels below.
    """
    swatch = fig.add_axes((0, 0, 0.01, 0.01), label=f"{ZERO_LABEL} swatch")
    swatch.set_facecolor(GREY_NO_VALUE)
    swatch.set_xticks([])
    swatch.set_yticks([])
    for spine in swatch.spines.values():
        spine.set_linewidth(bar.outline.get_linewidth())

    def seat(_ax, _renderer):
        box = bar.ax.get_position()
        gap, width = SWATCH_GAP_PX / fig.bbox.width, SWATCH_WIDTH_PX / fig.bbox.width
        return Bbox.from_extents(box.x0 - gap - width, box.y0, box.x0 - gap, box.y1)

    swatch.set_axes_locator(seat)
    swatch.annotate(
        ZERO_LABEL, xy=(0, 0.5), xycoords="axes fraction", xytext=(-SWATCH_GAP_PX * 72 / fig.dpi, 0),
        textcoords="offset points", ha="right", va="center", fontsize=TEXT_SIZE,
    )


def all_events_fraction_map(
    grid: ProjectGrid,
    fractions_by_event: Sequence[Sequence[np.ndarray]],
    domain: np.ndarray,
    *,
    combined_peak_depths: Sequence[np.ndarray],
    event_labels: Sequence[str],
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
    driver: Literal["pluvial", "coastal", "compound"],
) -> Figure:
    """The six named events of the coupled model: the combined peak depth and one driver's fraction of each.

    The one layout is two rows by six event columns, the widest panels a 16:9 slide allows (DR-10): the first row is
    the combined peak depth (``combined_peak_depths``, one plane per event: the combined run's per-cell peak depth,
    the plane the fractions divide by) and the second is the fraction of ``driver``, one of ``DRIVERS``. Each driver
    has its own figure. Event labels are in notebook comparison order; ``fractions_by_event`` holds the three
    fractions of each event in pluvial, coastal, compound order, as in :func:`event_fraction_map`. All six depth
    maps share one colour range, the pooled 99th percentile of the
    events' flooded cells (``scale_range``, the rule of the depth players), so the colours compare between events;
    a deeper cell takes the top colour. Its colourbar, "Peak flood depth (m)", lies above the fraction colourbar.

    A fraction of exactly zero is not colored: it is drawn in the no-value gray (a NaN fraction already is), and the
    fraction colourbar starts with a swatch of that gray labelled "0% attribution".
    """
    _positive(threshold)
    if (
        len(fractions_by_event) != 6 or len(event_labels) != 6 or len(combined_peak_depths) != 6
        or any(len(row) != 3 for row in fractions_by_event)
    ):
        raise ValueError(
            "The all-events figure needs six named events with a combined peak depth and three fractions each"
        )
    if driver not in DRIVERS:
        raise ValueError(f"Unknown all-events driver: {driver!r}: one of {', '.join(DRIVERS)}")
    inside = np.asarray(domain, dtype=bool) & study_mask(grid, study_area)
    with np.errstate(invalid="ignore"):
        depths = [
            np.ma.masked_where(~(inside & np.isfinite(plane) & (plane >= threshold)), np.asarray(plane))
            for plane in combined_peak_depths
        ]
    limits = scale_range("depth", depths, floor=threshold, default=threshold)
    # No panel draws its own colourbar: the two are placed together below, once the figure has its final size.
    depth_scale = MapScale(mpl.colormaps["Blues"], Normalize(limits.low, limits.high), None, limits.extend)
    fraction = fraction_scale("binned")
    fraction_bar = ("Fraction of combined depth (unitless)", fraction.extend, fraction.ticks or None)
    fraction = fraction._replace(label=None)
    # A fraction of exactly zero is not colored: it is the in-domain no-value gray (a NaN fraction already is).
    nonzero = [[np.ma.masked_where(np.asarray(plane) == 0, plane) for plane in row] for row in fractions_by_event]
    chosen = DRIVERS.index(driver)
    planes = [*depths, *(row[chosen] for row in nonzero)]
    scales = [depth_scale] * 6 + [fraction] * 6
    row_labels, column_labels = (DEPTH_COLUMN, driver.capitalize()), event_labels
    fig = map_panels(
        _label("Coupled model — combined depth and fractions of the six named events", grid),
        grid,
        [np.ma.masked_where(~inside, values) for values in planes],
        [""] * len(planes),
        scales,
        outline=outline,
        study_area=inside,
        rows=len(row_labels),
    )
    fig.set_size_inches(10.9, 6.4)
    # Narrow gutters leave more of the full-panel slide height to the maps, without distorting their aspect.
    # A colourbar label drawn after the layout pass does not push the Easting name down, so the bottom keeps a margin.
    fig.get_layout_engine().set(h_pad=0.015, hspace=0.005, w_pad=0.045, wspace=0.005, rect=(0, 0.0105, 1, 0.9895))
    columns = len(column_labels)
    axes = fig.axes[: len(planes)]
    # The two colourbars, each as wide as the maps allow, one under the other below every map: a bar serving only a
    # column or the bottom row of the grid would be narrower than its own labels.
    label, extend, ticks = fraction_bar
    fraction_panel = next(ax for ax in axes if ax.collections[0].norm is fraction.norm)
    fraction_colorbar = shared_colorbar(fig, axes, fraction_panel.collections[0], label, extend, ticks=ticks)
    # The second bar lands above the first.
    depth_colorbar = shared_colorbar(fig, axes, axes[0].collections[0], DEPTH_BAR_LABEL, depth_scale.extend)
    # The layout leaves under 8 px between a bar's label and the bar below it; the bars' pad grows to clear that.
    for bar in (depth_colorbar, fraction_colorbar):
        bar.ax._colorbar_info["pad"] = BAR_PAD
    _zero_swatch(fig, fraction_colorbar)
    for row, label in enumerate(row_labels):
        ax = axes[row * columns]
        # Turned up the page, a row's name takes 20 px of the width its six panels need, not 70.
        ax.text(-0.04, 0.5, label, transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=TEXT_SIZE)
    headings = []
    for ax, label in zip(axes[:columns], column_labels, strict=True):
        headings.append(panel_heading(ax, fill(label, 10)))
    # The scale-bar strip leaves a panel narrower than its heading ('Compound'); the columns spread until no two touch.
    space_column_headings(fig, headings)
    return fig


def _rule_panel(codes: np.ndarray, rule: str, domain: np.ndarray):
    """The class array, its (label, colour) list and its header for one event rule, refused if the rule is unknown."""
    if rule not in _RULE_PANELS:
        raise ValueError(f"Unknown event rule {rule!r}: one of {', '.join(EVENT_RULES)}")
    classes, header = _RULE_PANELS[rule]
    return (*_with_greys(codes, classes, domain), header)


def event_class_map(
    grid: ProjectGrid,
    codes: np.ndarray,
    rule: str,
    domain: np.ndarray,
    *,
    label: str,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """One event's class map under one rule of ``products.EVENT_RULES`` (DR-54), one panel with its classes and legend.

    ``codes`` are ``attribution.event_classes``' uint8 codes of the rule: pluvial 0, coastal 1, compound 2 and, for
    threshold-four, each alone 3 and, for dominance, tie 3; the code just above the last class is a cell with no
    class (combined depth below the threshold), drawn light grey. A code above that is refused. A cell outside
    ``domain`` is dark grey. Neither grey has a legend entry.
    """
    _positive(threshold)
    array, classes, header = _rule_panel(codes, rule, domain)
    return _categorical_panels(
        f"{label} — driver classes, {header}", grid, [array], [classes], [""], outline, study_area
    )


def event_class_maps(
    grid: ProjectGrid,
    four: np.ndarray,
    three: np.ndarray,
    dominance: np.ndarray,
    domain: np.ndarray,
    *,
    label: str,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The three class maps of one event (DR-54), one panel per rule of ``products.EVENT_RULES``.

    Each panel has the classes, the legend entries and the greys of the same rule in ``event_class_map``.
    """
    _positive(threshold)
    panels = [
        _rule_panel(codes, rule, domain) for rule, codes in zip(EVENT_RULES, (four, three, dominance), strict=True)
    ]
    return _categorical_panels(
        f"{label} — driver classes",
        grid,
        [array for array, _, _ in panels],
        [classes for _, classes, _ in panels],
        [header for _, _, header in panels],
        outline,
        study_area,
    )


def multi_event_class_map(
    grid: ProjectGrid,
    classes: Sequence[np.ndarray],
    rule_names: Sequence[str],
    domain: np.ndarray,
    *,
    label: str,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The developer's classification of a cell's population under each event rule, one panel per rule (DR-55).

    Codes: pluvial 0 when every flooded event of the population takes pluvial, coastal 1 likewise, combined 2
    when the population holds both or any compound, each-alone or tie event; 3 is a cell with no flooded event
    (light grey). A cell outside ``domain`` is dark grey. Neither grey has a legend entry.
    """
    _positive(threshold)
    panels = [_with_greys(codes, _POPULATION, domain) for codes in classes]
    return _categorical_panels(
        f"{label} — population classification",
        grid,
        [codes for codes, _ in panels],
        [legend for _, legend in panels],
        list(rule_names),
        outline,
        study_area,
    )


def multi_event_share_class_map(
    grid: ProjectGrid,
    shares: np.ndarray,
    domain: np.ndarray,
    *,
    label: str,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The dominance share class: the class most flooded events of the cell's population take (DR-55).

    Codes: pluvial 0, coastal 1, compound 2, tie 3 (its own class); 4 is a cell with no flooded event (light grey).
    """
    _positive(threshold)
    codes, legend = _with_greys(shares, _EVENT_DOMINANCE, domain)
    return _categorical_panels(f"{label} — dominance share class", grid, [codes], [legend], [""], outline, study_area)


class EventScale(NamedTuple):
    """The colour mapping of the event-id map: its scale, the events' bar order, and the labelled ticks."""

    scale: MapScale
    order: np.ndarray  # order[k] is the index into the caller's events of the event at bar position k
    position: np.ndarray  # position[i] is the bar position of the caller's event i
    ticks: tuple[int, ...]  # bar positions of the labelled ticks, ascending
    tick_labels: tuple[str, ...]


def event_keys(event_ids: Sequence[str], event_start: Sequence, named: Mapping[str, str]) -> dict[str, int]:
    """The key 1, 2, ... of each named event id in order of ``event_start``, earliest first (DR-56)."""
    ids = list(event_ids)
    if len(event_start) != len(ids):
        raise ValueError(f"{len(ids)} event ids and {len(event_start)} start times: supply one start time per event")
    if unknown := sorted(set(named) - set(ids)):
        raise ValueError(f"Named events not in the event ids: {unknown}")
    starts = pd.to_datetime(pd.Series(list(event_start)))
    by_date = sorted(named, key=lambda event: (starts.iloc[ids.index(event)], ids.index(event)))
    return {event: key for key, event in enumerate(by_date, start=1)}


def event_colour_scale(
    event_ids: Sequence[str],
    event_start: Sequence,
    named: Mapping[str, str],
) -> EventScale:
    """One jet colour per event id, the events along the bar by ``event_start``, earliest first (DR-56).

    ``event_ids`` and ``event_start`` are in the caller's order (the bundle's events.csv) and ``named`` maps the
    event id of each named event to its name. The scale is matplotlib's jet sampled at the event count as a
    ListedColormap with one boundary per event, so an event keeps its colour in every panel. The ticks are the
    named events, labelled with their keys 1 to 6 in date order (``event_keys``), and the first and last event,
    labelled with their dates.
    """
    n = len(event_ids)
    if n == 0 or len(event_start) != n:
        raise ValueError(f"{n} event ids and {len(event_start)} start times: supply one start time per event")
    if unknown := sorted(set(named) - set(event_ids)):
        raise ValueError(f"Named events not in the event ids: {unknown}")
    starts = pd.to_datetime(pd.Series(list(event_start)))
    order = np.asarray(starts.argsort(kind="stable"))
    position = np.empty(n, dtype=np.intp)
    position[order] = np.arange(n)
    cmap = mpl.colors.ListedColormap(mpl.colormaps["jet"](np.linspace(0, 1, n)))
    norm = mpl.colors.BoundaryNorm(np.arange(n + 1) - 0.5, n)
    # The named events are labelled on the bar by the keys 1 to 6 in date order (their names overlap, DR-56).
    keys = event_keys(event_ids, event_start, named)
    labels = {int(position[list(event_ids).index(event)]): str(key) for event, key in keys.items()}
    for end in (0, n - 1):
        labels.setdefault(end, starts.iloc[order[end]].strftime("%Y-%m-%d"))
    ticks = tuple(sorted(labels))
    scale = MapScale(cmap, norm, "Event, earliest to latest", "neither", ticks)
    return EventScale(scale, order, position, ticks, tuple(labels[t] for t in ticks))


def event_id_map(
    grid: ProjectGrid,
    cell_events: Sequence[np.ndarray],
    targets: Sequence[float],
    event_ids: Sequence[str],
    event_start: Sequence,
    named: Mapping[str, str],
    domain: np.ndarray,
    *,
    label: str,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Every flooded cell coloured by its X-year event, one panel per target on one event scale (DR-56).

    ``cell_events`` holds a (y, x) array per target of the index into ``event_ids`` of the cell's X-year event
    (hazard.event_index), negative where the cell is not flooded at the threshold (light grey). The one bar is
    ordered by ``event_start`` and labelled at the named events and the first and last event.
    """
    _positive(threshold)
    if len(cell_events) != len(targets):
        raise ValueError(f"{len(cell_events)} event planes for {len(targets)} targets")
    events = event_colour_scale(event_ids, event_start, named)
    planes = []
    for plane in cell_events:
        index = np.asarray(plane)
        if index.size and index.max() >= len(event_ids):
            raise ValueError(f"Event index {int(index.max())} beyond the {len(event_ids)} event ids")
        planes.append(np.where(index >= 0, events.position[np.clip(index, 0, None)], np.nan).astype(np.float64))

    def decorate(fig: Figure, axes: Sequence) -> None:
        bar = fig.axes[-1]
        bar.set_xticks(list(events.ticks))
        bar.set_xticklabels(list(events.tick_labels), fontsize=TEXT_SIZE)
        # Neighbouring events are a few pixels apart on the bar, so the labels alternate over two rows.
        for row, tick in enumerate(bar.xaxis.get_major_ticks()):
            tick.set_pad(2 + 1.4 * TEXT_SIZE * (row % 2))  # a row is one text height apart, so the rows never touch

    inside = np.asarray(domain, dtype=bool) & study_mask(grid, study_area)
    return map_panels(
        _label(f"{label} — event of the X-year depth", grid),
        grid,
        [np.ma.masked_where(~inside, plane) for plane in planes],
        [f"{t:g}-year" for t in targets],
        [events.scale] * len(planes),
        outline=outline,
        study_area=inside,
        decorate=decorate,
    )


def event_lookup_table(
    event_ids: Sequence[str],
    event_start: Sequence,
    event_types: Sequence[str],
    named: Mapping[str, str],
) -> pd.DataFrame:
    """The lookup table of the event map for the markdown above it.

    Columns: position on the bar, key (the 1 to 6 the bar shows at a named event, blank elsewhere), event (the plain
    display id, ``Year 2, combined 1``; the data id stays in ``event_ids``), start date, event type and name.
    """
    events = event_colour_scale(event_ids, event_start, named)
    keys = event_keys(event_ids, event_start, named)
    starts = pd.to_datetime(pd.Series(list(event_start)))
    rows = [
        {
            "position": position + 1,
            "key": str(keys.get(event_ids[index], "")),
            "event": plain_event_id(event_ids[index]),
            "event_start": starts.iloc[index].strftime("%Y-%m-%d"),
            "event_type": event_type_label(event_types[index]),
            "name": named.get(event_ids[index], ""),
        }
        for position, index in enumerate(events.order)
    ]
    return pd.DataFrame(rows)


def unique_event_count_map(
    grid: ProjectGrid,
    counts: Sequence[np.ndarray],
    targets: Sequence[float],
    domain: np.ndarray,
    *,
    label: str,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The number of unique events within each cell's confidence interval, one panel per target (DR-56).

    Continuous on T57's rule: from zero to the 99th percentile of the counts pooled over the panels, the bar
    extended where a count exceeds it. A cell with no event is light grey.
    """
    if len(counts) != len(targets):
        raise ValueError(f"{len(counts)} count planes for {len(targets)} targets")
    planes = [np.where(np.asarray(c) > 0, np.asarray(c), np.nan).astype(np.float64) for c in counts]
    limits = scale_range("unique events", planes, default=1.0)
    scale = MapScale(
        mpl.colormaps["viridis"], Normalize(limits.low, limits.high), "Unique events in the interval", limits.extend
    )
    return _value_panels(
        f"{label} — unique events within the confidence interval",
        grid,
        planes,
        domain,
        [scale] * len(planes),
        [f"{t:g}-year" for t in targets],
        outline,
        study_area,
    )


_DEEPER = (
    ("pluvial-only run deeper", EVENT_CLASS_COLORS["pluvial"]),
    ("coastal-only run deeper", EVENT_CLASS_COLORS["coastal"]),
    ("both single-driver runs deeper", EVENT_CLASS_COLORS["both"]),
)


def negative_event_map(
    grid: ProjectGrid,
    deeper: np.ndarray,
    domain: np.ndarray,
    *,
    label: str,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The negative cells of one event (C < max(P, K), C at or above the threshold), by the deeper run (DR-57).

    ``deeper`` codes: pluvial-only run deeper 0, coastal-only 1, both 2; 3 is a cell that is not negative
    (light grey). A cell outside ``domain`` is dark grey. Neither grey has a legend entry.
    """
    codes, legend = _with_greys(deeper, _DEEPER, domain)
    return _categorical_panels(
        f"{label} — negative compound cells by the deeper single-driver run",
        grid,
        [codes],
        [legend],
        [""],
        outline,
        study_area,
    )


def deeper_count_map(
    grid: ProjectGrid,
    pluvial_deeper: np.ndarray,
    coastal_deeper: np.ndarray,
    domain: np.ndarray,
    *,
    label: str,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The cell-events where a single-driver run is deeper than the combined run, two panels on one count scale (DR-57).

    The panels are the pluvial-only run deeper and the coastal-only run deeper, one bar by T57's rule: from zero
    to the 99th percentile of the counts pooled over both panels, extended where a count exceeds it. A cell with
    no such event is light grey and a cell outside ``domain`` or the study area dark grey.
    """
    inside = np.asarray(domain, dtype=bool) & study_mask(grid, study_area)
    planes = [
        np.where((np.asarray(counts) > 0) & inside, np.asarray(counts), np.nan).astype(np.float64)
        for counts in (pluvial_deeper, coastal_deeper)
    ]
    limits = scale_range("deeper-run cell-events", planes, default=1.0)
    scale = MapScale(
        mpl.colormaps["magma_r"].copy(),
        Normalize(limits.low, limits.high),
        "Cell-events where the single-driver run is deeper",
        limits.extend,
    )
    return _value_panels(
        f"{label} — negative compound cell-events by the deeper single-driver run",
        grid,
        planes,
        domain,
        [scale, scale],
        ["Pluvial-only run deeper", "Coastal-only run deeper"],
        outline,
        study_area,
    )


def negative_by_event_type_figure(
    event_types: Sequence[str],
    pluvial_deeper: Sequence[int],
    coastal_deeper: Sequence[int],
    flooded: Sequence[int],
    *,
    label: str,
) -> Figure:
    """Negative cell-events by event type and deeper run, one bar each, with the share of the flooded cell-events.

    The three sequences hold, per event type, the cell-events where the pluvial-only run is deeper, where the
    coastal-only run is deeper, and the flooded cell-events; each bar is annotated with its share of the latter.
    """
    n = len(event_types)
    if not (len(pluvial_deeper) == len(coastal_deeper) == len(flooded) == n) or n == 0:
        raise ValueError("Supply one count of each kind for every event type")
    x = np.arange(n)
    width = 0.38
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(f"{label} — negative cell-events by event type and deeper run")
        ax = fig.subplots()
        groups = []
        for offset, counts, name, color in (
            (-width / 2, pluvial_deeper, "pluvial-only run deeper", EVENT_CLASS_COLORS["pluvial"]),
            (width / 2, coastal_deeper, "coastal-only run deeper", EVENT_CLASS_COLORS["coastal"]),
        ):
            groups.append(ax.bar(x + offset, counts, width, color=color, label=name))
        # The shares are annotated event type by event type, the pluvial-deeper bar before the coastal-deeper one.
        for position, total in enumerate(flooded):
            for bars, counts in zip(groups, (pluvial_deeper, coastal_deeper), strict=True):
                bar = bars[position]
                share = f"{float(f'{100 * counts[position] / total:.2g}'):g} %" if total else "no flooded cell-event"
                ax.annotate(
                    share, (bar.get_x() + width / 2, bar.get_height()), ha="center", va="bottom", fontsize=TEXT_SIZE
                )
        ax.set(
            xticks=x,
            xticklabels=[fill(event_type_label(name), EVENT_TYPE_WRAP) for name in event_types],
            ylabel="Negative cell-events",
        )
        legend_above(ax)
        return fig
