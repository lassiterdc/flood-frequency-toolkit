import re
from base64 import b64decode
from dataclasses import replace
from struct import unpack
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, QuadMesh
from matplotlib.colors import BoundaryNorm, to_hex, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.text import Text
from shapely import box

from fast_track_eda.attribution import NetworkAttribution
from fast_track_eda.figures import (
    FRACTION_EDGES,
    FRACTION_OVER_COLOR,
    FRACTION_UNDER_COLOR,
    display_figure,
    fraction_scale,
)
from fast_track_eda.figures_attribution import (
    NEGATIVE_BINS,
    NON_VALUE_COLORS,
    all_events_fraction_map,
    attribution_any_map,
    attribution_driver_map,
    attribution_eligible_map,
    attribution_fraction_panel,
    attribution_median_map,
    attribution_network_point_map,
    attribution_point_map,
    attribution_share_map,
    attribution_spread_map,
    counterfactual_fraction_map,
    deeper_count_map,
    depth_difference_map,
    display_table,
    dominance_class_map,
    event_class_map,
    event_class_maps,
    event_colour_scale,
    event_fraction_map,
    event_id_map,
    event_keys,
    event_lookup_table,
    exceedance_class_map,
    exceedance_share_map,
    multi_event_class_map,
    multi_event_share_class_map,
    negative_by_event_type_figure,
    negative_count_map,
    negative_deficit_histogram,
    negative_event_map,
    negative_joint_histogram,
    negative_summary_table,
    no_value_label,
    sensitivity_figure,
    t_scenario_figure,
    unique_event_count_map,
)
from fast_track_eda.hazard import FamilyHazard, HazardResult, ProjectGrid
from fast_track_eda.products import DRIVERS, variant_name

from . import captions
from .test_attribution import CRS, EVENT_IDS, EVENT_YEARS, SENSITIVITY, _run, _three
from .test_attribution import _planes as _depths
from .test_network_figures import LINK, TIGHT, synthetic_network

PROJECT = "combined"
FAMILIES = ("tritonswmm", "triton_only")
TARGETS = (1, 10)
YEARS = tuple(range(2001, 2019))
GRID = ProjectGrid(
    np.array(["one"]), YEARS, np.array([0.0, 10.0, 20.0, 30.0]), np.array([10.0, 0.0]), "EPSG:26918", "d"
)
NAN = np.nan


def _planes(pluvial, coastal, compound):
    return np.stack([np.asarray(plane, dtype=np.float32) for plane in (pluvial, coastal, compound)])


X4 = (100.0, 103.5, 107.0, 110.5)
Y2 = (207.0, 203.5)
CI_TARGET = 1.0  # the only CI target of the run; the 10-year products are point products
ELIGIBLE = variant_name("eligible", "flooding_threshold_m", SENSITIVITY.flooding_threshold_m)


def _run_two_families(tmp_path):
    """A real run_attribution result on a 2 by 4 grid: both families, hazard targets 1 and 10, CI at 1 only."""

    def cells(value):
        columns = {(row, column): [value] * len(EVENT_IDS) for row in range(2) for column in range(4)}
        return {family: _depths(columns, ny=2, nx=4) for family in FAMILIES}

    configs = _three(tmp_path, cells(2.0), cells(1.0), cells(1.0), y=Y2, x=X4)
    shape = (len(TARGETS), 2, 4)
    zeros = np.zeros(shape, dtype=np.float32)
    members = np.packbits(np.ones((*shape, len(EVENT_IDS)), dtype=bool), axis=-1)
    grid = ProjectGrid(np.asarray(EVENT_IDS), EVENT_YEARS, np.asarray(X4), np.asarray(Y2), CRS, "0" * 64)
    hazards = {
        (PROJECT, family): FamilyHazard(
            zeros, zeros.copy(), zeros.copy(), np.zeros(shape, dtype=np.int64), members.copy()
        )
        for family in FAMILIES
    }
    hazard = HazardResult(TARGETS, 0, 1, 0.9, {PROJECT: grid}, hazards, {})
    return _run(configs, hazard, ci_targets=(CI_TARGET,))


def _family(scale, entry):
    """One family on a 2 by 4 grid: the last column is outside the domain, one cell has no eligible event.

    ``entry`` is the CI-target FamilyAttribution of a real run; its arrays are replaced by hand-set ones of the
    same shape and dtype, the T27 variants the maps read included, so the structure stays the producer's.
    """
    domain = np.array([[True, True, True, False], [True, True, True, False]])
    median = _planes(
        [[0.5, 0.5, NAN, NAN], [0.5, 0.5, 0.5, NAN]],
        [[0.5, 0.5, NAN, NAN], [0.5, 0.5, 0.5, NAN]],
        [[0.2, 0.2, NAN, NAN], [0.2, 0.2, 0.2, NAN]],
    )
    eligible = np.array([[3, 3, 0, 0], [3, 3, 3, 0]], dtype=np.uint8) * np.uint8(scale)
    any_map = np.array([[1, 0, 2, 3], [0, 0, 1, 3]], dtype=np.uint8)
    share_map = np.array([[1, 0, 2, 3], [0, 0, 1, 3]], dtype=np.uint8)
    driver_map = np.array([[1, 2, 4, 5], [3, 0, 1, 5]], dtype=np.uint8)
    return domain, replace(
        entry,
        median=median,
        spread=median * scale,
        point=_planes(
            [[0.5, 2.5, NAN, NAN], [1.0, 0.25, 0.75, NAN]],
            [[0.5, -0.5, NAN, NAN], [0.0, 0.75, 0.25, NAN]],
            [[0.0, -0.25, NAN, NAN], [0.0, 0.0, 0.0, NAN]],
        ),
        eligible=eligible,
        any_map=any_map,
        share_map=share_map,
        driver_map=driver_map,
        variants=entry.variants
        | {"any_map": any_map, "share_map": share_map, "driver_map": driver_map, ELIGIBLE: eligible},
    )


@pytest.fixture
def result(tmp_path):
    run = _run_two_families(tmp_path)
    families, domains = dict(run.families), {}
    for scale, family in enumerate(FAMILIES, start=1):
        domains[family], ci = _family(scale, run.families[family, CI_TARGET])
        families[family, CI_TARGET] = ci
        families[family, 10] = replace(run.families[family, 10], point=ci.point)
    return replace(run, families=families, domains=domains)


THRESHOLD = 0.01
OUTLINE = box(-5, -5, 35, 15)
STUDY = np.ones((2, 4), dtype=bool)
KEYWORDS = {"threshold": THRESHOLD, "outline": OUTLINE, "study_area": STUDY}
RENDERINGS = ("binned", "continuous")
LIGHT_GREY, DARK_GREY = "#bdbdbd", "#4d4d4d"


def _panel_axes(fig):
    return [ax for ax in fig.axes if ax.get_xlabel() == "Easting"]


def _meshes(fig):
    """The value mesh of every map panel: the first mesh each panel axis draws."""
    return [next(c for c in ax.collections if isinstance(c, QuadMesh)) for ax in _panel_axes(fig)]


def _grey_layers(ax):
    """The grey layers of a panel as {colour: cells painted}: the single-colour meshes that follow the value mesh."""
    layers = {}
    for layer in [c for c in ax.collections if isinstance(c, QuadMesh)][1:]:
        if layer.cmap.N == 1:
            layers[to_hex(layer.cmap(0.5))] = ~np.ma.getmaskarray(layer.get_array()).reshape(2, 4)
    return layers


def _bars(fig):
    return [ax for ax in fig.axes if ax not in _panel_axes(fig)]


def _bar_label(bar):
    """The colour-bar name on one line: a name wider than a narrow bar is wrapped at its spaces."""
    return " ".join((bar.get_xlabel() or bar.get_ylabel()).split())


def _legend_colors(fig):
    legend = fig.legends[0]
    return {
        text.get_text(): patch.get_facecolor()
        for text, patch in zip(legend.get_texts(), legend.get_patches(), strict=True)
    }


def _texts(fig):
    return [text.get_text() for text in fig.findobj(Text)]


def _outline_lines(fig):
    return [
        [c for c in ax.collections if isinstance(c, LineCollection) and c.get_label().startswith("_")]
        for ax in _panel_axes(fig)
    ]


def _listed_colors(fig):
    """Every colour a legend of the figure or of one of its panels lists."""
    legends = [*fig.legends, *(ax.get_legend() for ax in fig.axes if ax.get_legend())]
    return {to_hex(patch.get_facecolor()) for legend in legends for patch in legend.get_patches()}


def assert_greys_unlisted(fig):
    assert not {LIGHT_GREY, DARK_GREY} & _listed_colors(fig), "a legend lists a grey class"


@pytest.mark.parametrize("rendering", RENDERINGS)
def test_like_products_share_one_scale_and_a_colourbar_per_scale(result, rendering):
    figures = [
        attribution_point_map(result, (PROJECT, FAMILIES[0]), 10, GRID, rendering=rendering, **KEYWORDS),
        attribution_point_map(result, (PROJECT, FAMILIES[1]), 1, GRID, rendering=rendering, **KEYWORDS),
    ]

    def scale(mesh):
        bounds = getattr(mesh.norm, "boundaries", None)
        return (mesh.norm.vmin, mesh.norm.vmax, None if bounds is None else tuple(bounds), mesh.cmap.name)

    scales = [[scale(mesh) for mesh in _meshes(fig)] for fig in figures]
    assert scales[0] == scales[1]
    assert len(scales[0]) == 3
    for fig in figures:
        assert not fig.legends  # the only classes without a value are the greys, which have no entry
        # One bar per scale: the binned bins are the same for all three fractions; the continuous compound
        # fraction is zero-centred and has its own.
        expected = (
            ["Fraction of combined depth"]
            if rendering == "binned"
            else ["Compound fraction", "Fraction of combined depth"]
        )
        assert sorted(_bar_label(bar) for bar in _bars(fig)) == expected
        FigureCanvasAgg(fig).draw()
        left = min(ax.get_position().x0 for ax in _panel_axes(fig))
        right = max(ax.get_position().x1 for ax in _panel_axes(fig))
        for bar in _bars(fig):
            assert bar.get_position().width <= right - left + 1e-9
    # The spread scale is read from the whole result, so both families use the largest spread of either.
    limits = {
        (mesh.norm.vmin, mesh.norm.vmax)
        for family in FAMILIES
        for mesh in _meshes(attribution_spread_map(result, (PROJECT, family), CI_TARGET, GRID, **KEYWORDS))
    }
    assert len(limits) == 1
    assert next(iter(limits)) == (0, pytest.approx(1.0))
    assert len(_bars(attribution_spread_map(result, (PROJECT, FAMILIES[0]), CI_TARGET, GRID, **KEYWORDS))) == 1


def test_the_binned_fractions_use_the_six_fixed_bins_and_the_continuous_compound_is_zero_centred(result):
    key = (PROJECT, FAMILIES[0])
    for build, target in ((attribution_point_map, 10), (attribution_median_map, CI_TARGET)):
        binned = _meshes(build(result, key, target, GRID, rendering="binned", **KEYWORDS))
        for mesh in binned:
            assert isinstance(mesh.norm, BoundaryNorm)
            assert tuple(mesh.norm.boundaries) == FRACTION_EDGES
            assert mesh.cmap.N == len(FRACTION_EDGES) + 1
        compound = _meshes(build(result, key, target, GRID, rendering="continuous", **KEYWORDS))[2]
        assert compound.norm.vmin == -compound.norm.vmax
        assert compound.norm(0.0) == pytest.approx(0.5)
        assert compound.cmap.name == "RdBu_r"


@pytest.mark.parametrize("rendering", RENDERINGS)
def test_a_fraction_above_one_is_drawn_as_computed(result, rendering):
    pluvial = _meshes(attribution_point_map(result, (PROJECT, FAMILIES[0]), 10, GRID, rendering=rendering, **KEYWORDS))[
        0
    ]
    assert float(np.nanmax(np.ma.getdata(pluvial.get_array()))) == 2.5
    assert pluvial.cmap(pluvial.norm(2.5)) == to_rgba("#b2182b")
    assert pluvial.cmap(pluvial.norm(2.5)) != pluvial.cmap(pluvial.norm(1.0))
    assert pluvial.cmap(pluvial.norm(-0.5)) == to_rgba("#fdb863")
    if rendering == "binned":
        # A fraction of exactly 1 (pluvial equal to the combined depth) is in "0.75 to 1", exactly 0 in "0 to 0.25".
        assert (pluvial.norm(0.0), pluvial.norm(0.25), pluvial.norm(0.75), pluvial.norm(1.0)) == (1, 2, 4, 4)


def test_the_two_greys_are_the_only_non_value_classes_and_no_value_colour_equals_either():
    assert NON_VALUE_COLORS == {"ineligible": LIGHT_GREY, "unclassified": LIGHT_GREY, "outside domain": DARK_GREY}
    assert no_value_label("point", THRESHOLD) == f"X-year combined depth below {THRESHOLD:g} m"
    assert no_value_label("ci", THRESHOLD) == f"X-year combined depth below {THRESHOLD:g} m"
    greys = {to_rgba(color) for color in NON_VALUE_COLORS.values()}
    for rendering in RENDERINGS:
        for compound in (False, True):
            scale = fraction_scale(rendering, compound=compound)
            samples = (
                np.linspace(-0.6, 1.6, 45)
                if rendering == "binned"
                else np.linspace(scale.norm.vmin, scale.norm.vmax, 21)
            )
            assert not {scale.cmap(scale.norm(value)) for value in samples} & greys


def test_t59_row_6_arm(result):
    key = (PROJECT, FAMILIES[0])
    outside_last_column = STUDY.copy()
    outside_last_column[:, 3] = False
    keywords = KEYWORDS | {"study_area": outside_last_column}
    point = attribution_point_map(result, key, 10, GRID, rendering="binned", **keywords)
    median = attribution_median_map(result, key, CI_TARGET, GRID, rendering="binned", **keywords)
    for fig in (point, median):
        for ax in _panel_axes(fig):
            layers = _grey_layers(ax)
            assert set(layers) == {LIGHT_GREY, DARK_GREY}
            assert layers[DARK_GREY][:, 3].all() and not layers[DARK_GREY][:, :3].any()  # the cells outside the mask
            assert layers[LIGHT_GREY][:, :3].any() and not layers[LIGHT_GREY][:, 3].any()  # no value inside it
        assert_greys_unlisted(fig)
    # The cell of the point map below the threshold is the NaN cell of the domain; the CI map's unclassified cell
    # is the domain cell with no median. Both are light grey.
    assert _grey_layers(_panel_axes(point)[0])[LIGHT_GREY][0, 2]
    assert _grey_layers(_panel_axes(median)[0])[LIGHT_GREY][0, 2]
    # The classified maps draw the same two greys from their class colours.
    any_map = attribution_any_map(result, key, CI_TARGET, GRID, **keywords)
    assert {to_hex(color) for color in _meshes(any_map)[0].cmap.colors} >= {LIGHT_GREY, DARK_GREY}
    assert_greys_unlisted(any_map)
    # A cell outside the domain is dark grey whatever the study area: the last column of the fixture's domain.
    assert _grey_layers(_panel_axes(attribution_point_map(result, key, 10, GRID, rendering="binned", **KEYWORDS))[0])[
        DARK_GREY
    ][:, 3].all()


def test_t59_row_6_negative_control():
    from fast_track_eda.figures import present_legend

    fig = Figure()
    classes = (("coloured", "#d95f0e"), ("no value", LIGHT_GREY), ("outside", DARK_GREY))
    present_legend(fig, classes, np.array([0, 1, 2]))
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "coloured"
    ]  # the legend builder never lists a grey
    handmade = Figure()
    handmade.legend(handles=[Patch(facecolor=LIGHT_GREY, label="X-year combined depth below 0.01 m")])
    with pytest.raises(AssertionError, match="lists a grey class"):
        assert_greys_unlisted(handmade)


def test_a_grey_layer_exists_only_for_cells_it_paints(result):
    key = (PROJECT, FAMILIES[0])
    full = result.domains[FAMILIES[0]]
    dense = replace(result.families[FAMILIES[0], 10], point=np.nan_to_num(result.families[FAMILIES[0], 10].point))
    everywhere = replace(result, families={(FAMILIES[0], 10): dense}, domains={FAMILIES[0]: np.ones_like(full)})
    fig = attribution_point_map(everywhere, key, 10, GRID, rendering="binned", **KEYWORDS)
    assert not fig.legends
    assert all(not _grey_layers(ax) for ax in _panel_axes(fig))  # every cell has a value: no grey at all
    partial = replace(everywhere, domains={FAMILIES[0]: full})
    only_outside = attribution_point_map(partial, key, 10, GRID, rendering="binned", **KEYWORDS)
    assert all(set(_grey_layers(ax)) == {DARK_GREY} for ax in _panel_axes(only_outside))


def test_the_eligible_count_map_scales_to_the_largest_count_of_the_result(result):
    first = _meshes(attribution_eligible_map(result, (PROJECT, FAMILIES[0]), CI_TARGET, GRID, **KEYWORDS))[0]
    second = _meshes(attribution_eligible_map(result, (PROJECT, FAMILIES[1]), 1, GRID, **KEYWORDS))[0]
    assert (first.norm.vmin, first.norm.vmax) == (second.norm.vmin, second.norm.vmax) == (0, 6)
    # A zero count inside the domain has no value: it is masked and drawn light grey, not the value zero.
    assert np.ma.getmaskarray(first.get_array())[0, 2]


def test_attribution_figures_are_images_with_no_caption_or_caveat(result):
    key = (PROJECT, FAMILIES[0])
    ten = attribution_point_map(result, key, 10, GRID, rendering="binned", **KEYWORDS)
    assert not captions(ten)
    shown = []
    with patch("IPython.display.display", lambda data, raw=False, metadata=None: shown.append(data)):
        display_figure(ten)
    assert [list(data) for data in shown] == [["image/png"]]
    assert all(a <= b for a, b in zip(unpack(">II", b64decode(shown[0]["image/png"])[16:24]), (1000, 500)))
    assert "EPSG:26918" in ten.get_label()


@pytest.mark.parametrize(
    ("build", "attribute"),
    [(attribution_any_map, "any_map"), (attribution_share_map, "share_map"), (attribution_driver_map, "driver_map")],
)
def test_classification_maps_list_the_coloured_present_classes_and_read_the_base_variant(result, build, attribute):
    key = (PROJECT, FAMILIES[0])
    fig = build(result, key, 1, GRID, **KEYWORDS)
    labels = list(_legend_colors(fig))
    assert "unclassified" not in labels
    assert not [label for label in labels if label == "outside domain" or label.startswith("X-year combined depth below")]
    assert len(set(_legend_colors(fig).values())) == len(labels)
    assert_greys_unlisted(fig)
    # A class absent from the plotted array is absent from the legend; the maps read the T27 base variant.
    family = result.families[FAMILIES[0], 1]
    zeros = np.zeros_like(getattr(family, attribute))
    sparse = replace(
        result, families={(FAMILIES[0], 1): replace(family, variants=family.variants | {attribute: zeros})}
    )
    assert list(_legend_colors(build(sparse, key, 1, GRID, **KEYWORDS))) == [
        "neither" if attribute == "driver_map" else "not marked"
    ]
    # The CI products exist only at the run's ci_targets.
    with pytest.raises(ValueError, match=rf"CI product '{attribute}'.*outside ci_targets"):
        build(result, key, 10, GRID, **KEYWORDS)


def test_the_network_point_map_names_the_present_reasons_and_refuses_an_unattributed_key(result):
    network = synthetic_network(PROJECT, YEARS, exchange=False)
    fractions = np.array([[0.5, NAN], [0.25, NAN], [0.0, NAN]], dtype=np.float32)
    key = (PROJECT, TIGHT, "link", "max_flow")
    attribution = NetworkAttribution(fractions, np.array([0, 1]))
    shaped = replace(result, network={(TIGHT, LINK, 10): attribution})
    fig = attribution_network_point_map(shaped, network, key, 10, GRID, outline=OUTLINE)
    assert list(_legend_colors(fig)) == ["empty X-year id"]  # codes 2 and 3 are absent from the array
    assert not captions(fig)
    assert "EPSG:26918" in fig.get_label()
    assert len(_bars(fig)) == 2  # the pluvial and coastal panels share one bar; the compound fraction has its own
    assert len(_panel_axes(fig)) == 3
    both = replace(shaped, network={(TIGHT, LINK, 10): NetworkAttribution(fractions, np.array([2, 3]))})
    fig = attribution_network_point_map(both, network, key, 10, GRID, outline=OUTLINE)
    assert list(_legend_colors(fig)) == [
        "non-finite input",
        "zero combined value",
    ]  # element statuses keep their entries
    assert len(set(_legend_colors(fig).values())) == 2
    with pytest.raises(ValueError, match="No network attribution"):
        attribution_network_point_map(shaped, network, key, 1, GRID, outline=OUTLINE)


def test_every_landed_attribution_map_draws_the_outline_once_per_panel(result):
    key = (PROJECT, FAMILIES[0])
    figures = [
        attribution_point_map(result, key, 1, GRID, rendering="binned", **KEYWORDS),
        attribution_median_map(result, key, 1, GRID, rendering="continuous", **KEYWORDS),
        attribution_spread_map(result, key, 1, GRID, **KEYWORDS),
        attribution_eligible_map(result, key, 1, GRID, **KEYWORDS),
        attribution_any_map(result, key, 1, GRID, **KEYWORDS),
        attribution_driver_map(result, key, 1, GRID, **KEYWORDS),
        attribution_fraction_panel(result, key, TARGETS, GRID, rendering="continuous", **KEYWORDS),
    ]
    for fig in figures:
        for lines in _outline_lines(fig):
            assert len(lines) == 1
            np.testing.assert_array_equal(lines[0].get_edgecolor(), [[0, 0, 0, 1]])
        assert not [t for t in _texts(fig) if "excludes zero" in t.lower()]


def assert_fraction_panel(fig, drivers=("pluvial", "coastal", "compound")):
    """2 x 3 panels, a driver heading each column, one bar labelled fraction of combined depth (T59 row 8)."""
    panels = _panel_axes(fig)
    assert len(panels) == 6
    FigureCanvasAgg(fig).draw()
    assert len({round(ax.get_position().y0, 3) for ax in panels}) == 2
    assert len({round(ax.get_position().x0, 3) for ax in panels}) == 3
    headings = [ax.texts[-1].get_text().lower() for ax in panels[:3]]  # headers are on the top row only
    assert not [ax.texts for ax in panels[3:] if len(ax.texts) > 1]
    assert [name for name in headings[:3] if any(d in name for d in drivers)] == headings[:3]
    assert [next(d for d in drivers if d in name) for name in headings[:3]] == list(drivers)
    (bar,) = _bars(fig)
    assert _bar_label(bar).lower() == "fraction of combined depth"


@pytest.mark.parametrize("rendering", RENDERINGS)
def test_t59_row_8_arm(result, rendering):
    fig = attribution_fraction_panel(result, (PROJECT, FAMILIES[0]), TARGETS, GRID, rendering=rendering, **KEYWORDS)
    assert_fraction_panel(fig)
    meshes = _meshes(fig)
    assert len({id(mesh.norm) for mesh in meshes}) == 1  # one scale for the six panels, the compound one included
    # The compound fraction of the 1-year event holds -0.25 (a negative compound value): the under-colour.
    compound = meshes[2]
    assert compound.cmap(compound.norm(-0.25)) == to_rgba(FRACTION_UNDER_COLOR)
    assert -0.25 in np.ma.getdata(compound.get_array()).ravel().tolist()
    assert compound.cmap(compound.norm(1.5)) == to_rgba(FRACTION_OVER_COLOR)
    panels = _panel_axes(fig)  # the rows are named in the image beside their first panel, the columns on top
    assert [panels[0].texts[0].get_text(), panels[3].texts[0].get_text()] == ["1-year", "10-year"]


def test_t59_row_8_negative_control(result):
    # Three bars, one per driver, are refused: a figure drawn the landed way (a bar per scale of three panels).
    fig = attribution_point_map(result, (PROJECT, FAMILIES[0]), 10, GRID, rendering="continuous", **KEYWORDS)
    with pytest.raises(AssertionError):
        assert_fraction_panel(fig)
    three_bars = Figure()
    axes = three_bars.subplots(2, 3)
    for ax in axes.ravel():
        ax.set_xlabel("Easting")
        ax.text(0, 0, "pluvial")
    for column in range(3):
        three_bars.colorbar(
            axes[0, column].imshow(np.zeros((2, 2))), ax=axes[:, column], label="fraction of combined depth"
        )
    with pytest.raises(AssertionError):
        assert_fraction_panel(three_bars)
    with pytest.raises(ValueError, match="No attribution for .* at 5 years"):
        attribution_fraction_panel(result, (PROJECT, FAMILIES[0]), (1, 5), GRID, rendering="binned", **KEYWORDS)


# --- the Q3 figures of plain arrays -----------------------------------------------------------------

DOMAIN = np.array([[True, True, True, False], [True, True, True, False]])


@pytest.mark.parametrize("rendering", RENDERINGS)
def test_counterfactual_fractions_are_one_minus_the_retained_fraction_and_not_forecasts(rendering):
    pluvial = np.array([[0.5, 0.25, NAN, NAN], [1.0, 0.0, 0.75, NAN]])
    coastal = np.array([[0.5, 0.75, NAN, NAN], [0.0, 1.0, 0.25, NAN]])
    fig = counterfactual_fraction_map(GRID, pluvial, coastal, DOMAIN, label="x", rendering=rendering, **KEYWORDS)
    first, second = _meshes(fig)
    np.testing.assert_allclose(first.get_array().filled(9), np.where(DOMAIN & np.isfinite(coastal), 1 - coastal, 9))
    np.testing.assert_allclose(second.get_array().filled(9), np.where(DOMAIN & np.isfinite(pluvial), 1 - pluvial, 9))
    assert "simulated contrasts, not forecasts of an intervention" in fig.get_label()
    assert len(_bars(fig)) == 1  # both panels are on the one fraction scale
    assert not captions(fig)
    assert not fig.legends


@pytest.mark.parametrize("rendering", RENDERINGS)
def test_depth_differences_are_the_combined_depth_times_the_formulation_fraction(rendering):
    depth = np.array([[2.0, 2.0, NAN, NAN], [3.0, 4.0, 5.0, NAN]])
    # Cell (0, 0): P = 1, K = 0.5, so C − P = 1, C − K = 1.5 and C − max(P, K) = 1 = C times the compound fraction.
    pluvial = np.array([[0.5, 1.0, NAN, NAN], [1.0, 1.0, 1.0, NAN]])
    coastal = np.array([[0.25, 0.0, NAN, NAN], [1.0, 0.5, 0.5, NAN]])
    compound = np.array([[0.5, 0.0, NAN, NAN], [0.0, 0.5, 0.5, NAN]])
    fig = depth_difference_map(
        GRID, depth, (pluvial, coastal, compound), DOMAIN, label="x", rendering=rendering, **KEYWORDS
    )
    c_p, c_k, c_max = (mesh.get_array() for mesh in _meshes(fig))
    assert (c_p[0, 0], c_k[0, 0], c_max[0, 0]) == (1.0, 1.5, 1.0)
    assert (c_p[0, 1], c_k[0, 1], c_max[0, 1]) == (0.0, 2.0, 0.0)
    meshes = _meshes(fig)
    assert len({id(mesh.norm) for mesh in meshes}) == 1  # one fixed signed scale across the three panels
    assert "metres" in fig.get_label()
    assert len(_bars(fig)) == 1


def test_exceedance_and_dominance_classes_list_only_present_classes_with_the_panel_threshold():
    classes = np.array([[0, 1, 2, 3], [4, 0, 1, 2]], dtype=np.uint8)
    fig = exceedance_class_map(GRID, classes, DOMAIN, label="x", target=1, **KEYWORDS | {"threshold": 0.03})
    # Class 3 sits only in the outside column of this fixture, so "both ... below t" is absent from the legend;
    # the no-class and outside-domain classes are greys and have no entry.
    assert list(_legend_colors(fig)) == [
        "neither single-driver simulation below 0.03 m",
        "coastal-only simulation below 0.03 m",
        "pluvial-only simulation below 0.03 m",
    ]
    assert_greys_unlisted(fig)
    dominance = np.array([[0, 1, 2, 2], [4, 0, 1, 2]], dtype=np.uint8)
    fig = dominance_class_map(
        GRID, dominance, np.ones_like(DOMAIN), label="x", target=1, **KEYWORDS | {"threshold": 0.1}
    )
    labels = list(_legend_colors(fig))
    assert labels == ["pluvial", "coastal", "compound"]  # no tie; the class below the threshold is a grey


def test_exceedance_class_shares_are_counts_over_the_eligible_count_on_one_shared_bar():
    counts = [np.array([[1, 2, 0, 0], [0, 0, 0, 0]])] * 3
    eligible = [
        np.array([[4, 4, 0, 0], [2, 2, 2, 0]]),
        np.array([[4, 4, 4, 0], [2, 2, 2, 0]]),
        np.array([[4, 4, 4, 0], [2, 2, 2, 0]]),
    ]
    fig = exceedance_share_map(
        GRID, counts, eligible, (0.01, 0.03, 0.1), DOMAIN, label="x", target=1, outline=OUTLINE, study_area=STUDY
    )
    first, second, third = (mesh.get_array() for mesh in _meshes(fig))
    np.testing.assert_allclose(first[:, :3].filled(-1), [[0.25, 0.5, -1], [0, 0, 0]])
    np.testing.assert_allclose(second[:, :3].filled(-1), [[0.25, 0.5, 0], [0, 0, 0]])
    assert not [ax for ax in _panel_axes(fig) if ax.get_legend()]  # the unclassified and outside classes are greys
    assert not fig.legends
    assert len(_bars(fig)) == 1  # the three panels share the one 0 to 1 share scale


def test_sensitivity_figures_have_a_panel_per_parameter_value_and_the_base_threshold_labels():
    maps = [
        np.array([[1, 0, 2, 3], [0, 0, 1, 3]], dtype=np.uint8),
        np.array([[1, 1, 2, 3], [0, 0, 1, 3]], dtype=np.uint8),
        np.array([[0, 0, 2, 3], [0, 0, 0, 3]], dtype=np.uint8),
    ]
    fig = sensitivity_figure(
        GRID,
        maps,
        (0.05, 0.1, 0.2),
        parameter="compound_threshold",
        map_kind="any",
        label="x",
        target=1,
        threshold=0.01,
        outline=OUTLINE,
        study_area=STUDY,
    )
    assert [" ".join(ax.texts[0].get_text().split()) for ax in _panel_axes(fig)] == [
        "Compound fraction threshold = 0.05",
        "Compound fraction threshold = 0.1",
        "Compound fraction threshold = 0.2",
    ]
    assert "sensitivity to compound_threshold" in fig.get_label()
    assert len(fig.legends) == 1
    assert list(_legend_colors(fig)) == ["not marked", "marked"]  # the unclassified and outside classes are greys
    assert not _bars(fig)
    third_only = sensitivity_figure(
        GRID,
        maps[2:],
        (0.2,),
        parameter="compound_threshold",
        map_kind="share",
        label="x",
        target=1,
        threshold=0.01,
        outline=OUTLINE,
        study_area=STUDY,
    )
    assert "marked" not in list(_legend_colors(third_only))


def test_threshold_scenarios_share_one_scale_and_list_only_the_coloured_classes_once():
    thresholds = (0.01, 0.03, 0.1)
    eligible = [np.array([[3, 3, 0, 0], [3, 3, 3, 0]], dtype=np.uint8) * np.uint8(k) for k in (1, 2, 3)]
    fig = t_scenario_figure(
        GRID,
        eligible,
        thresholds,
        map_kind="eligible",
        domain=DOMAIN,
        label="x",
        target=1,
        outline=OUTLINE,
        study_area=STUDY,
    )
    meshes = _meshes(fig)
    assert len({id(mesh.norm) for mesh in meshes}) == 1
    assert meshes[0].norm.vmax == 9
    assert len(_bars(fig)) == 1
    assert not fig.legends and not [ax for ax in _panel_axes(fig) if ax.get_legend()]
    codes = [np.array([[1, 0, 2, 3], [0, 0, 1, 3]], dtype=np.uint8)] * 3
    categorical = t_scenario_figure(
        GRID,
        codes,
        thresholds,
        map_kind="any",
        domain=DOMAIN,
        label="x",
        target=1,
        outline=OUTLINE,
        study_area=STUDY,
    )
    assert list(_legend_colors(categorical)) == ["not marked", "marked"]
    assert len(categorical.legends) == 1  # the coloured classes are the same at every threshold


def test_the_negative_compound_figures_draw_the_accumulated_arrays():
    cutoffs = (0.0, 0.001, 0.01, 0.03)
    counts = [np.array([[4, 3, 0, 0], [2, 1, 0, 0]]) // (k + 1) for k in range(4)]
    fig = negative_count_map(GRID, counts, cutoffs, DOMAIN, label="x", outline=OUTLINE, study_area=STUDY)
    assert [ax.texts[0].get_text() for ax in _panel_axes(fig)] == [
        "deficit above 0 (exact)",
        "deficit above 0.001 m",
        "deficit above 0.01 m",
        "deficit above 0.03 m",
    ]
    meshes = _meshes(fig)
    assert len({id(mesh.norm) for mesh in meshes}) == 1
    assert meshes[0].norm.vmax == pytest.approx(np.percentile(np.concatenate([c.ravel() for c in counts]), 99))
    assert not fig.legends
    assert len(_bars(fig)) == 1
    assert meshes[0].get_array()[0, 0] == 4  # a zero count in the domain is a value, not a blank class

    deficit = np.zeros(NEGATIVE_BINS)
    deficit[-1], deficit[0] = 7, 2
    histogram = negative_deficit_histogram(deficit, cutoffs[1:], label="x")
    ax = histogram.axes[0]
    assert [line.get_xdata()[0] for line in ax.lines] == [-0.001, -0.01, -0.03]
    assert len({(line.get_color(), line.get_linestyle()) for line in ax.lines}) == 3  # each cutoff its own style
    assert len({line.get_linestyle() for line in ax.lines}) == 3
    assert ax.get_xlim() == (-1.0, 0.0)
    with pytest.raises(ValueError, match="200 bins"):
        negative_deficit_histogram(np.zeros(5), cutoffs, label="x")

    joint = np.zeros((NEGATIVE_BINS, NEGATIVE_BINS))
    joint[10, 20] = 3
    figure = negative_joint_histogram(joint, label="x")
    line = figure.axes[0].lines[0]
    assert (list(line.get_xdata()), list(line.get_ydata())) == ([0.0, 5.0], [0.0, 5.0])
    assert figure.axes[0].collections[0].get_array().count() == 1
    with pytest.raises(ValueError, match="200 by 200"):
        negative_joint_histogram(np.zeros((3, 3)), label="x")
    # No negative case at all still draws a figure.
    assert negative_joint_histogram(np.zeros_like(joint), label="x").axes


def test_the_negative_histograms_zoom_to_where_99_9_percent_of_the_cell_events_lie():
    # 1,000 cases in the bin beside zero, 10 in the next and one far out: the far case is outside the 99.9 percent.
    deficit = np.zeros(NEGATIVE_BINS)
    deficit[-1], deficit[-2], deficit[10] = 1000, 10, 1
    assert negative_deficit_histogram(deficit, [], label="x").axes[0].get_xlim() == pytest.approx((-0.01, 0.0))
    joint = np.zeros((NEGATIVE_BINS, NEGATIVE_BINS))
    joint[0, 0], joint[3, 2], joint[150, 120] = 1000, 10, 1
    ax = negative_joint_histogram(joint, label="x").axes[0]
    assert (
        ax.get_xlim() == ax.get_ylim() == pytest.approx((0.0, 0.1))
    )  # the larger of the two marginals' limits, one square window


def test_the_negative_summary_table_is_at_most_four_by_four_with_headers():
    summary = {
        "tritonswmm": {
            "cell_events": 1200,
            "cells": 300,
            "events": 40,
            "cell_events_cutoff": 200,
            "cells_cutoff": 90,
            "events_cutoff": 12,
        },
        "triton_only": {
            "cell_events": 0,
            "cells": 0,
            "events": 0,
            "cell_events_cutoff": 0,
            "cells_cutoff": 0,
            "events_cutoff": 0,
        },
    }
    table = negative_summary_table(summary, cutoff=0.01)
    assert table.shape[0] + 1 <= 4 and table.shape[1] + 1 <= 4  # headers count toward the 4 by 4
    assert table.loc["TRITON-SWMM"].tolist() == ["1,200 / 200", "300 / 90", "40 / 12"]
    assert table.columns.tolist()[0].startswith("cell-events")
    assert "0.01 m" in table.columns[0]
    with pytest.raises(ValueError, match="at most 3 families"):
        negative_summary_table({str(k): summary["tritonswmm"] for k in range(4)}, cutoff=0.01)
    shown = []
    with patch("IPython.display.display", lambda data, raw=False: shown.append((data, raw))):
        display_table(table)
    assert [list(data) for data, _ in shown] == [["text/html"]]
    assert shown[0][0]["text/html"].lstrip().startswith("<table")
    assert all(raw for _, raw in shown)
    # The rendered HTML is what a reader counts: header row plus three families is 4 rows of 4 cells, no more.
    three = {name: summary["tritonswmm"] for name in ("tritonswmm", "triton_only", "triton_loose")}
    shown.clear()
    with patch("IPython.display.display", lambda data, raw=False: shown.append((data, raw))):
        display_table(negative_summary_table(three, cutoff=0.01))
    html = shown[0][0]["text/html"]
    rows = html.split("</tr>")[:-1]
    assert len(rows) <= 4
    assert all(len(re.findall(r"<t[hd]\b", row)) <= 4 for row in rows)
    assert "<th>family</th>" in rows[0]
    headers = re.findall(r"<th\b[^>]*>(.*?)</th>", html)
    assert {"TRITON-SWMM", "TRITON", "TRITON-loose"} <= set(headers)
    assert not [s for s in headers if re.search(r"\b(?:\w+_\w+|tritonswmm|t\d+p\d+)\b", s)]
    from .test_figures import assert_deck_names

    assert_deck_names(headers)


def test_display_table_translates_only_headings_and_does_not_mutate_the_data():
    from .test_figures import assert_deck_names

    frame = pd.DataFrame(
        {"R-c tritonswmm": [1], "R-c swmm_only": [2], "event_count": [3]},
        index=pd.Index(["t0p1"], name="member_id"),
    )
    shown = []
    with patch("IPython.display.display", lambda data, raw=False: shown.append(data)):
        display_table(frame)
    html = shown[0]["text/html"]
    headers = re.findall(r"<th\b[^>]*>(.*?)</th>", html)
    assert {"R-c TRITON-SWMM", "R-c SWMM", "event count", "member id", "0.10 m²"} <= set(headers)
    assert not [s for s in headers if re.search(r"\b(?:\w+_\w+|tritonswmm|t\d+p\d+)\b", s)]
    assert_deck_names(headers)
    assert list(frame.columns) == ["R-c tritonswmm", "R-c swmm_only", "event_count"]
    assert list(frame.index) == ["t0p1"]


@pytest.mark.parametrize(
    "parameter,kind",
    [
        ("compound_threshold", "any"),
        ("compound_threshold", "share"),
        ("compound_share", "share"),
        ("driver_threshold", "driver"),
        ("driver_share", "driver"),
    ],
)
def test_sensitivity_panel_headers_have_no_identifier(parameter, kind):
    from .test_figures import assert_plain_visible_text

    figure = sensitivity_figure(
        GRID,
        [np.zeros(STUDY.shape, dtype=np.uint8)] * 3,
        (0.05, 0.1, 0.2),
        parameter=parameter,
        map_kind=kind,
        label="raw_metadata",
        target=1,
        threshold=0.01,
        outline=OUTLINE,
        study_area=STUDY,
    )
    assert_plain_visible_text(figure)


# --- the result-reading maps against a result run_attribution produced ----------------------------------

RESULT_MAPS = [
    (attribution_median_map, {"rendering": "binned"}, "median"),
    (attribution_spread_map, {}, "spread"),
    (attribution_eligible_map, {}, "eligible"),
    (attribution_any_map, {}, "any_map"),
    (attribution_share_map, {}, "share_map"),
    (attribution_driver_map, {}, "driver_map"),
]


@pytest.fixture
def run_result(tmp_path):
    """The result of run_attribution itself: no array of it is hand-set."""
    return _run_two_families(tmp_path)


@pytest.mark.parametrize(("build", "extra", "name"), RESULT_MAPS)
def test_a_ci_map_draws_from_a_run_at_a_ci_target_and_is_refused_by_name_at_any_other(run_result, build, extra, name):
    key = (PROJECT, FAMILIES[0])
    fig = build(run_result, key, CI_TARGET, GRID, **extra, **KEYWORDS)
    assert fig.get_label().startswith(f"{PROJECT} / {FAMILIES[0]} — {CI_TARGET:g}-year")
    assert _panel_axes(fig)
    with pytest.raises(ValueError, match=rf"CI product '{name}.*outside ci_targets"):
        build(run_result, key, 10, GRID, **extra, **KEYWORDS)
    # The point maps need no CI target: the run holds them at every hazard target.
    for target in TARGETS:
        assert _panel_axes(attribution_point_map(run_result, key, target, GRID, rendering="binned", **KEYWORDS))


def test_the_eligible_and_classification_maps_read_the_t27_base_variants_of_a_run(run_result):
    key = (PROJECT, FAMILIES[0])
    entry = run_result.families[FAMILIES[0], CI_TARGET]
    counts = entry.variants[ELIGIBLE]
    drawn = _meshes(attribution_eligible_map(run_result, key, CI_TARGET, GRID, **KEYWORDS))[0].get_array()
    np.testing.assert_array_equal(np.ma.getdata(drawn), counts)
    # Replace the base variants and leave the family attributes: the maps follow the variants.
    marked = np.ones_like(entry.any_map)
    variants = entry.variants | {ELIGIBLE: np.full_like(counts, 7), "any_map": marked}
    shaped = replace(
        run_result, families={**run_result.families, (FAMILIES[0], CI_TARGET): replace(entry, variants=variants)}
    )
    mesh = _meshes(attribution_eligible_map(shaped, key, CI_TARGET, GRID, **KEYWORDS))[0]
    assert (mesh.norm.vmin, mesh.norm.vmax) == (0, 7)
    assert list(_legend_colors(attribution_any_map(shaped, key, CI_TARGET, GRID, **KEYWORDS))) == ["marked"]
    with pytest.raises(ValueError, match="no sensitivity set"):
        attribution_eligible_map(replace(run_result, sensitivity=None), key, CI_TARGET, GRID, **KEYWORDS)


def test_attribution_products_have_readable_layouts_at_project_coordinates(result, tmp_path):
    from .test_figures import assert_rendered_layout

    grid = replace(GRID, x=3697000 + np.arange(4) * 500, y=1060000 + np.arange(2) * 1000)
    outline = box(3696800, 1059600, 3698700, 1061400)
    key = (PROJECT, FAMILIES[0])
    kw = {"threshold": 0.01, "outline": outline, "study_area": STUDY}
    names = {"label": "example", "target": CI_TARGET, "outline": outline, "study_area": STUDY}
    no_target = {key: value for key, value in names.items() if key != "target"}  # DR-54: these two take none
    fraction = np.full((2, 4), 0.5)
    counts = np.array([[1, 2, 0, 0], [1, 3, 4, 0]])
    eligible = np.array([[2, 3, 0, 0], [2, 4, 4, 0]])
    thresholds = (0.01, 0.03, 0.1)
    codes = np.array([[0, 1, 2, 3], [4, 0, 1, 2]], dtype=np.uint8)
    full = np.ones_like(DOMAIN)
    figures = {}
    for rendering in RENDERINGS:
        figures[f"point-{rendering}"] = attribution_point_map(result, key, 10, grid, rendering=rendering, **kw)
        figures[f"fraction-panel-{rendering}"] = attribution_fraction_panel(
            result, key, TARGETS, grid, rendering=rendering, **kw
        )
        figures[f"median-{rendering}"] = attribution_median_map(result, key, CI_TARGET, grid, rendering=rendering, **kw)
        figures[f"counterfactual-{rendering}"] = counterfactual_fraction_map(
            grid, fraction, fraction, DOMAIN, threshold=0.01, rendering=rendering, **no_target
        )
        figures[f"difference-{rendering}"] = depth_difference_map(
            grid, fraction, [fraction] * 3, DOMAIN, threshold=0.01, rendering=rendering, **no_target
        )
    for name, builder in (
        ("spread", attribution_spread_map),
        ("eligible", attribution_eligible_map),
        ("any", attribution_any_map),
        ("share", attribution_share_map),
        ("driver", attribution_driver_map),
    ):
        figures[name] = builder(result, key, CI_TARGET, grid, **kw)
    figures["exceedance"] = exceedance_class_map(grid, codes, full, threshold=0.01, **names)
    figures["dominance"] = dominance_class_map(grid, codes, full, threshold=0.01, **names)
    mark_codes = np.array([[0, 1, 2, 3], [0, 1, 0, 3]], dtype=np.uint8)
    driver_codes = np.array([[0, 1, 2, 3], [4, 5, 0, 1]], dtype=np.uint8)
    for parameter, kind in (
        ("compound_threshold", "any"),
        ("compound_threshold", "share"),
        ("compound_share", "share"),
        ("driver_threshold", "driver"),
        ("driver_share", "driver"),
    ):
        variants = [driver_codes if kind == "driver" else mark_codes] * 3
        figures[f"sensitivity-{parameter}-{kind}"] = sensitivity_figure(
            grid, variants, (0.05, 0.1, 0.2), parameter=parameter, map_kind=kind, threshold=0.01, **names
        )
    for kind, values in (("eligible", eligible), ("any", mark_codes), ("share", mark_codes), ("driver", driver_codes)):
        figures[f"t-{kind}"] = t_scenario_figure(grid, [values] * 3, thresholds, map_kind=kind, domain=DOMAIN, **names)
    for kind in ("neither", "coastal", "pluvial", "both"):
        figures[f"t-exceedance-{kind}"] = exceedance_share_map(
            grid, [counts] * 3, [eligible] * 3, thresholds, DOMAIN, **names
        )
    figures["negative-count"] = negative_count_map(
        grid, [counts] * 4, (0, 0.001, 0.01, 0.03), DOMAIN, label="example", outline=outline, study_area=STUDY
    )
    figures["negative-histogram"] = negative_deficit_histogram(
        np.arange(NEGATIVE_BINS), (0.001, 0.01, 0.03), label="example"
    )
    joint = np.ones((NEGATIVE_BINS, NEGATIVE_BINS))
    joint[10, 10] = 40
    figures["negative-joint"] = negative_joint_histogram(joint, label="example")
    net = synthetic_network(PROJECT, YEARS, exchange=False)
    shaped = replace(
        result,
        network={
            (TIGHT, LINK, 10): NetworkAttribution(
                np.array([[0.5, np.nan], [0.2, np.nan], [0.5, np.nan]]), np.array([0, 1])
            )
        },
    )
    figures["network-point"] = attribution_network_point_map(
        shaped, net, (PROJECT, TIGHT, "link", "max_flow"), 10, grid, outline=outline
    )
    for name, figure in figures.items():
        assert_rendered_layout(figure)
        if name in ("t-any", "exceedance", "negative-count"):
            figure.savefig(tmp_path / f"{name}.png")


# --- C30: event-based and multi-event figures (DR-53 to DR-57) -----------------------------------------------

C30_IDS = [f"year.{k}_event_type.compound_event_id.1" for k in range(71)]
# events.csv order is not date order: the start times run backwards, so the bar order is the reverse.
EVENT_START = [f"2000-01-{1 + k % 28:02d}" if k < 28 else f"{2001 + k // 28}-{1 + k % 12:02d}-15" for k in range(71)]
NAMED = {C30_IDS[5]: "Isabel", C30_IDS[40]: "Matthew"}


def test_c30_event_map_jet_colours_bar_order_and_ticks():
    events = event_colour_scale(C30_IDS, EVENT_START, NAMED)
    cmap, norm = events.scale.cmap, events.scale.norm
    assert cmap.N == 71 and len(norm.boundaries) == 72  # one colour and one boundary per event
    import matplotlib as mpl

    np.testing.assert_allclose(cmap.colors, mpl.colormaps["jet"](np.linspace(0, 1, 71)))
    dates = np.array(EVENT_START, dtype="datetime64[D]")
    assert (np.diff(dates[events.order]) >= np.timedelta64(0, "D")).all()  # bar positions in event_start order
    assert len(set(map(tuple, cmap.colors))) == 71
    # Ticks exactly at the named events and the first and last event: the keys 1 and 2 in date order, and the dates.
    wanted = {int(events.position[C30_IDS.index(e)]) for e in NAMED} | {0, 70}
    assert set(events.ticks) == wanted
    by_tick = dict(zip(events.ticks, events.tick_labels, strict=True))
    assert by_tick[int(events.position[5])] == "1" and by_tick[int(events.position[40])] == "2"
    assert by_tick[0] == str(dates[events.order[0]]) and by_tick[70] == str(dates[events.order[-1]])
    # The same id has one colour in every panel; flooded cells only, the rest light grey and outside dark grey.
    first = np.array([[5, 40, -1, 5], [0, 70, 5, 40]])
    second = np.array([[40, 5, 5, -1], [70, 0, -1, 5]])
    inside = DOMAIN.copy()
    fig = event_id_map(
        GRID, [first, second], (1, 2), C30_IDS, EVENT_START, NAMED, inside,
        label="x", threshold=THRESHOLD, outline=OUTLINE, study_area=STUDY,
    )  # fmt: skip
    meshes = _meshes(fig)
    assert len({id(mesh.norm) for mesh in meshes}) == 1 and len(_bars(fig)) == 1
    colour = {}
    for mesh, plane in zip(meshes, (first, second), strict=True):
        drawn = np.ma.getdata(mesh.get_array())
        for event, value in zip(plane[DOMAIN], np.ma.getdata(mesh.get_array())[DOMAIN], strict=True):
            if event >= 0:
                colour.setdefault(event, mesh.cmap(mesh.norm(value)))
                assert colour[event] == mesh.cmap(mesh.norm(value))
        assert np.isnan(drawn[plane < 0]).all() or np.ma.getmaskarray(mesh.get_array())[plane < 0].all()
    assert [t.get_text() for t in _bars(fig)[0].get_xticklabels()] == list(events.tick_labels)
    assert not fig.legends
    with pytest.raises(ValueError, match="Named events"):
        event_colour_scale(C30_IDS, EVENT_START, {"zz": "x"})
    table = event_lookup_table(C30_IDS, EVENT_START, ["surge"] * 71, NAMED)
    assert list(table["position"]) == list(range(1, 72)) and set(table["name"]) == {"", "Isabel", "Matthew"}
    assert set(table["event_type"]) == {"surge"}
    named_rows = table[table["name"] != ""]
    assert list(named_rows["key"]) == ["1", "2"] and list(named_rows["name"]) == ["Isabel", "Matthew"]
    assert set(table["key"]) == {"", "1", "2"}
    assert pd.to_datetime(table["event_start"]).is_monotonic_increasing


def test_c30_count_map_continuous_scale():
    counts = [np.array([[1, 2, 0, 0], [3, 400, 2, 0]]), np.array([[2, 2, 0, 0], [3, 3, 2, 0]])]
    fig = unique_event_count_map(GRID, counts, (1, 2), DOMAIN, label="x", outline=OUTLINE, study_area=STUDY)
    meshes = _meshes(fig)
    assert len({id(mesh.norm) for mesh in meshes}) == 1 and len(_bars(fig)) == 1
    norm = meshes[0].norm
    assert type(norm).__name__ == "Normalize"  # continuous, not binned
    pooled = np.array([1, 2, 3, 400, 2, 2, 2, 3, 3, 2], dtype=float)
    assert norm.vmin == 0 and norm.vmax == pytest.approx(np.percentile(pooled, 99))
    assert meshes[0].colorbar.extend == "max"
    assert np.ma.getmaskarray(meshes[0].get_array())[0, 2]  # no event: light grey, not the value zero
    with pytest.raises(ValueError, match="count planes"):
        unique_event_count_map(GRID, counts[:1], (1, 2), DOMAIN, label="x", outline=OUTLINE, study_area=STUDY)


def test_c30_event_and_multi_event_maps_greys_without_legend():
    fraction = np.array([[0.5, 0.25, np.nan, np.nan], [1.0, 0.0, 0.75, np.nan]])
    fractions = event_fraction_map(
        GRID, [fraction, fraction, fraction], DOMAIN, label="x", threshold=THRESHOLD,
        rendering="binned", outline=OUTLINE, study_area=STUDY,
    )  # fmt: skip
    four = np.array([[0, 1, 4, 4], [3, 2, 0, 4]], dtype=np.uint8)
    three = np.array([[0, 1, 3, 3], [2, 2, 0, 3]], dtype=np.uint8)
    dominance = np.array([[0, 1, 4, 4], [3, 2, 0, 4]], dtype=np.uint8)
    classes = event_class_maps(
        GRID, four, three, dominance, DOMAIN, label="x", threshold=THRESHOLD, outline=OUTLINE, study_area=STUDY
    )
    population = np.array([[0, 1, 3, 3], [2, 2, 0, 3]], dtype=np.uint8)
    multi = multi_event_class_map(
        GRID,
        [population] * 3,
        ["a", "b", "c"],
        DOMAIN,
        label="x",
        threshold=THRESHOLD,
        outline=OUTLINE,
        study_area=STUDY,
    )
    share = multi_event_share_class_map(
        GRID, np.array([[0, 1, 4, 4], [3, 2, 0, 4]], dtype=np.uint8), DOMAIN,
        label="x", threshold=THRESHOLD, outline=OUTLINE, study_area=STUDY,
    )  # fmt: skip
    for fig in (fractions, classes, multi, share):
        assert_greys_unlisted(fig)
    for ax in _panel_axes(fractions):
        assert _grey_layers(ax)[DARK_GREY][:, 3].all()  # the outside column, every panel
    assert _grey_layers(_panel_axes(fractions)[0])[LIGHT_GREY][0, 2]  # a cell below the threshold
    for fig in (classes, multi, share):
        for mesh in _meshes(fig):  # the class colours carry both greys; the outside column takes the dark one
            colours = [to_hex(c) for c in mesh.cmap.colors]
            assert colours[-2:] == [LIGHT_GREY, DARK_GREY]
            assert (np.ma.getdata(mesh.get_array())[:, 3] == len(colours) - 1).all()
    # The legends list the coloured classes present, the four-class panel its fourth class only when it occurs.
    assert len(fractions.legends) == 0 and len(_bars(fractions)) == 1
    labels = [[t.get_text() for t in ax.get_legend().get_texts()] for ax in _panel_axes(classes)]
    assert labels[0] == ["pluvial", "coastal", "compound", "each alone"]
    assert labels[1] == ["pluvial", "coastal", "compound"]
    assert labels[2] == ["pluvial", "coastal", "compound", "tie"]
    assert [t.get_text() for t in multi.legends[0].get_texts()] == ["pluvial", "coastal", "combined"]
    assert [t.get_text() for t in share.legends[0].get_texts()] == ["pluvial", "coastal", "compound", "tie"]


def test_c30_deeper_run_map_three_classes_and_bar_figure():
    deeper = np.array([[0, 1, 3, 3], [2, 3, 0, 3]], dtype=np.uint8)
    fig = negative_event_map(GRID, deeper, DOMAIN, label="x", outline=OUTLINE, study_area=STUDY)
    assert list(_legend_colors(fig)) == [
        "pluvial-only run deeper",
        "coastal-only run deeper",
        "both single-driver runs deeper",
    ]
    assert len(_meshes(fig)[0].cmap.colors) == 5  # three classes and the two greys
    assert_greys_unlisted(fig)
    only_pluvial = np.zeros((2, 4), dtype=np.uint8)
    assert list(
        _legend_colors(negative_event_map(GRID, only_pluvial, DOMAIN, label="x", outline=OUTLINE, study_area=STUDY))
    ) == ["pluvial-only run deeper"]
    bars = negative_by_event_type_figure(
        ["surge", "rain", "compound"], [10, 0, 5], [4, 8, 0], [1000, 500, 0], label="x"
    )
    ax = bars.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["surge", "rain", "combined"]
    assert len(ax.patches) == 6  # one bar per event type and deeper run
    assert [round(p.get_height()) for p in ax.patches] == [10, 0, 5, 4, 8, 0]
    notes = [t.get_text() for t in ax.texts]
    assert notes[:4] == ["1 %", "0.4 %", "0 %", "1.6 %"] and notes[4:] == ["no flooded cell-event"] * 2
    with pytest.raises(ValueError, match="one count of each kind"):
        negative_by_event_type_figure(["a"], [1], [1], [], label="x")


# --- C36: the notebook interfaces of the attribution figures (DR-54, DR-56, DR-57) --------------------------

RULES = ("threshold-four", "threshold-three", "dominance")
C36_CODES = {
    "threshold-four": np.array([[0, 1, 4, 2], [3, 2, 0, 4]], dtype=np.uint8),
    "threshold-three": np.array([[0, 1, 3, 2], [2, 2, 0, 3]], dtype=np.uint8),
    "dominance": np.array([[0, 1, 4, 3], [3, 2, 0, 4]], dtype=np.uint8),
}


def _panel_signature(fig, index):
    """What one panel draws: its cell colours, its header and the legend of its figure."""
    ax = _panel_axes(fig)[index]
    mesh = _meshes(fig)[index]
    return (
        np.ma.getdata(mesh.get_array()).tolist(),
        [to_hex(c) for c in mesh.cmap.colors],
        [t.get_text() for t in ax.texts],
        sorted(_grey_layers(ax)),
    )


def test_c36_event_class_map_one_rule_equals_event_class_maps_panel():
    kw = {"label": "x", "threshold": THRESHOLD, "outline": OUTLINE, "study_area": STUDY}
    three = event_class_maps(GRID, *(C36_CODES[rule] for rule in RULES), DOMAIN, **kw)
    for index, rule in enumerate(RULES):
        one = event_class_map(GRID, C36_CODES[rule], rule, DOMAIN, **kw)
        assert len(_panel_axes(one)) == 1
        assert _panel_signature(one, 0)[:2] == _panel_signature(three, index)[:2]
        assert _panel_signature(one, 0)[3] == _panel_signature(three, index)[3]
        assert_greys_unlisted(one)
        present = [t.get_text() for t in _panel_axes(three)[index].get_legend().get_texts()]
        assert [t.get_text() for t in one.legends[0].get_texts()] == present or not present
        colours = [to_hex(c) for c in _meshes(one)[0].cmap.colors]
        assert colours[-2:] == [LIGHT_GREY, DARK_GREY]
        drawn = np.ma.getdata(_meshes(one)[0].get_array())
        assert (drawn[:, 3] == len(colours) - 1).all()  # the outside column takes the dark grey
        assert (drawn == len(colours) - 2).any()  # a cell with no class takes the light grey


def test_c36_event_class_map_refuses_unknown_rule_and_code_above_layout():
    kw = {"label": "x", "threshold": THRESHOLD, "outline": OUTLINE, "study_area": STUDY}
    with pytest.raises(ValueError, match="Unknown event rule 'median'"):
        event_class_map(GRID, C36_CODES["dominance"], "median", DOMAIN, **kw)
    # threshold-three has the classes 0 to 2 and the no-class code 3: a 4 in the domain is a drifted layout.
    drifted = np.array([[0, 1, 4, 2], [2, 2, 0, 3]], dtype=np.uint8)
    with pytest.raises(ValueError, match="Class code 4"):
        event_class_map(GRID, drifted, "threshold-three", DOMAIN, **kw)
    # The same 4 is valid in the four-class rule (its no-class code) and outside the domain it is never read.
    event_class_map(GRID, drifted, "threshold-four", DOMAIN, **kw)
    outside = drifted.copy()
    outside[:, 3] = 9
    event_class_map(GRID, outside, "threshold-three", DOMAIN & ~(outside == 4), **kw)


def test_c36_deeper_count_map_two_panels_one_scale_with_greys():
    pluvial = np.array([[3, 0, 5, 9], [1, 2, 0, 9]])
    coastal = np.array([[0, 2, 1, 9], [400, 0, 2, 9]])
    fig = deeper_count_map(GRID, pluvial, coastal, DOMAIN, label="x", outline=OUTLINE, study_area=STUDY)
    meshes = _meshes(fig)
    assert len(meshes) == 2 and len({id(mesh.norm) for mesh in meshes}) == 1 and len(_bars(fig)) == 1
    pooled = np.array([3, 5, 1, 2, 2, 1, 400, 2], dtype=float)  # in-domain cells with a count, the 9s excluded
    assert meshes[0].norm.vmin == 0 and meshes[0].norm.vmax == pytest.approx(np.percentile(pooled, 99))
    assert meshes[0].colorbar.extend == "max"
    assert [ax.texts[0].get_text() for ax in _panel_axes(fig)] == ["Pluvial-only run deeper", "Coastal-only run deeper"]
    for ax in _panel_axes(fig):
        layers = _grey_layers(ax)
        assert layers[DARK_GREY][:, 3].all() and layers[LIGHT_GREY].any()
    assert_greys_unlisted(fig)
    assert np.ma.getmaskarray(meshes[0].get_array())[0, 1]  # no event: light grey, not the value zero


def test_c36_fraction_and_difference_maps_take_no_target():
    import inspect

    for build in (counterfactual_fraction_map, depth_difference_map):
        assert "target" not in inspect.signature(build).parameters
    fraction = np.full((2, 4), 0.5)
    kw = {"label": "x", "rendering": "binned", "threshold": THRESHOLD, "outline": OUTLINE, "study_area": STUDY}
    assert counterfactual_fraction_map(GRID, fraction, fraction, DOMAIN, **kw)
    assert depth_difference_map(GRID, fraction, [fraction] * 3, DOMAIN, **kw)
    with pytest.raises(TypeError, match="target"):
        counterfactual_fraction_map(GRID, fraction, fraction, DOMAIN, target=1, **kw)


def _notebook_layout(named_labels: bool):
    """Four panels of the notebook's 537 x 551 grid at the kit size, with 71 event dates in the notebook's spacing.

    The real events.csv is not in the toolkit tree; the dates are ascending from 2001 and the six named events sit
    at the bar positions M54 measured: November 2009 nor'easter 30, Irene 33, Hermine 39 and Matthew 41, with
    Isabel and Dorian clear of them. The ids are in a shuffled events.csv order.
    """
    ny, nx = 537, 551
    grid = ProjectGrid(
        np.array(["e"]), YEARS, 3697000.0 + np.arange(nx) * 3.5, 1060000.0 + np.arange(ny) * 3.5, "EPSG:32147", "d"
    )
    dates = [str(np.datetime64("2001-01-01") + 100 * k) for k in range(71)]  # ascending, 100 days apart
    positions = {"Isabel": 12, "Nov 2009 nor'easter": 30, "Irene": 33, "Hermine": 39, "Matthew": 41, "Dorian": 60}
    shuffle = np.random.default_rng(4).permutation(71)  # events.csv row r holds the event of bar position shuffle[r]
    ids = [f"year.{r}_event_type.compound_event_id.1" for r in range(71)]
    starts = [dates[p] for p in shuffle]
    named = {ids[r]: name for r, p in enumerate(shuffle) for name, q in positions.items() if p == q}
    plane = np.zeros((ny, nx), dtype=int)
    domain = np.ones((ny, nx), dtype=bool)
    study = np.ones((ny, nx), dtype=bool)
    outline = box(grid.x[0], grid.y[0], grid.x[-1], grid.y[-1])
    fig = event_id_map(
        grid, [plane] * 4, (1, 2, 5, 10), ids, starts, named, domain,
        label="x", threshold=THRESHOLD, outline=outline, study_area=study,
    )  # fmt: skip
    events = event_colour_scale(ids, starts, named)
    if named_labels:  # the negative control: the names on the bar, at the pad matplotlib draws by default
        (bar,) = _bars(fig)
        bar.set_xticklabels(
            [
                named.get(ids[int(events.order[t])], text)
                for t, text in zip(events.ticks, events.tick_labels, strict=True)
            ]
        )
        for tick in bar.xaxis.get_major_ticks():
            tick.set_pad(3.5)
    return fig, ids, starts, named, events


def _label_boxes(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    (bar,) = _bars(fig)
    return [(t.get_text(), t.get_window_extent(renderer)) for t in bar.get_xticklabels() if t.get_text()]


def _overlaps(boxes):
    from itertools import combinations

    return [(a, b) for (a, box_a), (b, box_b) in combinations(boxes, 2) if box_a.overlaps(box_b)]


def test_c36_bar_keys_one_to_six_no_overlap_on_notebook_layout():
    fig, ids, starts, named, events = _notebook_layout(named_labels=False)
    assert tuple(fig.get_size_inches()) == (10, 5) and len(_panel_axes(fig)) == 4
    boxes = _label_boxes(fig)
    labels = [text for text, _ in boxes]
    dates = sorted(starts)
    assert labels == [dates[0], "1", "2", "3", "4", "5", "6", dates[-1]]  # keys in date order, the dates at the ends
    assert not _overlaps(boxes), _overlaps(boxes)
    assert events.tick_labels == tuple(labels)
    assert sorted(event_keys(ids, starts, named).values()) == [1, 2, 3, 4, 5, 6]
    table = event_lookup_table(ids, starts, ["surge"] * 71, named)
    assert list(table[table["key"] != ""]["name"]) == [
        "Isabel", "Nov 2009 nor'easter", "Irene", "Hermine", "Matthew", "Dorian",
    ]  # fmt: skip


def test_c36_named_labels_overlap_negative_control():
    fig, *_ = _notebook_layout(named_labels=True)
    pairs = _overlaps(_label_boxes(fig))
    names = {frozenset(pair) for pair in pairs}
    assert frozenset({"Nov 2009 nor'easter", "Hermine"}) in names  # M54: the pairs the keys remove
    assert frozenset({"Irene", "Matthew"}) in names


# --- C47: every text of an attribution figure is 12 pt or more, and the bar labels do not collide ----------


def _drawn_texts(fig):
    from matplotlib.text import Text

    FigureCanvasAgg(fig).draw()
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def _assert_text_at_least(fig, minimum=12):
    small = [(t.get_text(), t.get_fontsize()) for t in _drawn_texts(fig) if t.get_fontsize() < minimum]
    assert not small, small


@pytest.mark.parametrize("driver", DRIVERS)
def test_all_events_fraction_maps_preserve_event_driver_order_and_binned_colours(driver):
    grid = ProjectGrid(np.array(["event"]), YEARS, np.arange(5) * 100, np.arange(5) * 100, "EPSG:32147", "d")
    outline = box(-50, -50, 450, 450)
    study = np.ones((5, 5), dtype=bool)
    domain = study.copy()
    domain[0, 0] = False
    labels = (
        "Isabel (2003)",
        "November 2009 nor'easter",
        "Irene (2011)",
        "Hermine (2016)",
        "Matthew (2016)",
        "Dorian (2019)",
    )
    events, depths = [], []
    for event in range(6):
        planes = []
        for which in range(3):
            plane = np.full(study.shape, (event * 3 + which - 1) / 12)
            plane[0, 1] = np.nan
            planes.append(plane)
        events.append(planes)
        depth = np.full(study.shape, 0.4 * (event + 1))
        depth[0, 1] = np.nan
        depth[1, 1] = THRESHOLD / 2  # dry: below the flooding threshold
        depths.append(depth)
    fig = all_events_fraction_map(
        grid, events, domain, combined_peak_depths=depths, event_labels=labels, threshold=THRESHOLD,
        outline=outline, study_area=study, driver=driver,
    )
    panels = _panel_axes(fig)
    assert len(panels) == 12  # two rows (combined depth, the driver's fraction) by six events
    columns = 6
    depth_norms = set()
    for position, panel in enumerate(panels):
        row, column = divmod(position, columns)
        event, kind = column, row  # kind 0 is the combined depth, kind 1 the driver's fraction
        mesh = panel.collections[0]
        greys = {
            to_hex(layer.cmap(0.5)): ~np.ma.getmaskarray(layer.get_array()).reshape(study.shape)
            for layer in panel.collections[1:]
            if isinstance(layer, QuadMesh)
        }
        np.testing.assert_array_equal(greys[DARK_GREY], ~domain)
        if kind == 0:
            expected = depths[event]
            shown = domain & np.isfinite(expected) & (expected >= THRESHOLD)
            np.testing.assert_array_equal(mesh.get_array().compressed(), expected[shown])
            np.testing.assert_array_equal(greys[LIGHT_GREY], domain & ~shown)
            assert mesh.cmap.name == "Blues"
            depth_norms.add(id(mesh.norm))
        else:
            expected = events[event][DRIVERS.index(driver)]
            shown = domain & np.isfinite(expected) & (expected != 0)  # a zero fraction is not colored
            assert np.ma.getmaskarray(mesh.get_array()).sum() == study.size - shown.sum()
            np.testing.assert_array_equal(mesh.get_array().compressed(), expected[shown])
            assert tuple(mesh.norm.boundaries) == FRACTION_EDGES
            assert to_hex(mesh.cmap(mesh.norm(-0.1))) == FRACTION_UNDER_COLOR
            assert to_hex(mesh.cmap(mesh.norm(1.1))) == FRACTION_OVER_COLOR
            np.testing.assert_array_equal(greys[LIGHT_GREY], domain & ~shown)  # zero and NaN: the no-value gray
        assert panel.get_aspect() == 1
    assert len(depth_norms) == 1  # one depth scale for the six events
    depth_norm = _meshes(fig)[0].norm
    pooled = np.concatenate([d[domain & np.isfinite(d) & (d >= THRESHOLD)] for d in depths])
    assert depth_norm.vmin == THRESHOLD and depth_norm.vmax == pytest.approx(np.percentile(pooled, 99))
    assert len({id(mesh.norm) for mesh in _meshes(fig)}) == 2
    row_labels, column_labels = ("Combined depth", driver.capitalize()), labels

    def texts(ax):
        return [" ".join(t.get_text().split()) for t in ax.texts]

    assert all(label in texts(panels[row * columns]) for row, label in enumerate(row_labels))
    assert all(label in texts(panels[column]) for column, label in enumerate(column_labels))
    swatches = [ax for ax in _bars(fig) if ax.get_label() == "0% attribution swatch"]
    bars = [ax for ax in _bars(fig) if ax not in swatches]
    assert sorted(_bar_label(bar) for bar in bars) == ["Fraction of combined depth (unitless)", "Peak flood depth (m)"]
    FigureCanvasAgg(fig).draw()
    assert len(swatches) == 1 and [t.get_text() for t in swatches[0].texts] == ["0% attribution"]
    assert to_hex(swatches[0].get_facecolor()) == LIGHT_GREY  # the gray the zero-fraction cells are drawn in
    fraction_bar = next(bar for bar in bars if _bar_label(bar).startswith("Fraction"))
    assert swatches[0].get_position().x1 <= fraction_bar.get_position().x0  # the first entry, at the bar's head
    assert swatches[0].get_position().y0 == pytest.approx(fraction_bar.get_position().y0)
    FigureCanvasAgg(fig).draw()
    extents = [panel.get_position() for panel in panels]
    assert max(e.width for e in extents) - min(e.width for e in extents) < 1e-9  # equal physical scale
    assert max(e.height for e in extents) - min(e.height for e in extents) < 1e-9
    for bar in bars:  # both bars lie below every map and no wider than the maps' extent
        assert bar.get_position().y1 <= min(e.y0 for e in extents) + 1e-9
        assert bar.get_position().width <= max(e.x1 for e in extents) - min(e.x0 for e in extents) + 1e-9
    upper, lower = sorted(bars, key=lambda bar: -bar.get_position().y1)
    assert lower.get_position().y1 <= upper.get_position().y0  # one under the other, not overlapping
    assert _bar_label(upper) == "Peak flood depth (m)"
    _assert_text_at_least(fig)
    assert not _text_overlaps(fig)
    from .test_figures import assert_saved_image_uncut

    assert_saved_image_uncut(fig)


def _attribution_text_figures(result):
    kw = {"threshold": THRESHOLD, "outline": OUTLINE, "study_area": STUDY}
    key = (PROJECT, FAMILIES[0])
    fraction = np.full((2, 4), 0.5)
    codes = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.uint8)
    thresholds = (0.01, 0.03, 0.1)
    counts = np.array([[4, 3, 0, 0], [2, 1, 0, 0]])
    domain = DOMAIN
    figures = {
        "point": attribution_point_map(result, key, 1, GRID, rendering="binned", **kw),
        "median": attribution_median_map(result, key, CI_TARGET, GRID, rendering="continuous", **kw),
        "any": attribution_any_map(result, key, CI_TARGET, GRID, **kw),
        "driver": attribution_driver_map(result, key, CI_TARGET, GRID, **kw),
        "fraction-panel": attribution_fraction_panel(result, key, TARGETS, GRID, rendering="binned", **kw),
        "counterfactual": counterfactual_fraction_map(
            GRID, fraction, fraction, domain, label="x", rendering="binned", **kw
        ),
        "event-class": event_class_maps(
            GRID, codes, codes, codes, domain, label="x", threshold=THRESHOLD, outline=OUTLINE, study_area=STUDY
        ),
        "deeper": deeper_count_map(GRID, counts, counts, domain, label="x", outline=OUTLINE, study_area=STUDY),
        "negative-count": negative_count_map(
            GRID, [counts] * 2, (0, 0.01), domain, label="x", outline=OUTLINE, study_area=STUDY
        ),
        "negative-bars": negative_by_event_type_figure(["surge", "rain"], [10, 5], [4, 8], [1000, 500], label="x"),
        "deficit": negative_deficit_histogram(np.arange(NEGATIVE_BINS), (0.001, 0.01), label="x"),
        "joint": negative_joint_histogram(np.ones((NEGATIVE_BINS, NEGATIVE_BINS)), label="x"),
        # Different classes per panel draw one legend above each panel (figures.panel_legend).
        "panel-legends": t_scenario_figure(
            GRID,
            [codes] * 3,
            thresholds,
            map_kind="any",
            domain=domain,
            label="x",
            target=1,
            outline=OUTLINE,
            study_area=STUDY,
        ),
    }
    return figures


def test_c47_attribution_text_artists_12pt(result):
    figures = _attribution_text_figures(result)
    for name, fig in figures.items():
        _assert_text_at_least(fig)
        assert _drawn_texts(fig), name
    # The explicit sub-size sites of the old code are among the checked texts.
    bars = figures["negative-bars"]
    assert {t.get_text() for t in _drawn_texts(bars)} >= {"1 %", "pluvial-only run deeper"}  # annotation and legend
    events = _notebook_layout(named_labels=False)[0]
    assert {t.get_text() for t in _drawn_texts(events)} >= {"1", "6"}  # the bar keys
    assert {t.get_text() for t in _drawn_texts(figures["event-class"])} >= {"pluvial"}  # the legend
    assert any("m" in t.get_text() for t in _drawn_texts(figures["point"]))  # the scale bar
    from fast_track_eda.figures import FIGURE_STYLE

    small = negative_by_event_type_figure(["a"], [1], [1], [10], label="x")
    small.text(0.5, 0.5, "tiny", fontsize=7)
    with pytest.raises(AssertionError, match="tiny"):
        _assert_text_at_least(small)
    assert FIGURE_STYLE["legend.fontsize"] == 12


def _text_overlaps(fig):
    from itertools import combinations

    renderer = FigureCanvasAgg(fig).get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in _drawn_texts(fig)]
    return [(a, b) for (a, box_a), (b, box_b) in combinations(boxes, 2) if box_a.overlaps(box_b)]


def test_c47_no_label_box_overlap_four_and_one_panel_layouts():
    four, ids, starts, named, _ = _notebook_layout(named_labels=False)
    assert len(_panel_axes(four)) == 4
    assert not _text_overlaps(four), _text_overlaps(four)
    # One panel on the notebook's grid: the same events, one plane.
    ny, nx = 537, 551
    grid = ProjectGrid(
        np.array(["e"]), YEARS, 3697000.0 + np.arange(nx) * 3.5, 1060000.0 + np.arange(ny) * 3.5, "EPSG:32147", "d"
    )
    one = event_id_map(
        grid,
        [np.zeros((ny, nx), dtype=int)],
        (1,),
        ids,
        starts,
        named,
        np.ones((ny, nx), dtype=bool),
        label="x",
        threshold=THRESHOLD,
        outline=box(grid.x[0], grid.y[0], grid.x[-1], grid.y[-1]),
        study_area=np.ones((ny, nx), dtype=bool),
    )
    assert len(_panel_axes(one)) == 1
    assert not _text_overlaps(one), _text_overlaps(one)
    # The bar labels, panel headers, axis names and scale bar are the texts compared, so a collision of any is caught.
    names = {t.get_text() for t in _drawn_texts(four)}
    assert {"Easting", "Northing", "1-year", "10-year", "1", "6"} <= names


def test_the_histogram_and_bar_legends_are_outside_the_data_and_the_saved_images_are_not_cut():
    from .test_figures import assert_legends_clear_of_data, assert_saved_image_uncut

    figures = [
        negative_by_event_type_figure(
            ["surge", "rain", "compound"], [10, 5, 7], [4, 8, 6], [1000, 500, 700], label="x"
        ),
        negative_deficit_histogram(np.arange(NEGATIVE_BINS), (0.001, 0.01), label="x"),
        negative_joint_histogram(np.ones((NEGATIVE_BINS, NEGATIVE_BINS)), label="x"),
    ]
    for figure in figures:
        assert assert_legends_clear_of_data(figure) == 1
        assert_saved_image_uncut(figure)


# --- the word compound: the interaction part of a depth, never "both drivers present" ---------------


def test_the_both_forcings_event_class_displays_combined_where_event_types_are_drawn():
    from matplotlib.backends.backend_agg import FigureCanvasAgg as Canvas

    from fast_track_eda import loose_coupling
    from fast_track_eda.figures import event_type_label, plain_event_id

    from .test_loose_coupling import _grid

    types = ["compound", "rain", "surge"]
    assert [event_type_label(name) for name in types] == ["combined", "rain", "surge"]
    table = event_lookup_table(C30_IDS, EVENT_START, (types * 24)[:71], NAMED)
    assert set(table["event_type"]) == {"combined", "rain", "surge"}
    # The visible column is the plain display id, one per event; the data ids stay in the caller's event_ids.
    assert "event_id" not in table and table["event"].is_unique and len(table) == len(C30_IDS)
    assert set(table["event"]) == {plain_event_id(i) for i in C30_IDS}
    bars = negative_by_event_type_figure(types, [10, 5, 7], [4, 8, 6], [1000, 500, 700], label="x")
    assert [t.get_text() for t in bars.axes[0].get_xticklabels()] == ["combined", "rain", "surge"]
    scatter = loose_coupling.flooding_inflow_figure(np.array([3.0, 2.0, 1.0]), np.array([1.0, 1.0, 0.5]), types)
    assert [t.get_text() for t in scatter.legends[0].get_texts()] == ["combined", "rain", "surge"]
    planes = loose_coupling.type_mean_difference(np.ones((3, 2, 3)), np.zeros((3, 2, 3)), types)
    heads = loose_coupling.loose_minus_plain_map_figure(
        planes, _grid(), outline=box(-1, -1, 4, 3), study_area=np.ones((2, 3), dtype=bool)
    )
    Canvas(heads).draw()
    assert {"combined", "rain", "surge"} <= {t.get_text() for t in heads.findobj(Text)}
    for figure in (bars, scatter, heads):
        assert not [t for t in _texts(figure) if "compound" in t.lower()]


def test_the_interaction_class_keeps_the_word_compound_in_its_legends():
    from fast_track_eda.figures import plain_label, wrapped_legend_labels

    assert plain_label("compound") == "compound"
    assert wrapped_legend_labels(["pluvial", "coastal", "compound"]) == ["pluvial", "coastal", "compound"]


def test_the_threshold_maps_name_the_compound_fraction_not_a_compound_event(result):
    from fast_track_eda.figures import COMPOUND_WORDING

    key = (PROJECT, FAMILIES[0])
    for figure, kind in (
        (attribution_any_map(result, key, CI_TARGET, GRID, **KEYWORDS), "any"),
        (attribution_share_map(result, key, CI_TARGET, GRID, **KEYWORDS), "share"),
    ):
        drawn = {" ".join(text.split()) for text in _texts(figure)}
        assert COMPOUND_WORDING[f"{kind}_title"] in figure.get_label()
        assert COMPOUND_WORDING["any_legend" if kind == "any" else "share_label"] in drawn
        assert not [text for text in drawn if "compound event" in text.lower()]


# --- the compound class colour holds apart from the other classes under colour-vision deficiencies -------------------

_CVD = {
    "normal": np.eye(3),
    "deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}  # Machado, Oliveira and Fernandes 2009, severity 1, applied to linear sRGB


def _lab(hex_color, deficiency):
    rgb = np.array([int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    seen = np.clip(np.asarray(_CVD[deficiency]) @ linear, 0, 1)
    xyz = np.array(
        [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]
    ) @ seen / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def _ciede2000(first, second):
    import math

    (l1, a1, b1), (l2, a2, b2) = first, second
    c_bar = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = 0.5 * (1 - math.sqrt(c_bar**7 / (c_bar**7 + 25**7)))
    ap1, ap2 = (1 + g) * a1, (1 + g) * a2
    cp1, cp2 = math.hypot(ap1, b1), math.hypot(ap2, b2)
    h1 = math.degrees(math.atan2(b1, ap1)) % 360 if cp1 else 0.0
    h2 = math.degrees(math.atan2(b2, ap2)) % 360 if cp2 else 0.0
    dh = 0.0 if cp1 * cp2 == 0 else (h2 - h1 if abs(h2 - h1) <= 180 else h2 - h1 - 360 * math.copysign(1, h2 - h1))
    d_h = 2 * math.sqrt(cp1 * cp2) * math.sin(math.radians(dh / 2))
    l_bar, cp_bar = (l1 + l2) / 2, (cp1 + cp2) / 2
    if cp1 * cp2 == 0:
        h_bar = h1 + h2
    elif abs(h1 - h2) <= 180:
        h_bar = (h1 + h2) / 2
    else:
        h_bar = (h1 + h2 + 360) / 2 if h1 + h2 < 360 else (h1 + h2 - 360) / 2
    t = (
        1 - 0.17 * math.cos(math.radians(h_bar - 30)) + 0.24 * math.cos(math.radians(2 * h_bar))
        + 0.32 * math.cos(math.radians(3 * h_bar + 6)) - 0.20 * math.cos(math.radians(4 * h_bar - 63))
    )  # fmt: skip
    r_t = -math.sin(math.radians(60 * math.exp(-(((h_bar - 275) / 25) ** 2)))) * 2 * math.sqrt(
        cp_bar**7 / (cp_bar**7 + 25**7)
    )
    s_l = 1 + 0.015 * (l_bar - 50) ** 2 / math.sqrt(20 + (l_bar - 50) ** 2)
    s_c, s_h = 1 + 0.045 * cp_bar, 1 + 0.015 * cp_bar * t
    dl, dc = l2 - l1, cp2 - cp1
    return math.sqrt((dl / s_l) ** 2 + (dc / s_c) ** 2 + (d_h / s_h) ** 2 + r_t * (dc / s_c) * (d_h / s_h))


# The red this class had (#b2182b) against the coastal orange measured 24.4 normal, 17.8 deuteranopia, 21.4 protanopia
# and 14.3 tritanopia; the class is held clear of coastal and of "both" by more than that in every vision.
COMPOUND_SEPARATION = {"normal": 30.0, "deuteranopia": 20.0, "protanopia": 25.0, "tritanopia": 25.0}


@pytest.mark.parametrize("deficiency", list(_CVD))
@pytest.mark.parametrize("other", ["coastal", "both"])
def test_the_compound_color_is_farther_from_coastal_and_both_than_the_old_red_was_from_coastal(deficiency, other):
    from fast_track_eda.figures_attribution import EVENT_CLASS_COLORS

    gap = _ciede2000(_lab(EVENT_CLASS_COLORS["compound"], deficiency), _lab(EVENT_CLASS_COLORS[other], deficiency))
    assert gap >= COMPOUND_SEPARATION[deficiency], (deficiency, other, gap)
    old = _ciede2000(_lab("#b2182b", deficiency), _lab(EVENT_CLASS_COLORS["coastal"], deficiency))
    assert old < COMPOUND_SEPARATION[deficiency]  # the margin is one the old red against the orange did not meet


@pytest.mark.parametrize("deficiency", list(_CVD))
def test_the_compound_color_is_told_apart_from_every_other_class_color_in_every_vision(deficiency):
    from fast_track_eda.figures_attribution import EVENT_CLASS_COLORS

    gaps = {
        other: _ciede2000(_lab(EVENT_CLASS_COLORS["compound"], deficiency), _lab(color, deficiency))
        for other, color in EVENT_CLASS_COLORS.items()
        if other != "compound"
    }
    assert min(gaps.values()) >= 15.0, gaps


def test_the_compound_color_is_one_color_across_the_class_maps_and_legends():
    from fast_track_eda import figures_attribution as fa

    assert fa.EVENT_CLASS_COLORS["compound"] == fa.COMPOUND_COLOR == fa._DOMINANCE_COLORS[2]
    assert fa.COMPOUND_COLOR != "#b2182b"


def test_the_compound_volume_line_is_the_shared_compound_color_in_a_black_casing_and_no_other_line_is_cased():
    from matplotlib import patheffects

    from fast_track_eda import figures_event_summary as fes
    from fast_track_eda.figures_attribution import COMPOUND_COLOR

    from .test_figures_event_summary import _panels

    figure = fes.volume_timeseries_figure(_panels(np.random.default_rng(4)), "2x3")
    ax = figure.axes[0]
    lines = {line.get_label(): line for line in ax.get_lines() if line.get_label() in fes.LINE_LABELS.values()}
    compound = lines[fes.LINE_LABELS["compound"]]
    assert fes.LINE_COLORS["compound"] == COMPOUND_COLOR and to_hex(compound.get_color()) == COMPOUND_COLOR
    (effect,) = compound.get_path_effects()
    assert isinstance(effect, patheffects.withStroke)
    assert to_hex(effect._gc["foreground"]) == "#000000"
    # a literal, not the module's constant: a zero casing is a stroke as wide as the line and protects nothing
    assert effect._gc["linewidth"] - compound.get_linewidth() == pytest.approx(1.6)
    assert compound.get_linestyle() == "--"  # the dash is the channel besides hue that sets the signed line apart
    for label, line in lines.items():
        if label != fes.LINE_LABELS["compound"]:
            assert not line.get_path_effects()
            assert line.get_linestyle() == "-"
