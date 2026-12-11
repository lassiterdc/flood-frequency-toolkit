"""Reviewer tests for chunk 1b.2 (C24): the round 2 figure layer (DR-47 to DR-49, T57, T59), on synthetic arrays."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from shapely import box

from fast_track_eda.figures import (
    GREY_OUTSIDE,
    GREYS,
    binned_hazard_map,
    contrast_map,
    contrast_pair_figure,
    contrast_small_multiples,
    flooded_in_one_only_pair_map,
)
from fast_track_eda.figures_attribution import attribution_spread_map, negative_count_map
from fast_track_eda.network import AGREEMENT_CLASSES  # noqa: F401  (import keeps the network module in the suite)
from fast_track_eda.network_figures import network_companion_scatter, network_figures
from fast_track_eda.tests.test_figures import KW as HAZARD_KW
from fast_track_eda.tests.test_figures import LEFT, PAIR, STUDY, assert_rendered_layout
from fast_track_eda.tests import captions
from fast_track_eda.tests.test_figures import result as hazard  # noqa: F401  (fixture)
from fast_track_eda.tests.test_figures_attribution import FAMILIES, GRID, PROJECT
from fast_track_eda.tests.test_figures_attribution import result as attribution  # noqa: F401  (fixture)
from fast_track_eda.tests.test_network_figures import synthetic_network
from fast_track_eda.tests.test_review_1b_1_figure_conventions import _all_attribution_figures

OUTLINE = box(-5, -5, 35, 15)


def _panels(fig):
    return [ax for ax in fig.axes if ax.get_xlabel() == "Easting"]


def _value_meshes(fig):
    """The first mesh each map panel draws: the value mesh."""
    return [next(c for c in ax.collections if isinstance(c, QuadMesh)) for ax in _panels(fig)]


def _bars(fig):
    return [ax for ax in fig.axes if ax not in _panels(fig)]


def _big(result, n=40, spike=50.0):
    """The attribution fixture on an n by n grid whose CI arrays hold one extreme cell in an otherwise small field."""
    rng = np.random.default_rng(1)
    base = rng.uniform(0.0, 0.5, size=(3, n, n)).astype(np.float32)
    base[0, 0, 0] = spike
    entry = result.families[FAMILIES[0], 1]
    family = replace(entry, median=base, spread=base, point=base, eligible=np.full((n, n), 3, "u1"))
    big = replace(
        result,
        families={key: family for key in result.families},
        domains={name: np.ones((n, n), bool) for name in FAMILIES},
    )
    grid = replace(GRID, x=3697000.0 + np.arange(n) * 5.0, y=1060000.0 + np.arange(n) * 5.0)
    return big, grid, base


def test_the_spread_map_range_is_the_pooled_99th_percentile_with_the_bar_extended_for_the_extreme_cell(attribution):  # noqa: F811
    # DR-47 (2), T57: every quantity without a table range is drawn to the 99th percentile of the finite values
    # pooled over the figure's panels, never to the maximum, so one extreme cell cannot flatten the map.
    big, grid, base = _big(attribution)
    study = np.ones(base.shape[1:], bool)
    fig = attribution_spread_map(
        big,
        (PROJECT, FAMILIES[0]),
        1,
        grid,
        threshold=0.01,
        outline=box(3697000, 1060000, 3697200, 1060200),
        study_area=study,
    )
    norm = _value_meshes(fig)[0].norm
    assert norm.vmax == pytest.approx(np.percentile(base.ravel(), 99))
    assert norm.vmax < base.max()
    assert _value_meshes(fig)[0].colorbar.extend == "max"


def test_the_negative_count_map_range_is_the_pooled_99th_percentile_with_the_bar_extended_for_the_extreme_cell():
    n = 40
    counts = np.random.default_rng(2).integers(0, 4, size=(n, n)).astype(np.float64)
    counts[0, 0] = 1000.0
    grid = replace(GRID, x=3697000.0 + np.arange(n) * 5.0, y=1060000.0 + np.arange(n) * 5.0)
    fig = negative_count_map(
        grid,
        [counts] * 4,
        (0, 0.001, 0.01, 0.03),
        np.ones((n, n), bool),
        label="example",
        outline=box(3697000, 1060000, 3697200, 1060200),
        study_area=np.ones((n, n), bool),
    )
    norm = _value_meshes(fig)[0].norm
    assert norm.vmax == pytest.approx(np.percentile(np.tile(counts.ravel(), 4), 99))
    assert norm.vmax < counts.max()
    assert _value_meshes(fig)[0].colorbar.extend == "max"


def test_a_companion_scatter_draws_every_point_inside_its_axes_not_on_the_edge():
    # DR-25: per-element points of the tight against the loose value. The largest element and a zero must be
    # whole markers, so the axes leave room beyond the data on both ends.
    tight = np.array([[0.0, 2.0, 8.0], [1.0, 3.0, 9.0], [2.0, 4.0, 5.0], [0.0, 1.0, 7.0]])
    loose = tight * 1.1
    fig = network_companion_scatter(tight, loose, (1, 2, 5, 10), variable="max_flow")
    for ax, x, y in zip(fig.axes, loose, tight, strict=True):
        low, high = ax.get_xlim()
        assert low < min(x.min(), y.min()) and max(x.max(), y.max()) < high, (low, high)
        low, high = ax.get_ylim()
        assert low < min(x.min(), y.min()) and max(x.max(), y.max()) < high, (low, high)


def test_the_layout_helper_still_refuses_a_map_under_the_landed_55_percent_floor():
    # DR-38: the landed floor (a map at least 55% of the widest map its column and row allow) survives the rows and
    # columns migration; a panel at about 45% is refused.
    fig = Figure(figsize=(10, 5), layout="none")
    ax = fig.add_axes([0.1, 0.5, 0.225, 0.45])
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Easting", ylabel="Northing")
    ax.tick_params(labelbottom=False, labelleft=False)
    ideal = min(fig.bbox.width, fig.bbox.height)
    FigureCanvasAgg(fig).draw()
    assert 0.4 * ideal < ax.bbox.width < 0.55 * ideal
    with pytest.raises(AssertionError):
        assert_rendered_layout(fig)


def _every_map(attribution, hazard):  # noqa: F811
    figs = dict(_all_attribution_figures(attribution))
    kw = {"threshold": 0.01, "outline": HAZARD_KW["outline"], "study_area": STUDY}
    figs["hazard-binned"] = binned_hazard_map(hazard, LEFT, 10, **kw)
    figs["contrast"] = contrast_map(hazard, PAIR, 10, **kw)
    figs["contrast-small"] = contrast_small_multiples(hazard, PAIR, (1, 2, 5, 10), rendering="binned", **kw)
    figs["contrast-pair"] = contrast_pair_figure(hazard, [PAIR, PAIR], (1, 2, 5, 10), rendering="continuous", **kw)
    figs["flooded-pair"] = flooded_in_one_only_pair_map(
        hazard, [PAIR, PAIR], 10, thresholds=(0.01, 0.03, 0.1), outline=HAZARD_KW["outline"], study_area=STUDY
    )
    network = synthetic_network("p", tuple(range(2000, 2018)), exchange=True)
    grid = replace(GRID, x=np.arange(5.0), y=np.arange(2.0))
    for index, (_, figure) in enumerate(network_figures(network, {"p": grid}, outline=box(-1, -1, 5, 2))):
        figs[f"network-{index}"] = figure
    return figs


def test_every_map_figure_has_no_coordinate_tick_labels_one_scale_bar_on_its_lower_left_panel_and_no_grey_legend_entry(
    attribution,  # noqa: F811
    hazard,  # noqa: F811
):
    # T59 rows 4, 6 and 23 over every kind the layer draws, not the three kinds the coder's arm uses.
    for name, fig in _every_map(attribution, hazard).items():
        FigureCanvasAgg(fig).draw()
        panels = _panels(fig)
        for ax in panels:
            for axis in (ax.xaxis, ax.yaxis):
                assert not [t.get_text() for t in axis.get_ticklabels() if t.get_text()], name
        bars = [(ax, a) for ax in panels for a in ax.artists if isinstance(a, AnchoredSizeBar)]
        assert len(bars) == 1, (name, len(bars))
        lowest = min(ax.get_position().y0 for ax in panels)
        leftmost = min(ax.get_position().x0 for ax in panels if abs(ax.get_position().y0 - lowest) < 1e-6)
        host = bars[0][0].get_position()
        assert abs(host.y0 - lowest) < 1e-6 and abs(host.x0 - leftmost) < 1e-6, name
        assert not captions(fig) or name.startswith("network-"), name
        legends = [*fig.legends, *(ax.get_legend() for ax in panels if ax.get_legend())]
        for legend in legends:
            for patch in legend.get_patches():
                assert to_rgb(patch.get_facecolor()[:3]) not in {to_rgb(grey) for grey in GREYS}, name


def test_the_dark_grey_outside_layer_lies_above_the_values_and_the_light_grey_beneath(hazard):  # noqa: F811
    inside = STUDY.copy()
    inside[:, 0] = False
    fig = binned_hazard_map(hazard, LEFT, 10, threshold=0.01, outline=HAZARD_KW["outline"], study_area=inside)
    (ax,) = _panels(fig)
    meshes = [c for c in ax.collections if isinstance(c, QuadMesh)]
    value = meshes[0]
    dark = [m for m in meshes if [to_rgb(c) for c in m.get_cmap().colors] == [to_rgb(GREY_OUTSIDE)]]
    assert len(dark) == 1 and dark[0].get_zorder() > value.get_zorder()
    light = [m for m in meshes[1:] if m is not dark[0]]
    assert all(m.get_zorder() < value.get_zorder() for m in light)


def _square_domain_result(n=60):
    """Two contrasts of one project on a roughly square watershed grid in project coordinates (the deck's geometry)."""
    from fast_track_eda.hazard import FamilyHazard, HazardResult, Interval, ProjectGrid

    x, y = 3697000.0 + np.arange(n) * 30.0, 1060000.0 + np.arange(n) * 30.0
    grid = ProjectGrid(np.array(["e"]), tuple(range(18)), x, y, "EPSG:32147", "d")
    rng = np.random.default_rng(0)
    a, b, c = ("combined", "tritonswmm"), ("combined", "triton_only"), ("combined", "triton_loose")

    def family(scale):
        depth = (rng.uniform(0, 0.6, (4, n, n)) * scale).astype(np.float32)
        return FamilyHazard(depth, depth, depth, np.empty(0), np.empty(0))

    families = {a: family(1.0), b: family(0.9), c: family(0.8)}
    intervals = {}
    for key in ((a, b), (a, c)):
        delta = families[key[0]].point - families[key[1]].point
        intervals[key] = Interval(delta, delta, delta)
    result = HazardResult((1, 2, 5, 10), 1, 20, 0.05, {"combined": grid}, families, intervals)
    return result, [(a, b), (a, c)], np.ones((n, n), bool), box(x[0], y[0], x[-1], y[-1])


def test_the_row_headings_of_the_pair_figures_are_distinct_whole_and_clear_of_the_northing_label():
    # The 3c.2 reviewer's F1: each row is named inside the image. Checked on the deck's square geometry, where
    # panels are widest, on the renderer's extents: no heading overlaps the y label or leaves the 1000 x 500 canvas.
    result, keys, study, outline = _square_domain_result()
    figures = (
        contrast_pair_figure(
            result, keys, (1, 2, 5, 10), threshold=0.01, rendering="binned", outline=outline, study_area=study
        ),
        flooded_in_one_only_pair_map(result, keys, 10, thresholds=(0.01, 0.1, 0.3), outline=outline, study_area=study),
    )
    for fig in figures:
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        renderer = canvas.get_renderer()
        panels = _panels(fig)
        columns = len({round(ax.get_position().x0, 3) for ax in panels})
        headings = [t for ax in panels[::columns] for t in ax.texts if t.get_rotation() == 90]
        assert len(headings) == 2
        assert len({" ".join(t.get_text().split()) for t in headings}) == 2
        for heading, ax in zip(headings, panels[::columns], strict=True):
            box_ = heading.get_window_extent(renderer)
            assert box_.x0 >= 0 and box_.y0 >= 0 and box_.x1 <= fig.bbox.x1 and box_.y1 <= fig.bbox.y1
            assert not box_.overlaps(ax.yaxis.label.get_window_extent(renderer))
