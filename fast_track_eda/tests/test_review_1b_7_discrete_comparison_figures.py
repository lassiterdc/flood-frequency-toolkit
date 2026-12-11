"""Independent review of 1b.7: the discrete return-period comparison figures as grouped bars with shared model names.

Each check reads the drawn artists or the saved image of the actual figure at the real-length model names, so a line
left in a discrete comparison, a bar that does not start at zero, a missing value drawn as zero, a lost interval, a
family with two names or two colours, a legend off the image, text below 12 pt and two cutoffs told apart by colour
alone are each a failure of their own.
"""

from io import BytesIO

import numpy as np
import pytest
from matplotlib.container import BarContainer
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.image import imread
from matplotlib.text import Text

from fast_track_eda import loose_coupling
from fast_track_eda.figures import TEXT_SIZE, figure_png, flooded_area_plot
from fast_track_eda.figures_attribution import (
    NEGATIVE_BINS,
    negative_by_event_type_figure,
    negative_deficit_histogram,
)
from fast_track_eda.figures_resolution import member_exchange_figure, rank_agreement_figure
from fast_track_eda.hazard import FamilyHazard, HazardResult, ProjectGrid
from fast_track_eda.network_figures import PLAIN_LABELS, network_companion_summary
from fast_track_eda.resolution import RankAgreement

TARGETS = (1.0, 2.0, 5.0, 10.0)
FAMILIES = ("tritonswmm", "swmm_only", "triton_only", "triton_loose")
STUDY = np.ones((2, 4), dtype=bool)
MEMBERS = ("full network", "t0p05 pruned network", "t0p1 pruned network", "t0p2 pruned network", "t0p5 pruned network")


def _bars(ax):
    """The bar containers of an axes, in group order, without the error-bar containers that ride beside them."""
    return [c for c in ax.containers if isinstance(c, BarContainer)]


def _drawn(figure):
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return canvas.get_renderer()


def _ink_on_border(figure):
    alpha = imread(BytesIO(figure_png(figure)), format="png")[..., 3]
    edges = {"top": alpha[0], "bottom": alpha[-1], "left": alpha[:, 0], "right": alpha[:, -1]}
    return [name for name, edge in edges.items() if edge.max() > 0]


def _texts_below_12(figure):
    _drawn(figure)
    return {
        t.get_text(): t.get_fontsize()
        for t in figure.findobj(Text)
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < TEXT_SIZE
    }


def _legends(figure):
    return [*figure.legends, *(ax.get_legend() for ax in figure.axes if ax.get_legend() is not None)]


def _legend_names(figure):
    return [" ".join(t.get_text().split()) for legend in _legends(figure) for t in legend.get_texts()]


def _flooded_area_figure():
    depth = np.array([[0.05, 0.1, 0.2, 0.3], [0.11, 0.12, 0.2, 0.1]])
    keys = [("combined", family) for family in FAMILIES]

    def family(scale):
        point = np.stack([depth * scale * (1 + 0.1 * i) for i in range(4)])
        return FamilyHazard(point, point - 0.01, point + 0.02, np.empty(0), np.empty(0))

    grid = ProjectGrid(
        np.array(["one"]), tuple(range(18)), np.array([0, 10, 20, 30]), np.array([40, 0]), "EPSG:26918", "d"
    )
    result = HazardResult(
        TARGETS, 1, 20, 0.05, {"combined": grid}, {key: family(1 + i) for i, key in enumerate(keys)}, {}
    )
    return flooded_area_plot(result, keys, threshold=0.01, study_area=STUDY)


def _flood_volume_figure():
    volumes = {m: [2e6 * (i + 1), 4e6 * (i + 1), 5e6, 6e6] for i, m in enumerate(loose_coupling.MODELS)}
    return loose_coupling.flood_volume_figure(volumes, TARGETS)


def _summary_figure(tight=None):
    if tight is None:
        tight = np.array([[1.0, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]])
    return network_companion_summary(tight, tight + 0.5, TARGETS, variable="coupling_exchange_volume_net")


def _member_figure(gap_at=None):
    curves = {}
    for shift, name in enumerate(MEMBERS):
        point = np.array([1.0, 2, 3, 4]) + shift
        if gap_at is not None and shift == 1:
            point[gap_at] = np.nan
        curves[name] = (point, point - 0.5, point + 1.0)
    return member_exchange_figure(TARGETS, curves, quantity="volume")


def _rank_figure(gap=False):
    series = {}
    for shift, member in enumerate(("t0p05", "t0p1", "t0p2", "t0p5")):
        rho = [0.99 - 0.01 * shift - 0.005 * i for i in range(4)]
        points = [RankAgreement(r, 1000 - 200 * i) for i, r in enumerate(rho)]
        if gap and shift == 1:
            points[2] = RankAgreement(None, 0, reason="too few shared elements")
        series[member] = tuple(points)
    return rank_agreement_figure(series, TARGETS, label="rank")


BAR_FIGURES = {
    "flooded_area": _flooded_area_figure,
    "flood_volume": _flood_volume_figure,
    "companion_summary": _summary_figure,
    "member_exchange": _member_figure,
}


@pytest.mark.parametrize("make", BAR_FIGURES.values(), ids=BAR_FIGURES)
def test_each_discrete_comparison_is_bars_from_zero_with_no_line_series(make):
    figure = make()
    for ax in figure.axes:
        assert not [line for line in ax.lines if len(line.get_xdata()) > 2 and line.get_linestyle() != "None"], "a comparison line is left"
        assert _bars(ax)
        for container in _bars(ax):
            assert all(bar.get_y() == 0 for bar in container)
        assert ax.get_ylim()[0] <= 0.0
    assert not _ink_on_border(figure)


@pytest.mark.parametrize("make", BAR_FIGURES.values(), ids=BAR_FIGURES)
def test_each_discrete_comparison_has_its_bars_side_by_side_and_not_overlapping(make):
    ax = make().axes[0]
    assert len(_bars(ax)) > 1
    centres = np.array([[b.get_x() + b.get_width() / 2 for b in container] for container in _bars(ax)])
    width = _bars(ax)[0][0].get_width()
    assert (np.diff(centres, axis=0) >= width - 1e-9).all()


@pytest.mark.parametrize("make", BAR_FIGURES.values(), ids=BAR_FIGURES)
def test_each_discrete_comparison_is_at_12_pt_with_its_legend_whole_and_clear_of_the_bars(make):
    figure = make()
    assert not _texts_below_12(figure)
    renderer = _drawn(figure)
    (legend,) = _legends(figure)
    box = legend.get_window_extent(renderer)
    assert figure.bbox.x0 <= box.x0 and box.x1 <= figure.bbox.x1 and box.y1 <= figure.bbox.y1
    for ax in figure.axes:
        for patch in ax.patches:
            assert not box.overlaps(patch.get_window_extent(renderer)), "the legend covers a bar"
    assert max(len(line) for t in legend.get_texts() for line in t.get_text().split("\n")) <= 30


def test_a_family_has_one_plain_name_and_one_colour_in_every_figure_that_draws_it():
    figures = [_flooded_area_figure(), _flood_volume_figure(), _summary_figure()]
    for figure in figures:
        assert not [n for n in _legend_names(figure) if "_" in n or n in FAMILIES]
    colours = {}
    for figure in figures:
        for container in _bars(figure.axes[0]):
            colours.setdefault(to_hex(container[0].get_facecolor()), set()).add(container.get_label())
    assert all(len(names) == 1 for names in colours.values()), colours
    assert {PLAIN_LABELS["tritonswmm"], PLAIN_LABELS["swmm_only"]} <= {n for s in colours.values() for n in s}
    names = [name for s in colours.values() for name in s]
    assert len(names) == len(set(names)), "one name has two colours"


@pytest.mark.parametrize("index", [0, 2])
def test_a_missing_member_value_is_a_gap_not_a_zero_bar(index):
    bars = _bars(_member_figure(gap_at=index).axes[0])[1]
    assert np.isnan(bars.datavalues[index])
    assert not np.isfinite(bars[index].get_height()) or bars[index].get_height() != 0


def test_a_return_period_with_no_finite_element_is_a_gap_in_both_summary_panels():
    tight = np.array([[1.0, 2, 3], [2, 3, 4], [np.nan] * 3, [4, 5, 6]])
    for ax in _summary_figure(tight).axes:
        for container in _bars(ax):
            assert np.isnan(container.datavalues[2])
            assert np.isfinite(np.delete(container.datavalues, 2)).all()


def test_member_exchange_keeps_each_bar_interval_as_its_whisker_with_the_bounds_unchanged():
    ax = _member_figure().axes[0]
    for shift, container in enumerate(_bars(ax)):
        point = np.array([1.0, 2, 3, 4]) + shift
        np.testing.assert_allclose(container.datavalues, point)
        (whiskers,) = container.errorbar.lines[2]
        segments = np.array(whiskers.get_segments())
        np.testing.assert_allclose(segments[:, 0, 1], point - 0.5)
        np.testing.assert_allclose(segments[:, 1, 1], point + 1.0)


def test_the_two_summary_panels_are_a_median_and_a_90th_percentile_on_their_own_scales():
    panels = [ax for ax in _summary_figure().axes if _bars(ax)]
    assert [ax.texts[0].get_text() for ax in panels] == ["Median", "90th percentile"]
    assert panels[0].get_ylim() != panels[1].get_ylim()
    name = " ".join(panels[0].get_ylabel().split())
    assert name == PLAIN_LABELS["coupling_exchange_volume_net"]


def test_flooded_area_has_three_depth_panels_with_return_period_ticks_and_its_axis_names():
    figure = _flooded_area_figure()
    assert len(figure.axes) == 3
    for ax in figure.axes:
        assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "5", "10"]
    texts = [t.get_text() for t in figure.findobj(Text)]
    assert "Flooded area (km²)" in texts and "Return period (years)" in texts


def test_rank_agreement_keeps_dodged_points_not_bars_with_the_honest_axis_and_its_gap():
    figure = _rank_figure(gap=True)
    ax = figure.axes[0]
    assert not ax.patches, "a bar of a correlation near 1 has no honest baseline"
    members = [line for line in ax.lines if line.get_linestyle() == "None"]
    assert len(members) == 4
    assert len({tuple(np.round(line.get_xdata() - np.arange(4), 6)) for line in members}) == 4
    assert np.isnan(members[1].get_ydata()[2])
    bottom, top = ax.get_ylim()
    assert top == 1.0 and bottom < 0.99
    (dashed,) = [line for line in ax.lines if line.get_linestyle() == "--"]
    assert set(dashed.get_ydata()) == {1.0}
    assert "too few shared elements" in figure.get_label()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "5", "10"]
    assert all(" (" in text for text in _legend_names(figure))
    assert not _texts_below_12(figure)
    assert not _ink_on_border(figure)


def test_the_cutoff_lines_differ_in_colour_and_in_dash_and_every_cutoff_is_drawn():
    cutoffs = (0.0, 0.001, 0.01, 0.03)
    figure = negative_deficit_histogram(np.arange(NEGATIVE_BINS) + 1, cutoffs, label="x")
    drawn = [line for line in figure.axes[0].lines if line.get_label().startswith("cutoff")]
    assert len(drawn) == len(cutoffs)
    assert len({to_hex(line.get_color()) for line in drawn}) == len(cutoffs)
    assert len({line._unscaled_dash_pattern for line in drawn}) == len(cutoffs)
    assert {line.get_linewidth() for line in drawn} == {2.0}
    assert not _texts_below_12(figure)


def test_event_type_names_are_wrapped_without_losing_a_word_and_the_image_is_whole():
    names = ["storm surge with heavy rainfall", "rain", "compound tropical cyclone"]
    figure = negative_by_event_type_figure(names, [10, 5, 7], [4, 8, 6], [1000, 500, 700], label="x")
    ticks = [t.get_text() for t in figure.axes[0].get_xticklabels()]
    assert [" ".join(t.split()) for t in ticks] == ["sea level with heavy rainfall", *names[1:]]
    assert max(len(line) for t in ticks for line in t.split("\n")) <= 14
    assert not _texts_below_12(figure)
    assert not _ink_on_border(figure)
