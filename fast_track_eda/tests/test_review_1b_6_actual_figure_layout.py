"""Independent review of 1b.6 (G89 Q2): the figures a notebook cell shows at their real label lengths.

Each check reads the saved image or the drawn artists of the notebook 01 (hazard and network), 02 (attribution) and
03 (resolution) figures, so a label that loses a word or unit, text below 12 pt, a legend over a plotted mark or over
another legend, and ink on the saved image's border are each a failure of their own.
"""

from io import BytesIO

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.image import imread
from matplotlib.patches import Patch
from matplotlib.text import Text
from shapely.geometry import box

from fast_track_eda.figures import TEXT_SIZE, MapScale, figure_png, map_panels, panel_legend
from fast_track_eda.figures_attribution import (
    NEGATIVE_BINS,
    negative_by_event_type_figure,
    negative_deficit_histogram,
    negative_joint_histogram,
)
from fast_track_eda.figures_resolution import member_exchange_figure, rank_agreement_figure
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.network_figures import PLAIN_LABELS
from fast_track_eda.resolution import RankAgreement

NY, NX = 537, 551  # the notebooks' grid at 3.5 m
GRID = ProjectGrid(
    np.array(["e"]),
    tuple(range(2001, 2019)),
    3697000.0 + np.arange(NX) * 3.5,
    1060000.0 + np.arange(NY) * 3.5,
    "EPSG:32147",
    "d",
)

# Colour-bar names as the three notebooks draw them: composed plain statistic names (01, 03) and the attribution
# scale names (02), the longest of each family.
BAR_LABELS = (
    f"Difference in {PLAIN_LABELS['coupling_exchange_volume_net']}",
    f"CI width of {PLAIN_LABELS['max_height_above_crown']}",
    PLAIN_LABELS["duration_proxy"],
    "Cell-events where the single-driver run is deeper",
    "Events with negative compound depth",
    "Unique events in the interval",
    "Interval width (m)",
)

# The per-panel legends of the notebook 02 event-class maps: the coloured classes of each rule, at their real wording.
THRESHOLD_LEGEND = ("pluvial", "coastal", "compound", "each alone")


def _map(label, panels, names=None):
    scale = MapScale(mpl.colormaps["viridis"], Normalize(0, 1), label)
    plane = np.linspace(0, 1, NX)[None, :] * np.ones((NY, 1))
    return map_panels(
        "review",
        GRID,
        [plane] * panels,
        names or [""] * panels,
        [scale] * panels,
        outline=box(GRID.x[0], GRID.y[0], GRID.x[-1], GRID.y[-1]),
        study_area=np.ones((NY, NX), dtype=bool),
    )


def _ink_on_border(figure):
    alpha = imread(BytesIO(figure_png(figure)), format="png")[..., 3]
    edges = {"top": alpha[0], "bottom": alpha[-1], "left": alpha[:, 0], "right": alpha[:, -1]}
    return {name: float(edge.max()) for name, edge in edges.items() if edge.max() > 0}


def _drawn(figure):
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return canvas.get_renderer()


def _colourbar(figure):
    (bar,) = [ax for ax in figure.axes if ax.get_label() == "<colorbar>"]
    return bar


@pytest.mark.parametrize("panels", [1, 2, 3])
@pytest.mark.parametrize("label", BAR_LABELS)
def test_a_real_colourbar_name_keeps_every_word_and_unit_at_12_pt_inside_the_saved_image(label, panels):
    figure = _map(label, panels)
    drawn = _colourbar(figure).xaxis.label
    assert " ".join(drawn.get_text().split()) == label
    assert drawn.get_fontsize() == TEXT_SIZE
    renderer = _drawn(figure)
    lines = drawn.get_text().split("\n")
    widest = max(
        renderer.get_text_width_height_descent(line, drawn.get_fontproperties(), ismath=False)[0] for line in lines
    )
    assert widest <= _colourbar(figure).get_window_extent(renderer).width
    assert not _ink_on_border(figure)


def test_a_wrapped_colourbar_name_does_not_touch_the_tick_labels_above_it():
    figure = _map(BAR_LABELS[0], 1)
    renderer = _drawn(figure)
    bar = _colourbar(figure)
    name = bar.xaxis.label.get_window_extent(renderer)
    ticks = [t.get_window_extent(renderer) for t in bar.get_xticklabels() if t.get_text()]
    assert ticks
    assert not [t for t in ticks if t.overlaps(name)]


def _legends_of(figure):
    return [*figure.legends, *(ax.get_legend() for ax in figure.axes if ax.get_legend() is not None)]


def _marks(ax):
    """The display points of what an axes plots: each line's points and each filled band or bar outline."""
    points = []
    for line in ax.lines:
        points.extend(map(tuple, ax.transData.transform(np.column_stack([line.get_xdata(), line.get_ydata()]))))
    for collection in ax.collections:
        for path in collection.get_paths():
            points.extend(map(tuple, collection.get_transform().transform(path.vertices)))
    for patch in ax.patches:
        points.extend(map(tuple, patch.get_patch_transform().transform(patch.get_path().vertices)))
    return points


def _rank_and_exchange():
    series = {
        member: tuple(RankAgreement(rho, n) for rho, n in zip(values, (1079, 700, 400, 166), strict=True))
        for member, values in zip(
            ("t0p05", "t0p1", "t0p2", "t0p5"),
            ((0.99, 0.98, 0.97, 0.96), (0.98, 0.97, 0.96, 0.95), (0.96,) * 4, (0.95,) * 4),
            strict=True,
        )
    }
    curves = {
        name: (np.array([1.0, 2, 3, 4]) + shift, np.array([0.5, 1.5, 2.5, 3.5]), np.array([1.5, 2.5, 3.5, 4.5]))
        for shift, name in enumerate(("full network", "t0p1 pruned network", "t0p2 pruned network"))
    }
    return [
        rank_agreement_figure(series, (1.0, 2.0, 5.0, 10.0), label="rank"),
        member_exchange_figure((1.0, 2.0, 5.0, 10.0), curves, quantity="volume"),
    ]


def _histograms():
    return [
        negative_by_event_type_figure(
            ["surge", "rain", "compound"], [10, 5, 7], [4, 8, 6], [1000, 500, 700], label="x"
        ),
        negative_deficit_histogram(np.arange(NEGATIVE_BINS), (0.001, 0.01), label="x"),
        negative_joint_histogram(np.ones((NEGATIVE_BINS, NEGATIVE_BINS)), label="x"),
    ]


@pytest.mark.parametrize("make", [_rank_and_exchange, _histograms], ids=["resolution", "attribution"])
def test_no_chart_legend_covers_a_plotted_point_band_or_bar_and_the_image_is_whole(make):
    for figure in make():
        renderer = _drawn(figure)
        (legend,) = _legends_of(figure)
        box_ = legend.get_window_extent(renderer)
        under = [(x, y) for ax in figure.axes for x, y in _marks(ax) if box_.contains(x, y)]
        assert not under, "a plotted mark lies under the legend"
        assert not _ink_on_border(figure)


def _small_texts(figure):
    _drawn(figure)
    return {
        text.get_text(): text.get_fontsize()
        for text in figure.findobj(Text)
        if text.get_visible() and text.get_text().strip() and text.get_fontsize() < TEXT_SIZE
    }


@pytest.mark.parametrize("make", [_rank_and_exchange, _histograms], ids=["resolution", "attribution"])
def test_every_text_of_the_repaired_chart_figures_is_at_least_12_pt(make):
    for figure in make():
        assert not _small_texts(figure)


def _three_panel_legend_map(headers):
    figure = _map("Depth (m)" if headers else BAR_LABELS[0], 3, headers)
    handles = [Patch(color=color, label=name) for color, name in zip("rbgk", THRESHOLD_LEGEND, strict=True)]
    for ax in figure.axes[:3]:
        panel_legend(ax, handles)
    return figure


def test_every_text_of_a_map_with_a_wrapped_bar_name_and_panel_legends_is_at_least_12_pt():
    assert not _small_texts(_three_panel_legend_map(None))


def test_three_panel_legends_with_real_threshold_wording_clear_each_other_the_headers_and_the_border():
    figure = _three_panel_legend_map([f"flooding threshold {value:g} m,\n10-year event" for value in (0.05, 0.1, 0.3)])
    renderer = _drawn(figure)
    panels = figure.axes[:3]
    legends = [ax.get_legend().get_window_extent(renderer) for ax in panels]
    for i, first in enumerate(legends):
        assert not [j for j, other in enumerate(legends) if j > i and first.overlaps(other)]
        for ax in panels:
            assert first.y0 >= ax.get_window_extent(renderer).y1 - 0.5, "legend over a map"
            for text in ax.texts:
                if tuple(text.get_position()) == (0.5, 1.0):
                    assert not text.get_window_extent(renderer).overlaps(first)
    assert not _ink_on_border(figure)
