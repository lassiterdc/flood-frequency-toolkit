"""Reviewer checks for chunk 2c.1 (figure restyle, DR-14 / AC-C5-1): every figure kind, not one sample.

Migrated by chunk 1b.2 (DR-38, DR-48): a figure is an image, so display_figure emits the image alone and the
label and the 10-year caveat are no longer outputs; the guarantee kept is the deck size, no title and no caveat
drawn in the image.
"""

from base64 import b64decode
from struct import unpack
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from shapely import box

from fast_track_eda.figures import (
    FIGURE_STYLE,
    binned_hazard_map,
    ci_width_map,
    continuous_hazard_map,
    contrast_map,
    display_figure,
    flooded_area_plot,
)
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.network_figures import network_figures

from . import captions
from .test_figures import LEFT, OTHER, PAIR, result  # noqa: F401  (pytest fixture)
from .test_network_figures import synthetic_network

OUTLINE = box(-5, -20, 35, 45)
STUDY = np.ones((2, 4), dtype=bool)


def _depth_figures(hazard):
    yield binned_hazard_map(hazard, LEFT, 10, threshold=0.01, outline=OUTLINE, study_area=STUDY)
    yield binned_hazard_map(hazard, LEFT, 1, threshold=0.01, outline=OUTLINE, study_area=STUDY)
    yield continuous_hazard_map(hazard, OTHER, 10, threshold=0.02, scale="log", outline=OUTLINE, study_area=STUDY)
    yield ci_width_map(hazard, LEFT, 10, threshold=0.01, outline=OUTLINE, study_area=STUDY)
    yield contrast_map(hazard, PAIR, 10, threshold=0.01, outline=OUTLINE, study_area=STUDY)
    yield flooded_area_plot(hazard, [LEFT], threshold=0.01, study_area=STUDY)


def _network_figures():
    project = "test-project"
    years = tuple(range(2000, 2018))
    network = synthetic_network(project, years, exchange=True)
    grid = ProjectGrid(np.array(["storm"]), years, np.arange(5), np.arange(2), "EPSG:32147", "test")
    return [figure for _, figure in network_figures(network, {project: grid}, outline=box(-1, -1, 5, 2))]


def _emitted(figure):
    shown = []
    with patch("IPython.display.display", lambda data, raw=False, metadata=None: shown.append(data)):
        display_figure(figure)
    return shown


def _assert_restyled(figure):
    width, height = figure.get_size_inches()
    # 5 in, or 5.25 in for a one-row map with a figure legend (the legend gap's 12 px of frame height, measured to
    # within 0.005 in of the panel-height fit)
    assert width == FIGURE_STYLE["figure.figsize"][0] == 10 and min(abs(height - 5.0), abs(height - 5.25)) < 5e-3
    assert not figure.get_suptitle()
    assert all(ax.get_title() == "" for ax in figure.axes)
    label = figure.get_label()
    assert label.strip()
    assert not any(text.get_text() == label for text in figure.texts), "title must not also be drawn on the canvas"
    assert not captions(figure)
    shown = _emitted(figure)
    assert [list(data) for data in shown] == [["image/png"]]
    assert all(a <= b for a, b in zip(unpack(">II", b64decode(shown[0]["image/png"])[16:24]), (1000, 520)))


def test_every_depth_figure_kind_is_deck_sized_untitled_and_emits_its_image_alone(result):  # noqa: F811
    figures = list(_depth_figures(result))
    assert len(figures) == 6
    for figure in figures:
        _assert_restyled(figure)


def test_every_network_figure_kind_is_deck_sized_untitled_and_emits_its_image_alone():
    figures = _network_figures()
    assert len(figures) > 10
    for figure in figures:
        _assert_restyled(figure)
        assert "EPSG:32147" in figure.get_label()


def test_a_figure_with_no_label_emits_only_its_image():
    figure = Figure(figsize=FIGURE_STYLE["figure.figsize"])
    figure.subplots()
    assert [list(data) for data in _emitted(figure)] == [["image/png"]]


def test_style_matches_the_deck_kit_table():
    assert FIGURE_STYLE == {
        "font.family": "sans-serif",
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.transparent": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "savefig.dpi": 100,
        "figure.figsize": (10, 5),
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 0,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    }
