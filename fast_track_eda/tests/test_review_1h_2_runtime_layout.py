"""Reviewer tests for chunk 1h.2 (G89 Q2): the accumulated-cost and TRITON split figures on the full 16-group roster.

Independent of the coder's tests: every drawn text is at the house size (12 pt, DR-73), the figures draw without a
layout warning, and the accumulated figures keep their unit label and their positive bar heights.
"""

import io
import warnings

import matplotlib as mpl
import pytest

from fast_track_eda import runtime
from fast_track_eda.tests.test_runtime import roster_figures

TEXT_SIZE = 12
NAMES = ["accumulated wall", "accumulated core", "triton split"]


@pytest.fixture(scope="module")
def figures(tmp_path_factory):
    return roster_figures(tmp_path_factory.mktemp("roster"))[0]


@pytest.mark.parametrize("name", NAMES)
def test_every_drawn_text_is_at_least_twelve_points(figures, name):
    fig = figures[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.savefig(io.BytesIO())
    small = [
        (text.get_text()[:40], text.get_fontsize())
        for text in fig.findobj(mpl.text.Text)
        if text.get_visible() and text.get_text() and text.get_fontsize() < TEXT_SIZE
    ]
    assert not small, small


@pytest.mark.parametrize("name", ["accumulated wall", "accumulated core"])
def test_accumulated_bars_keep_the_unit_label_and_positive_heights(figures, name):
    fig = figures[name]
    assert all(patch.get_width() > 0 for patch in fig.axes[0].patches)
    unit_label = runtime._view("wall" if "wall" in name else "core")[2]
    assert [text.get_text() for text in fig.texts] == [f"{unit_label}\nMember labels: minimum element area for pruning"]
