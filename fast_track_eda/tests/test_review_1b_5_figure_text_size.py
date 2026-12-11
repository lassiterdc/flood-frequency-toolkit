"""Reviewer tests for chunk 1b.5 (C47): every figure text is 12 pt or more, on the real event dates (DR-47, DR-73).

The coder's overlap test uses synthetic dates. These tests read the combined bundle's real 71-event events.csv, match
the six named events by their start dates, and draw the event map at the notebook's layout. They also scan the source of
figures.py and figures_attribution.py for any explicit text size under 12.
"""

import ast
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from shapely import box

from fast_track_eda import figures, figures_attribution
from fast_track_eda.figures import (
    FIGURE_STYLE,
    TEXT_SIZE,
    continuous_hazard_map,
)
from fast_track_eda.figures_attribution import event_colour_scale, event_id_map
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.tests.test_figures import LEFT, OUTLINE, STUDY
from fast_track_eda.tests.test_figures import result as hazard  # noqa: F401  (fixture)

EVENTS_CSV = Path.home() / "data/bundle_stash_3c2run/norfolk_observed_combined/events.csv"
NAMED_DATES = ("2003-09-17", "2009-11-11", "2011-08-27", "2016-09-02", "2016-10-08", "2019-09-06")
_SIZE_WORDS = {"xx-small": 6.9, "x-small": 8.3, "small": 10.0, "smaller": 10.0}  # at the default 12 pt: names are < 12


def _texts(fig):
    FigureCanvasAgg(fig).draw()
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def test_no_explicit_text_size_in_the_two_modules_is_a_literal_under_12_or_a_relative_size_word():
    # DR-47/DR-73: the explicit sites are not only the ones the coder listed. Any fontsize, labelsize, set_size or
    # FontProperties(size=) given a number under 12, or a size word (small, x-small ...), is a defect.
    offenders = []
    for module in (figures, figures_attribution):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            pairs = [(kw.arg, kw.value) for kw in node.keywords if kw.arg in {"fontsize", "labelsize", "size"}]
            if isinstance(node.func, ast.Attribute) and node.func.attr == "set_size" and node.args:
                pairs.append(("set_size", node.args[0]))
            for name, value in pairs:
                if isinstance(value, ast.Constant) and isinstance(value.value, int | float) and value.value < 12:
                    offenders.append((module.__name__, node.lineno, name, value.value))
                if isinstance(value, ast.Constant) and value.value in _SIZE_WORDS:
                    offenders.append((module.__name__, node.lineno, name, value.value))
    assert not offenders, offenders


def _real_events():
    events = pd.read_csv(EVENTS_CSV)
    starts = pd.to_datetime(events["event_start"])
    ids = events["event_id"].tolist()
    named = {}
    for name, date in zip(
        ("Isabel", "November 2009 nor'easter", "Irene", "Hermine", "Matthew", "Dorian"), NAMED_DATES, strict=True
    ):
        (row,) = np.flatnonzero(starts.dt.strftime("%Y-%m-%d") == date)
        named[ids[row]] = name
    return ids, starts.dt.strftime("%Y-%m-%d %H:%M").tolist(), named


def _notebook_figure(panels):
    ids, starts, named = _real_events()
    ny, nx = 537, 551
    grid = ProjectGrid(
        np.array(["e"]),
        tuple(range(2001, 2019)),
        3697000.0 + np.arange(nx) * 3.5,
        1060000.0 + np.arange(ny) * 3.5,
        "EPSG:32147",
        "d",
    )
    everywhere = np.ones((ny, nx), dtype=bool)
    fig = event_id_map(
        grid,
        [np.zeros((ny, nx), dtype=int)] * panels,
        (1, 2, 5, 10)[:panels],
        ids,
        starts,
        named,
        everywhere,
        label="x",
        threshold=0.01,
        outline=box(grid.x[0], grid.y[0], grid.x[-1], grid.y[-1]),
        study_area=everywhere,
    )
    return fig


def _overlaps(fig):
    renderer = FigureCanvasAgg(fig).get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in _texts(fig)]
    return [(a, b) for (a, box_a), (b, box_b) in combinations(boxes, 2) if box_a.overlaps(box_b)]


@pytest.mark.skipif(not EVENTS_CSV.exists(), reason="the combined bundle's events.csv is not in the stash")
@pytest.mark.parametrize("panels", [4, 1])
def test_on_the_real_event_dates_every_text_of_the_event_map_is_12_pt_and_no_two_text_boxes_overlap(panels):
    fig = _notebook_figure(panels)
    assert all(t.get_fontsize() >= 12 for t in _texts(fig)), [
        (t.get_text(), t.get_fontsize()) for t in _texts(fig) if t.get_fontsize() < 12
    ]
    assert not _overlaps(fig), _overlaps(fig)
    labels = [t.get_text() for t in fig.axes[-1].get_xticklabels() if t.get_text()]
    assert labels[0] == "2001-06-15" and labels[-1] == "2023-12-17" and labels[1:-1] == list("123456")


@pytest.mark.skipif(not EVENTS_CSV.exists(), reason="the combined bundle's events.csv is not in the stash")
def test_the_negative_control_the_names_as_bar_labels_at_12_pt_overlap_on_the_real_dates():
    # The keys 1 to 6 replace the names because the names collide (M54). At 12 pt the names still collide on the real
    # dates with the bar's two label rows in place, so the control is real. Advisory: a single row of the short keys
    # does not collide either, so the two rows are not what keeps the keys apart.
    ids, starts, named = _real_events()
    fig = _notebook_figure(4)
    events = event_colour_scale(ids, starts, named)
    names = [
        named.get(ids[int(events.order[t])], text) for t, text in zip(events.ticks, events.tick_labels, strict=True)
    ]
    fig.axes[-1].set_xticklabels(names)
    renderer = FigureCanvasAgg(fig).get_renderer()
    bar = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.axes[-1].get_xticklabels() if t.get_text()]
    assert [(a, b) for (a, box_a), (b, box_b) in combinations(bar, 2) if box_a.overlaps(box_b)]


@pytest.mark.skipif(not EVENTS_CSV.exists(), reason="the combined bundle's events.csv is not in the stash")
def test_the_event_bar_rows_and_tick_size_change_neither_the_event_order_the_colours_nor_the_tick_positions():
    ids, starts, named = _real_events()
    scale = event_colour_scale(ids, starts, named)
    by_date = sorted(range(len(ids)), key=lambda i: (starts[i], i))
    assert [int(i) for i in scale.order] == by_date and scale.scale.cmap.N == 71
    fig = _notebook_figure(4)
    bar = fig.axes[-1]
    assert [int(round(t)) for t in bar.get_xticks()] == list(scale.ticks)
    assert (scale.scale.norm.vmin, scale.scale.norm.vmax) == (-0.5, 70.5)


def test_the_continuous_colour_bar_tick_cap_leaves_the_norm_and_the_extend_unchanged(hazard):  # noqa: F811
    # shared_colorbar now caps a continuous bar at four tick intervals; the range and extension must stay those of
    # scale_range, for a linear and for a log depth scale.
    kw = {"threshold": 0.01, "outline": OUTLINE, "study_area": STUDY}
    for scale in ("linear", "log"):
        fig = continuous_hazard_map(hazard, LEFT, 10, scale=scale, **kw)
        FigureCanvasAgg(fig).draw()
        mesh = next(c for ax in fig.axes for c in ax.collections if getattr(c, "colorbar", None) is not None)
        norm = mesh.norm
        ticks = [t for t in mesh.colorbar.ax.get_xticks() if norm.vmin <= t <= norm.vmax]
        assert 2 <= len(ticks) <= 5, (scale, ticks)
        labels = [t.get_text() for t in mesh.colorbar.ax.get_xticklabels() if t.get_text()]
        assert labels and all(t.get_fontsize() >= 12 for t in mesh.colorbar.ax.get_xticklabels() if t.get_text())


def test_the_style_text_sizes_read_the_one_constant():
    assert TEXT_SIZE >= 12
    sizes = {
        k: v for k, v in FIGURE_STYLE.items() if k.endswith(("size", "labelsize", "fontsize")) and "figure" not in k
    }
    assert sizes and all(v == TEXT_SIZE or v == 0 for v in sizes.values()), sizes
