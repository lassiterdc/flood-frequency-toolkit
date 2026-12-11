"""Reviewer tests for chunk 1b.4 (C36): the notebook interfaces of the attribution figures, on the real event dates.

The coder's layout check uses synthetic dates. These tests read the combined bundle's real events.csv (71 events) and
match the six named events to it by their DR-54 start dates, then draw the event map at the notebook's layout (four
panels, a 537 x 551 grid, the kit figure size) and measure the renderer's label boxes. They skip without the stash.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from shapely import box

from fast_track_eda.figures_attribution import event_colour_scale, event_id_map, event_keys, event_lookup_table
from fast_track_eda.hazard import ProjectGrid

EVENTS_CSV = Path.home() / "data/bundle_stash_3c2run/norfolk_observed_combined/events.csv"
NAMED_DATES = {
    "Isabel": "2003-09-17",
    "November 2009 nor'easter": "2009-11-11",
    "Irene": "2011-08-27",
    "Hermine": "2016-09-02",
    "Matthew": "2016-10-08",
    "Dorian": "2019-09-06",
}
pytestmark = pytest.mark.skipif(not EVENTS_CSV.exists(), reason="the combined bundle's events.csv is not in the stash")


def _real_events():
    events = pd.read_csv(EVENTS_CSV)
    starts = pd.to_datetime(events["event_start"])
    ids = events["event_id"].tolist()
    named = {}
    for name, date in NAMED_DATES.items():
        (row,) = np.flatnonzero(starts.dt.strftime("%Y-%m-%d") == date)
        named[ids[row]] = name
    return ids, starts.dt.strftime("%Y-%m-%d %H:%M").tolist(), named, events["event_type"].tolist()


def _notebook_figure(named_labels: bool):
    ids, starts, named, _ = _real_events()
    ny, nx = 537, 551
    grid = ProjectGrid(
        np.array(["e"]),
        tuple(range(2001, 2019)),
        3697000.0 + np.arange(nx) * 3.5,
        1060000.0 + np.arange(ny) * 3.5,
        "EPSG:32147",
        "d",
    )
    plane = np.zeros((ny, nx), dtype=int)
    everywhere = np.ones((ny, nx), dtype=bool)
    outline = box(grid.x[0], grid.y[0], grid.x[-1], grid.y[-1])
    fig = event_id_map(
        grid,
        [plane] * 4,
        (1, 2, 5, 10),
        ids,
        starts,
        named,
        everywhere,
        label="x",
        threshold=0.01,
        outline=outline,
        study_area=everywhere,
    )
    if named_labels:
        events = event_colour_scale(ids, starts, named)
        bar = fig.axes[-1]
        bar.set_xticklabels(
            [
                named.get(ids[int(events.order[t])], text)
                for t, text in zip(events.ticks, events.tick_labels, strict=True)
            ]
        )
        for tick in bar.xaxis.get_major_ticks():
            tick.set_pad(3.5)
    return fig


def _boxes(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    bar = fig.axes[-1]
    return [(t.get_text(), t.get_window_extent(renderer)) for t in bar.get_xticklabels() if t.get_text()]


def test_the_real_event_dates_give_keys_one_to_six_in_date_order_and_the_dates_at_both_ends():
    ids, starts, named, types = _real_events()
    keys = event_keys(ids, starts, named)
    by_name = {named[event]: key for event, key in keys.items()}
    assert by_name == {
        "Isabel": 1,
        "November 2009 nor'easter": 2,
        "Irene": 3,
        "Hermine": 4,
        "Matthew": 5,
        "Dorian": 6,
    }
    table = event_lookup_table(ids, starts, types, named)
    assert list(table["event_start"])[0] == "2001-06-15" and list(table["event_start"])[-1] == "2023-12-17"
    assert [named_row for named_row in table[table["key"] != ""]["name"]] == list(NAMED_DATES)


def test_on_the_real_dates_the_key_labels_do_not_overlap_and_keep_a_gap_at_the_notebook_layout():
    fig = _notebook_figure(named_labels=False)
    boxes = _boxes(fig)
    assert [text for text, _ in boxes] == ["2001-06-15", "1", "2", "3", "4", "5", "6", "2023-12-17"]
    assert tuple(fig.get_size_inches()) == (10, 5) and len([a for a in fig.axes if a.get_xlabel() == "Easting"]) == 4
    for (a, box_a), (b, box_b) in combinations(boxes, 2):
        assert not box_a.overlaps(box_b), (a, b)
    ordered = sorted(boxes, key=lambda item: item[1].x0)
    for (a, first), (b, second) in zip(ordered, ordered[1:], strict=False):
        if abs(first.y0 - second.y0) < 1:  # two labels on one row
            assert second.x0 - first.x1 >= 2, (a, b, "labels on one row closer than 2 px")


def test_on_the_real_dates_the_named_labels_overlap_as_the_negative_control_says():
    boxes = _boxes(_notebook_figure(named_labels=True))
    overlapping = {frozenset((a, b)) for (a, box_a), (b, box_b) in combinations(boxes, 2) if box_a.overlaps(box_b)}
    assert overlapping, "the negative control must find overlaps among the names"
