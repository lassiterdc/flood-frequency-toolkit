"""Reviewer tests for chunk 1b.3 (C30): event-based and multi-event figures (DR-54 to DR-57).

The class arrays are written here from Design 82's wording and the coordinator's pinned layout: pluvial 0, coastal 1,
compound 2; each alone 3 in the four-class array; tie 3 in the dominance array; no class is the code just above the
last class; deeper-run codes pluvial 0, coastal 1, both 2, not negative 3. They never come from the coder's helpers.
"""

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_hex
from shapely import box

from fast_track_eda.figures import GREY_NO_VALUE, GREY_OUTSIDE
from fast_track_eda.figures_attribution import (
    event_class_maps,
    event_colour_scale,
    event_id_map,
    negative_by_event_type_figure,
    negative_event_map,
)
from fast_track_eda.hazard import ProjectGrid

X = 3697000.0 + np.arange(4) * 500.0
Y = 1060000.0 + np.arange(2) * 500.0
GRID = ProjectGrid(np.array(["e"]), tuple(range(2001, 2019)), X, Y, "EPSG:32147", "d")
OUTLINE = box(X[0] - 100, Y[0] - 100, X[-1] + 100, Y[-1] + 100)
STUDY = np.ones((2, 4), bool)
DOMAIN = np.array([[True, True, True, False], [True, True, True, False]])
T = 0.01
NAMED_DATES = {  # DR-54: the six named events of named_events.csv
    "Isabel": "2003-09-17",
    "November 2009 nor'easter": "2009-11-11",
    "Irene": "2011-08-27",
    "Hermine": "2016-09-02",
    "Matthew": "2016-10-08",
    "Dorian": "2019-09-06",
}


def _panels(fig):
    return [ax for ax in fig.axes if ax.get_xlabel() == "Easting"]


def _bars(fig):
    return [ax for ax in fig.axes if ax not in _panels(fig)]


def _value_mesh(ax):
    return next(c for c in ax.collections if isinstance(c, QuadMesh))


def _colours(ax):
    """The hex colour the value mesh paints in each cell of one panel."""
    mesh = _value_mesh(ax)
    array = mesh.get_array()
    values, masked = np.ma.getdata(array).reshape(2, 4), np.ma.getmaskarray(array).reshape(2, 4)
    painted = np.vectorize(lambda v: to_hex(mesh.cmap(mesh.norm(v))) if np.isfinite(v) else "masked")(values)
    return np.where(masked, "masked", painted)


def _classify(pluvial, coastal, combined, threshold):
    """DR-54's three class arrays from one event's depths, with the pinned codes (a reference written from the text)."""
    p_hit, k_hit = pluvial >= threshold, coastal >= threshold
    four = np.select([p_hit & ~k_hit, k_hit & ~p_hit, ~p_hit & ~k_hit, p_hit & k_hit], [0, 1, 2, 3])
    three = np.where(p_hit & k_hit, np.where(pluvial >= coastal, 0, 1), four)
    fractions = np.stack([pluvial / combined, coastal / combined, (combined - np.maximum(pluvial, coastal)) / combined])
    fractions[2] = np.where(fractions[2] < 0, -np.inf, fractions[2])  # a negative compound never wins
    top = fractions.max(axis=0)
    ties = (fractions == top).sum(axis=0) > 1
    dominance = np.where(ties, 3, fractions.argmax(axis=0))
    below = combined < threshold  # cells with no class: the code just above the last class
    return (
        np.where(below, 4, four).astype(np.uint8),
        np.where(below, 3, three).astype(np.uint8),
        np.where(below, 4, dominance).astype(np.uint8),
    )


def test_the_class_maps_paint_the_design_classes_and_the_two_greys_from_arrays_built_from_the_design_text():
    combined = np.array([[0.5, 0.5, 0.5, 0.5], [0.5, 0.005, 0.5, 0.5]])
    pluvial = np.array([[0.2, 0.0, 0.0, 0.3], [0.3, 0.0, 0.2, 0.4]])  # t = 0.01: reaches it where >= 0.01
    coastal = np.array([[0.0, 0.2, 0.0, 0.3], [0.3, 0.0, 0.1, 0.0]])
    four, three, dominance = _classify(pluvial, coastal, combined, T)
    assert four[0].tolist() == [0, 1, 2, 3] and three[0].tolist() == [0, 1, 2, 0]
    fig = event_class_maps(
        GRID, four, three, dominance, DOMAIN, label="x", threshold=T, outline=OUTLINE, study_area=STUDY
    )
    for ax, array, last_class in zip(_panels(fig), (four, three, dominance), (3, 2, 3), strict=True):
        painted = _colours(ax)
        assert (painted[:, 3] == GREY_OUTSIDE).all()  # outside the domain: dark grey
        for row, col in np.argwhere(DOMAIN):
            if array[row, col] > last_class:  # the code just above the last class
                assert painted[row, col] == GREY_NO_VALUE
            else:
                assert painted[row, col] not in (GREY_NO_VALUE, GREY_OUTSIDE)
        coloured = {painted[row, col] for row, col in np.argwhere(DOMAIN) if array[row, col] <= last_class}
        assert len(coloured) == len(
            {array[row, col] for row, col in np.argwhere(DOMAIN) if array[row, col] <= last_class}
        )
    legends = [[t.get_text() for t in ax.get_legend().get_texts()] for ax in _panels(fig)]
    assert legends[0][:3] == ["pluvial", "coastal", "compound"] and "each alone" in legends[0]
    assert legends[2][-1] == "tie"


def test_a_class_code_above_the_pinned_layout_is_refused_rather_than_drawn_as_the_outside_grey():
    # The contract risk: attribution.event_classes is still being built. A three-class array whose no-class code is 4
    # (one above the pin) would draw an in-domain cell in the dark outside grey with no error. Codes beyond the
    # pinned layout can only mean a drifted layout, so the figure must refuse them.
    four = np.array([[0, 1, 2, 3], [4, 4, 0, 1]], dtype=np.uint8)
    drifted_three = np.array([[0, 1, 2, 2], [4, 4, 0, 1]], dtype=np.uint8)  # 4 is not a code of the three-class array
    with pytest.raises(ValueError, match="code"):
        event_class_maps(
            GRID, four, drifted_three, four, DOMAIN, label="x", threshold=T, outline=OUTLINE, study_area=STUDY
        )


def _events(n=71, seed=3):
    """71 events in a shuffled events.csv order spanning 2000 to 2019, the six named events among them."""
    rng = np.random.default_rng(seed)
    pool = [str(pd.Timestamp("2000-01-01") + pd.Timedelta(days=d))[:10] for d in range(365 * 20)]
    pool = [d for d in pool if d not in NAMED_DATES.values() and d < "2019-12-20"]
    starts = sorted(rng.choice(pool, size=n - len(NAMED_DATES) - 1, replace=False).tolist())
    starts += [*NAMED_DATES.values(), "2019-12-20"]  # an unnamed last event, after Dorian
    ids = [f"event_{k:03d}" for k in range(n)]
    order = rng.permutation(n)
    starts = [starts[i] for i in order]
    named = {ids[k]: name for k, start in enumerate(starts) for name, date in NAMED_DATES.items() if start == date}
    return ids, starts, named


def test_the_event_scale_is_jet_sampled_at_the_event_count_ordered_by_start_with_ticks_at_the_design_events():
    ids, starts, named = _events()
    scale = event_colour_scale(ids, starts, named)
    jet = mpl.colormaps["jet"](np.linspace(0, 1, 71))
    np.testing.assert_allclose(scale.scale.cmap.colors, jet)
    by_date = sorted(range(71), key=lambda i: (starts[i], i))
    assert [int(i) for i in scale.order] == by_date  # earliest first
    # DR-56 (iteration 88): the named events carry the keys 1 to 6 in date order, not their names.
    in_date_order = sorted(named, key=lambda event: by_date.index(ids.index(event)))
    expected = {by_date.index(ids.index(event)): str(key) for key, event in enumerate(in_date_order, start=1)}
    expected[0], expected[70] = starts[by_date[0]], starts[by_date[-1]]
    assert dict(zip(scale.ticks, scale.tick_labels, strict=True)) == expected
    assert len(scale.ticks) == 8


def test_event_map_cells_take_the_jet_colour_of_their_event_in_every_panel_whatever_the_csv_order():
    ids, starts, named = _events()
    by_date = sorted(range(71), key=lambda i: (starts[i], i))
    rank = {event: position for position, event in enumerate(by_date)}
    first = np.array([[3, 17, -1, 3], [60, 70, 3, 17]])
    second = np.array([[17, 3, 3, -1], [70, 60, -1, 3]])
    fig = event_id_map(
        GRID, [first, second], (1, 2), ids, starts, named, DOMAIN,
        label="x", threshold=T, outline=OUTLINE, study_area=STUDY,
    )  # fmt: skip
    jet = mpl.colormaps["jet"]
    for ax, plane in zip(_panels(fig), (first, second), strict=True):
        painted = _colours(ax)
        for row, col in np.argwhere(DOMAIN):
            if plane[row, col] >= 0:
                assert painted[row, col] == to_hex(jet(rank[int(plane[row, col])] / 70)), (row, col)
            else:
                assert painted[row, col] == "masked"  # not flooded: the light grey layer shows through
        assert (painted[:, 3] == "masked").all()  # outside the domain: the dark grey layer lies above
    assert not fig.legends and not [ax for ax in _panels(fig) if ax.get_legend()]


def test_a_negative_cell_map_uses_the_three_design_classes_and_the_two_greys_without_legend_entries():
    deeper = np.array([[0, 1, 2, 3], [3, 3, 0, 2]], dtype=np.uint8)  # pluvial 0, coastal 1, both 2, not negative 3
    fig = negative_event_map(GRID, deeper, DOMAIN, label="x", outline=OUTLINE, study_area=STUDY)
    (ax,) = _panels(fig)
    painted = _colours(ax)
    assert painted[0, 3] == painted[1, 3] == GREY_OUTSIDE
    assert painted[1, 0] == painted[1, 1] == GREY_NO_VALUE  # inside the domain, not negative: light grey
    assert len({painted[0, 0], painted[0, 1], painted[0, 2]}) == 3
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "pluvial-only run deeper",
        "coastal-only run deeper",
        "both single-driver runs deeper",
    ]


def test_the_bar_figure_prints_every_share_of_flooded_cell_events_as_a_plain_percent_including_100():
    fig = negative_by_event_type_figure(["surge", "rain"], [1000, 5], [0, 2], [1000, 500], label="x")
    notes = [t.get_text() for t in fig.axes[0].texts]
    assert notes[0] == "100 %", notes  # one bar holding every flooded cell-event of its type
    assert notes[2] == "1 %" and notes[3] == "0.4 %"
