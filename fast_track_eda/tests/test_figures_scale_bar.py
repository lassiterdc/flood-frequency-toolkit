"""The scale bar and its label lie off the data, off every tick, label, legend, title and neighbouring panel.

The measurements are taken from the rendered figure (Agg renderer): the bar's window extent against every other
artist's, so a layout that lets the label touch a tick, run through a legend or sit over colored cells fails here
whichever builder drew it.
"""

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.text import Text
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from shapely.geometry import box

from fast_track_eda.figures import (
    TEXT_SIZE,
    binned_hazard_map,
    draw_scale_bar,
    flooded_in_one_only_pair_map,
    seat_axis_labels,
)
from fast_track_eda.figures_attribution import all_events_fraction_map
from fast_track_eda.figures_exposure import depth_class_map
from fast_track_eda.figures_resolution import member_depth_small_multiple
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.network_figures import network_value_small_multiples

from .test_figures import KW, LEFT, PAIR, result  # noqa: F401  (the fixture)
from .test_figures_attribution import THRESHOLD, YEARS
from .test_figures_exposure import _spatial
from .test_network_figures import GRID as NETWORK_GRID
from .test_network_figures import OUTLINE as NETWORK_OUTLINE
from .test_network_figures import TARGET_SET, TIGHT, _geometry

CLEAR_PX = 2.0  # the developer's floor: nothing within 2 px of the bar or its label


def _gap(a, b) -> float:
    """The pixels between two boxes along the axis where they are further apart; negative when they overlap."""
    return max(a.x0 - b.x1, b.x0 - a.x1, a.y0 - b.y1, b.y0 - a.y1)


def _obstacles(figure, renderer, own):
    """(kind, box) of every other thing drawn: panels, colourbars, tick marks, tick labels, texts and legends."""
    found = []
    for ax in figure.axes:
        if not ax.get_visible():
            continue
        found.append(("axes", ax.get_window_extent(renderer)))
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if not low <= tick.get_loc() <= high:
                    continue
                found += [
                    ("tick", line.get_window_extent(renderer))
                    for line in (tick.tick1line, tick.tick2line)
                    if line.get_visible()
                ]
                if tick.label1.get_visible() and tick.label1.get_text():
                    found.append(("tick label", tick.label1.get_window_extent(renderer)))
    for text in figure.findobj(Text):
        if text not in own and text.get_visible() and text.get_text().strip():
            found.append(("text", text.get_window_extent(renderer)))
    found += [("legend", legend.get_window_extent(renderer)) for legend in figure.findobj(Legend)]
    return found


def measure_scale_bar(figure):
    """The one scale bar's least clearance (px) from everything else drawn, its box and its panel's box."""
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    (bar,) = figure.findobj(AnchoredSizeBar)
    own = set(bar.findobj(Text))
    window = bar.get_window_extent(renderer)
    others = _obstacles(figure, renderer, own)
    least = min(_gap(window, other) for _, other in others if other.width and other.height)
    return least, window, bar.axes.get_window_extent(renderer)


def _all_events(layout):
    grid = ProjectGrid(np.array(["event"]), YEARS, np.arange(5) * 482.125, np.arange(5) * 469.875, "EPSG:32147", "d")
    study = np.ones((5, 5), dtype=bool)
    domain = study.copy()
    domain[0, 0] = False
    labels = ("Isabel", "Nov 2009 nor'easter", "Irene", "Hermine", "Matthew", "Dorian")
    events = [[np.full(study.shape, (e * 3 + d) / 20) for d in range(3)] for e in range(6)]
    depths = [np.full(study.shape, 0.4 * (e + 1)) for e in range(6)]
    return all_events_fraction_map(
        grid, events, domain, combined_peak_depths=depths, event_labels=labels, threshold=THRESHOLD,
        outline=box(0, 0, 2410, 2350), study_area=study, layout=layout,
    )  # fmt: skip


def _resolution():
    grid = ProjectGrid(
        np.array(["e"]), tuple(range(2001, 2019)), np.array([0.5, 1.5, 2.5]) * 640, np.array([0.5, 1.5]) * 640,
        "EPSG:26918", "d",
    )  # fmt: skip
    depth = np.array([[0.005, 0.2, 0.3], [0.0, 0.5, np.nan]])
    return member_depth_small_multiple(
        grid, {"full": depth, "t0p1": depth}, 10, threshold=0.01, scale="linear",
        outline=box(0, 0, 1920, 1280), study_area=np.ones((2, 3), dtype=bool),
    )  # fmt: skip


def _exposure():
    grid = ProjectGrid(
        np.array(["event"]), (2001,), np.arange(3) * 640.0, np.arange(2)[::-1] * 640.0, "EPSG:32147", "t"
    )
    study = np.array([[True, True, False], [True, True, True]])
    return depth_class_map(grid, _spatial(), 2.0, outline=box(-320, -320, 1920, 960), study_area=study)


def _network():
    return network_value_small_multiples(
        NETWORK_GRID, _geometry(), "link", ["second", "first"], np.array([[1, 2], [2, 3], [3, 4], [4, 10.0]]),
        TARGET_SET, variable="max_flow", family=TIGHT, outline=NETWORK_OUTLINE,
    )  # fmt: skip


FIGURES = {
    "all-events-tall": lambda result: _all_events("rows"),
    "all-events-wide": lambda result: _all_events("columns"),
    "hazard-map": lambda result: binned_hazard_map(result, LEFT, 10, **KW),
    "flooded-in-one-only-pair": lambda result: flooded_in_one_only_pair_map(
        result, [PAIR, PAIR], 10, thresholds=(0.01, 0.1), outline=KW["outline"], study_area=KW["study_area"]
    ),
    "resolution-multi-panel": lambda result: _resolution(),
    "exposure-map": lambda result: _exposure(),
    "network-map": lambda result: _network(),
}


@pytest.mark.parametrize("name", list(FIGURES))
def test_the_scale_bar_and_its_label_are_clear_of_everything_drawn(name, result):  # noqa: F811
    figure = FIGURES[name](result)
    least, bar, panel = measure_scale_bar(figure)
    assert least > CLEAR_PX, f"{name}: the scale bar is {least:.1f} px from something drawn"
    assert bar.y1 < panel.y0, f"{name}: the scale bar must hang below its panel, off the data"
    assert bar.x1 <= panel.x1 + 0.5, f"{name}: the bar is right-aligned under its own panel"
    (artist,) = figure.findobj(AnchoredSizeBar)
    assert artist.txt_label._text.get_fontsize() == TEXT_SIZE
    panels = [ax for ax in figure.axes if ax.get_aspect() == 1.0]
    sizes = {(round(ax.get_window_extent().width, 3), round(ax.get_window_extent().height, 3)) for ax in panels}
    assert len(sizes) == 1, f"{name}: panels differ in physical scale: {sizes}"


def test_a_label_over_another_artist_fails_loudly_instead_of_drawing_over_it(result):  # noqa: F811
    figure = binned_hazard_map(result, LEFT, 10, **KW)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    (bar,) = figure.findobj(AnchoredSizeBar)
    window = bar.get_window_extent(canvas.get_renderer())
    figure.text(
        (window.x0 + window.x1) / 2 / figure.bbox.width, (window.y0 + window.y1) / 2 / figure.bbox.height, "blocker"
    )
    with pytest.raises(ValueError, match="scale bar lies within"):
        canvas.draw()


def test_a_panel_with_no_room_below_it_fails_loudly_instead_of_drawing_the_bar_off_the_figure():
    figure = Figure(figsize=(4, 3), layout=None)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1000), ylim=(0, 750), aspect="equal")
    ax.tick_params(labelbottom=False, labelleft=False)
    draw_scale_bar(ax)
    with pytest.raises(ValueError, match="scale bar lies outside the figure"):
        FigureCanvasAgg(figure).draw()


NEIGHBOUR_PX = 8.0  # the developer's floor between neighbouring texts, legends and colourbar labels


def text_pair_gaps(figure):
    """(gap px, a, b) for every pair of drawn non-tick texts and legend frames of the figure, nearest first."""
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    ticks = {
        label
        for ax in figure.axes
        for axis in (ax.xaxis, ax.yaxis)
        for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks())
        for label in (tick.label1, tick.label2)
    }
    ticks |= {text for legend in figure.findobj(Legend) for text in legend.findobj(Text)}  # a legend is one item
    items = [
        (" ".join(t.get_text().split()), t.get_window_extent(renderer))
        for t in figure.findobj(Text)
        if t not in ticks and t.get_visible() and t.get_text().strip()
    ]
    items += [("<legend>", legend.get_window_extent(renderer)) for legend in figure.findobj(Legend)]
    pairs = [(_gap(a, b), name_a, name_b) for i, (name_a, a) in enumerate(items) for name_b, b in items[i + 1 :]]
    return sorted(pairs)


@pytest.mark.parametrize("name", list(FIGURES))
def test_neighbouring_texts_and_legends_stand_8_px_clear_in_every_figure_the_bar_touches(name, result):  # noqa: F811
    nearest = text_pair_gaps(FIGURES[name](result))[:1]
    assert not nearest or nearest[0][0] >= NEIGHBOUR_PX - 0.2, nearest


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_all_events_column_headings_and_the_bar_label_stand_8_px_from_their_neighbours(layout):
    figure = _all_events(layout)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    panels = [ax for ax in figure.axes if ax.get_aspect() == 1.0]
    columns = 4 if layout == "rows" else 6
    headings = [ax.texts[-1].get_window_extent(renderer) for ax in panels[:columns]]
    assert all(b.x0 - a.x1 >= NEIGHBOUR_PX for a, b in zip(headings, headings[1:])), headings
    easting = next(t for t in figure.findobj(Text) if t.get_text() == "Easting")
    labels = [
        ax.get_xlabel() and ax.xaxis.label.get_window_extent(renderer)
        for ax in figure.axes
        if ax.get_aspect() != 1.0 and ax.xaxis.label.get_text()
    ]
    assert labels
    assert all(easting.get_window_extent(renderer).y1 + NEIGHBOUR_PX <= label.y0 for label in labels), labels


def test_a_layout_that_never_settles_is_reported_not_read():
    from fast_track_eda.figures import _settle_layout

    figure = Figure(figsize=(4, 3))
    ax = figure.add_axes((0.1, 0.1, 0.8, 0.8))
    original = ax.get_window_extent

    def drifting(renderer=None, _state=[0.0]):
        _state[0] += 1.0
        return original(renderer).translated(_state[0], 0)

    ax.get_window_extent = drifting
    with pytest.raises(RuntimeError, match="still moving"):
        _settle_layout(figure)


LABEL_CLEAR_PX = 8.0  # the developer's floor between the bar's label and the shared Easting name beneath it
HEADING_DESCENT_PX = 3.0  # the least space between a panel's top edge and the lowest ink of its heading


def _seated(figure):
    """The figure as a notebook cell shows it: the shared axis names seated against the panels, then drawn."""
    seat_axis_labels(figure)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return canvas.get_renderer()


@pytest.mark.parametrize("name", ["exposure-map", "hazard-map", "flooded-in-one-only-pair", "all-events-tall"])
def test_the_scale_bar_label_stands_8_px_above_the_shared_easting_name(name, result):  # noqa: F811
    figure = FIGURES[name](result)
    renderer = _seated(figure)
    (bar,) = figure.findobj(AnchoredSizeBar)
    easting = next(t for t in figure.texts if t.get_text() == "Easting")
    clear = bar.get_window_extent(renderer).y0 - easting.get_window_extent(renderer).y1
    assert clear >= LABEL_CLEAR_PX, f"{name}: the scale bar's lowest row is {clear:.1f} px above 'Easting'"


def _heading_clearances(figure):
    """(text, px) for every Text of every Axes that touches or straddles the panel's top edge, whoever drew it.

    The measure does not look at how a heading was built (``ax.text``, ``set_title``, an annotation): any text whose
    box begins at or above 1 px under the panel's top edge is a heading, and its lowest ink (the box includes the
    descent) must stand clear of the edge.
    """
    renderer = _seated(figure)
    found = []
    for ax in figure.axes:
        top = ax.get_window_extent(renderer).y1
        for text in ax.findobj(Text):
            if text.axes is not ax or not (text.get_visible() and text.get_text().strip()):
                continue
            box = text.get_window_extent(renderer)
            if box.y0 >= top - 1 and box.y1 > top:  # a text wholly inside the panel is not a heading
                found.append((text.get_text(), box.y0 - top))
    return found


def _chart_figures():
    from types import SimpleNamespace

    from fast_track_eda import figures_event_summary as fes
    from fast_track_eda import loose_coupling, runtime
    from fast_track_eda.figures import flooded_area_plot

    from .test_figures import STUDY
    from .test_figures_event_summary import _panels, _scatter_inputs
    from .test_review_1h_3_cost_figure_readability import COSTS, RANK, TARGETS

    rng = np.random.default_rng(3)
    ids = np.arange(6)
    plain = SimpleNamespace(event_ids=ids, peak=rng.uniform(1e6, 9e6, 6), final=rng.uniform(1e6, 9e6, 6))
    loose = SimpleNamespace(event_ids=ids, peak=rng.uniform(1e6, 9e6, 6), final=rng.uniform(1e6, 9e6, 6))
    types = ["pluvial_event", "coastal_event", "combined_event"] * 2
    precip, level, volumes = _scatter_inputs()
    return {
        "volume-timeseries": lambda result: fes.volume_timeseries_figure(_panels(np.random.default_rng(1)), "2x3"),
        "event-scatter": lambda result: fes.event_scatter_figure(precip, level, volumes),
        "peak-final-volume": lambda result: loose_coupling.peak_final_volume_figure(plain, loose, types),
        "cost-fidelity": lambda result: runtime.cost_fidelity_figure(
            COSTS, {"rank agreement": RANK}, TARGETS, ylabel="Rank agreement"
        ),
        "flooded-area": lambda result: flooded_area_plot(result, [LEFT], threshold=0.01, study_area=STUDY),
    }


@pytest.mark.parametrize(
    "name", [*FIGURES, "volume-timeseries", "event-scatter", "peak-final-volume", "cost-fidelity", "flooded-area"]
)
def test_a_panel_heading_stands_3_px_above_its_panel_including_descenders(name, result):  # noqa: F811
    builders = {**FIGURES, **_chart_figures()}
    clearances = _heading_clearances(builders[name](result))
    assert clearances or name == "hazard-map", f"{name}: no panel heading found"  # a one-panel map has none
    for text, clear in clearances:
        assert clear >= HEADING_DESCENT_PX, f"{name}: {text!r} has {clear:.1f} px above its panel"


def test_a_heading_with_descenders_keeps_the_pad_whatever_the_panel_height():
    from fast_track_eda.figures import panel_heading

    for height in (2.0, 6.0):
        figure = Figure(figsize=(4, height))
        ax = figure.add_axes((0.2, 0.2, 0.6, 0.6))
        heading = panel_heading(ax, "Weighted share (g)")
        renderer = FigureCanvasAgg(figure).get_renderer()
        figure.draw_without_rendering()
        assert heading.get_window_extent(renderer).y0 - ax.get_window_extent(renderer).y1 >= HEADING_DESCENT_PX
