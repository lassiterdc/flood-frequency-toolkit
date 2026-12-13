"""2h.12 review: the scale bar and its '250 m' label stand on blank paper, whichever builder drew them.

The check is pixel based and independent of the artists' own bookkeeping: the figure is drawn twice with the bar
visible, then once more with the bar's own ``draw`` replaced by a no-op (its layout footprint is unchanged, so every
other artist stays where it was). Every pixel of the bar's box, grown by the developer's 2 px floor, must be the pure
figure background in that bar-less render: a data cell, tick mark, tick label, legend, colourbar, title or
neighbouring panel inside the box leaves ink there.
"""

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from shapely.geometry import box

from fast_track_eda import figures, figures_attribution, figures_exposure, figures_resolution, network_figures
from fast_track_eda.figures import TEXT_SIZE, binned_hazard_map, scale_bar_length
from fast_track_eda.figures_attribution import DRIVERS, all_events_fraction_map
from fast_track_eda.hazard import ProjectGrid

from .test_figures import KW, LEFT, result  # noqa: F401  (the fixture)

FLOOR_PX = 2


def _all_events(driver):
    grid = ProjectGrid(
        np.array(["event"]), (2001, 2002, 2003), np.arange(5) * 482.125, np.arange(5) * 469.875, "EPSG:32147", "d"
    )
    study = np.ones((5, 5), dtype=bool)
    domain = study.copy()
    domain[0, 0] = False
    fractions = [[np.full(study.shape, (e * 3 + d) / 20) for d in range(3)] for e in range(6)]
    depths = [np.full(study.shape, 0.4 * (e + 1)) for e in range(6)]
    return all_events_fraction_map(
        grid, fractions, domain, combined_peak_depths=depths,
        event_labels=("Isabel", "Nov 2009 nor'easter", "Irene", "Hermine", "Matthew", "Dorian"),
        threshold=0.01, outline=box(0, 0, 2410, 2350), study_area=study, driver=driver,
    )  # fmt: skip


BUILDERS = {
    **{f"all-events-{driver}": (lambda result, driver=driver: _all_events(driver)) for driver in DRIVERS},
    "hazard-map": lambda result: binned_hazard_map(result, LEFT, 10, **KW),
}


def _ink_under_bar(figure) -> tuple[int, tuple[int, int, int, int]]:
    """Non-background pixels inside the (bar box + floor) of a render drawn without the bar's own ink."""
    canvas = FigureCanvasAgg(figure)
    for _ in range(3):
        canvas.draw()
    (bar,) = figure.findobj(AnchoredSizeBar)
    window = bar.get_window_extent(canvas.get_renderer())
    bar.draw = lambda renderer: None  # the bar keeps its layout footprint but leaves no ink
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())[..., :3]
    height = pixels.shape[0]
    x0, x1 = int(np.floor(window.x0)) - FLOOR_PX, int(np.ceil(window.x1)) + FLOOR_PX
    top, bottom = int(np.floor(height - window.y1)) - FLOOR_PX, int(np.ceil(height - window.y0)) + FLOOR_PX
    assert x0 >= 0 and top >= 0 and x1 <= pixels.shape[1] and bottom <= height, "the bar is off the figure"
    patch = pixels[top:bottom, x0:x1]
    return int((patch != 255).any(axis=-1).sum()), (x0, top, x1, bottom)


@pytest.mark.parametrize("name", list(BUILDERS))
def test_the_scale_bar_box_is_blank_paper_without_the_bar(name, result):  # noqa: F811
    figure = BUILDERS[name](result)
    ink, where = _ink_under_bar(figure)
    assert ink == 0, f"{name}: {ink} pixels of data, ticks or text lie within {FLOOR_PX} px of the bar box {where}"


def _inside_the_panel(ax):
    """The pre-2h.12 bar: lower right INSIDE the panel, over its cells and its ticks."""
    low, high = ax.get_xlim()
    length = scale_bar_length(abs(high - low))
    label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
    bar = AnchoredSizeBar(
        ax.transData, length, label, "lower right", pad=0.4, frameon=False, fontproperties=FontProperties(size=TEXT_SIZE)
    )
    ax.add_artist(bar)
    return bar


@pytest.mark.parametrize("name", list(BUILDERS))
def test_mutation_a_bar_drawn_back_inside_the_panel_is_caught(name, result, monkeypatch):  # noqa: F811
    for module in (figures, figures_attribution, figures_exposure, figures_resolution, network_figures):
        monkeypatch.setattr(module, "draw_scale_bar", _inside_the_panel)
    ink, _ = _ink_under_bar(BUILDERS[name](result))
    assert ink > 0, f"{name}: the mutation must put data or ticks under the bar's box"


HEADING_CLEAR_PX = 8


@pytest.mark.parametrize("name", [f"all-events-{driver}" for driver in DRIVERS])
def test_no_two_texts_of_the_all_events_figure_are_closer_than_8_px(name, result):  # noqa: F811
    """Column headings, row headings, colourbar labels and the Easting name keep 8 px between them."""
    figure = BUILDERS[name](result)
    canvas = FigureCanvasAgg(figure)
    for _ in range(3):
        canvas.draw()
    renderer = canvas.get_renderer()
    ticks = {
        label
        for ax in figure.axes
        for axis in (ax.xaxis, ax.yaxis)
        for tick in axis.get_major_ticks() + axis.get_minor_ticks()
        for label in (tick.label1, tick.label2)
    }
    boxes = [
        (text.get_text().replace("\n", " "), text.get_window_extent(renderer))
        for text in figure.findobj(Text)
        if text.get_visible() and text.get_text().strip() and text not in ticks
    ]
    assert len(boxes) > 8
    tight = []
    for i, (first, a) in enumerate(boxes):
        for second, b in boxes[i + 1 :]:
            gap = max(a.x0 - b.x1, b.x0 - a.x1, a.y0 - b.y1, b.y0 - a.y1)
            if gap < HEADING_CLEAR_PX:
                tight.append((round(gap, 1), first, second))
    assert not tight, f"{name}: texts closer than {HEADING_CLEAR_PX} px: {sorted(tight)[:4]}"
