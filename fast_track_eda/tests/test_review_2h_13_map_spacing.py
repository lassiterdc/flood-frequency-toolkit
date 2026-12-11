"""2h.13 review: the scale bar's label stands 8 px above the shared 'Easting' name and every panel heading's lowest
ink (descenders included) stands 3 px above its panel, on the notebook-06 map families and the other map families."""

from dataclasses import replace

import geopandas as gpd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from shapely.geometry import box

from fast_track_eda.figures import seat_axis_labels
from fast_track_eda.figures_exposure import depth_class_map, distance_band_map, unit_exposure_map

from .test_figures_exposure import GRID, OUTLINE, STUDY, _aggregate, _spatial
from .test_figures_scale_bar import FIGURES, _all_events, result  # noqa: F401  (the fixture)

LABEL_TO_EASTING_PX = 8.0
DESCENDER_PX = 3.0


def _units():
    return gpd.GeoDataFrame(
        {"id": ["a", "b", "c"]},
        geometry=[box(-1, -1.5, 1, 4.5), box(1, -1.5, 3, 4.5), box(3, -1.5, 5, 4.5)],
        crs="EPSG:32147",
    )


def _bands(n):
    return distance_band_map(
        GRID, {f"m{i}": replace(_spatial(), member=f"m{i}") for i in range(n)}, outline=OUTLINE, study_area=STUDY
    )


NOTEBOOK_06 = {
    "spatial-depth-class": lambda r: depth_class_map(GRID, _spatial(), 2.0, outline=OUTLINE, study_area=STUDY),
    "distance-bands-2": lambda r: _bands(2),
    "distance-bands-3": lambda r: _bands(3),
    "unit-map": lambda r: unit_exposure_map(
        GRID, _units(), _aggregate(), 1.0, layer="Footprints", member="Full", measure="area", threshold=0.01,
        cover="f_min=0", outline=OUTLINE, unit_column="id",
    ),
}  # fmt: skip
ALL = {**NOTEBOOK_06, **FIGURES, "all-events-wide": lambda r: _all_events("columns")}


def _drawn(figure):
    seat_axis_labels(figure)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return canvas.get_renderer()


def _label_to_easting(figure):
    renderer = _drawn(figure)
    (bar,) = figure.findobj(AnchoredSizeBar)
    easting = next(t for t in figure.texts if t.get_text() == "Easting")
    return bar.get_window_extent(renderer).y0 - easting.get_window_extent(renderer).y1


def _heading_gaps(figure):
    """(text, px between its lowest ink and its panel's top edge) for every heading sitting over a panel."""
    renderer = _drawn(figure)
    gaps = []
    for ax in figure.axes:
        top = ax.get_window_extent(renderer).y1
        for text in [*ax.texts, ax.title, ax._left_title, ax._right_title]:
            if not (text.get_visible() and text.get_text().strip()):
                continue
            box_ = text.get_window_extent(renderer)
            if box_.y0 >= top - 1:  # a text inside the panel (a row label, an annotation) is not a heading
                gaps.append((text.get_text(), box_.y0 - top))
    return gaps


@pytest.mark.parametrize("name", list(ALL))
def test_the_bar_label_stands_8_px_above_the_shared_easting_name(name, result):  # noqa: F811
    clear = _label_to_easting(ALL[name](result))
    assert clear >= LABEL_TO_EASTING_PX, f"{name}: {clear:.1f} px between the bar's label and 'Easting'"


@pytest.mark.parametrize("name", list(ALL))
def test_every_heading_over_a_panel_stands_3_px_above_it(name, result):  # noqa: F811
    gaps = _heading_gaps(ALL[name](result))
    assert gaps or name == "hazard-map", f"{name}: no heading found"  # a one-panel map has none
    for text, gap in gaps:
        assert gap >= DESCENDER_PX, f"{name}: {text!r} is {gap:.1f} px above its panel"


def test_the_measure_turns_red_when_a_heading_sits_on_the_panel_edge():
    """Mutation: the pre-2h.13 anchoring (va='bottom' on the edge itself) must be read as a failure."""
    figure = Figure(figsize=(4, 3))
    ax = figure.add_axes((0.2, 0.2, 0.6, 0.6))
    ax.text(0.5, 1.0, "Weighted share (g)", transform=ax.transAxes, ha="center", va="bottom")
    ((_, gap),) = _heading_gaps(figure)
    assert gap < DESCENDER_PX
