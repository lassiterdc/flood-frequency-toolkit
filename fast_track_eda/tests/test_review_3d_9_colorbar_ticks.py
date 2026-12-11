"""Review the displayed colourbar after the notebook's final layout pass."""

from itertools import combinations

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from shapely import box

from fast_track_eda.figures import DIFFERENCE_EDGES, FRACTION_EDGES, continuous_hazard_map
from fast_track_eda.figures_attribution import counterfactual_fraction_map
from fast_track_eda.figures_resolution import DepthPanel, member_difference_small_multiple
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.network_figures import network_value_small_multiples

from .test_figures import KW, LEFT, assert_saved_image_uncut, assert_text_at_least, result as hazard_result
from .test_network_figures import GRID, OUTLINE, TARGET_SET, TIGHT, _geometry


def _assert_final_clearance(figure, expected=None):
    # Saving performs the final layout (including seating the outer axis names).
    assert_saved_image_uncut(figure)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    (bar,) = [ax for ax in figure.axes if ax.get_label() == "<colorbar>"]
    panels = [ax for ax in figure.axes if ax is not bar]
    low, high = bar.get_xlim()
    ticks = [t for t in bar.xaxis.get_major_ticks() if low <= t.get_loc() <= high]
    assert_text_at_least(figure)
    for panel in panels:
        assert panel.bbox.width / np.ptp(panel.get_xlim()) == pytest.approx(
            panel.bbox.height / np.ptp(panel.get_ylim()), rel=1e-12
        )
    assert len(ticks) >= 2
    if expected is not None:
        np.testing.assert_allclose([tick.get_loc() for tick in ticks], expected, rtol=0, atol=1e-14)
    margin = 2 * figure.dpi / 72
    for tick in ticks:
        text = tick.label1
        assert text.get_visible() and text.get_text() and text.get_fontsize() >= 12
        extent = text.get_window_extent(renderer)
        assert (extent.x0 + extent.x1) / 2 == pytest.approx(bar.transData.transform((tick.get_loc(), 0))[0])
    boxes = [tick.label1.get_window_extent(renderer) for tick in ticks]
    for a, b in combinations(boxes, 2):
        clearance = max(b.x0 - a.x1, a.x0 - b.x1, b.y0 - a.y1, a.y0 - b.y1)
        assert clearance >= margin - 0.1
    name = bar.xaxis.label.get_window_extent(renderer)
    for extent in boxes:
        assert bar.bbox.y0 - extent.y1 >= margin - 0.1
        assert all(panel.bbox.y0 - extent.y1 >= margin - 0.1 for panel in panels)
        assert extent.y0 - name.y1 >= margin - 0.1


def test_difference_boundaries_clear_the_bar_name_and_panels_after_saving():
    # Five equal-aspect panels leave a comparatively narrow shared bar.
    coords = np.arange(12) * 3.5
    grid = ProjectGrid(np.array(["e"]), tuple(range(18)), coords, coords, "EPSG:32147", "review")
    depth = np.full((12, 12), 0.5)
    delta = np.linspace(-0.4, 0.4, depth.size).reshape(depth.shape)
    panels = {member: DepthPanel(delta, depth, depth + delta) for member in ("t0p05", "t0p1", "t0p2", "t0p5", "t1p0")}
    figure = member_difference_small_multiple(
        grid, panels, 1, reference="full", threshold=0.01, rendering="binned",
        outline=box(0, 0, coords[-1], coords[-1]), study_area=np.ones(depth.shape, bool),
    )
    _assert_final_clearance(figure, DIFFERENCE_EDGES)


def test_hazard_log_ticks_clear_the_bar_name_and_panel_after_saving(hazard_result):
    figure = continuous_hazard_map(hazard_result, LEFT, 10, scale="log", **KW)
    _assert_final_clearance(figure, (0.01, 0.1))


def test_attribution_boundaries_clear_the_bar_name_and_panels_after_saving():
    coords = np.arange(12) * 3.5
    grid = ProjectGrid(np.array(["e"]), tuple(range(18)), coords, coords, "EPSG:32147", "review")
    fraction = np.linspace(-0.5, 1.5, 144).reshape(12, 12)
    domain = np.ones(fraction.shape, bool)
    figure = counterfactual_fraction_map(
        grid, fraction, fraction, domain, label="counterfactual", rendering="binned", threshold=0.01,
        outline=box(0, 0, coords[-1], coords[-1]), study_area=domain,
    )
    _assert_final_clearance(figure, FRACTION_EDGES)


def test_network_ticks_clear_the_bar_name_and_panels_after_saving():
    figure = network_value_small_multiples(
        GRID, _geometry(), "link", ["second", "first"], np.array([[1., 2.], [2., 3.], [3., 4.], [4., 10.]]),
        TARGET_SET, variable="max_flow", family=TIGHT, outline=OUTLINE,
    )
    _assert_final_clearance(figure)
