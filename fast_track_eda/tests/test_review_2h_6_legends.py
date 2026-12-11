"""Reviewer regression for 2h.6: figure legends stand clear of the panel, read on one line and show their swatches."""

import re
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from shapely.geometry import box

from fast_track_eda import figures, loose_coupling, network_figures
from fast_track_eda.figures import MODEL_LABELS, flooded_area_plot, legend_above
from fast_track_eda.network_figures import (
    duration_proxy_map,
    exchange_return_period_figure,
    network_class_map,
    network_companion_summary,
)

from .test_figures import LEFT, STUDY, result  # noqa: F401  (result is a fixture)
from .test_network_figures import GRID, PROJECT, TARGET_SET, TIGHT, YEARS, synthetic_network

MIN_GAP_PX = 8.0
SLIDE = "#ddebf5"


def _renderer(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return canvas.get_renderer()


def _legends(fig):
    return [*fig.legends, *(a.get_legend() for a in fig.axes if a.get_legend() is not None)]


def gap_px(fig):
    """Pixels from each legend frame's lower edge to the highest axes, title or text box that lies below it."""
    renderer = _renderer(fig)
    gaps = []
    for legend in _legends(fig):
        frame = legend.get_frame().get_window_extent(renderer)
        tops = []
        for ax in fig.axes:
            boxes = [ax.get_window_extent(renderer)]
            boxes += [t.get_window_extent(renderer) for t in (ax.title, *ax.texts) if t.get_text()]
            tops += [b.y1 for b in boxes if b.x1 > frame.x0 and b.x0 < frame.x1 and b.y0 < frame.y0]
        gaps.append(frame.y0 - max(tops))
    return gaps


def panel_extents(fig):
    _renderer(fig)
    return np.array([ax.get_window_extent().extents for ax in fig.axes if ax.get_visible()])


def standalone_figures():
    grid = replace(GRID, x=3697000 + GRID.x * 400, y=1060000 + GRID.y * 1000)
    outline = box(3696800, 1059600, 3698800, 1061400)
    geometry = synthetic_network(PROJECT, YEARS, exchange=True).projects[PROJECT].geometry.copy()
    for field in ("node", "vertex", "polygon"):
        geometry[f"{field}_x"] = geometry[f"{field}_x"] * 400 + 3697000
        geometry[f"{field}_y"] = geometry[f"{field}_y"] * 1000 + 1060000
    ids = ["second", "first"]
    values = np.array([[1, 2], [2, 3], [3, 4], [4, 10.0]])
    classes = ["both", "tight only", "loose only", "neither"]
    return {
        "duration proxy map": duration_proxy_map(
            grid, geometry, ids, np.array([2.0, np.inf]), family=TIGHT, outline=outline
        ),
        "class map": network_class_map(grid, geometry, "link", ids, np.array([1, 2]), classes, label="c", outline=outline),
        "exchange bars": exchange_return_period_figure(
            TARGET_SET, {"coupled exchange to the surface": (values[:, 0], values[:, 0] - 1, values[:, 0] + 1)}
        ),
        "companion summary": network_companion_summary(values, values[::-1], TARGET_SET, variable="max_flow"),
        "flood volume": loose_coupling.flood_volume_figure({m: [1.0, 2.0] for m in MODEL_LABELS}, (1, 2)),
    }


@pytest.mark.parametrize("name", ("duration proxy map", "class map", "exchange bars", "companion summary", "flood volume"))
def test_a_figure_legend_stands_eight_pixels_clear_of_the_panels_below_it(name):
    gaps = gap_px(standalone_figures()[name])
    assert gaps and min(gaps) >= MIN_GAP_PX, (name, gaps)


def test_a_legend_above_a_bar_panel_stands_eight_pixels_clear():
    fig, ax = plt.subplots(layout="constrained")
    ax.bar([0, 1, 2], [1, 2, 3], color="#e8d9b0", label="below 0.01 m")
    ax.bar([0, 1, 2], [1, 1, 1], color="#08306b", label="0.3 m or more")
    legend_above(ax)
    assert min(gap_px(fig)) >= MIN_GAP_PX
    plt.close(fig)


def test_every_legend_entry_is_one_line_and_keeps_its_unit_beside_its_number():
    for name, fig in standalone_figures().items():
        entries = [t.get_text() for lg in _legends(fig) for t in lg.get_texts()]
        assert entries, name
        assert not [e for e in entries if "\n" in e], (name, entries)
    wrapped = figures.wrapped_legend_labels(["Member shallower by more than 0.1 m of depth at the cell", "x"])
    assert not re.search(r"\d\n(?:m|mm|km²|years?)\b", "".join(wrapped))


def _luminance(color):
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast(color, other):
    a, b = _luminance(color), _luminance(other)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def test_every_legend_swatch_has_contrast_against_white_and_the_slide_or_an_edge():
    swatches = 0
    for name, fig in standalone_figures().items():
        for lg in _legends(fig):
            for handle in lg.legend_handles:
                if not isinstance(handle, Patch):
                    continue
                swatches += 1
                face = handle.get_facecolor()
                visible = _contrast(face[:3], "white") >= 1.5 and _contrast(face[:3], SLIDE) >= 1.5
                edged = handle.get_linewidth() > 0 and handle.get_edgecolor()[3] > 0
                assert visible or edged, (name, face)
    assert swatches >= 6


def test_a_pale_class_colour_gets_an_edge_and_a_dark_one_does_not():
    assert figures.swatch_needs_edge("#ddebf5") and figures.swatch_needs_edge("#e8d9b0")
    assert not figures.swatch_needs_edge("#08306b")


def test_the_map_keeps_the_panel_the_unpadded_figure_has(monkeypatch):
    seated = panel_extents(standalone_figures()["duration proxy map"])
    monkeypatch.setattr(network_figures, "seat_legend_gap", lambda fig, ax, **kw: None)
    bare = panel_extents(standalone_figures()["duration proxy map"])
    assert seated[:, 2] - seated[:, 0] == pytest.approx(bare[:, 2] - bare[:, 0], abs=1.0)
    assert seated[:, 3] - seated[:, 1] == pytest.approx(bare[:, 3] - bare[:, 1], abs=1.0)


def test_area_by_bin_panels_are_the_ones_the_parent_drew_under_the_six_point_pad(result):  # noqa: F811
    figure = flooded_area_plot(result, [LEFT], threshold=0.01, study_area=STUDY)
    assert tuple(figure.get_size_inches()) == (10, 5)
    seated = panel_extents(figure)
    figure.get_layout_engine().set(h_pad=figures.LEGEND_GAP_PT / 72)
    figure.draw_without_rendering()
    assert np.array([ax.get_window_extent().extents for ax in figure.axes]) == pytest.approx(seated)
    assert min(gap_px(figure)) >= MIN_GAP_PX


def test_the_flood_volume_bars_keep_their_panel_when_the_gap_is_already_clear(monkeypatch):
    seated = panel_extents(standalone_figures()["flood volume"])
    monkeypatch.setattr(loose_coupling, "seat_legend_gap", lambda fig, ax, **kw: None)
    bare = panel_extents(standalone_figures()["flood volume"])
    assert seated[:, 3] - seated[:, 1] == pytest.approx(bare[:, 3] - bare[:, 1], abs=1.0)
