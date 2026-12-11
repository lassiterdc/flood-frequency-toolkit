"""Review the final notebook PNG geometry, not only the pre-save layout."""

import re
from io import BytesIO

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.image import imread
from matplotlib.text import Text
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from shapely import box

from fast_track_eda.figures import figure_png, flooded_in_one_only_pair_map
from fast_track_eda.hazard import FamilyHazard, HazardResult, Interval, ProjectGrid


def test_flooded_pair_final_png_row_headings_clear_all_other_text_and_map_frames():
    project = "combined"
    keys = [(project, family) for family in ("tritonswmm", "triton_only", "triton_loose")]
    pairs = [(keys[0], keys[1]), (keys[0], keys[2])]
    # Same near-square, 1,928.5 m width as the deck grid; all three flooding classes are present.
    grid = ProjectGrid(
        np.array(["e"]), (2023,), np.arange(4) * 482.125, np.arange(4) * 469.875, "EPSG:32147", "id"
    )
    points = [
        np.tile(pattern, (1, 4, 1))
        for pattern in ([0.2, 0.2, 0.0, 0.0], [0.2, 0.0, 0.2, 0.0], [0.2, 0.0, 0.0, 0.2])
    ]
    families = {key: FamilyHazard(p, p, p, np.empty(0), np.empty(0)) for key, p in zip(keys, points, strict=True)}
    contrasts = {}
    for pair in pairs:
        delta = families[pair[0]].point - families[pair[1]].point
        contrasts[pair] = Interval(delta, delta, delta)
    hazard = HazardResult((10,), 42, 1, 0.1, {project: grid}, families, contrasts)
    figure = flooded_in_one_only_pair_map(
        hazard, pairs, 10, thresholds=(0.01, 0.03, 0.1), outline=box(0, 0, 1_446, 1_409),
        study_area=np.ones((4, 4), bool),
    )
    # figure_png seats the outer axis labels and freezes the panel geometry that the reader actually sees.
    png = imread(BytesIO(figure_png(figure)), format="png")
    assert not np.concatenate([png[0, :, 3], png[-1, :, 3], png[:, 0, 3], png[:, -1, 3]]).any()
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    artists = [t for t in figure.findobj(Text) if t.get_visible() and t.get_text()]
    assert min(t.get_fontsize() for t in artists) >= 12
    assert not [t.get_text() for t in artists if re.search(r"\b(?:\w+_\w+|tritonswmm|t\d+p\d+)\b", t.get_text(), re.I)]
    rows = [(ax, t) for ax in figure.axes for t in ax.texts if t.get_rotation() == 90]
    assert [" ".join(t.get_text().split()) for _, t in rows] == [
        "TRITON-SWMM versus TRITON",
        "TRITON-SWMM versus TRITON-loose",
    ]
    for ax, text in rows:
        extent = text.get_window_extent(renderer)
        assert ax.bbox.x0 - extent.x1 >= 4 * figure.dpi / 72
        assert not [
            other.get_text() for other in artists if other is not text and extent.overlaps(other.get_window_extent(renderer))
        ]
        assert not [panel for panel in figure.axes if extent.overlaps(panel.bbox)]
    (legend,) = figure.legends
    for ax in figure.axes:
        for text in ax.texts:
            if text.get_position() == (0.5, 1.0):
                assert legend.get_window_extent(renderer).y0 > text.get_window_extent(renderer).y1
    assert len(figure.axes) == 6
    widths = [ax.transData.transform((250, 0))[0] - ax.transData.transform((0, 0))[0] for ax in figure.axes]
    assert widths == pytest.approx([widths[0]] * 6)
    bars = figure.findobj(AnchoredSizeBar)
    assert len(bars) == 1
    assert bars[0].txt_label._text.get_text() == "250 m"
