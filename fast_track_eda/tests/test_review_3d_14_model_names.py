"""The canonical names at visible notebook/figure boundaries, including historical inputs."""

import re
from unittest.mock import patch

import pandas as pd
from matplotlib.text import Text

from fast_track_eda.figures import MODEL_LABELS, figure_png
from fast_track_eda.figures_attribution import display_table, negative_by_event_type_figure
from fast_track_eda.network_figures import plain_label
from fast_track_eda.runtime import CONFIGURATION_LABELS
from fast_track_eda.timelapse import FAMILY_LABELS


def test_legacy_notebook_model_names_render_as_canonical_table_headings():
    # These are the FAMILY_NAMES values used by the existing notebook generators.
    old_names = ["coupled TRITON-SWMM", "TRITON-only", "loosely coupled TRITON-SWMM", "SWMM alone"]
    frame = pd.DataFrame([[1, 2, 3, 4]], columns=old_names)
    with patch("IPython.display.display") as display:
        display_table(frame)
    html = display.call_args.args[0]["text/html"]
    head = re.search(r"<thead>(.*?)</thead>", html, re.S).group(1)
    headers = re.findall(r"<th[^>]*>(.*?)</th>", head)
    assert headers[1:] == ["TRITON-SWMM", "TRITON", "TRITON-loose", "SWMM"]
    assert list(frame.columns) == old_names


def test_shared_model_registries_have_the_same_canonical_names():
    expected = {"TRITON-SWMM", "TRITON", "TRITON-loose", "SWMM"}
    assert set(MODEL_LABELS.values()) == expected
    assert set(CONFIGURATION_LABELS.values()) == expected
    assert set(FAMILY_LABELS.values()) == expected - {"SWMM"}
    assert [plain_label(key) for key in MODEL_LABELS] == list(MODEL_LABELS.values())


def test_event_type_render_replaces_historical_writing_without_changing_bar_counts():
    types = ["SURGE-only", "Storm-surge with heavy rainfall", "rain"]
    figure = negative_by_event_type_figure(types, [10, 5, 7], [4, 8, 6], [1000, 500, 700], label="event types")
    figure_png(figure)
    labels = [" ".join(t.get_text().split()) for t in figure.axes[0].get_xticklabels()]
    assert labels == ["coastal-only", "sea level with heavy rainfall", "rain"]
    assert [p.get_height() for p in figure.axes[0].patches] == [10, 5, 7, 4, 8, 6]
    assert not [t.get_text() for t in figure.findobj(Text) if t.get_visible() and re.search(r"surge", t.get_text(), re.I)]
