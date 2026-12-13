"""The panel floor and the panel boxes a displayed figure carries (DR-6), and the driver layout of the six-event figure (DR-10)."""

from __future__ import annotations

from base64 import b64decode
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image

from fast_track_eda.figures import PANEL_FLOOR_PX, display_figure, panel_axes
from fast_track_eda.figures_attribution import DRIVERS, all_events_fraction_map

from .test_figures_scale_bar import _all_events


def _displayed(figure) -> tuple[Image.Image, list[list[float]]]:
    """The image and the ``panels`` metadata ``display_figure`` emits for the figure."""
    shown = []
    with patch("IPython.display.display", lambda data, raw=False, metadata=None: shown.append((data, metadata))):
        display_figure(figure)
    ((data, metadata),) = shown
    assert list(data) == ["image/png"] and list(metadata) == ["image/png"]
    return Image.open(BytesIO(b64decode(data["image/png"]))), metadata["image/png"]["panels"]


def test_the_toolkit_floor_is_150_by_150_px_as_a_width_height_pair():
    assert PANEL_FLOOR_PX == (150, 150)


@pytest.mark.parametrize("driver", DRIVERS)
def test_the_driver_layout_draws_two_rows_by_six_event_columns_and_every_panel_meets_the_floor(driver):
    figure = _all_events(driver)
    panels = panel_axes(figure)
    assert figure.axes[0].get_subplotspec().get_gridspec().get_geometry() == (2, 6)
    assert len(panels) == 12
    _displayed(figure)  # seats the layout, as the notebook shows it
    for ax in panels:
        box = ax.get_window_extent()
        assert box.width >= PANEL_FLOOR_PX[0] and box.height >= PANEL_FLOOR_PX[1], (driver, box.width, box.height)


def test_an_unknown_driver_is_refused():
    with pytest.raises(ValueError, match="Unknown all-events driver"):
        _all_events("surge")


def test_the_layout_argument_is_gone():
    with pytest.raises(TypeError):
        all_events_fraction_map(layout="rows")  # type: ignore[call-arg]


def test_the_panel_boxes_are_the_panels_fractions_of_the_stored_png_from_its_top_left():
    """Two panels of known colour, one wide and one tall, are found in the PNG where the metadata says."""
    figure = Figure(figsize=(6, 3), dpi=100, layout="none")
    wide = figure.add_subplot(2, 2, 1)
    tall = figure.add_subplot(1, 2, 2)
    wide.set_position((0.10, 0.60, 0.55, 0.30))
    tall.set_position((0.75, 0.10, 0.15, 0.70))
    for ax, color in ((wide, "red"), (tall, "blue")):
        ax.set_facecolor(color)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    image, panels = _displayed(figure)
    pixels = np.asarray(image.convert("RGBA"))
    width, height = image.size
    assert len(panels) == 2
    for box, channel in zip(panels, (0, 2), strict=True):  # red, then blue
        ink = (pixels[..., channel] > 200) & (pixels[..., 3] > 200) & (pixels[..., 2 - channel] < 50)
        rows, columns = np.nonzero(ink)
        found = [columns.min() / width, rows.min() / height, (columns.max() + 1) / width, (rows.max() + 1) / height]
        assert found == pytest.approx(box, abs=1.5 / min(width, height))
    assert all(0 <= value <= 1 for box in panels for value in box)


def test_colorbars_and_the_zero_swatch_are_no_panels_in_the_metadata():
    _, panels = _displayed(_all_events("pluvial"))
    assert len(panels) == 12
