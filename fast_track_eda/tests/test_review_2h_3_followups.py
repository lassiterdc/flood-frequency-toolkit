"""Review of chunk 2h.3: the one-row map legend gap, the volume-layout checker and the combined/compound wording."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from fast_track_eda import figures, figures_event_summary as fes
from fast_track_eda import notebook_check as nc
from fast_track_eda.figures import (
    class_scale,
    event_type_label,
    figure_png,
    map_panels,
    plain_label,
    present_legend,
)
from fast_track_eda.figures_exposure import depth_class_map, distance_band_map
from fast_track_eda.products import event_summary_notebook_products

from .test_figures_event_summary import _notebook, _panels, _restamped, _write
from .test_figures_exposure import GRID, OUTLINE, STUDY, _spatial

HEADING_INK = 350  # sum of RGB below this is text ink, not the legend frame's light grey


def _long_runs(mask_row, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, mask_row, False]))
    return any(hi - lo >= minimum for lo, hi in zip(edges[::2], edges[1::2], strict=True))


def legend_heading_gap(pixels):
    """Rows of clear space between the legend frame's bottom edge and the first heading ink below it.

    ``None`` without a legend frame (two long light-grey bands: its top and bottom edges); negative when heading ink
    is drawn over the frame's bottom edge rows. The measure that found 22 touching maps in notebook 06.
    """
    grey = (
        (np.abs(pixels[:, :, 0] - pixels[:, :, 1]) < 4)
        & (np.abs(pixels[:, :, 1] - pixels[:, :, 2]) < 4)
        & (pixels[:, :, 0] >= 190)
        & (pixels[:, :, 0] <= 235)
    )
    width = pixels.shape[1] // 4
    candidates = [y for y in range(min(len(pixels), 260)) if grey[y].sum() >= width and _long_runs(grey[y], width)]
    bands = []
    for y in candidates:
        if bands and y - bands[-1][-1] <= 1:
            bands[-1].append(y)
        else:
            bands.append([y])
    if len(bands) < 2:
        return None
    bottom = bands[1]
    columns = np.flatnonzero(grey[bottom[0]])
    left, right = max(0, columns.min() - 300), columns.max() + 300
    ink = pixels[bottom[0] :, left:right].sum(axis=2) < HEADING_INK
    first = bottom[0] + int(np.flatnonzero(ink.any(axis=1))[0])
    return first - (bottom[-1] + 1)


def _pixels(figure):
    with Image.open(BytesIO(figure_png(figure))) as image:
        return np.asarray(image.convert("RGB")).astype(int)


def _panel_size(figure):
    figure.draw_without_rendering()
    extent = figure.axes[0].get_window_extent()
    return extent.width, extent.height


def test_gap_measure_separates_touching_from_clear_headings():
    def figure(heading_row):
        image = np.full((120, 400, 3), 255)
        image[10:12, 20:380] = 204
        image[50:53, 20:380] = 204
        image[heading_row : heading_row + 12, 40:200] = 0
        return image

    assert legend_heading_gap(figure(52)) < 0
    assert legend_heading_gap(figure(53)) == 0
    assert legend_heading_gap(figure(65)) == 12


@pytest.mark.parametrize("kind", ["depth-class", "distance-bands-2", "distance-bands-3"])
def test_one_row_legend_maps_leave_a_positive_gap_below_the_legend_frame(kind):
    result = _spatial()
    if kind == "depth-class":
        figure = depth_class_map(GRID, result, 2, outline=OUTLINE, study_area=STUDY)
    else:
        members = {name: result for name in ("t0p05", "t0p1", "t0p2")[: int(kind[-1])]}
        figure = distance_band_map(GRID, members, outline=OUTLINE, study_area=STUDY)
    gap = legend_heading_gap(_pixels(figure))
    assert gap is not None and gap > 0


def test_a_one_row_legend_gap_does_not_shrink_the_map_panel(monkeypatch):
    classes = (("low", "#cccccc"), ("high", "#b2182b"))
    plane = np.where(STUDY, np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]), np.nan)

    def legended():
        return map_panels(
            "x",
            GRID,
            [plane],
            ["heading"],
            [class_scale(classes)],
            outline=OUTLINE,
            study_area=STUDY,
            decorate=lambda fig, axes: present_legend(fig, classes, plane),
        )

    wide = legended()
    # The default layout spacing is 3 pt: a gap of 3 pt asks nothing of it, so that figure's panel is the reference.
    monkeypatch.setattr(figures, "LEGEND_GAP_PT", 3.0)
    default_spacing = legended()
    assert default_spacing.get_figheight() == pytest.approx(5.0)
    assert _panel_size(wide) == pytest.approx(_panel_size(default_spacing), abs=0.05)
    assert wide.get_figheight() > default_spacing.get_figheight()  # the figure, not the panel, pays for the gap


@pytest.mark.parametrize(("drawn", "cell_layout"), [("3x2", "2x3"), ("2x3", "3x2")])
def test_checker_refuses_the_other_layouts_pixels_whatever_the_record_says(tmp_path, drawn, cell_layout):
    (entry,) = event_summary_notebook_products((cell_layout,))
    cells = _notebook(layouts=(drawn,), scatter=False)
    cells[-1]["id"] = entry.cell_id
    with pytest.raises(ValueError, match="drawn as layout"):
        nc.check_event_summary_notebook(_write(tmp_path, cells), (cell_layout,))
    cells = _restamped(cells, entry.cell_id, **{fes.LAYOUT_KEY: cell_layout})
    with pytest.raises(ValueError, match="shape of layout"):
        nc.check_event_summary_notebook(_write(tmp_path, cells), (cell_layout,))


@pytest.mark.parametrize("layout", ["2x3", "3x2"])
def test_checker_accepts_each_layout_it_drew_and_both_together(tmp_path, layout):
    nc.check_event_summary_notebook(_write(tmp_path, _notebook(layouts=(layout,), scatter=False)), (layout,))
    both = _notebook(layouts=("2x3", "3x2"), scatter=True)
    nc.check_event_summary_notebook(_write(tmp_path, both), ("2x3", "3x2"), scatter=True)


def test_a_volume_png_records_its_grid_and_has_its_layouts_orientation():
    for layout in ("2x3", "3x2"):
        width, height = fes.VOLUME_FIGSIZE[layout]
        png = fes.event_figure_png(fes.volume_timeseries_figure(_panels(np.random.default_rng(5)), layout))
        with Image.open(BytesIO(png)) as image:
            assert image.text[fes.LAYOUT_KEY] == layout
            assert (image.width > image.height) == (width > height)


def test_the_combined_class_is_renamed_only_at_the_event_type_boundary():
    assert event_type_label("compound") == event_type_label("Compound") == "combined"
    assert plain_label("compound") == "compound"
    assert event_type_label("rain") == "rain" and event_type_label("surge") == "surge"
