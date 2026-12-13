import json
import re
from base64 import b64decode
from io import BytesIO
from struct import unpack
from unittest.mock import patch

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import BoundaryNorm, LogNorm, Normalize, to_hex
from matplotlib.figure import Figure
from matplotlib.text import Text
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from shapely import Polygon, box

from fast_track_eda.figures import (
    DIFFERENCE_EDGES,
    FIGURE_STYLE,
    GREY_NO_VALUE,
    GREY_OUTSIDE,
    SUBSTITUTE_OUTLINE_LABEL,
    TEXT_SIZE,
    MapScale,
    binned_hazard_map,
    ci_width_map,
    continuous_hazard_map,
    contrast_map,
    contrast_pair_figure,
    contrast_small_multiples,
    depth_bins,
    display_figure,
    draw_outline,
    draw_scale_bar,
    figure_cell_id,
    figure_png,
    flooded_area_plot,
    flooded_in_one_only_map,
    flooded_in_one_only_pair_map,
    load_outline,
    map_panels,
    record_length_caption,
    scale_bar_length,
    scale_range,
    subcatchment_outline,
    watershed_mask,
)
from fast_track_eda.hazard import FamilyHazard, HazardResult, Interval, ProjectGrid
from fast_track_eda.network import DEFAULT_PAIRED_COMPARISONS
from fast_track_eda.network_figures import PLAIN_LABELS, network_figures, network_value_small_multiples
from fast_track_eda.notebook_check import INVENTORY_KEY, check_notebook, notebook_inventory

from . import captions
from .test_network_figures import EXCHANGE, LINK, PROXY, TIGHT, assert_legend_gap, synthetic_network
from .test_network_figures import PAIR as THRESHOLD_PAIR

OUTLINE = box(-5, -20, 35, 45)
STUDY = np.ones((2, 4), dtype=bool)
KW = {"threshold": 0.01, "outline": OUTLINE, "study_area": STUDY}

LEFT = ("combined", "swmm")
RIGHT = ("combined", "triton")
PAIR = (LEFT, RIGHT)
OTHER = ("loose", "swmm")
TARGETS = (10, 1, 5, 2)


@pytest.fixture
def result():
    left = np.array([[0.005, 0.01, 0.1, 0.3], [0.11, 0.12, np.nan, 0.0]])
    right = np.array([[0.002, 0.0, 0.4, 0.02], [0.12, 0.10, np.nan, 0.03]])

    def family(depth):
        point = np.stack((depth, depth / 2, depth, depth))
        return FamilyHazard(point, point - 0.025, point + 0.05, np.empty(0), np.empty(0))

    delta = np.broadcast_to(left - right, (4, *left.shape))
    lower = np.broadcast_to([[0.001, 0.0, -0.4, 0.1], [-0.03, -0.01, np.nan, -0.04]], delta.shape)
    upper = np.broadcast_to([[0.01, 0.03, 0.0, 0.5], [-0.001, 0.05, np.nan, -0.01]], delta.shape)
    x, y = np.array([0, 10, 20, 30]), np.array([40, 0])
    grids = {
        "combined": ProjectGrid(np.array(["one"]), tuple(range(18)), x, y, "EPSG:26918", "digest"),
        "loose": ProjectGrid(np.array(["one"]), tuple(range(12)), x, y, "EPSG:26918", "digest"),
    }
    return HazardResult(
        TARGETS,
        1,
        20,
        0.05,
        grids,
        {LEFT: family(left), RIGHT: family(right), OTHER: family(left)},
        {PAIR: Interval(delta, lower, upper)},
    )


def _texts(figure):
    return [text.get_text() for text in figure.findobj(Text)]


def _legend_labels(figure):
    return [text.get_text() for legend in figure.legends for text in legend.get_texts()]


def _panels(figure):
    return [ax for ax in figure.axes if ax.get_xlabel() == "Easting"]


def _bars(figure):
    return [ax for ax in figure.axes if ax not in _panels(figure)]


def _layer_colors(ax):
    """The colours of the single-colour layers (the greys) drawn on a map panel."""
    return {
        to_hex(layer.cmap(0.5))
        for layer in ax.collections
        if getattr(layer.cmap, "N", 0) == 1 and layer.get_array().size
    }


def test_depth_maps_use_threshold_boundaries_and_marginal_ci_width(result):
    binned = binned_hazard_map(result, LEFT, 10, **KW)
    bins = binned.axes[0].collections[0].get_array().reshape(2, 4)
    np.testing.assert_array_equal(bins.mask, [[True, False, False, False], [False, False, True, True]])
    np.testing.assert_array_equal(bins.compressed(), [0, 1, 2, 1, 1])
    assert not captions(binned)  # DR-48: no record caveat inside the image

    continuous = continuous_hazard_map(
        result, OTHER, 10, threshold=0.02, scale="log", outline=OUTLINE, study_area=STUDY
    )
    mesh = continuous.axes[0].collections[0]
    assert isinstance(mesh.norm, LogNorm)
    np.testing.assert_allclose(mesh.get_array().compressed(), [0.1, 0.3, 0.11, 0.12])
    assert not captions(continuous)

    width = ci_width_map(result, LEFT, 10, **KW).axes[0].collections[0].get_array()
    np.testing.assert_allclose(width.compressed(), [0.075] * 5)
    png = BytesIO()
    continuous.savefig(png, format="png")
    assert png.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


def test_a_difference_map_is_the_plain_difference_with_no_significance_marking(result):
    single = contrast_map(result, PAIR, 10, **KW)
    mesh = single.axes[0].collections[0]
    np.testing.assert_allclose(mesh.get_array().compressed(), [0.01, -0.3, 0.28, -0.01, 0.02, -0.03])
    with pytest.raises(ValueError, match="combined.*loose"):
        contrast_map(result, (LEFT, OTHER), 10, **KW)
    multiples = [
        contrast_small_multiples(result, PAIR, (1, 2, 5, 10), rendering=rendering, **KW)
        for rendering in ("binned", "continuous")
    ]
    for figure in (single, *multiples):
        assert not [text for text in _texts(figure) if "excludes zero" in text.lower()]
        assert not _legend_labels(figure)
        assert not [ax for ax in figure.axes if ax.get_legend()]
        # No scatter marker layer: the layers are the value mesh, the greys and the outline.
        for ax in _panels(figure):
            assert not [c for c in ax.collections if isinstance(c, PathCollection)]


def test_a_small_multiple_has_four_panels_on_one_norm_and_one_shared_colourbar(result):
    binned, continuous = (
        contrast_small_multiples(result, PAIR, (1, 2, 5, 10), rendering=rendering, **KW)
        for rendering in ("binned", "continuous")
    )
    for figure in (binned, continuous):
        panels = _panels(figure)
        assert [text.get_text() for ax in panels for text in ax.texts] == ["1-year", "2-year", "5-year", "10-year"]
        meshes = [ax.collections[0] for ax in panels]
        assert len(meshes) == 4
        assert len({id(mesh.norm) for mesh in meshes}) == 1
        assert len(_bars(figure)) == 1
        assert meshes[0].colorbar is not None
    norm = binned.axes[0].collections[0].norm
    assert isinstance(norm, BoundaryNorm)
    assert tuple(norm.boundaries) == DIFFERENCE_EDGES
    meshes = [ax.collections[0] for ax in _panels(continuous)]
    pooled = np.abs(np.concatenate([mesh.get_array().compressed() for mesh in meshes]))
    limit = meshes[0].norm
    assert limit.vmax == pytest.approx(np.percentile(pooled, 99))
    assert limit.vmin == -limit.vmax
    assert meshes[0].colorbar.extend == ("both" if pooled.max() > limit.vmax else "neither")


def assert_one_shared_bar(figure):
    """One colourbar below the panel grid, no wider than the grid (T59 row 1)."""
    FigureCanvasAgg(figure).draw()
    panels, bars = _panels(figure), _bars(figure)
    assert len(bars) == 1, f"{len(bars)} colourbars for one scale"
    left = min(ax.get_position().x0 for ax in panels)
    right = max(ax.get_position().x1 for ax in panels)
    bar = bars[0].get_position()
    assert bar.width <= right - left + 1e-9
    assert bar.y1 <= min(ax.get_position().y0 for ax in panels) + 1e-9


def test_t59_row_1_arm(result):
    for figure in (
        contrast_small_multiples(result, PAIR, (1, 2, 5, 10), rendering="continuous", **KW),
        contrast_small_multiples(result, PAIR, (1, 2, 5, 10), rendering="binned", **KW),
        continuous_hazard_map(result, LEFT, 10, scale="linear", **KW),
    ):
        assert_one_shared_bar(figure)


def test_t59_row_1_negative_control(result):
    figure = Figure(layout="constrained")
    axes = figure.subplots(1, 4)
    for ax in axes:
        ax.set_xlabel("Easting")
        figure.colorbar(ax.imshow(np.arange(4).reshape(2, 2)), ax=ax, orientation="horizontal")
    with pytest.raises(AssertionError, match="4 colourbars"):
        assert_one_shared_bar(figure)


def test_t59_row_3_arm():
    # Four panels of eight links: one extreme element must not set the top of the scale.
    values = np.tile(np.arange(1.0, 9.0), (4, 1)) * 2
    values[3, 7] = 4000.0
    figure = _surcharge_figure(values)
    meshes = [ax.collections[0] for ax in _panels(figure)]
    top = meshes[0].norm.vmax
    assert top == pytest.approx(np.percentile(values, 99))
    assert top < values.max()
    assert meshes[0].colorbar.extend == "max"


def test_t59_row_3_negative_control():
    values = np.tile(np.arange(1.0, 9.0), (4, 1)) * 2
    values[3, 7] = 4000.0
    top = _panels(_surcharge_figure(values))[0].collections[0].norm.vmax
    with pytest.raises(AssertionError):
        assert top == pytest.approx(values.max())  # the extreme element setting the top is refused


def _surcharge_figure(values):
    from .test_network_figures import GRID
    from .test_network_figures import OUTLINE as NETWORK_OUTLINE

    geometry = synthetic_network("p", tuple(range(2000, 2018)), exchange=False).projects["p"].geometry
    return network_value_small_multiples(
        GRID,
        geometry,
        "node",
        ["a", "b", "c", "d", "e", "a", "b", "c"][:8],
        values,
        (1, 2, 5, 10),
        variable="hours_surcharged",
        family=TIGHT,
        outline=NETWORK_OUTLINE,
    )


def assert_no_coordinate_tick_labels(figure):
    FigureCanvasAgg(figure).draw()
    panels = _panels(figure)
    assert panels
    for ax in panels:
        assert ax.get_xlabel() == "Easting"
        for axis in (ax.xaxis, ax.yaxis):
            assert not [tick.get_text() for tick in axis.get_ticklabels() if tick.get_text()]
    assert any(ax.get_ylabel() == "Northing" for ax in panels)


def test_t59_row_4_arm(result):
    assert_no_coordinate_tick_labels(binned_hazard_map(result, LEFT, 10, **KW))
    assert_no_coordinate_tick_labels(contrast_small_multiples(result, PAIR, (1, 2), rendering="binned", **KW))
    assert_no_coordinate_tick_labels(contrast_pair_figure(result, [PAIR, PAIR], (1, 2), rendering="binned", **KW))


def test_t59_row_4_negative_control():
    figure = Figure()
    ax = figure.subplots()
    ax.set(xlabel="Easting", ylabel="Northing", xlim=(3697000, 3698000), ylim=(1060000, 1061000))
    with pytest.raises(AssertionError):
        assert_no_coordinate_tick_labels(figure)


def assert_image_only(figure):
    """display_figure emits one image/png and no output of text, and the figure draws no caption beyond its axis names (T59 row 5)."""
    shown = []
    with patch("IPython.display.display", lambda data, raw=False, metadata=None: shown.append(data)):
        display_figure(figure)
    assert [list(data) for data in shown] == [["image/png"]]
    assert all(a <= b for a, b in zip(unpack(">II", b64decode(shown[0]["image/png"])[16:24]), (1000, 520)))
    assert not captions(figure)


def _every_figure_kind(result):
    yield binned_hazard_map(result, LEFT, 10, **KW)
    yield continuous_hazard_map(result, OTHER, 10, threshold=0.02, scale="log", outline=OUTLINE, study_area=STUDY)
    yield ci_width_map(result, LEFT, 10, **KW)
    yield contrast_map(result, PAIR, 10, **KW)
    yield contrast_small_multiples(result, PAIR, (1, 2, 5, 10), rendering="binned", **KW)
    yield contrast_pair_figure(result, [PAIR, PAIR], (1, 2, 5, 10), rendering="continuous", **KW)
    yield flooded_in_one_only_map(result, PAIR, 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY)
    yield flooded_in_one_only_pair_map(
        result, [PAIR, PAIR], 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY
    )
    yield flooded_area_plot(result, [LEFT], threshold=0.01, study_area=STUDY)
    project = "test-project"
    years = tuple(range(2000, 2018))
    network = synthetic_network(project, years, exchange=True)
    grid = ProjectGrid(np.array(["storm"]), years, np.arange(5), np.arange(2), "EPSG:32147", "test")
    for _, figure in network_figures(network, {project: grid}, outline=box(-1, -1, 5, 2)):
        yield figure


def test_t59_row_5_arm(result):
    figures = list(_every_figure_kind(result))
    assert len(figures) > 20
    for figure in figures:
        assert_image_only(figure)


def test_t59_row_5_negative_control(result):
    figure = binned_hazard_map(result, LEFT, 10, **KW)
    figure.text(0.5, 0.02, record_length_caption(18), fontsize="small")
    with pytest.raises(AssertionError):
        assert_image_only(figure)


def assert_pair_layout(figure, rows, columns):
    """One scale across all panels, one bar, the kit's figure size and a rows x columns panel grid (T59 row 7)."""
    panels = _panels(figure)
    assert tuple(figure.get_size_inches()) == (10, 5)
    assert len(panels) == rows * columns
    FigureCanvasAgg(figure).draw()
    assert len({round(ax.get_position().y0, 3) for ax in panels}) == rows
    assert len({round(ax.get_position().x0, 3) for ax in panels}) == columns
    assert len(_bars(figure)) == 1, "panels on separately scaled bars"


def test_t59_row_7_arm(result):
    for rendering in ("binned", "continuous"):
        figure = contrast_pair_figure(result, [PAIR, PAIR], (1, 2, 5, 10), rendering=rendering, **KW)
        assert_pair_layout(figure, 2, 4)
        meshes = [ax.collections[0] for ax in _panels(figure)]
        assert len({id(mesh.norm) for mesh in meshes}) == 1
    figure = flooded_in_one_only_pair_map(
        result, [PAIR, PAIR], 10, thresholds=(0.01, 0.03, 0.1), outline=OUTLINE, study_area=STUDY
    )
    FigureCanvasAgg(figure).draw()
    panels = _panels(figure)
    assert len(panels) == 6
    assert len({round(ax.get_position().y0, 3) for ax in panels}) == 2
    assert len({round(ax.get_position().x0, 3) for ax in panels}) == 3
    assert len(figure.legends) == 1
    with pytest.raises(ValueError, match="two contrasts"):
        contrast_pair_figure(result, [PAIR], (1, 2), rendering="binned", **KW)


def test_t59_row_7_negative_control(result):
    separate = Figure(figsize=(10, 5), layout="constrained")
    for row in range(2):
        for column in range(4):
            ax = separate.add_subplot(2, 4, row * 4 + column + 1)
            ax.set_xlabel("Easting")
            separate.colorbar(ax.imshow(np.arange(4).reshape(2, 2)), ax=ax)
    with pytest.raises(AssertionError, match="separately scaled"):
        assert_pair_layout(separate, 2, 4)


def test_the_pair_figure_scales_on_the_pooled_percentile_of_both_contrasts(result):
    figure = contrast_pair_figure(result, [PAIR, PAIR], (1, 2, 5, 10), rendering="continuous", **KW)
    meshes = [ax.collections[0] for ax in _panels(figure)]
    pooled = np.abs(np.concatenate([mesh.get_array().compressed() for mesh in meshes]))
    assert meshes[0].norm.vmax == pytest.approx(np.percentile(pooled, 99))


def test_the_binned_map_and_the_area_plot_share_three_disjoint_bins_and_labels(result):
    edges, labels = depth_bins(0.01)
    assert edges == (0.01, 0.1, 0.3)
    assert labels == ("0.01 to 0.1 m", "0.1 to 0.3 m", "at least 0.3 m")
    binned = binned_hazard_map(result, LEFT, 10, **KW)
    assert _legend_labels(binned) == list(labels)  # every bin is present in this array, in code order
    assert not any("sensitivity" in text for text in _texts(binned))
    area = flooded_area_plot(result, [LEFT], threshold=0.01, study_area=STUDY)
    assert [ax.texts[0].get_text() for ax in area.axes] == list(labels)
    assert not any("sensitivity" in text for text in _texts(area))
    with pytest.raises(ValueError, match="threshold"):
        depth_bins(0.1)


def _bar_heights(ax, index=0):
    """The heights of the ``index``-th group of bars drawn on an axes, one per return period."""
    return np.array(ax.containers[index].datavalues)


def test_flooded_area_names_a_model_family_in_plain_words_and_its_own_colour(result):
    named = {("combined", "tritonswmm"): result.families[LEFT], ("combined", "triton_only"): result.families[RIGHT]}
    renamed = HazardResult(result.targets, result.seed, result.n_samples, result.ci_alpha, result.projects, named, {})
    figure = flooded_area_plot(renamed, list(named), threshold=0.01, study_area=STUDY)
    assert _legend_labels(figure) == ["TRITON-SWMM", "TRITON"]
    assert mpl.colors.to_hex(figure.axes[0].containers[0][0].get_facecolor()) == "#3182bd"


def test_flooded_area_uses_projected_cell_size_and_disjoint_bins(result):
    figure = flooded_area_plot(result, [LEFT], threshold=0.01, study_area=STUDY)
    first, second, third = (_bar_heights(ax) for ax in figure.axes)
    assert [label.get_text() for label in figure.axes[0].get_xticklabels()] == ["1", "2", "5", "10"]
    np.testing.assert_allclose(first, np.array([3, 1, 1, 1]) * 0.0004)
    np.testing.assert_allclose(second, np.array([1, 3, 3, 3]) * 0.0004)
    np.testing.assert_allclose(third, np.array([0, 1, 1, 1]) * 0.0004)
    assert all(bar.get_y() == 0 for ax in figure.axes for bar in ax.patches)  # a zero baseline
    assert not captions(figure)


def test_t59_row_11_arm(result):
    # The grid centres 0 and 10 on one row: the outline contains the centre at 0 and not the one at 10.
    grid = ProjectGrid(np.array(["e"]), (2001,), np.array([0.0, 10.0]), np.array([0.0]), "EPSG:26918", "d")
    np.testing.assert_array_equal(watershed_mask(grid, box(-1, -1, 5, 1)), [[True, False]])
    with pytest.raises(ValueError, match="shape"):
        flooded_area_plot(result, [LEFT], threshold=0.01, study_area=np.ones((3, 3), dtype=bool))
    # Flooded area counts the cells inside the mask only: drop the first column of the fixture's grid.
    inside = STUDY.copy()
    inside[:, 0] = False
    full = flooded_area_plot(result, [LEFT], threshold=0.01, study_area=STUDY)
    masked = flooded_area_plot(result, [LEFT], threshold=0.01, study_area=inside)
    cell = 0.0004
    # Column 0 holds 0.005 and 0.11 m: at 1 year (half depth) 0.055 m is in bin one, later 0.11 m is in bin two.
    np.testing.assert_allclose(_bar_heights(masked.axes[0]), np.array([2, 1, 1, 1]) * cell)
    np.testing.assert_allclose(_bar_heights(masked.axes[1]), np.array([1, 2, 2, 2]) * cell)
    np.testing.assert_allclose(_bar_heights(full.axes[1]), np.array([1, 3, 3, 3]) * cell)


def test_t59_row_11_negative_control(result):
    inside = STUDY.copy()
    inside[:, 0] = False
    masked = flooded_area_plot(result, [LEFT], threshold=0.01, study_area=inside)
    counted_outside = np.array([1, 3, 3, 3]) * 0.0004  # the outside cell's area included
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(_bar_heights(masked.axes[1]), counted_outside)


def _scale_bars(figure):
    return [(ax, artist) for ax in _panels(figure) for artist in ax.artists if isinstance(artist, AnchoredSizeBar)]


def assert_one_scale_bar(figure):
    """Exactly one scale bar, on the lower-left panel, of the length the rule names and labelled to match (row 23)."""
    bars = _scale_bars(figure)
    assert len(bars) == 1, f"{len(bars)} scale bars"
    ax, bar = bars[0]
    panels = _panels(figure)
    FigureCanvasAgg(figure).draw()
    lower = min(p.get_position().y0 for p in panels)
    left = min(p.get_position().x0 for p in panels if abs(p.get_position().y0 - lower) < 1e-6)
    assert abs(ax.get_position().x0 - left) < 1e-6 and abs(ax.get_position().y0 - lower) < 1e-6
    length = bar.size_bar.get_children()[0].get_width()
    low, high = ax.get_xlim()
    assert length <= (high - low) / 4 + 1e-9
    assert length == scale_bar_length(high - low)
    label = bar.txt_label.get_text()
    assert label == (f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m")
    return length, label


def _wide_result():
    """A 1,928.5 m wide panel: 551 cell centres 3.5 m apart (M51)."""
    x = 3697000 + np.arange(551) * 3.5
    y = 1060000 + np.arange(2) * 3.5
    grid = ProjectGrid(np.array(["one"]), tuple(range(18)), x, y, "EPSG:32147", "digest")
    depth = np.full((4, 2, 551), 0.2, dtype=np.float32)
    family = FamilyHazard(depth, depth, depth, np.empty(0), np.empty(0))
    return HazardResult((1, 2, 5, 10), 1, 20, 0.05, {"combined": grid}, {LEFT: family, RIGHT: family}, {}), grid


def test_t59_row_23_arm(result):
    wide, grid = _wide_result()
    outline = box(grid.x[0], grid.y[0], grid.x[-1], grid.y[-1])
    study = np.ones((2, 551), dtype=bool)
    figure = binned_hazard_map(wide, LEFT, 10, threshold=0.01, outline=outline, study_area=study)
    assert _panels(figure)[0].get_xlim()[1] - _panels(figure)[0].get_xlim()[0] == pytest.approx(1928.5)
    assert assert_one_scale_bar(figure) == (250.0, "250 m")
    for figure in (
        contrast_small_multiples(result, PAIR, (1, 2, 5, 10), rendering="binned", **KW),
        contrast_pair_figure(result, [PAIR, PAIR], (1, 2, 5, 10), rendering="binned", **KW),
        flooded_in_one_only_pair_map(
            result, [PAIR, PAIR], 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY
        ),
    ):
        assert_one_scale_bar(figure)
    assert [scale_bar_length(extent) for extent in (400, 1928.5, 4000, 40000, 100000)] == [100, 250, 1000, 10000, 10000]
    ax = _panels(figure)[0]
    assert draw_scale_bar(ax).txt_label.get_text().endswith(" m")


def test_t59_row_23_negative_control(result):
    figure = contrast_small_multiples(result, PAIR, (1, 2, 5, 10), rendering="binned", **KW)
    for ax in _panels(figure)[1:]:
        draw_scale_bar(ax)  # a bar on every panel
    with pytest.raises(AssertionError, match="scale bars"):
        assert_one_scale_bar(figure)
    none = Figure()
    none.subplots().set_xlabel("Easting")
    with pytest.raises(AssertionError, match="0 scale bars"):
        assert_one_scale_bar(none)


def test_the_scale_range_is_the_pooled_percentile_with_the_extend_where_values_exceed_it():
    planes = [np.arange(1.0, 101.0), np.array([np.nan, 1000.0])]
    low_high = scale_range("hours_surcharged", planes)
    assert low_high.low == 0.0
    assert low_high.high == pytest.approx(np.percentile(np.r_[np.arange(1.0, 101.0), 1000.0], 99))
    assert low_high.extend == "max"
    assert scale_range("hours_surcharged", [np.array([1.0, 2.0, 3.0])]).extend in ("neither", "max")
    signed = scale_range("depth difference", [np.array([-5.0, 1.0, 2.0] * 40)], signed=True)
    assert signed.low == -signed.high
    fullness = scale_range("max_over_full_flow", [np.array([5.0])])
    assert (fullness.low, fullness.high, fullness.extend) == (0.0, 2.0, "max")
    assert 1.0 in fullness.ticks
    assert scale_range("max_over_full_flow", [np.array([5.0, -5.0])], signed=True).high == pytest.approx(5.0, rel=0.02)
    assert scale_range("anything", []).high == 1.0


def test_the_greys_are_light_inside_the_study_area_and_dark_outside_with_no_legend_entry(result):
    inside = STUDY.copy()
    inside[:, 3] = False  # the last column lies outside the study area
    figure = binned_hazard_map(result, LEFT, 10, threshold=0.01, outline=OUTLINE, study_area=inside)
    (ax,) = _panels(figure)
    assert _layer_colors(ax) == {GREY_NO_VALUE, GREY_OUTSIDE}
    assert _legend_labels(figure) == list(depth_bins(0.01)[1])  # the greys have no entry
    everywhere = binned_hazard_map(result, LEFT, 10, **KW)
    assert _layer_colors(_panels(everywhere)[0]) == {GREY_NO_VALUE}


def test_flooded_in_one_only_has_a_panel_per_threshold_and_names_only_present_classes(result):
    figure = flooded_in_one_only_map(result, PAIR, 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY)
    first, second = (ax.collections[0].get_array() for ax in _panels(figure))
    blank = -1
    np.testing.assert_array_equal(first.filled(blank).reshape(2, 4), [[blank, 1, 0, 0], [0, 0, blank, 2]])
    np.testing.assert_array_equal(second.filled(blank).reshape(2, 4), [[blank, blank, 0, 1], [0, 0, blank, blank]])
    assert _legend_labels(figure) == ["flooded in both", "flooded only in swmm", "flooded only in triton"]
    one = flooded_in_one_only_map(result, PAIR, 10, thresholds=(0.1,), outline=OUTLINE, study_area=STUDY)
    assert _legend_labels(one) == ["flooded in both", "flooded only in swmm"]


def _two_contrasts(result):
    """The fixture with a second contrast of the same project: swmm minus triton_loose beside swmm minus triton."""
    from dataclasses import replace

    other = (LEFT, ("combined", "triton_loose"))
    return (
        replace(
            result,
            families={**result.families, other[1]: result.families[RIGHT]},
            contrasts={**result.contrasts, other: result.contrasts[PAIR]},
        ),
        other,
    )


def _row_labels(figure):
    """The row headings drawn in the image: the rotated texts of the first panel of each row."""
    panels = _panels(figure)
    columns = len({round(ax.get_position().x0, 3) for ax in panels})
    return [text.get_text() for ax in panels[::columns] for text in ax.texts if text.get_rotation() == 90]


def test_each_row_of_the_contrast_pair_and_the_flooded_pair_is_named_inside_the_image(result):
    both, other = _two_contrasts(result)
    contrast = contrast_pair_figure(both, [PAIR, other], (1, 2), rendering="binned", **KW)
    labels = _row_labels(contrast)
    assert len(labels) == 2 and labels[0] != labels[1]
    assert [" ".join(label.split()) for label in labels] == [
        "swmm minus triton",
        "swmm minus TRITON-loose",
    ]
    assert_image_only(contrast)  # a row heading is part of the plot, not a text output
    flooded = flooded_in_one_only_pair_map(
        both, [PAIR, other], 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY
    )
    labels = _row_labels(flooded)
    assert [" ".join(label.split()) for label in labels] == [
        "swmm versus triton",
        "swmm versus TRITON-loose",
    ]
    assert all(any(ax.get_ylabel() == "Northing" for ax in _panels(f)) for f in (contrast, flooded))
    with pytest.raises(ValueError, match="row labels"):
        from fast_track_eda.figures import map_panels

        map_panels("x", both.projects["combined"], [], [], [], outline=OUTLINE, study_area=STUDY, row_labels=["a", "b"])


def test_the_two_row_figure_lists_the_present_classes_of_both_contrasts_once(result):
    other = (LEFT, ("combined", "triton_loose"))
    right = result.families[RIGHT]
    families = {**result.families, other[1]: right}
    contrasts = {**result.contrasts, other: result.contrasts[PAIR]}
    from dataclasses import replace

    wide = replace(result, families=families, contrasts=contrasts)
    figure = flooded_in_one_only_pair_map(
        wide, [PAIR, other], 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY
    )
    assert len(figure.legends) == 1
    labels = _legend_labels(figure)
    assert labels[:2] == ["Both flooded", "swmm only"]
    assert set(labels[2:]) == {"triton only", "TRITON-loose only"}
    assert len(set(labels)) == len(labels)


def assert_plain_visible_text(figure):
    """Draw the text before checking it; metadata and invisible artist labels are not display text."""
    FigureCanvasAgg(figure).draw()
    text = [t.get_text() for t in figure.findobj(Text) if t.get_visible() and t.get_text()]
    assert text
    assert not [s for s in text if re.search(r"\b(?:\w+_\w+|tritonswmm|t\d+p\d+)\b", s, re.I)]
    assert_deck_names(text)


def assert_deck_names(text):
    """Reject retired words in displayed names; the exact new TRITON-loose model name is allowed."""
    banned = (
        r"\b(?:tight|booked|surge|(?:SWMM|TRITON)(?: alone|-only)|plain TRITON|sewer-only|loosely coupled)\b"
        r"|(?<!TRITON-)\bloose\b"
    )
    assert not [s for s in text if re.search(banned, s, re.I)]


def test_legacy_model_names_draw_canonical_map_headings_and_legends(result):
    from matplotlib.patches import Patch

    from fast_track_eda.figures import figure_legend, grouped_bars, legend_above

    grid = result.projects["combined"]
    plane = result.families[LEFT].point[0]
    scale = MapScale(mpl.colormaps["Blues"], Normalize(0, 1), None)
    names = ["coupled TRITON-SWMM", "TRITON-only"]
    fig = map_panels(
        "caller metadata",
        grid,
        [plane, plane],
        names,
        [scale, scale],
        outline=OUTLINE,
        study_area=STUDY,
        row_labels=["loosely coupled TRITON-SWMM"],
    )
    handle = Patch(label="SWMM alone")
    figure_legend(fig, [handle])
    assert_plain_visible_text(fig)
    assert {"TRITON", "TRITON-SWMM", "TRITON-loose", "SWMM"} <= set(_texts(fig))
    assert names == ["coupled TRITON-SWMM", "TRITON-only"]
    assert handle.get_label() == "SWMM alone"
    assert fig.get_label() == "caller metadata"

    chart = Figure()
    ax = chart.subplots()
    groups = {"swmm_only": [2, 3]}
    labels = {"swmm_only": "SWMM alone"}
    grouped_bars(ax, names, groups, labels=labels)
    legend_above(ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["TRITON-SWMM", "TRITON"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["SWMM"]
    assert groups == {"swmm_only": [2, 3]} and labels == {"swmm_only": "SWMM alone"}


def test_legacy_event_words_draw_through_map_and_colorbar_adapters(result):
    from fast_track_eda.figures import model_or_member_label, shared_colorbar

    grid = result.projects["combined"]
    plane = result.families[LEFT].point[0]
    scale = MapScale(mpl.colormaps["Blues"], Normalize(0, 1), "storm surge (m)")
    names = ["rain", "surge"]
    rows = ["storm surge"]
    fig = map_panels(
        "surge metadata",
        grid,
        [plane, plane],
        names,
        [scale, scale],
        outline=OUTLINE,
        study_area=STUDY,
        row_labels=rows,
    )
    assert_plain_visible_text(fig)
    assert {"rain", "sea level", "sea level (m)"} <= {" ".join(s.split()) for s in _texts(fig)}
    assert names == ["rain", "surge"] and rows == ["storm surge"] and scale.label == "storm surge (m)"
    assert fig.get_label() == "surge metadata"

    direct = Figure(figsize=(10, 5), layout="constrained")
    ax = direct.subplots()
    colorbar = shared_colorbar(direct, [ax], mpl.cm.ScalarMappable(scale.norm, scale.cmap), "storm-surge (m)")
    assert_plain_visible_text(direct)
    assert " ".join(colorbar.ax.get_xlabel().split()) == "sea level (m)"
    assert model_or_member_label("SURGE-only") == "coastal-only"
    assert model_or_member_label("coupled only") == "TRITON-SWMM only"


@pytest.mark.parametrize("adapter", ["figure", "panel", "present", "above", "wrapped"])
def test_legacy_event_and_class_words_draw_through_every_legend_adapter(adapter):
    from matplotlib.patches import Patch

    from fast_track_eda.figures import figure_legend, legend_above, panel_legend, present_legend, wrapped_legend_labels

    fig = Figure(figsize=(10, 5), layout="constrained")
    ax = fig.subplots()
    FigureCanvasAgg(fig)
    names = ["surge-only", "coupled only", "SWMM-only only", "storm-surge-only", "SWMM-booked overflow"]
    colors = ["red", "green", "blue", "orange", "purple"]
    handles = [Patch(label=name, facecolor=color) for name, color in zip(names, colors, strict=True)]
    if adapter == "figure":
        figure_legend(fig, handles)
    elif adapter == "panel":
        panel_legend(ax, handles)
    elif adapter == "present":
        present_legend(fig, list(zip(names, colors, strict=True)), np.arange(len(names)))
    elif adapter == "above":
        legend_above(ax, handles, labels=names)
    else:
        fig.legend(handles, wrapped_legend_labels(names))
    assert_plain_visible_text(fig)
    legend = fig.legends[0] if fig.legends else ax.get_legend()
    assert [" ".join(t.get_text().split()) for t in legend.get_texts()] == [
        "coastal-only",
        "TRITON-SWMM only",
        "SWMM only",
        "coastal-only",
        "SWMM-reported overflow",
    ]
    assert [handle.get_label() for handle in handles] == names


def test_legacy_event_words_draw_through_grouped_bar_ticks_and_auto_legend():
    from fast_track_eda.figures import grouped_bars, legend_above

    fig = Figure()
    ax = fig.subplots()
    names, groups, labels = ["rain", "surge"], {"coastal": [1, 2]}, {"coastal": "storm surge"}
    grouped_bars(ax, names, groups, labels=labels)
    legend_above(ax)
    assert_plain_visible_text(fig)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["rain", "sea level"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["sea level"]
    assert [bar.get_height() for bar in ax.patches] == [1, 2]
    assert names == ["rain", "surge"] and groups == {"coastal": [1, 2]} and labels == {"coastal": "storm surge"}


def test_legacy_units_and_continuity_terms_draw_without_losing_data():
    from fast_track_eda.figures_resolution import member_exchange_figure
    from fast_track_eda.loose_coupling import SewerOutfall, outfall_continuity_figure
    from fast_track_eda.network_figures import exchange_return_period_figure

    point = np.array([1.0, 2.0])
    curves = {"coupled only": (point, point, point)}
    for fig in (
        exchange_return_period_figure((1, 2), curves, unit="storm surge"),
        member_exchange_figure((1, 2), curves, quantity="caller metadata", unit="storm surge"),
    ):
        assert_plain_visible_text(fig)
        assert {"TRITON-SWMM only", "Volume (sea level)"} <= set(_texts(fig))
        assert list(curves) == ["coupled only"]
    terms = {"surge": point * 1e6, "storm surge": point * 2e6}
    outfall = SewerOutfall(np.array(["a", "b"]), point * 3e6, terms, {})
    fig = outfall_continuity_figure(outfall, ["rain", "rain"])
    assert_plain_visible_text(fig)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Outfall total volume", "sea level", "sea level"]
    assert [bar.get_width() for bar in ax.patches] == [4.5, 1.5, 3.0]
    assert list(terms) == ["surge", "storm surge"]


def test_real_family_names_and_clearance_on_the_paired_figures_and_flooded_area(result):
    from dataclasses import replace

    both, other = _two_contrasts(result)
    rename = {LEFT: ("combined", "tritonswmm"), RIGHT: ("combined", "triton_only"), other[1]: other[1]}
    keys = [(rename[a], rename[b]) for a, b in (PAIR, other)]
    data = replace(
        both,
        families={rename[k]: both.families[k] for k in rename},
        contrasts={key: both.contrasts[old] for key, old in zip(keys, (PAIR, other), strict=True)},
    )
    for figure in (
        contrast_pair_figure(data, keys, TARGETS, rendering="continuous", **KW),
        contrast_pair_figure(data, keys, TARGETS, rendering="binned", **KW),
        flooded_in_one_only_pair_map(data, keys, 10, thresholds=(0.01, 0.03, 0.1), outline=OUTLINE, study_area=STUDY),
        flooded_area_plot(data, list(data.families), threshold=0.01, study_area=STUDY),
    ):
        assert_plain_visible_text(figure)
        renderer = figure.canvas.get_renderer()
        for ax in figure.axes:
            for text in ax.texts:
                if text.get_rotation() == 90:
                    assert ax.bbox.x0 - text.get_window_extent(renderer).x1 >= 4 * figure.dpi / 72
                if text.get_position() == (0.5, 1.0):
                    for legend in figure.legends:
                        assert (
                            legend.get_window_extent(renderer).y0 - text.get_window_extent(renderer).y1
                            >= 6 * figure.dpi / 72
                        )
        if figure.legends:
            assert_legends_clear_of_data(figure)

    # Compare exported geometry at the deck's near-square physical extent, not just the pre-save axes. The baselines
    # are the geometry with the scale bar's strip (2h.12) taken from the panels' height inside the fixed 10 by 5 inch
    # figure; before the strip they were 191.295 / 714 / 24.798 and 186.279 / 859 / 24.148 (panel, PNG width, 250 m).
    # The 3 pt heading pad above every panel (2h.13) then takes about 2 px more of each panel's width. 2h.16 moved the
    # pad to 4 pt (the rendered ink keeps 3 blank rows): the baselines are now 178.2 / 721 / 23.1 and 173.8 / 832 / 22.5.
    project = keys[0][0][0]
    grid = replace(data.projects[project], x=np.arange(4) * 482.125, y=np.arange(2) * 939.75)
    data = replace(data, projects={project: grid})
    kw = {"outline": box(0, 0, 1446.375, 939.75), "study_area": STUDY}
    figures = (
        (
            flooded_in_one_only_pair_map(data, keys, 10, thresholds=(0.01, 0.03, 0.1), **kw),
            178.2,
            721,
            23.1,
            1.0,
        ),
        (
            contrast_pair_figure(data, keys, TARGETS, threshold=0.01, rendering="continuous", **kw),
            173.8,
            832,
            22.5,
            0.99,
        ),
        (
            contrast_pair_figure(data, keys, TARGETS, threshold=0.01, rendering="binned", **kw),
            173.8,
            832,
            22.5,
            0.99,
        ),
    )
    for figure, baseline_panel, baseline_png, baseline_span, embed_fraction in figures:
        width, height = unpack(">II", figure_png(figure)[16:24])
        assert width <= baseline_png * 1.01 and height <= 500
        for ax in _panels(figure):
            panel_width = ax.bbox.width
            span = ax.transData.transform((250, 0))[0] - ax.transData.transform((0, 0))[0]
            assert panel_width >= baseline_panel - 0.01
            assert span >= baseline_span - 0.001
            assert panel_width / width >= embed_fraction * baseline_panel / baseline_png


def test_the_area_plot_overlays_families_of_one_project_one_panel_per_bin(result):
    figure = flooded_area_plot(result, [LEFT, RIGHT], threshold=0.01, study_area=STUDY)
    assert [len(ax.containers) for ax in figure.axes] == [2, 2, 2]
    assert _legend_labels(figure) == ["swmm", "triton"]
    with pytest.raises(ValueError, match="one project"):
        flooded_area_plot(result, [LEFT, OTHER], threshold=0.01, study_area=STUDY)


def test_every_map_draws_the_outline_as_one_black_line_with_no_legend_entry(result):
    figures = [
        binned_hazard_map(result, LEFT, 10, **KW),
        continuous_hazard_map(result, LEFT, 10, scale="linear", **KW),
        ci_width_map(result, LEFT, 10, **KW),
        contrast_map(result, PAIR, 10, **KW),
        contrast_small_multiples(result, PAIR, (1, 2), rendering="binned", **KW),
        contrast_pair_figure(result, [PAIR, PAIR], (1, 2), rendering="binned", **KW),
        flooded_in_one_only_map(result, PAIR, 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY),
    ]
    for figure in figures:
        for ax in _panels(figure):
            lines = [c for c in ax.collections if isinstance(c, LineCollection)]
            assert len(lines) == 1
            np.testing.assert_array_equal(lines[0].get_edgecolor(), [[0, 0, 0, 1]])
            assert len(lines[0].get_segments()) == 1
            assert lines[0].get_label().startswith("_")
            assert lines[0] not in ax.get_legend_handles_labels()[0]
        assert not any("outline" in label.lower() for label in _legend_labels(figure))


def test_the_outline_draws_every_ring_and_leaves_the_axis_limits_alone(result):
    ring = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)], holes=[[(5, 5), (10, 5), (10, 10), (5, 10)]])
    figure = binned_hazard_map(result, LEFT, 10, **KW)
    ax = figure.axes[0]
    before = ax.get_xlim(), ax.get_ylim()
    lines = draw_outline(ax, ring)
    assert len(lines.get_segments()) == 2
    assert (ax.get_xlim(), ax.get_ylim()) == before
    with pytest.raises(ValueError, match="polygon"):
        draw_outline(ax, ring.exterior)


def test_the_subcatchment_outline_is_the_union_of_the_polygons_in_epsg_32147(tmp_path):
    import xarray as xr

    xs = [0, 2, 2, 0, 1, 3, 3, 1]
    ys = [0, 0, 2, 2, 1, 1, 3, 3]
    geometry = xr.Dataset(
        {
            "polygon_subcatchment": ("polygon", ["a"] * 4 + ["b"] * 4),
            "polygon_x": ("polygon", xs),
            "polygon_y": ("polygon", ys),
        }
    )
    path = tmp_path / "network.nc"
    geometry.to_netcdf(path, group="geometry", engine="netcdf4")
    union = subcatchment_outline(path)
    assert union.geom_type == "Polygon"
    assert union.area == pytest.approx(7)
    assert union.bounds == (0, 0, 3, 3)
    assert SUBSTITUTE_OUTLINE_LABEL == "SWMM drainage area (substitute for the watershed)"


def test_the_outline_loader_returns_the_polygon_in_epsg_32147_with_its_label(tmp_path):
    import geopandas

    frame = geopandas.GeoDataFrame(geometry=[box(-76.30, 36.85, -76.20, 36.95)], crs="EPSG:4326")
    folder = tmp_path / "experiments" / "fast_track_eda" / "watershed"
    folder.mkdir(parents=True)
    frame.to_file(folder / "watershed.gpkg", driver="GPKG")
    record = {"path": "watershed.gpkg", "source": "test", "label": "watershed", "crs": "EPSG:4326"}
    (folder / "OUTLINE.json").write_text(json.dumps(record), encoding="utf-8")
    geometry, label = load_outline(tmp_path)
    assert label == "watershed"
    assert geometry.equals_exact(frame.to_crs("EPSG:32147").union_all(), 1e-6)
    del record["label"]
    (folder / "OUTLINE.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="label"):
        load_outline(tmp_path)


def test_display_figure_emits_a_1000_by_520_image_and_no_text(result):
    figure = binned_hazard_map(result, LEFT, 10, **KW)
    assert not figure.get_suptitle()
    shown = []
    with patch("IPython.display.display", lambda data, raw=False, metadata=None: shown.append((data, raw))):
        display_figure(figure)
    assert [raw for _, raw in shown] == [True]
    assert all(a <= b for a, b in zip(unpack(">II", b64decode(shown[0][0]["image/png"])[16:24]), (1000, 520)))
    assert list(shown[0][0]) == ["image/png"]


def test_figure_cell_ids_are_unchanged_for_the_existing_kinds():
    assert figure_cell_id("binned", LEFT, 10) == "binned-971d2cc3beee290d7f80"
    assert figure_cell_id("continuous", LEFT, 1) == "continuous-b530aad58ee149637675"
    assert figure_cell_id("ci-width", LEFT, 2) == "ci-width-37ecde5d9ce11e93c5ba"
    assert figure_cell_id("contrast", PAIR, 5) == "contrast-7ce6de6e187d859a0c6d"
    assert figure_cell_id("area", LEFT) == "area-4e940cfdde5258ce463d"
    assert figure_cell_id("network-value", (LEFT[0], "tritonswmm", ("link", "max_flow")), 10) == (
        "network-value-6e29a73114767943ee0a"
    )
    assert figure_cell_id("network-threshold-agreement", (LEFT[0], "tritonswmm", None)) == (
        "network-threshold-agreement-a8055bbf54502ad5f462"
    )


def _emitted_kinds():
    """Every kind the product tables or the network inventory can emit: products.KINDS holds every attribution
    kind, and the network kinds are those of the landed inventory."""
    from fast_track_eda.network_figures import _network_inventory, _network_maps
    from fast_track_eda.products import KINDS

    network = {
        spec.kind
        for spec in _network_maps(_network_inventory(synthetic_network("p", tuple(range(2000, 2018)), exchange=True)))
    }
    return set(KINDS) | network


def test_every_emitted_kind_gives_a_cell_id_within_the_nbformat_limit():
    kinds = _emitted_kinds()
    assert max(map(len, kinds)) + 21 > 64  # the long kinds exist, so the cap is exercised
    for kind in kinds:
        for key, target in ((LEFT, 1), (LEFT, None), (PAIR, 10), (("a", "b", ("link", "x")), 5)):
            assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", figure_cell_id(kind, key, target)), kind


def test_a_long_kind_is_cut_in_its_prefix_only_so_the_id_stays_unique_and_stable():
    sensitivity = {
        kind: figure_cell_id(kind, LEFT, 1)
        for kind in (
            "attribution-sensitivity-compound_share-share_map",
            "attribution-sensitivity-compound_threshold-any_map",
            "attribution-sensitivity-compound_threshold-share_map",
            "attribution-sensitivity-driver_share-driver_map",
            "attribution-sensitivity-driver_threshold-driver_map",
        )
    }
    assert all(len(cell_id) <= 64 for cell_id in sensitivity.values())
    assert len(set(sensitivity.values())) == 5  # two share a 43-character prefix; the digest tells them apart
    assert sensitivity["attribution-sensitivity-compound_share-share_map"] == (
        "attribution-sensitivity-compound_share-shar-098fbd16f24e5fdd3383"
    )
    assert sensitivity["attribution-sensitivity-driver_threshold-driver_map"] == (
        "attribution-sensitivity-driver_threshold-dr-77c113dfe4533974d199"
    )
    assert figure_cell_id("attribution-sensitivity-driver_share-driver_map", LEFT, 1) != figure_cell_id(
        "attribution-sensitivity-driver_share-driver_map", LEFT, 2
    )


def test_a_kind_within_the_limit_keeps_the_original_cell_id_formula():
    from hashlib import sha256
    from json import dumps

    for kind in sorted(_emitted_kinds()):
        if len(kind) + 21 <= 64:
            payload = dumps((kind, LEFT, 1.0))
            assert figure_cell_id(kind, LEFT, 1) == f"{kind}-{sha256(payload.encode()).hexdigest()[:20]}"


def _output(**data):
    return {"output_type": "display_data", "data": data, "metadata": {}}


def _cell(cell_id, *outputs):
    return {
        "cell_type": "code",
        "source": ["display_figure(fig)"],
        "id": cell_id,
        "execution_count": 1,
        "outputs": list(outputs),
        "metadata": {},
    }


def _figure_cell(kind, key, target, caption_length=None):
    outputs = [_output(**{"image/png": "cG5n", "image/svg+xml": "<svg/>"})]
    if caption_length is not None:
        outputs.append(
            _output(
                **{
                    "text/markdown": (
                        f"The 10-year result is limited by the {caption_length}-year record "
                        "and conditional on its coverage-year roster."
                    )
                }
            )
        )
    return _cell(figure_cell_id(kind, key, target), *outputs)


@pytest.fixture
def notebook(result):
    cells = [
        {
            "cell_type": "markdown",
            "source": "One-off improvisation, not prior art, with no design momentum.",
            "id": "disclaimer",
            "metadata": {},
        },
        _cell("inventory", _output(**{"application/json": notebook_inventory(result)})),
    ]

    def add(kind, key, target, length):
        cells.append(_figure_cell(kind, key, target, length if target == 10 or kind == "area" else None))

    for key, length in ((LEFT, 18), (RIGHT, 18), (OTHER, 12)):
        for target in (1, 2, 5, 10):
            for kind in ("binned", "continuous", "ci-width"):
                add(kind, key, target, length)
        add("area", key, None, length)
    for target in (1, 2, 5, 10):
        add("contrast", PAIR, target, 18)
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": cells}


def test_checker_accepts_one_figure_with_alternative_mime_types(tmp_path, notebook):
    path = tmp_path / "hazard.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    check_notebook(path)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing-family-map", "Missing figure image.*loose"),
        ("missing-contrast", "Missing figure image.*contrast"),
        ("missing-id", "cell ID"),
        ("two-figures", "exactly one executed image"),
        ("incorrect-caveat", "Missing record-length caption.*loose"),
        ("unexecuted", "has not executed"),
    ],
)
def test_checker_rejects_incomplete_executed_notebook(tmp_path, notebook, problem, message):
    cells = notebook["cells"]
    loose_ten = next(cell for cell in cells if cell["id"] == figure_cell_id("continuous", OTHER, 10))
    if problem == "missing-family-map":
        loose_ten["outputs"].pop(0)
    elif problem == "missing-contrast":
        contrast = next(cell for cell in cells if cell["id"] == figure_cell_id("contrast", PAIR, 2))
        cells.remove(contrast)
    elif problem == "missing-id":
        del loose_ten["id"]
    elif problem == "two-figures":
        loose_ten["outputs"].append(loose_ten["outputs"][0])
    elif problem == "incorrect-caveat":
        caption = loose_ten["outputs"][1]["data"]
        caption["text/markdown"] = caption["text/markdown"].replace("12-year", "18-year")
    else:
        loose_ten["execution_count"] = None
    path = tmp_path / "hazard.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_notebook(path)


def _add_network_cells(notebook, result, *, exchange):
    project = LEFT[0]
    years = result.projects[project].coverage_years
    net = synthetic_network(project, years, exchange=exchange)
    cells = notebook["cells"]
    inventory = notebook_inventory(result, net)
    cells[1]["outputs"] = [_output(**{"application/json": inventory})]

    def add(kind, key, target=None):
        caption = len(years) if target in (10, None) else None
        cells.append(_figure_cell(f"network-{kind}", key, target, caption))

    for target in TARGETS:
        for key in net.frequency:
            add("value", key, target)
            add("ci-width", key, target)
        for ((project, left), (_, right)), item in net.contrasts:
            add("contrast", (project, left, right, item), target)
        for key in net.paired_comparisons:
            add("paired-comparison", key, target)
    for key in net.thresholds:
        add("minimum-exceedance", key)
        add("bounds", key)
    for ((project, left), (_, right)), item in net.threshold_contrasts:
        add("threshold-comparison", (project, left, right, item))
    for project, pair in net.threshold_pairs:
        add("threshold-agreement", (project, pair.family, pair))
    return inventory[INVENTORY_KEY]["network"]


@pytest.mark.parametrize("exchange", [True, False])
def test_checker_accepts_two_part_inventory_with_and_without_exchange(tmp_path, notebook, result, exchange):
    inventory = _add_network_cells(notebook, result, exchange=exchange)
    if not exchange:
        assert {item["collection"] for item in inventory["absent"]} == {
            "statistics",
            "thresholds",
            "paired_comparisons",
            "threshold_pairs",
        }
        assert all(item != EXCHANGE[:2] for _, _, item in inventory["statistics"])
        assert not inventory["paired_comparisons"] and not inventory["threshold_pairs"]
    path = tmp_path / "network.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    check_notebook(path)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing-value", "Missing figure image.*network-value"),
        ("missing-pair", "Missing figure image.*network-paired-comparison"),
        ("missing-agreement", "Missing figure image.*network-threshold-agreement"),
        ("missing-10-year-caption", "Missing record-length caption.*network-value"),
        ("missing-threshold-caption", "Missing record-length caption.*network-bounds"),
        ("invalid-absence", "Invalid recorded network absence.*max_flow"),
        ("unlisted-figure", "Unexpected figure cell IDs:.*network-value"),
    ],
)
def test_checker_rejects_incomplete_network_notebook(tmp_path, notebook, result, problem, message):
    inventory = _add_network_cells(notebook, result, exchange=problem != "invalid-absence")
    project = LEFT[0]
    cells = notebook["cells"]
    stat = project, TIGHT, LINK
    if problem in ("unlisted-figure", "invalid-absence"):
        inventory["statistics"].remove(stat)
        if problem == "invalid-absence":
            inventory["absent"].append(
                {"project": project, "collection": "statistics", "item": LINK, "variable": LINK.variable}
            )
    else:
        kind, key, target = {
            "missing-value": ("network-value", stat, 1),
            "missing-pair": ("network-paired-comparison", (project, DEFAULT_PAIRED_COMPARISONS[0]), 1),
            "missing-agreement": ("network-threshold-agreement", (project, TIGHT, THRESHOLD_PAIR), None),
            "missing-10-year-caption": ("network-value", stat, 10),
            "missing-threshold-caption": ("network-bounds", (project, TIGHT, PROXY), None),
        }[problem]
        cell_id = figure_cell_id(kind, key, target)
        cell = next(cell for cell in cells if cell["id"] == cell_id)
        if problem.endswith("caption"):
            cell["outputs"].pop()
        else:
            cells.remove(cell)
    path = tmp_path / "incomplete-network.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_notebook(path)


def assert_rendered_layout(figure):
    """Check the actual Agg renderer, including the text in legends and colourbars.

    Maps must occupy at least 55% of the maximum equal-aspect width in their allotted column and row,
    allowing for axis labels, legends and the shared colourbar below the grid without sacrificing the spatial extent.
    """
    from itertools import combinations

    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    texts = []

    def collect(artists):
        for text in artists:
            if text.get_visible() and text.get_text():
                extent = text.get_window_extent(renderer)
                assert extent.x0 >= -0.5 and extent.y0 >= -0.5, (text.get_text(), extent)
                assert extent.x1 <= figure.bbox.x1 + 0.5 and extent.y1 <= figure.bbox.y1 + 0.5, (
                    text.get_text(),
                    extent,
                )
                texts.append((text.get_text(), extent))

    collect(figure.texts)
    for legend in figure.legends:
        collect(legend.get_texts())
    for ax in figure.axes:
        collect(ax.texts + [ax.title])
        for axis in (ax.xaxis, ax.yaxis):
            collect([axis.label, axis.get_offset_text()])
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if low <= tick.get_loc() <= high:
                    collect([tick.label1, tick.label2])
        if legend := ax.get_legend():
            collect(legend.get_texts())
    for (name, extent), (label, box_) in combinations(texts, 2):
        assert not extent.overlaps(box_), (name, label, extent, box_)
    panels = _panels(figure)
    columns = len({round(ax.bbox.x0) for ax in panels})
    rows = len({round(ax.bbox.y0) for ax in panels})
    for ax in panels:
        aspect = 1 / ax.get_data_ratio()
        ideal_width = min(figure.bbox.width / columns, figure.bbox.height / rows * aspect)
        assert ax.bbox.width >= 0.55 * ideal_width, (figure.get_label(), ax.bbox.width, ideal_width)
    if panels:
        grid_width = max(ax.bbox.x1 for ax in panels) - min(ax.bbox.x0 for ax in panels)
        for bar in (ax for ax in figure.axes if ax not in panels):
            assert bar.bbox.width <= grid_width + 0.5
        # At most a fifth of the canvas may be empty above the topmost map or its decorations.
        assert max([ax.bbox.y1 for ax in panels] + [extent.y1 for _, extent in texts]) >= 0.8 * figure.bbox.height


def test_hazard_products_have_readable_layouts_at_project_coordinates(result):
    from dataclasses import replace

    grid = result.projects[LEFT[0]]
    grid = replace(grid, x=grid.x * 50 + 3697000, y=grid.y * 50 + 1060000)
    shifted = replace(result, projects={LEFT[0]: grid})
    outline = box(3696700, 1059000, 3698800, 1062500)
    study = watershed_mask(grid, outline)
    kwargs = {"threshold": 0.01, "outline": outline, "study_area": study}
    figures = [
        binned_hazard_map(shifted, LEFT, 10, **kwargs),
        continuous_hazard_map(shifted, LEFT, 10, scale="linear", **kwargs),
        continuous_hazard_map(shifted, LEFT, 10, scale="log", **kwargs),
        ci_width_map(shifted, LEFT, 10, **kwargs),
        *(
            contrast_small_multiples(shifted, PAIR, TARGETS, rendering=rendering, **kwargs)
            for rendering in ("binned", "continuous")
        ),
        contrast_pair_figure(shifted, [PAIR, PAIR], (1, 2, 5, 10), rendering="binned", **kwargs),
        flooded_in_one_only_map(shifted, PAIR, 10, thresholds=(0.01, 0.03, 0.1), outline=outline, study_area=study),
        flooded_in_one_only_pair_map(
            shifted, [PAIR, PAIR], 10, thresholds=(0.01, 0.03, 0.1), outline=outline, study_area=study
        ),
        flooded_area_plot(shifted, [LEFT, RIGHT], threshold=0.01, study_area=study),
    ]
    for figure in figures:
        assert_rendered_layout(figure)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_exact_fraction_of_one_is_in_the_top_in_range_bin_for_every_float_width(dtype):
    from fast_track_eda.figures import FRACTION_EDGES, fraction_scale

    # With extend="both" the norm returns -1 below 0, 1 for 0 to 0.25 ... 4 for 0.75 to 1 and cmap.N above 1.
    top = len(FRACTION_EDGES) - 1
    for compound in (False, True):
        scale = fraction_scale("binned", compound=compound)
        norm, over = scale.norm, scale.cmap.N
        assert isinstance(norm, BoundaryNorm)
        ones = np.ones((3, 2), dtype=dtype)
        assert np.all(norm(ones) == top)
        assert np.all(norm(np.ma.masked_invalid(ones)) == top)
        edges = np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5], dtype=dtype)
        assert norm(edges).tolist() == [-1, 1, 2, 3, 4, top, over]
        assert norm(np.nextafter(np.array([1.0], dtype=dtype), dtype(2)))[0] == over


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_difference_bins_are_compared_in_float64_whatever_the_data_width(dtype):
    from fast_track_eda.figures import difference_scale

    norm = difference_scale("binned").norm
    # A float32 value is binned by its own value against exact edges, not against float32-rounded edges.
    values = np.array([-0.5, -0.3, -0.1, -0.01, 0.01, 0.1, 0.3, 0.5, 0.0, 0.0625], dtype=dtype)
    assert norm(values).tolist() == norm(values.astype(np.float64)).tolist()
    assert norm(np.array([0.0625], dtype=dtype))[0] == norm(np.array([0.0625]))[0]


# --- C47: every text of a figure is 12 pt or more (DR-47, DR-73) -------------------------------------------


def drawn_text_sizes(figure):
    """The (text, size in points) of every visible, non-empty text artist of a figure once it is drawn."""
    FigureCanvasAgg(figure).draw()
    return [(t.get_text(), t.get_fontsize()) for t in figure.findobj(Text) if t.get_visible() and t.get_text().strip()]


def assert_text_at_least(figure, minimum=12):
    sizes = drawn_text_sizes(figure)
    assert sizes, "a figure with no text at all proves nothing"
    small = [(text, size) for text, size in sizes if size < minimum]
    assert not small, small


def test_c47_figure_style_text_sizes_12():
    assert TEXT_SIZE == 12
    for key in ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize"):
        assert FIGURE_STYLE[key] == 12, key


def _hazard_figures(result):
    kw = {"threshold": 0.01, "outline": OUTLINE, "study_area": STUDY}
    both, other = _two_contrasts(result)
    return {
        "binned": binned_hazard_map(result, LEFT, 10, **kw),
        "continuous": continuous_hazard_map(result, LEFT, 10, scale="linear", **kw),
        "ci-width": ci_width_map(result, LEFT, 10, **kw),
        "contrast": contrast_map(result, PAIR, 10, **kw),
        "small-multiples": contrast_small_multiples(result, PAIR, (1, 2, 5, 10), rendering="binned", **kw),
        "pair": contrast_pair_figure(both, [PAIR, other], (1, 2, 5, 10), rendering="continuous", **kw),
        "flooded": flooded_in_one_only_map(result, PAIR, 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY),
        "flooded-pair": flooded_in_one_only_pair_map(
            both, [PAIR, other], 10, thresholds=(0.01, 0.1), outline=OUTLINE, study_area=STUDY
        ),
        "area": flooded_area_plot(result, [LEFT, RIGHT], threshold=0.01, study_area=STUDY),
    }


def test_c47_figures_text_artists_12pt(result):
    figures = _hazard_figures(result)
    for name, figure in figures.items():
        assert_text_at_least(figure)
        texts = {text for text, _ in drawn_text_sizes(figure)}
        if name != "area":
            assert any(text.endswith(" m") for text in texts), name  # the scale bar's label is among them
    # Colour bar tick labels, legend entries, row headings and the outer axis names are among the checked texts.
    pair = drawn_text_sizes(figures["pair"])
    assert {"Easting", "Northing"} <= {text for text, _ in pair}
    assert any("minus" in text for text, _ in pair)
    assert "Both flooded" in {text for text, _ in drawn_text_sizes(figures["flooded-pair"])}
    # The negative control: a figure with one 9 pt text is refused.
    small = binned_hazard_map(result, LEFT, 10, **KW)
    small.text(0.5, 0.5, "tiny", fontsize=9)
    with pytest.raises(AssertionError, match="tiny"):
        assert_text_at_least(small)


def assert_saved_image_uncut(figure):
    """The PNG a notebook cell shows has no ink on its border: no label, name or legend is cut by the crop."""
    from matplotlib.image import imread

    alpha = imread(BytesIO(figure_png(figure)), format="png")[..., 3]
    edges = {"top": alpha[0], "bottom": alpha[-1], "left": alpha[:, 0], "right": alpha[:, -1]}
    assert not {name: float(edge.max()) for name, edge in edges.items() if edge.max() > 0}


def assert_legends_clear_of_data(figure):
    """Every legend lies outside the data region of the axes and inside the figure, and clears the panel headers.

    The data of a panel lies inside its axes box, and a column header is the text at the panel's top centre.
    """
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    found = 0
    for legend in figure.legends:
        found += 1
        extent = legend.get_window_extent(renderer)
        assert extent.x0 >= -0.5 and extent.x1 <= figure.bbox.x1 + 0.5 and extent.y1 <= figure.bbox.y1 + 0.5
        assert not [ax for ax in figure.axes if ax.get_window_extent(renderer).overlaps(extent)], "legend over a panel"
    for ax in figure.axes:
        if (legend := ax.get_legend()) is None:
            continue
        found += 1
        box_, extent = ax.get_window_extent(renderer), legend.get_window_extent(renderer)
        assert extent.y0 >= box_.y1 - 0.5, ("legend over the data", [t.get_text() for t in legend.get_texts()])
        assert extent.x0 >= -0.5 and extent.x1 <= figure.bbox.x1 + 0.5 and extent.y1 <= figure.bbox.y1 + 0.5
        for text in ax.texts:
            if tuple(text.get_position()) == (0.5, 1.0):
                assert not text.get_window_extent(renderer).overlaps(extent), text.get_text()
    return found


# The colour-bar labels the notebook 01 maps draw at 12 pt, at their real lengths (DR-74: a unit on every statistic).
REAL_BAR_LABELS = (
    f"CI width of {PLAIN_LABELS['max_height_above_crown']}",
    f"Difference in {PLAIN_LABELS['coupling_exchange_volume_net']}",
    PLAIN_LABELS["duration_proxy"],
    f"Difference in {PLAIN_LABELS['coupling_exchange_peak_to_surface']}",
)


def _notebook_map(label, panels=1):
    """The notebook's map: 551 by 537 cells at 3.5 m, so one panel is as narrow as the real single-panel maps."""
    ny, nx = 537, 551
    grid = ProjectGrid(
        np.array(["e"]),
        tuple(range(2001, 2019)),
        3697000.0 + np.arange(nx) * 3.5,
        1060000.0 + np.arange(ny) * 3.5,
        "EPSG:32147",
        "d",
    )
    scale = MapScale(mpl.colormaps["viridis"], Normalize(0, 1), label)
    everywhere = np.ones((ny, nx), dtype=bool)
    plane = np.linspace(0, 1, nx)[None, :] * np.ones((ny, 1))
    return map_panels(
        "x",
        grid,
        [plane] * panels,
        [""] * panels,
        [scale] * panels,
        outline=box(grid.x[0], grid.y[0], grid.x[-1], grid.y[-1]),
        study_area=everywhere,
    )


@pytest.mark.parametrize("label", REAL_BAR_LABELS)
def test_a_long_colourbar_label_is_wrapped_to_its_bar_and_the_saved_image_is_not_cut(label):
    figure = _notebook_map(label)
    (bar,) = [ax for ax in figure.axes if ax.get_label() == "<colorbar>"]
    drawn = bar.xaxis.label
    # No word or unit is lost and the size stays 12 pt; the label only gains line breaks.
    assert " ".join(drawn.get_text().split()) == label
    assert drawn.get_fontsize() == TEXT_SIZE
    assert "\n" in drawn.get_text(), "the label is wider than a one-panel bar, so it must be wrapped"
    FigureCanvasAgg(figure).draw()
    renderer = figure.canvas.get_renderer()
    widest = max(
        renderer.get_text_width_height_descent(line, drawn.get_fontproperties(), ismath=False)[0]
        for line in drawn.get_text().split("\n")
    )
    assert widest <= bar.get_window_extent(renderer).width
    assert_saved_image_uncut(figure)


def test_a_short_colourbar_label_is_left_on_one_line():
    figure = _notebook_map("Depth (m)")
    (bar,) = [ax for ax in figure.axes if ax.get_label() == "<colorbar>"]
    assert bar.xaxis.label.get_text() == "Depth (m)"
    assert_saved_image_uncut(figure)


@pytest.mark.parametrize("header", ["Dominance", "pluvial-only run deeper\nthan the coastal-only run,\n5-year event"])
def test_a_panel_legend_clears_a_column_header_of_one_or_several_lines(header):
    from matplotlib.patches import Patch

    from fast_track_eda.figures import panel_legend

    figure = _notebook_map("Depth (m)", panels=2)
    for ax in figure.axes[:2]:
        ax.text(0.5, 1.0, header, transform=ax.transAxes, ha="center", va="bottom", fontsize=TEXT_SIZE)
        panel_legend(ax, [Patch(color="red", label="pluvial-only run deeper"), Patch(color="blue", label="coastal")])
    assert assert_legends_clear_of_data(figure) == 2


def assert_readable_bar_ticks(figure, expected=None):
    """Every in-range major tick is labelled at 12 pt, with no overlapping text."""
    from itertools import combinations

    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    (bar,) = [ax for ax in figure.axes if ax.get_label() == "<colorbar>"]
    low, high = bar.get_xlim()
    ticks = [tick for tick in bar.xaxis.get_major_ticks() if low <= tick.get_loc() <= high]
    if expected is not None:
        np.testing.assert_allclose([tick.get_loc() for tick in ticks], expected)
    assert ticks
    for tick in ticks:
        assert tick.label1.get_text()
        assert tick.label1.get_fontsize() >= 12
    labels = [tick.label1 for tick in ticks]
    for first, second in combinations(labels, 2):
        assert not first.get_window_extent(renderer).overlaps(second.get_window_extent(renderer)), (
            first.get_text(),
            second.get_text(),
        )
    return labels


@pytest.mark.parametrize("panels", [1, 5])
def test_binned_difference_bar_labels_every_boundary_without_overlap(panels):
    from fast_track_eda.figures import difference_scale

    # Equal-aspect panels, as in notebook 03, can leave a 200 px bar even for five maps.
    axis = np.arange(12) * 3.5
    grid = ProjectGrid(np.array(["e"]), (2001,), axis, axis, "EPSG:32147", "d")
    values = np.linspace(-0.4, 0.4, 144).reshape(12, 12)
    scale = difference_scale("binned")
    figure = map_panels(
        "difference",
        grid,
        [values] * panels,
        ["member"] * panels,
        [scale] * panels,
        outline=box(0, 0, axis[-1], axis[-1]),
        study_area=np.ones(values.shape, dtype=bool),
    )
    assert_readable_bar_ticks(figure, DIFFERENCE_EDGES)
    assert_saved_image_uncut(figure)


def test_event_class_words_are_rain_surge_and_combined_while_the_forcing_stays_sea_level():
    from fast_track_eda.figures import event_type_label, plain_label

    assert [event_type_label(name) for name in ("pluvial", "rain", "surge", "compound")] == [
        "rain",
        "rain",
        "surge",
        "combined",
    ]
    # The class "surge" is the one reading of the word; the driver it names elsewhere is the sea level.
    assert plain_label("surge") == "sea level" and plain_label("storm surge") == "sea level"


def test_a_plain_event_id_reads_year_class_and_ordinal_and_stays_unique_per_event():
    from fast_track_eda.figures import plain_event_id

    ids = [
        f"year.{year}_event_type.{event_type}_event_id.{ordinal}"
        for year in (2, 14)
        for event_type in ("compound", "pluvial", "surge")
        for ordinal in (1, 2)
    ]
    plain = [plain_event_id(event_id) for event_id in ids]
    assert plain[0] == "Year 2, combined 1" and plain[-1] == "Year 14, surge 2"
    assert "Year 8, rain 3" == plain_event_id("year.8_event_type.pluvial_event_id.3")
    assert len(set(plain)) == len(ids)  # the display id is the id: no two events share one
    assert not [text for text in plain if "_" in text or "compound" in text]
    with pytest.raises(ValueError, match="is not year.N_event_type.T_event_id.N"):
        plain_event_id("e05")


def test_every_figure_kind_stands_its_legends_a_positive_gap_clear_of_the_panels(result):
    legends = sum(assert_legend_gap(figure) for figure in _every_figure_kind(result))
    assert legends >= 10  # the map legends, panel legends, bar legends and network legends were all measured


@pytest.mark.parametrize(("entries", "columns"), [(1, 1), (2, 2), (3, 3), (4, 2), (5, 3), (6, 3)])
def test_a_legend_above_its_bars_keeps_a_gap_and_fills_balanced_rows(entries, columns):
    from fast_track_eda.figures import grouped_bars, legend_above

    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        grouped_bars(ax, ["1", "2"], {f"entry {i}": [i + 1, i + 2] for i in range(entries)})
        legend = legend_above(ax, ncols=3)
    assert assert_legend_gap(fig) == 1
    assert legend._ncols == columns
    assert entries == 1 or entries % columns != 1  # never one lone entry on the last row


def test_a_wrapped_legend_entry_keeps_a_number_with_its_unit():
    from fast_track_eda.figures import wrapped_legend_labels

    (entry,) = wrapped_legend_labels(["Member shallower by > 0.1 m"])
    assert entry.splitlines() == ["Member shallower by >", "0.1 m"]
    assert "\xa0" not in entry


def test_pale_categorical_swatches_get_a_thin_dark_edge_and_dark_ones_do_not():
    from fast_track_eda.figures import grouped_bars, swatch_needs_edge

    assert all(swatch_needs_edge(color) for color in ("#deebf7", "#e7d8b1", "#ddebf5", "white"))
    assert not any(swatch_needs_edge(color) for color in ("#3182bd", "#9ecae1", "#969696", "#d95f0e"))
    ax = Figure().subplots()
    pale, dark = grouped_bars(ax, ["a"], {"pale": [1], "dark": [2]}, colors={"pale": "#deebf7", "dark": "#3182bd"})
    assert to_hex(pale.patches[0].get_edgecolor()) == "#000000" and pale.patches[0].get_linewidth() > 0
    assert dark.patches[0].get_edgecolor()[3] == 0


def assert_swatches_visible(figure):
    """Every colour patch of a legend has a visible edge when its fill is too close to white and the slide."""
    from matplotlib.patches import Patch

    from fast_track_eda.figures import swatch_needs_edge

    legends = [*figure.legends, *(ax.get_legend() for ax in figure.axes if ax.get_legend() is not None)]
    swatches = [handle for legend in legends for handle in legend.legend_handles if isinstance(handle, Patch)]
    for swatch in swatches:
        if swatch_needs_edge(swatch.get_facecolor()):
            assert swatch.get_linewidth() > 0 and swatch.get_edgecolor()[3] > 0, to_hex(swatch.get_facecolor())
    return len(swatches)


def test_area_by_bin_keeps_the_panels_the_parent_drew_under_the_six_point_pad(result):
    from fast_track_eda.figures import LEGEND_GAP_PT

    # The parent seated this figure's legend by setting the layout pad to LEGEND_GAP_PT with the figure at 10 by 5 in.
    figure = flooded_area_plot(result, [LEFT], threshold=0.01, study_area=STUDY)
    assert tuple(figure.get_size_inches()) == (10, 5)
    FigureCanvasAgg(figure).draw()
    seated = np.array([ax.get_window_extent().extents for ax in figure.axes])
    figure.get_layout_engine().set(h_pad=LEGEND_GAP_PT / 72)
    figure.draw_without_rendering()
    assert np.array([ax.get_window_extent().extents for ax in figure.axes]) == pytest.approx(seated)
    # a pad left at the default would give taller panels: the pad is in force
    reference = flooded_area_plot(result, [LEFT], threshold=0.01, study_area=STUDY)
    reference.get_layout_engine().set(h_pad=3 / 72)
    reference.draw_without_rendering()
    assert reference.axes[0].get_window_extent().height > figure.axes[0].get_window_extent().height
