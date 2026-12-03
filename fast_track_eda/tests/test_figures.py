import json
from io import BytesIO

import numpy as np
import pytest
from matplotlib.colors import LogNorm

from fast_track_eda.figures import (
    binned_hazard_map,
    ci_width_map,
    continuous_hazard_map,
    contrast_map,
    figure_cell_id,
    flooded_area_plot,
)
from fast_track_eda.hazard import FamilyHazard, HazardResult, Interval, ProjectGrid
from fast_track_eda.notebook_check import check_notebook, notebook_inventory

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


def test_depth_maps_use_threshold_boundaries_and_marginal_ci_width(result):
    binned = binned_hazard_map(result, LEFT, 10, threshold=0.01, severe_depth=0.1)
    bins = binned.axes[0].collections[0].get_array().reshape(2, 4)
    np.testing.assert_array_equal(bins.mask, [[True, False, False, False], [False, False, True, True]])
    np.testing.assert_array_equal(bins.compressed(), [0, 1, 1, 1, 1])
    assert any(
        "18-year record" in caption.get_text() and "conditional" in caption.get_text() for caption in binned.texts
    )

    continuous = continuous_hazard_map(result, OTHER, 10, threshold=0.02, scale="log")
    mesh = continuous.axes[0].collections[0]
    assert isinstance(mesh.norm, LogNorm)
    np.testing.assert_allclose(mesh.get_array().compressed(), [0.1, 0.3, 0.11, 0.12])
    assert any("12-year record" in caption.get_text() for caption in continuous.texts)

    width = ci_width_map(result, LEFT, 10, threshold=0.01).axes[0].collections[0].get_array()
    np.testing.assert_allclose(width.compressed(), [0.075] * 5)
    png = BytesIO()
    continuous.savefig(png, format="png")
    assert png.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


def test_paired_contrast_marks_only_visible_intervals_strictly_excluding_zero(result):
    mesh, markers = contrast_map(result, PAIR, 10, threshold=0.01).axes[0].collections
    np.testing.assert_allclose(mesh.get_array().compressed(), [0.01, -0.3, 0.28, -0.01, 0.02, -0.03])
    np.testing.assert_array_equal(markers.get_offsets(), [[30, 40], [0, 0], [30, 0]])
    with pytest.raises(ValueError, match="combined.*loose"):
        contrast_map(result, (LEFT, OTHER), 10, threshold=0.01)


def test_flooded_area_uses_projected_cell_size_and_disjoint_bins(result):
    figure = flooded_area_plot(result, LEFT, threshold=0.01, severe_depth=0.1, sensitivity_depth=0.3)
    nuisance, severe, sensitivity = figure.axes[0].lines
    np.testing.assert_array_equal(nuisance.get_xdata(), [1, 2, 5, 10])
    np.testing.assert_allclose(nuisance.get_ydata(), np.array([3, 1, 1, 1]) * 0.0004)
    np.testing.assert_allclose(severe.get_ydata(), np.array([1, 4, 4, 4]) * 0.0004)
    np.testing.assert_allclose(sensitivity.get_ydata(), np.array([0, 1, 1, 1]) * 0.0004)
    assert any("18-year record" in caption.get_text() for caption in figure.texts)


@pytest.fixture
def notebook(result):
    def output(**data):
        return {"output_type": "display_data", "data": data, "metadata": {}}

    def cell(cell_id, *outputs):
        return {
            "cell_type": "code",
            "source": ["display_figure(fig)"],
            "id": cell_id,
            "execution_count": 1,
            "outputs": list(outputs),
            "metadata": {},
        }

    cells = [
        {
            "cell_type": "markdown",
            "source": "One-off improvisation, not prior art, with no design momentum.",
            "id": "disclaimer",
            "metadata": {},
        }
    ]
    cells.append(cell("inventory", output(**{"application/json": notebook_inventory(result)})))

    def add(kind, key, target, length):
        image = output(**{"image/png": "cG5n", "image/svg+xml": "<svg/>"})
        outputs = [image]
        if target == 10 or kind == "area":
            outputs.append(
                output(
                    **{
                        "text/markdown": (
                            f"The 10-year result is limited by the {length}-year record "
                            "and conditional on its coverage-year roster."
                        )
                    }
                )
            )
        cells.append(cell(figure_cell_id(kind, key, target), *outputs))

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
