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
from fast_track_eda.network import DEFAULT_PAIRED_COMPARISONS
from fast_track_eda.notebook_check import INVENTORY_KEY, check_notebook, notebook_inventory

from .test_network_figures import EXCHANGE, LINK, PROXY, TIGHT, synthetic_network
from .test_network_figures import PAIR as THRESHOLD_PAIR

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
