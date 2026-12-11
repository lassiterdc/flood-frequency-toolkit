"""AC-C31-1: the loosely coupled investigation of DR-58 on a synthetic tree, bundle arrays and hazard result."""

import hashlib

import numpy as np
import pytest
import zarr
from shapely.geometry import box

from fast_track_eda import loose_coupling, raw_tree
from fast_track_eda.bundle import load_network
from fast_track_eda.hazard import FamilyHazard, HazardResult, ProjectGrid
from fast_track_eda.loose_coupling import (
    CELL_AREA_M2,
    MODELS,
    by_event_type,
    node_volume_totals,
    read_sewer_outfall,
    read_surface_volumes,
    type_mean_difference,
    xyear_flood_volumes,
)
from fast_track_eda.network import Statistic

from . import test_exchange

exchange_config = test_exchange.exchange_config

ANALYSIS_ID = "norfolk_observed_event_loose_v0_3_0"
SHA = "81d02dafd86a"
VERSION = "0.3.0"
TREE_EVENTS = ("e1", "e2", "e3")  # the order the tree stores
EXPECTED_EVENTS = ("e3", "e1", "e2")  # the bundle's order, which every result follows
EVENT_TYPES = {"e1": "compound", "e2": "pluvial", "e3": "compound"}
GRID = (2, 3)  # y, x
STEPS = 4
# Plane depth (m) of each event at each step: the whole grid holds one depth, so every volume is hand computable.
PLANE_DEPTH = {
    "triton_only": {"e1": (0.0, 0.5, 0.25, 0.25), "e2": (0.0, 0.1, 0.2, 0.1), "e3": (0.0, 1.0, 0.5, 0.5)},
    "triton_loose": {"e1": (0.0, 0.5, 1.5, 1.0), "e2": (0.0, 0.3, 0.2, 0.2), "e3": (0.0, 2.0, 1.0, 0.5)},
    "tritonswmm": {"e1": (0.0, 0.4, 0.3, 0.2), "e2": (0.0, 0.1, 0.1, 0.1), "e3": (0.0, 0.9, 0.4, 0.3)},
}
ELAPSED = (0, 60, 120, 180)
NODES = ("N1", "N2", "N3")
CONTINUITY = ("external_inflow", "external_outflow")


def _create(group, name, values, dims, **attrs):
    values = np.asarray(values)
    chunks = (1, 2, *values.shape[2:]) if values.ndim == 4 else values.shape or (1,)
    array = group.create_array(name, shape=values.shape, dtype=values.dtype, chunks=chunks)
    array[...] = values
    array.attrs.update({"_ARRAY_DIMENSIONS": list(dims)} | attrs)


def build_tree(path, *, final_scale=None):
    """A combined-role tree of three events in TREE_EVENTS order; final_scale maps (family, event) to a factor."""
    final_scale = final_scale or {}
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    root.attrs.update(analysis_id=ANALYSIS_ID, hhemt_producing_sha=SHA, hhemt_producing_version=VERSION)
    for family in MODELS:
        triton = root.require_group(f"{family}/triton")
        steps = [np.array(PLANE_DEPTH[family][event])[:, None, None] * np.ones((STEPS, *GRID)) for event in TREE_EVENTS]
        series = triton.require_group("timeseries")
        _create(
            series, "flood_depth", np.stack(steps).astype("float32"), ("event_iloc", "elapsed_s", "y", "x"), units="m"
        )
        _create(series, "elapsed_s", np.array(ELAPSED, dtype="int64"), ("elapsed_s",))
        _create(series, "event_id", np.array(TREE_EVENTS), ("event_iloc",))
        final = np.array([PLANE_DEPTH[family][e][-1] * np.prod(GRID) * CELL_AREA_M2 for e in TREE_EVENTS])
        final *= [final_scale.get((family, e), 1.0) for e in TREE_EVENTS]
        summary = triton.require_group("summary")
        _create(summary, "final_surface_flood_volume", final.astype("float64"), ("event_iloc",), units="m3")
        _create(summary, "event_id", np.array(TREE_EVENTS), ("event_iloc",))
    sewer = root.require_group("swmm_only/swmm_node/summary")
    _create(sewer, "event_id", np.array(TREE_EVENTS), ("event_iloc",))
    _create(sewer, "node_id", np.array(NODES), ("node_id",))
    nan = np.nan
    outfall = np.array([[nan, 1.0, 2.0], [nan, 0.5, 0.25], [nan, nan, nan]])
    _create(sewer, "outfall_total_vol", outfall, ("event_iloc", "node_id"), units="10^6 L")
    _create(sewer, "routing_continuity_external_inflow", np.array([3.0, 1.0, 5.0]), ("event_iloc",), units="10^6 L")
    _create(sewer, "routing_continuity_external_outflow", np.array([2.0, 0.5, 4.0]), ("event_iloc",), units="10^6 L")
    _create(sewer, "flow_continuity_error", np.array([0.1, 0.1, 0.1]), ("event_iloc",), units="percent")
    return path


def write_receipt(tmp_path, tree):
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text("{}", encoding="utf-8")
    validation = tmp_path / "ensemble_validation.md"
    validation.write_text(
        f"role: combined | manifest_sha256: {hashlib.sha256(manifest.read_bytes()).hexdigest()}"
        f" | source: /rivanna/source.zarr | analysis_id: {ANALYSIS_ID} | hhemt_producing_sha: {SHA}"
        f" | hhemt_producing_version: {VERSION}\n",
        encoding="utf-8",
    )
    itemize = tmp_path / "rsync.txt"
    itemize.write_text("", encoding="utf-8")
    receipt = tmp_path / "tree_receipt.json"
    raw_tree.write_receipt("combined", tree, manifest, validation, itemize, receipt)
    return receipt


@pytest.fixture
def estate(tmp_path):
    tree = build_tree(tmp_path / "analysis_datatree.zarr")
    return tree, write_receipt(tmp_path, tree)


def hand_series(family, event):
    return np.array(PLANE_DEPTH[family][event]) * np.prod(GRID) * CELL_AREA_M2


def _grid():
    y, x = np.arange(GRID[0], dtype=float), np.arange(GRID[1], dtype=float)
    return ProjectGrid(np.array(EXPECTED_EVENTS), (1,), x, y, "EPSG:32147", "0" * 64)


def _hazard(depths, outside):
    families = {}
    for model, planes in depths.items():
        point = np.stack(planes).astype("float32")
        point[:, outside] = np.nan
        empty = np.empty(point.shape)
        event_index = np.empty(point.shape, dtype=int)
        families["p", model] = FamilyHazard(point, empty, empty, event_index, np.empty((*point.shape, 1), np.uint8))
    return HazardResult((1.0, 2.0), 1, 10, 0.1, {"p": _grid()}, families, {})


def test_c31_xyear_volume_equals_hand_sum():
    study_area = np.array([[True, True, False], [True, False, False]])
    planes = {
        "triton_only": [np.full(GRID, 0.5), np.full(GRID, 1.0)],
        "triton_loose": [np.full(GRID, 0.75), np.full(GRID, 1.5)],
        "tritonswmm": [np.full(GRID, 0.25), np.full(GRID, 0.5)],
    }
    planes["triton_only"][0][0, 0] = 0.9  # a distinct cell, so a wrong mask changes the sum
    volumes = xyear_flood_volumes(_hazard(planes, ~study_area), "p", study_area)
    hand = {
        "triton_only": [(0.9 + 0.5 + 0.5) * CELL_AREA_M2, 3 * 1.0 * CELL_AREA_M2],
        "triton_loose": [3 * 0.75 * CELL_AREA_M2, 3 * 1.5 * CELL_AREA_M2],
        "tritonswmm": [3 * 0.25 * CELL_AREA_M2, 3 * 0.5 * CELL_AREA_M2],
    }
    assert set(volumes) == set(MODELS)
    for model, expected in hand.items():
        np.testing.assert_allclose(volumes[model], expected, rtol=1e-6)
    assert CELL_AREA_M2 == 3.5 * 3.5


def test_c31_peak_volume_and_step(estate):
    tree, receipt = estate
    for family in MODELS:
        read = read_surface_volumes(receipt, tree, family, EXPECTED_EVENTS)
        series = np.array([hand_series(family, e) for e in EXPECTED_EVENTS])
        np.testing.assert_array_equal(read.event_ids, EXPECTED_EVENTS)
        np.testing.assert_allclose(read.peak, series.max(axis=1))
        np.testing.assert_array_equal(read.peak_step, series.argmax(axis=1))
        np.testing.assert_array_equal(read.peak_elapsed_s, np.array(ELAPSED)[series.argmax(axis=1)])
        np.testing.assert_allclose(read.final, series[:, -1])
    loose = read_surface_volumes(receipt, tree, "triton_loose", EXPECTED_EVENTS)
    assert list(loose.peak_step) == [1, 2, 1]  # e3, e1, e2: the peak is not always the last step


def test_c31_final_volume_two_percent_off_stops_half_percent_passes(tmp_path):
    tree = build_tree(tmp_path / "off.zarr", final_scale={("triton_loose", "e2"): 1.02})
    receipt = write_receipt(tmp_path, tree)
    with pytest.raises(ValueError, match=r"triton_loose: event 'e2'.*more than 1%"):
        read_surface_volumes(receipt, tree, "triton_loose", EXPECTED_EVENTS)
    assert read_surface_volumes(receipt, tree, "triton_only", EXPECTED_EVENTS).family == "triton_only"
    ok_tree = build_tree(tmp_path / "ok.zarr", final_scale={("triton_loose", "e2"): 1.005})
    ok_receipt = write_receipt(tmp_path, ok_tree)
    assert read_surface_volumes(ok_receipt, ok_tree, "triton_loose", EXPECTED_EVENTS).family == "triton_loose"


def test_c31_node_outfall_and_continuity_sums_per_event_type(estate):
    tree, receipt = estate
    types = [EVENT_TYPES[e] for e in EXPECTED_EVENTS]
    flooded_m3 = np.array([6000.0, 1000.0, 2000.0])  # node_volume_totals on a bundle is worked by the c37 tests
    assert {k: v.sum() for k, v in by_event_type(flooded_m3, types).items()} == {"compound": 7000.0, "pluvial": 2000.0}
    sewer = read_sewer_outfall(receipt, tree, EXPECTED_EVENTS)
    # Tree order e1, e2, e3 holds outfall 3.0, 0.75 and none; e3's all-NaN row stays NaN, it is not a zero outfall.
    np.testing.assert_allclose(sewer.outfall, [np.nan, 3000.0, 750.0])
    assert set(sewer.terms) == set(CONTINUITY)
    np.testing.assert_allclose(sewer.terms["external_inflow"], [5000.0, 3000.0, 1000.0])
    np.testing.assert_allclose(sewer.terms["external_outflow"], [4000.0, 2000.0, 500.0])
    sums = {k: v.sum() for k, v in by_event_type(sewer.terms["external_inflow"], types).items()}
    assert sums == {"compound": 8000.0, "pluvial": 1000.0}


def test_c31_type_averaged_loose_minus_plain_map():
    rng = np.random.default_rng(3)
    loose = rng.uniform(0, 2, (4, *GRID)).astype("float32")
    plain = rng.uniform(0, 2, (4, *GRID)).astype("float32")
    plain[0, 0, 0] = np.nan
    types = ["compound", "pluvial", "compound", "compound"]
    planes = type_mean_difference(loose, plain, types)
    assert list(planes) == ["compound", "pluvial"]
    np.testing.assert_allclose(planes["pluvial"], loose[1].astype(float) - plain[1].astype(float))
    hand = (loose[[0, 2, 3]].astype(float) - plain[[0, 2, 3]].astype(float)).mean(axis=0)
    np.testing.assert_allclose(planes["compound"], hand)
    assert np.isnan(planes["compound"][0, 0])


def test_c31_receipt_failure_refused_before_read(estate, monkeypatch):
    tree, receipt = estate
    zarr.open_group(str(tree), mode="r+", use_consolidated=False).attrs["hhemt_producing_sha"] = "0badc0ffee00"

    def forbidden(*args, **kwargs):
        raise AssertionError("an array was opened before the receipt check")

    monkeypatch.setattr(loose_coupling, "_open_group", forbidden)
    monkeypatch.setattr(loose_coupling.raw_tree, "array_digest", forbidden)
    with pytest.raises(ValueError, match="hhemt_producing_sha"):
        read_surface_volumes(receipt, tree, "triton_loose", EXPECTED_EVENTS)
    with pytest.raises(ValueError, match="hhemt_producing_sha"):
        read_sewer_outfall(receipt, tree, EXPECTED_EVENTS)


def test_c31_returned_digests_equal_array_digest(estate):
    tree, receipt = estate
    surface = read_surface_volumes(receipt, tree, "triton_loose", EXPECTED_EVENTS)
    group = "triton_loose/triton"
    assert set(surface.digests) == {
        f"{group}/timeseries/flood_depth",
        f"{group}/timeseries/elapsed_s",
        f"{group}/timeseries/event_id",
        f"{group}/summary/final_surface_flood_volume",
        f"{group}/summary/event_id",
    }
    sewer = read_sewer_outfall(receipt, tree, EXPECTED_EVENTS)
    summary = "swmm_only/swmm_node/summary"
    assert set(sewer.digests) == {
        f"{summary}/event_id",
        f"{summary}/outfall_total_vol",
        f"{summary}/routing_continuity_external_inflow",
        f"{summary}/routing_continuity_external_outflow",
    }
    for digests in (surface.digests, sewer.digests):
        for path, digest in digests.items():
            assert digest == raw_tree.array_digest(tree, path)


def test_c31_figures_draw_on_plain_arrays(estate):
    tree, receipt = estate
    types = [EVENT_TYPES[e] + "_event" for e in EXPECTED_EVENTS]
    plain = read_surface_volumes(receipt, tree, "triton_only", EXPECTED_EVENTS)
    loose = read_surface_volumes(receipt, tree, "triton_loose", EXPECTED_EVENTS)
    sewer = read_sewer_outfall(receipt, tree, EXPECTED_EVENTS)
    planes = type_mean_difference(np.ones((3, *GRID)), np.zeros((3, *GRID)), types)
    figures = [
        loose_coupling.flood_volume_figure({m: [1.0, 2.0] for m in MODELS}, (1, 2)),
        loose_coupling.peak_final_volume_figure(plain, loose, types),
        loose_coupling.flooding_inflow_figure(np.array([3.0, 2.0, 1.0]), np.array([1.0, 1.0, 0.5]), types),
        loose_coupling.outfall_continuity_figure(sewer, types),
        loose_coupling.loose_minus_plain_map_figure(
            planes, _grid(), outline=box(-1, -1, 4, 3), study_area=np.ones(GRID, dtype=bool)
        ),
    ]
    from .test_figures import assert_plain_visible_text

    for figure in figures:
        assert_plain_visible_text(figure)


SEWER_NODES = f"/{test_exchange.LOOSE}/swmm_node"
FLOODED = Statistic("node", "tot_flooded_vol")
LATERAL = Statistic("node", "lateral_inflow_vol")


def test_c37_missing_tot_flooded_vol_adds_zero(exchange_config):
    # Node A has no tot_flooded_vol row for E1 and counts zero: E1 is 0 + 0.02 + 7 million litres (C is in the sum).
    with load_network(exchange_config()) as bundle:
        totals = node_volume_totals(bundle, SEWER_NODES, FLOODED, test_exchange.EVENTS)
        reversed_totals = node_volume_totals(bundle, SEWER_NODES, FLOODED, test_exchange.EVENTS[::-1])
    np.testing.assert_allclose(totals, [7100.0, 7020.0])
    np.testing.assert_allclose(reversed_totals, [7020.0, 7100.0])  # joined by event id, not position


def test_c37_missing_lateral_inflow_vol_stops_naming_event_and_node(exchange_config):
    with load_network(exchange_config(lateral_gap="B")) as bundle:
        with pytest.raises(ValueError, match="lateral_inflow_vol: no value for event 'E0', node 'B'"):
            node_volume_totals(bundle, SEWER_NODES, LATERAL, test_exchange.EVENTS)
        np.testing.assert_allclose(
            node_volume_totals(bundle, SEWER_NODES, FLOODED, test_exchange.EVENTS), [7100.0, 7020.0]
        )


def test_c37_totals_equal_hand_sums_after_t8_rules(exchange_config):
    with load_network(exchange_config()) as bundle:
        inflow = node_volume_totals(bundle, SEWER_NODES, LATERAL, test_exchange.EVENTS)
        flooded = node_volume_totals(bundle, SEWER_NODES, FLOODED, test_exchange.EVENTS)
        with pytest.raises(ValueError, match="event id .E9. is absent"):
            node_volume_totals(bundle, SEWER_NODES, LATERAL, ("E0", "E9"))
    # Lateral inflow over A, B and C: 0.03 + 0.04 + 0.03 and 0.01 + 0.02 + 0.09 million litres, times 1000.
    np.testing.assert_allclose(inflow, [100.0, 120.0])
    np.testing.assert_allclose(flooded, [7100.0, 7020.0])


def test_flood_volume_is_grouped_bars_from_zero_named_in_plain_words():
    volumes = {"triton_only": [2e6, 4e6], "triton_loose": [3e6, 5e6], "tritonswmm": [4e6, 6e6]}
    figure = loose_coupling.flood_volume_figure(volumes, (1, 10))
    ax = figure.axes[0]
    assert [c.get_label() for c in ax.containers] == [loose_coupling.MODEL_LABELS[m] for m in volumes]
    assert not any("_" in c.get_label() for c in ax.containers)
    for container, values in zip(ax.containers, volumes.values(), strict=True):
        np.testing.assert_allclose(container.datavalues, np.array(values) / 1e6)
        assert all(bar.get_y() == 0 for bar in container)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "10"]


def test_every_loose_coupling_legend_stands_a_positive_gap_clear_of_its_panels(estate):
    from .test_network_figures import assert_legend_gap

    tree, receipt = estate
    types = [EVENT_TYPES[e] + "_event" for e in EXPECTED_EVENTS]
    plain = read_surface_volumes(receipt, tree, "triton_only", EXPECTED_EVENTS)
    loose = read_surface_volumes(receipt, tree, "triton_loose", EXPECTED_EVENTS)
    sewer = read_sewer_outfall(receipt, tree, EXPECTED_EVENTS)
    figures = [
        loose_coupling.flood_volume_figure({m: [1.0, 2.0] for m in MODELS}, (1, 2)),
        loose_coupling.peak_final_volume_figure(plain, loose, types),
        loose_coupling.flooding_inflow_figure(np.array([3.0, 2.0, 1.0]), np.array([1.0, 1.0, 0.5]), types),
        loose_coupling.outfall_continuity_figure(sewer, types),
    ]
    for figure in figures:
        assert assert_legend_gap(figure) == 1
