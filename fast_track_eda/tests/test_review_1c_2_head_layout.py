"""Reviewer tests for chunk 1c.2 (C23: DR-46, T51) at tip 15339d6. Each failing test names a defect."""

import json

import numpy as np
import pytest
import xarray as xr
import zarr

from fast_track_eda import bottleneck, raw_tree
from fast_track_eda.bootstrap import VenueDecisionRequired
from fast_track_eda.bottleneck import check_heads, head_difference, head_layout_problem
from fast_track_eda.bundle import MANIFEST_FILE, load_network
from fast_track_eda.raw_tree import add_digests, head_array_paths, write_receipt
from fast_track_eda.tests.test_raw_tree import build_shared_tree, build_tree, write_validation

TIGHT, LOOSE = "tritonswmm", "swmm_only"
NODES = ("N2", "N1", "N3")


@pytest.fixture
def combined(bundle_factory):
    config_path, config = bundle_factory(network=True)
    with load_network(config) as network:
        ids = list(network.events["event_id"])
    return {"config": config_path, "manifest": config.bundle_dir / MANIFEST_FILE, "ids": tuple(ids)}


@pytest.fixture
def receipt_for(tmp_path, combined):
    def make(tree):
        itemize = tmp_path / "rsync.txt"
        itemize.write_text("", encoding="utf-8")
        validation = write_validation(tmp_path / "validation.md", combined["manifest"])
        out = tmp_path / "receipt.json"
        write_receipt("combined", tree, combined["manifest"], validation, itemize, out)
        return out

    return make


def shared(tmp_path, combined, name="s.zarr", **options):
    return build_shared_tree(tmp_path / name, event_ids=combined["ids"], node_ids=NODES, **options)


def group(tree, family=TIGHT):
    return zarr.open_group(str(tree), mode="r+", use_consolidated=False)[f"{family}/swmm_node/timeseries"]


def test_head_layout_problem_never_opens_a_dataset(tmp_path, combined, monkeypatch):
    """DR-46 (iteration 60, F4/SE69): the group is never opened as one xarray dataset."""
    trees = [shared(tmp_path, combined), build_tree(tmp_path / "p.zarr", event_ids=combined["ids"])]

    def refuse(*args, **kwargs):
        raise AssertionError("an xarray dataset was opened")

    for name in ("open_zarr", "open_dataset", "open_datatree", "open_mfdataset"):
        monkeypatch.setattr(xr, name, refuse, raising=False)
    for tree in trees:
        assert head_layout_problem(tree, TIGHT) is None
        assert head_layout_problem(tree, LOOSE) is None


def test_check_heads_records_what_head_layout_problem_returns(tmp_path, combined, receipt_for, monkeypatch):
    """The single tree-only implementation: check_heads has no layout rule of its own."""
    tree = shared(tmp_path, combined)
    out = receipt_for(tree)
    monkeypatch.setattr(bottleneck, "head_layout_problem", lambda tree, family: f"{family}: sentinel reason")
    assert check_heads(out, tree, config=combined["config"]) == "unavailable: tritonswmm: sentinel reason"
    assert json.loads(out.read_text(encoding="utf-8"))["head_difference"] == "unavailable: tritonswmm: sentinel reason"


def test_head_array_paths_by_layout(tmp_path, combined):
    eight = head_array_paths()
    assert len(eight) == 8 and len(set(eight)) == 8
    assert head_array_paths(build_tree(tmp_path / "p.zarr", event_ids=combined["ids"])) == eight
    assert head_array_paths(shared(tmp_path, combined, "e.zarr", event_dim="event_id")) == eight
    ten = head_array_paths(shared(tmp_path, combined))
    assert set(ten) == set(eight) | {f"{family}/swmm_node/timeseries/event_iloc" for family in (TIGHT, LOOSE)}
    assert len(ten) == 10


def test_a_timeseries_path_that_is_an_array_is_row_1_not_an_error(tmp_path, combined):
    tree = shared(tmp_path, combined)
    root = zarr.open_group(str(tree), mode="r+", use_consolidated=False)
    node = root[f"{TIGHT}/swmm_node"]
    del node["timeseries"]
    node.create_array("timeseries", shape=(2,), dtype="float64")
    reason = head_layout_problem(tree, TIGHT)
    assert reason is not None and reason.startswith("tritonswmm: T51 row 1 ")


def test_an_event_iloc_of_the_wrong_length_is_named_by_its_own_array(tmp_path, combined):
    """DR-46: an array of the wrong length is named by its own row; row 6 must name event_iloc, not event_id."""
    tree = shared(tmp_path, combined)
    g = group(tree)
    del g["event_iloc"]
    longer = g.create_array("event_iloc", shape=(len(combined["ids"]) + 1,), dtype="int64")
    longer[:] = np.arange(len(combined["ids"]) + 1)
    longer.attrs["_ARRAY_DIMENSIONS"] = ["event_iloc"]
    reason = head_layout_problem(tree, TIGHT)
    assert "T51 row 6 " in reason and "event_iloc has shape" in reason


def test_a_nan_in_shared_elapsed_s_is_row_12(tmp_path, combined):
    tree = shared(tmp_path, combined)
    g = group(tree)
    del g["elapsed_s"]
    array = g.create_array("elapsed_s", shape=(3,), dtype="float64")
    array[:] = [120.0, np.nan, 360.0]
    array.attrs["_ARRAY_DIMENSIONS"] = ["elapsed_s"]
    assert "T51 row 12 " in head_layout_problem(tree, TIGHT)


def test_a_per_event_head_on_another_time_dimension_is_row_3(tmp_path, combined):
    tree = build_tree(tmp_path / "p.zarr", event_ids=combined["ids"])
    group(tree)["head"].attrs["_ARRAY_DIMENSIONS"] = ["event_id", "node_id", "other"]
    assert "T51 row 3 " in head_layout_problem(tree, TIGHT)


def test_a_per_event_duplicate_node_is_row_11(tmp_path, combined):
    tree = build_tree(tmp_path / "p.zarr", event_ids=combined["ids"], node_ids=("N1", "N1", "N3"))
    assert "T51 row 11 " in head_layout_problem(tree, TIGHT)


def test_rows_are_ordered_before_events_a_later_event_with_row_15_beats_an_earlier_one_with_row_16(tmp_path, combined):
    def mutate(spec):
        spec["head"][1][0] = np.nan  # event 0: no finite step, row 16
        spec["head"][1][1, 0, 1] = np.nan  # event 1: a step finite at some nodes only, row 15

    reason = head_layout_problem(shared(tmp_path, combined, mutate=mutate), TIGHT)
    assert "T51 row 15 " in reason


def test_the_second_family_failing_is_named_by_its_own_family(tmp_path, combined, receipt_for):
    tree = shared(tmp_path, combined)
    del group(tree, LOOSE)["event_id"]
    out = receipt_for(tree)
    value = check_heads(out, tree, config=combined["config"])
    assert value.startswith("unavailable: swmm_only: ") and "T51 row 1 " in value


def test_row_17_is_decided_for_the_second_family_and_before_row_18(tmp_path, combined, receipt_for):
    tree = shared(tmp_path, combined)
    g = group(tree, LOOSE)
    g["event_id"][:] = g["event_id"][:][::-1]
    del group(tree, TIGHT)["node_id"]
    nodes = group(tree, TIGHT).create_array("node_id", shape=(3,), dtype="<U2")
    nodes[:] = ["N4", "N1", "N3"]  # tritonswmm also lacks a link end (row 18)
    nodes.attrs["_ARRAY_DIMENSIONS"] = ["node_id"]
    out = receipt_for(tree)
    value = check_heads(out, tree, config=combined["config"])
    assert "T51 row 17 " in value and "swmm_only" in value


def test_head_difference_prices_the_head_before_reading_any_of_it(tmp_path, combined, receipt_for, monkeypatch):
    """DR-26: before reading, the reader prices the plane and the buffer and raises VenueDecisionRequired."""
    tree = shared(tmp_path, combined)
    out = receipt_for(tree)
    assert check_heads(out, tree, config=combined["config"]) == "available"
    add_digests(out, tree, list(head_array_paths(tree)))
    reads = []
    original = zarr.Array.__getitem__

    def spy(self, selection):
        if self.path.endswith("/head"):
            reads.append(self.path)
        return original(self, selection)

    monkeypatch.setattr(zarr.Array, "__getitem__", spy)
    with pytest.raises(VenueDecisionRequired):
        head_difference(tree, out, TIGHT, ["N1"], ["N3"], memory_budget_bytes=0)
    assert reads == []


def test_shared_axis_cli_exit_zero_on_unavailable_and_digests_with_ten_paths(tmp_path, combined, receipt_for):
    tree = shared(tmp_path, combined)
    out = receipt_for(tree)
    raw_tree_main = raw_tree.main
    bottleneck.main(["--check-heads", str(out), str(tree), "--config", str(combined["config"])])
    raw_tree_main(["--add-digests", str(out), str(tree), *head_array_paths(tree)])
    raw_tree_main(["--check-receipt", str(out), str(tree), "--digest"])
    assert len(json.loads(out.read_text(encoding="utf-8"))["digests"]) == 10
