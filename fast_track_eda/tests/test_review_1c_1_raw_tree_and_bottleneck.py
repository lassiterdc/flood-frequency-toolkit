"""Reviewer tests for chunk 1c.1 (C11: DR-26, DR-32) at tip 6265c8c. Each failing test names a defect."""

import json

import numpy as np
import pytest
import zarr

from fast_track_eda import bottleneck, raw_tree
from fast_track_eda.bootstrap import VenueDecisionRequired
from fast_track_eda.bottleneck import check_heads, head_difference
from fast_track_eda.bundle import MANIFEST_FILE, load_network
from fast_track_eda.raw_tree import add_digests, check_receipt, head_array_paths, write_receipt
from fast_track_eda.tests.test_raw_tree import PRODUCING_SHA, build_tree, head_values, write_validation

TIGHT = "tritonswmm"
BIG = 10**9


@pytest.fixture
def combined(bundle_factory):
    config_path, config = bundle_factory(network=True)
    with load_network(config) as network:
        ids = list(network.events["event_id"])
    return {"config": config_path, "manifest": config.bundle_dir / MANIFEST_FILE, "ids": ids}


@pytest.fixture
def receipted(tmp_path, combined):
    def make(name="tree", **tree_options):
        itemize = tmp_path / "rsync.txt"
        itemize.write_text("", encoding="utf-8")
        tree = build_tree(tmp_path / f"{name}.zarr", **({"event_ids": combined["ids"]} | tree_options))
        validation = write_validation(tmp_path / f"{name}_validation.md", combined["manifest"])
        out = tmp_path / f"{name}_receipt.json"
        write_receipt("combined", tree, combined["manifest"], validation, itemize, out)
        return tree, out

    return make


def available(receipted, combined, **options):
    tree, out = receipted(**options)
    assert check_heads(out, tree, config=combined["config"]) == "available"
    add_digests(out, tree, list(head_array_paths()))
    return tree, out


def exit_code(call):
    with pytest.raises(SystemExit) as refused:
        call()
    return refused.value.code


def test_cli_check_receipt_on_a_missing_tree_exits_1_without_a_traceback(receipted, tmp_path):
    """Every raw_tree CLI refusal is exit 1 with a message; a tree path that does not exist is a refusal."""
    _, out = receipted()
    assert exit_code(lambda: raw_tree.main(["--check-receipt", str(out), str(tmp_path / "absent.zarr")])) == 1


def test_cli_check_heads_on_a_missing_config_exits_1_and_leaves_the_receipt(receipted, tmp_path):
    tree, out = receipted()
    before = out.read_bytes()
    argv = ["--check-heads", str(out), str(tree), "--config", str(tmp_path / "none.toml")]
    assert exit_code(lambda: bottleneck.main(argv)) == 1
    assert out.read_bytes() == before


def test_an_inconsistent_head_tree_is_unavailable_not_an_error(receipted, combined):
    """DR-26: an absent or unusable head array is "unavailable: {reason}" and exit 0, never an error."""
    tree, out = receipted()
    group = zarr.open_group(str(tree), mode="r+", use_consolidated=False)[f"{TIGHT}/swmm_node/timeseries"]
    del group["event_id"]
    longer = group.create_array("event_id", shape=(len(combined["ids"]) + 1,), dtype="<U8")
    longer[:] = [*combined["ids"], "extra"]
    longer.attrs["_ARRAY_DIMENSIONS"] = ["event_id"]
    assert check_heads(out, tree, config=combined["config"]).startswith("unavailable: ")


@pytest.mark.parametrize(
    ("options", "word"),
    [
        ({"heads": head_values().astype(int)}, "dtype"),
        ({"node_ids": ("N1", "N1", "N3")}, "duplicate"),
    ],
)
def test_check_heads_records_unusable_head_trees_as_unavailable(receipted, combined, options, word):
    tree, out = receipted(**options)
    value = check_heads(out, tree, config=combined["config"])
    assert value.startswith("unavailable: ") and word in value
    assert json.loads(out.read_text(encoding="utf-8"))["head_difference"] == value


def test_head_difference_over_many_links_matches_a_brute_force_reading(receipted, combined):
    """The link loop blocks 64 links at a time; 150 links cross a block edge."""
    tree, out = available(receipted, combined)
    nodes = ["N1", "N2", "N3"]
    rng = np.random.default_rng(7)
    first = [nodes[i] for i in rng.integers(0, 3, 150)]
    second = [nodes[i] for i in rng.integers(0, 3, 150)]
    result = head_difference(tree, out, TIGHT, first, second, memory_budget_bytes=BIG)

    heads = head_values()  # (event, node stored as N2, N1, N3, time)
    row = {"N2": 0, "N1": 1, "N3": 2}
    valid = np.array([[True, True, False], [True, True, True]])
    for event in range(2):
        for link, (a, b) in enumerate(zip(first, second, strict=True)):
            diff = heads[event, row[a]] - heads[event, row[b]]
            assert result[event, link] == diff[valid[event]].max()


def test_a_non_finite_head_at_a_valid_step_never_wins_and_all_non_finite_is_ineligible(receipted, combined):
    heads = head_values()
    heads[0, 1, 1] = np.nan  # N1, event 0, valid step 1
    heads[1, 1, :] = np.nan  # N1, event 1: no finite paired step
    tree, out = available(receipted, combined, heads=heads)
    result = head_difference(tree, out, TIGHT, ["N1"], ["N3"], memory_budget_bytes=BIG)
    assert result[0, 0] == -2.0  # step 0 only: 8 - 10
    assert np.isnan(result[1, 0])


def test_a_head_tree_permuted_after_the_check_is_refused_by_the_digest(receipted, combined):
    tree, out = available(receipted, combined)
    group = zarr.open_group(str(tree), mode="r+", use_consolidated=False)[f"{TIGHT}/swmm_node/timeseries"]
    group["event_id"][:] = group["event_id"][:][::-1]
    with pytest.raises(ValueError, match="digests"):
        head_difference(tree, out, TIGHT, ["N1"], ["N3"], memory_budget_bytes=BIG)


def test_the_venue_decision_is_raised_for_a_zero_budget(receipted, combined):
    tree, out = available(receipted, combined)
    with pytest.raises(VenueDecisionRequired):
        head_difference(tree, out, TIGHT, ["N1"], ["N3"], memory_budget_bytes=0)


def test_add_digests_cli_refuses_a_non_combined_receipt(receipted):
    tree, out = receipted()
    data = json.loads(out.read_text(encoding="utf-8"))
    out.write_text(json.dumps(data | {"role": "coastal-only"}), encoding="utf-8")
    assert exit_code(lambda: raw_tree.main(["--add-digests", str(out), str(tree), head_array_paths()[0]])) == 1


def test_check_receipt_against_a_validation_whose_manifest_differs_is_refused(receipted, tmp_path):
    tree, out = receipted()
    other = tmp_path / "other_manifest.json"
    other.write_text("{}", encoding="utf-8")
    stale = write_validation(tmp_path / "stale_validation.md", other, sha=PRODUCING_SHA)
    with pytest.raises(ValueError, match="manifest_sha256"):
        check_receipt(out, tree, validation=stale)
