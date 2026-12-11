import hashlib
import json

import numpy as np
import pytest
import xarray as xr
import zarr

from fast_track_eda import raw_tree
from fast_track_eda.bottleneck import main as bottleneck_main
from fast_track_eda.bundle import MANIFEST_FILE, load_network
from fast_track_eda.raw_tree import (
    add_digests,
    array_digest,
    check_receipt,
    head_array_paths,
    main,
    write_receipt,
)

ANALYSIS_ID = "norfolk_observed_event_v0_3_0"
PRODUCING_SHA = "81d02dafd86a"
PRODUCING_VERSION = "0.3.0"
EVENT_IDS = ("e1", "e2")
NODE_IDS = ("N2", "N1", "N3")  # deliberately not in link order
HEAD_ARRAY = "tritonswmm/swmm_node/timeseries/head"
ELAPSED = np.array([[0.0, 60.0, np.nan], [0.0, 60.0, 120.0]])


def head_values():
    """(event, node, time) in NODE_IDS order; the third step of the first event is padding."""
    values = np.zeros((2, 3, 3))
    values[0, 1] = [8.0, 7.0, 100.0]  # N1
    values[0, 2] = [10.0, 10.0, 0.0]  # N3
    values[0, 0] = [5.0, 5.0, 5.0]  # N2
    values[1, 1] = [1.0, 2.0, 3.0]
    values[1, 2] = [0.0, 0.0, 0.0]
    values[1, 0] = [4.0, 4.0, 4.0]
    return values


def build_tree(
    path,
    *,
    with_head=("tritonswmm", "swmm_only"),
    analysis_id=ANALYSIS_ID,
    elapsed=ELAPSED,
    event_ids=EVENT_IDS,
    node_ids=NODE_IDS,
    heads=None,
    units="m",
):
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    root.attrs.update(
        analysis_id=analysis_id, hhemt_producing_sha=PRODUCING_SHA, hhemt_producing_version=PRODUCING_VERSION
    )
    heads = head_values() if heads is None else heads
    for family in ("tritonswmm", "swmm_only"):
        summary = xr.Dataset(
            {"max_depth": (("event_id", "node_id"), np.ones((len(event_ids), len(node_ids))))},
            coords={"event_id": list(event_ids), "node_id": list(node_ids)},
        )
        summary.to_zarr(path, group=f"{family}/swmm_node/summary", mode="a", zarr_format=2, consolidated=False)
        if family in with_head:
            attrs = {} if units is None else {"units": units}
            dataset = xr.Dataset(
                {
                    "head": (("event_id", "node_id", "time"), heads, attrs),
                    "elapsed_s": (("event_id", "time"), elapsed),
                },
                coords={"event_id": list(event_ids), "node_id": list(node_ids)},
            )
            dataset.to_zarr(path, group=f"{family}/swmm_node/timeseries", mode="a", zarr_format=2, consolidated=False)
    return path


def shared_spec(event_ids=EVENT_IDS, node_ids=NODE_IDS, *, event_dim="event_iloc"):
    """The shared-axis layout the real trees have (M41): array name -> [dims, values, attrs].

    elapsed_s is one int64 axis, head is (event, node, elapsed_s) and the padding is all-node NaN after each
    event's leading run (two steps for the first event, all three for the second).
    """
    heads = head_values()
    heads[0, :, 2] = np.nan
    spec = {
        "head": [(event_dim, "node_id", "elapsed_s"), heads, {"units": "m"}],
        "elapsed_s": [("elapsed_s",), np.array([120, 240, 360], dtype="int64"), {}],
        "event_id": [(event_dim,), np.array(list(event_ids)), {}],
        "node_id": [("node_id",), np.array(list(node_ids)), {}],
    }
    if event_dim == "event_iloc":
        spec["event_iloc"] = [("event_iloc",), np.arange(len(event_ids), dtype="int64"), {}]
    return spec


def build_shared_tree(path, *, mutate=None, event_dim="event_iloc", event_ids=EVENT_IDS, node_ids=NODE_IDS):
    """A tree whose two families hold the shared-axis layout; mutate edits tritonswmm's spec alone."""
    build_tree(path, with_head=(), event_ids=event_ids, node_ids=node_ids)
    root = zarr.open_group(str(path), mode="r+", use_consolidated=False)
    for family in ("tritonswmm", "swmm_only"):
        spec = shared_spec(event_ids, node_ids, event_dim=event_dim)
        if mutate is not None and family == "tritonswmm":
            mutate(spec)
        group = root.require_group(f"{family}/swmm_node/timeseries")
        for name, (dims, values, attrs) in spec.items():
            array = group.create_array(name, shape=values.shape, dtype=values.dtype)
            array[...] = values
            array.attrs.update({"_ARRAY_DIMENSIONS": list(dims)} | attrs)
    return path


def write_validation(path, manifest, *, role="combined", sha=PRODUCING_SHA, version=PRODUCING_VERSION):
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    path.write_text(
        "note: unrelated line\n"
        f"role: {role} | manifest_sha256: {digest} | source: /rivanna/source.zarr | analysis_id: {ANALYSIS_ID}"
        f" | hhemt_producing_sha: {sha} | hhemt_producing_version: {version}\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def estate(tmp_path, bundle_factory):
    config_path, config = bundle_factory(network=True)
    with load_network(config) as network:
        ids = list(network.events["event_id"])
    manifest = config.bundle_dir / MANIFEST_FILE
    itemize = tmp_path / "rsync.txt"
    itemize.write_text("", encoding="utf-8")
    return {
        "tree": build_tree(tmp_path / "tree" / "analysis_datatree.zarr", event_ids=ids),
        "config": config_path,
        "ids": ids,
        "manifest": manifest,
        "validation": write_validation(tmp_path / "ensemble_validation.md", manifest),
        "itemize": itemize,
        "out": tmp_path / "manifests" / "combined" / "tree_receipt.json",
    }


def write(estate, **overrides):
    options = dict(
        role="combined",
        tree=estate["tree"],
        manifest=estate["manifest"],
        validation=estate["validation"],
        rsync_itemize=estate["itemize"],
        out=estate["out"],
    )
    return write_receipt(**(options | overrides))


def cli_write(estate, role="combined"):
    main(
        [
            "--write-receipt",
            role,
            str(estate["tree"]),
            "--manifest",
            str(estate["manifest"]),
            "--validation",
            str(estate["validation"]),
            "--rsync-itemize",
            str(estate["itemize"]),
            "--out",
            str(estate["out"]),
        ]
    )


def check_heads_cli(estate):
    bottleneck_main(["--check-heads", str(estate["out"]), str(estate["tree"]), "--config", str(estate["config"])])


def decide_available(estate):
    check_heads_cli(estate)
    main(["--add-digests", str(estate["out"]), str(estate["tree"]), *head_array_paths()])


def read_out(estate):
    return json.loads(estate["out"].read_text(encoding="utf-8"))


def first_chunk(tree, array):
    return next(path for path in (tree / array).iterdir() if not path.name.startswith("."))


def test_identity_receipt_carries_the_t24_fields_in_order(estate):
    receipt = write(estate)
    on_disk = read_out(estate)
    assert list(on_disk) == [field for field in raw_tree.RECEIPT_FIELDS if field != "head_difference"]
    assert on_disk == receipt
    assert on_disk["source"] == "/rivanna/source.zarr"
    assert on_disk["rsync_verified"] == "" and on_disk["digests"] == {}


@pytest.mark.parametrize(
    ("change", "field"),
    [({"sha": "deadbeef0000"}, "hhemt_producing_sha"), ({"version": "9.9.9"}, "hhemt_producing_version")],
)
def test_write_refuses_a_tree_that_differs_from_the_role_line(estate, change, field):
    write_validation(estate["validation"], estate["manifest"], **change)
    with pytest.raises(ValueError, match=field):
        write(estate)
    assert not estate["out"].exists()


def test_write_refuses_a_manifest_that_differs_from_the_role_line(estate):
    estate["manifest"].write_text('{"experiment": "changed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256"):
        write(estate)


def test_write_refuses_a_missing_role_line_and_a_nonempty_rsync_itemization(estate):
    with pytest.raises(ValueError, match="role line for 'coastal-only'"):
        write(estate, role="coastal-only")
    estate["itemize"].write_text(">fc.t...... group/array/0.0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rsync"):
        write(estate)


def test_check_receipt_refuses_a_changed_identity_and_passes_an_unchanged_tree(estate):
    write(estate)
    assert check_receipt(estate["out"], estate["tree"], validation=estate["validation"])["role"] == "combined"
    for field in ("analysis_id", "hhemt_producing_sha"):
        changed = build_tree(estate["tree"].with_name(f"changed_{field}.zarr"), event_ids=estate["ids"])
        zarr.open_group(str(changed), mode="r+", use_consolidated=False).attrs[field] = "changed"
        with pytest.raises(ValueError, match=field):
            check_receipt(estate["out"], changed)
    stale = write_validation(estate["validation"].with_name("stale.md"), estate["manifest"], sha="deadbeef0000")
    with pytest.raises(ValueError, match="hhemt_producing_sha"):
        check_receipt(estate["out"], estate["tree"], validation=stale)


def test_check_receipt_refuses_output_in_rsync_verified(estate):
    receipt = write(estate)
    estate["out"].write_text(json.dumps(receipt | {"rsync_verified": ">fc"}), encoding="utf-8")
    with pytest.raises(ValueError, match="rsync_verified"):
        check_receipt(estate["out"], estate["tree"])


def test_array_digest_covers_relative_paths_and_bytes(estate):
    tree = estate["tree"]
    first = array_digest(tree, HEAD_ARRAY)
    assert first == array_digest(tree, HEAD_ARRAY)
    chunk = first_chunk(tree, HEAD_ARRAY)
    renamed = chunk.with_name("renamed")
    chunk.rename(renamed)
    assert array_digest(tree, HEAD_ARRAY) != first
    renamed.rename(chunk)
    assert array_digest(tree, HEAD_ARRAY) == first
    chunk.write_bytes(chunk.read_bytes() + b"\0")
    assert array_digest(tree, HEAD_ARRAY) != first
    with pytest.raises(ValueError, match="absent"):
        array_digest(tree, "tritonswmm/swmm_node/timeseries/nothing")


def test_no_head_path_reaches_the_proxy_with_an_identity_valid_tree(estate, capsys, tmp_path):
    estate["tree"] = build_tree(tmp_path / "nohead.zarr", with_head=("tritonswmm",), event_ids=estate["ids"])
    cli_write(estate)

    check_heads_cli(estate)  # returns, so exit 0
    state = read_out(estate)["head_difference"]
    assert state.startswith("unavailable: ") and "swmm_only" in state
    assert "head_difference: unavailable" in capsys.readouterr().out

    with pytest.raises(SystemExit) as refused:
        main(["--add-digests", str(estate["out"]), str(estate["tree"]), HEAD_ARRAY])
    assert refused.value.code == 1
    assert "head_difference" in capsys.readouterr().err
    assert read_out(estate)["digests"] == {}

    main(["--check-receipt", str(estate["out"]), str(estate["tree"]), "--digest"])


def test_digest_check_refuses_head_digests_beside_an_unavailable_state(estate):
    receipt = write(estate)
    estate["out"].write_text(
        json.dumps(receipt | {"head_difference": "unavailable: no heads", "digests": {HEAD_ARRAY: "0"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="digests"):
        check_receipt(estate["out"], estate["tree"], digest=True)


def test_an_undecided_combined_receipt_refuses_the_digest_check(estate):
    write(estate)
    check_receipt(estate["out"], estate["tree"])
    with pytest.raises(ValueError, match="undecided"):
        check_receipt(estate["out"], estate["tree"], digest=True)


def test_available_path_refuses_after_one_head_chunk_changes(estate, capsys):
    cli_write(estate)
    decide_available(estate)
    receipt = read_out(estate)
    assert receipt["head_difference"] == "available"
    assert set(receipt["digests"]) == set(head_array_paths())
    assert receipt["digests"][HEAD_ARRAY] == array_digest(estate["tree"], HEAD_ARRAY)

    main(["--check-receipt", str(estate["out"]), str(estate["tree"]), "--digest"])

    chunk = first_chunk(estate["tree"], HEAD_ARRAY)
    chunk.write_bytes(chunk.read_bytes() + b"\0")
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        main(["--check-receipt", str(estate["out"]), str(estate["tree"]), "--digest"])
    assert refused.value.code == 1
    assert f"digests.{HEAD_ARRAY}" in capsys.readouterr().err
    main(["--check-receipt", str(estate["out"]), str(estate["tree"])])  # identity alone still holds


def test_incomplete_digest_set_is_refused_for_an_available_receipt(estate):
    write(estate)
    raw_tree.record_head_difference(estate["out"], raw_tree.AVAILABLE)
    add_digests(estate["out"], estate["tree"], [HEAD_ARRAY])
    with pytest.raises(ValueError, match="missing"):
        check_receipt(estate["out"], estate["tree"], digest=True)


def test_add_digests_refuses_paths_outside_the_tree(estate):
    write(estate)
    raw_tree.record_head_difference(estate["out"], raw_tree.AVAILABLE)
    for bad in ("../elsewhere", "/etc"):
        with pytest.raises(ValueError, match="relative"):
            add_digests(estate["out"], estate["tree"], [bad])


def test_a_recheck_of_the_heads_clears_earlier_digests(estate):
    write(estate)
    decide_available(estate)
    check_heads_cli(estate)
    receipt = read_out(estate)
    assert receipt["head_difference"] == "available" and receipt["digests"] == {}


def test_single_driver_receipts_carry_no_head_state(estate, tmp_path, capsys):
    coastal_tree = build_tree(tmp_path / "coastal.zarr", with_head=(), event_ids=estate["ids"])
    write_validation(estate["validation"], estate["manifest"], role="coastal-only")
    receipt = write(estate, role="coastal-only", tree=coastal_tree)
    assert "head_difference" not in receipt
    check_receipt(estate["out"], coastal_tree, digest=True)
    with pytest.raises(SystemExit):
        bottleneck_main(["--check-heads", str(estate["out"]), str(coastal_tree), "--config", str(estate["config"])])
    assert "combined" in capsys.readouterr().err
    estate["out"].write_text(json.dumps(receipt | {"head_difference": "available"}), encoding="utf-8")
    with pytest.raises(ValueError, match="only the combined role"):
        check_receipt(estate["out"], coastal_tree)


def test_cli_requires_the_write_options(estate, capsys):
    with pytest.raises(SystemExit) as refused:
        main(["--write-receipt", "combined", str(estate["tree"])])
    assert refused.value.code == 1
    assert "--manifest" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--add-digests", str(estate["out"]), str(estate["tree"])])


def test_head_array_paths_without_a_tree_returns_the_landed_eight(estate):
    expected = {
        f"{family}/swmm_node/timeseries/{name}"
        for family in ("tritonswmm", "swmm_only")
        for name in ("head", "node_id", "event_id", "elapsed_s")
    }
    assert len(head_array_paths()) == 8 and set(head_array_paths()) == expected
    assert set(head_array_paths(estate["tree"])) == expected  # a per-event tree digests the landed eight


def test_head_array_paths_of_a_shared_axis_tree_returns_ten(tmp_path):
    tree = build_shared_tree(tmp_path / "shared.zarr")
    paths = head_array_paths(tree)
    assert len(paths) == 10
    assert set(paths) - set(head_array_paths()) == {
        "tritonswmm/swmm_node/timeseries/event_iloc",
        "swmm_only/swmm_node/timeseries/event_iloc",
    }
    by_event_id = build_shared_tree(tmp_path / "by_id.zarr", event_dim="event_id")
    assert set(head_array_paths(by_event_id)) == set(head_array_paths())


def shared_receipt(estate, tmp_path, arrays):
    estate["tree"] = build_shared_tree(tmp_path / "shared.zarr", event_ids=estate["ids"])
    cli_write(estate)
    raw_tree.record_head_difference(estate["out"], raw_tree.AVAILABLE)
    add_digests(estate["out"], estate["tree"], list(arrays(estate["tree"])))


def test_check_receipt_digest_refuses_shared_axis_available_receipt_without_event_iloc(estate, tmp_path):
    shared_receipt(estate, tmp_path, lambda tree: head_array_paths())
    with pytest.raises(ValueError, match="event_iloc"):
        check_receipt(estate["out"], estate["tree"], digest=True)
    check_receipt(estate["out"], estate["tree"])  # identity alone does not need the digests


def test_check_receipt_digest_accepts_shared_axis_receipt_with_ten_digests(estate, tmp_path):
    shared_receipt(estate, tmp_path, head_array_paths)
    assert len(read_out(estate)["digests"]) == 10
    check_receipt(estate["out"], estate["tree"], digest=True)
    main(["--check-receipt", str(estate["out"]), str(estate["tree"]), "--digest"])


def test_check_receipt_digest_accepts_per_event_receipt_with_landed_eight(estate):
    cli_write(estate)
    decide_available(estate)
    assert len(read_out(estate)["digests"]) == 8
    check_receipt(estate["out"], estate["tree"], digest=True)
