"""Reviewer checks for chunk 4c.2 (C28, DR-52): the identity a resolution member store carries.

The three trees below are the shapes the campaign reported: a folder members/member_{id}, a root analysis_id
member_{id}, no member_id and no adapter_classes attribute.
"""

import json

import pytest
import zarr

from fast_track_eda.bundle import file_digest, load_bundle
from fast_track_eda.config import analysis_role, load_config
from fast_track_eda.reduce import main as reduce_main
from fast_track_eda.resolution_store import ANALYSIS_ID, _verify_member, readiness

from . import test_reduce, test_resolution_store
from .test_resolution_store import COMMIT, build_member

REAL_SHAPES = ("full", "t0p05", "t1p0")
inputs = test_resolution_store.inputs
t1p0_inputs = test_reduce.t1p0_inputs


def _attrs(tree):
    return dict(zarr.open_group(str(tree), mode="r", use_consolidated=False).attrs)


def test_the_three_real_shapes_are_accepted_and_each_entry_records_its_root(tmp_path, inputs):
    events, table, _ = inputs
    store = tmp_path / "store"
    for member in REAL_SHAPES:
        attrs = _attrs(build_member(store, member))
        assert attrs["analysis_id"] == f"member_{member}"
        assert not {"member_id", "adapter_classes"} & attrs.keys()
    record = readiness(store, table, COMMIT, events)
    assert record["analysis_id"] == ANALYSIS_ID
    entries = {entry["member_id"]: entry for entry in record["members"]}
    assert set(entries) == set(REAL_SHAPES)
    for member, entry in entries.items():
        assert entry["analysis_id"] == f"member_{member}"
        assert entry["rows"]["R-a"] == "pass"
    assert record["extra_members"] == []


@pytest.mark.parametrize("root", ["member_t0p05", "member_", "t1p0", "member_t1p0 "])
def test_a_folder_and_a_root_that_disagree_are_refused(tmp_path, inputs, root):
    events, table, _ = inputs
    build_member(tmp_path / "store", "t1p0", analysis_id=root)
    with pytest.raises(ValueError, match="does not agree with the folder name 'member_t1p0'"):
        readiness(tmp_path / "store", table, COMMIT, events)


def test_a_folder_holding_another_members_root_is_refused_whichever_folder_is_read_first(tmp_path, inputs):
    events, table, _ = inputs
    store = tmp_path / "store"
    build_member(store, "t1p0", analysis_id="member_t0p05")
    build_member(store, "t0p05", analysis_id="member_t1p0")
    with pytest.raises(ValueError, match="does not agree with the folder name"):
        readiness(store, table, COMMIT, events)


def test_a_root_that_is_not_a_string_is_refused_as_no_analysis_id(tmp_path, inputs):
    events, table, _ = inputs
    tree = build_member(tmp_path / "store", "t1p0")
    zarr.open_group(str(tree), mode="r+", use_consolidated=False, zarr_format=2).attrs["analysis_id"] = 5
    with pytest.raises(ValueError, match="the root records no analysis_id"):
        readiness(tmp_path / "store", table, COMMIT, events)


def test_two_diagnostic_form_folders_are_refused(tmp_path, inputs):
    events, table, _ = inputs
    for member in ("full", "t1p0"):
        build_member(tmp_path / "store", member, analysis_id=ANALYSIS_ID)
    with pytest.raises(ValueError):
        readiness(tmp_path / "store", table, COMMIT, events)


@pytest.mark.parametrize(
    "analysis_id",
    ["member_t1p0 ", "member_t1p0\n", "member_../x", "member_t/1", "member__t", "member_é", "MEMBER_t1p0"],
)
def test_the_member_rule_admits_nothing_that_is_not_a_plain_member_id(analysis_id):
    assert analysis_role(analysis_id) is None


def test_a_resolution_role_config_without_a_member_is_refused(project_factory):
    path = project_factory(
        project="norfolk_resolution_t1p0", experiment="member_t1p0", changes={"expected_role": "resolution"}
    )
    with pytest.raises(ValueError, match="member: required when expected_role is resolution"):
        load_config(path)


def test_the_reducer_refuses_the_retired_diagnostic_identity_by_name(
    datatree_factory, t1p0_inputs, event_index, swmm_model, tmp_path, capsys
):
    _, table = t1p0_inputs
    source = datatree_factory(name="diagnostic", analysis_id=ANALYSIS_ID, network=True)
    output = tmp_path / "bundle"
    with pytest.raises(SystemExit) as exc:
        reduce_main(test_reduce._c28_args(source, event_index, output, swmm_model, table, "t1p0"))
    assert exc.value.code == 1
    assert f"unknown analysis_id {ANALYSIS_ID!r}" in capsys.readouterr().err
    assert not output.exists()


def test_a_member_tree_reduced_without_member_is_caught_by_the_verifier(
    t1p0_inputs, project_factory, event_index, swmm_model, tmp_path
):
    """The disclosed choice: a resolution tree reduced without --member is allowed, so the verifier must refuse it."""
    source, table = t1p0_inputs
    changes = {"member": "t1p0", "variant_table": str(table)}
    path = project_factory(project="norfolk_resolution_t1p0", experiment="member_t1p0", network=True, changes=changes)
    config = load_config(path)
    arguments = test_reduce._c28_args(source, event_index, config.bundle_dir, swmm_model, table, "t1p0")
    reduce_main(arguments[: arguments.index("--member")])
    manifest_path = config.bundle_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    assert (manifest["experiment"], manifest["driver_role"]) == ("member_t1p0", "resolution")
    assert "member" not in manifest
    with load_bundle(config):
        pass  # the landed loader accepts it, which is why the verifier's member check matters
    tracked = tmp_path / "tracked" / "t1p0"
    tracked.mkdir(parents=True)
    (tracked / "MANIFEST.json").write_bytes(manifest_path.read_bytes())
    entry = {"manifest_sha256": file_digest(tracked / "MANIFEST.json")}
    with pytest.raises(ValueError, match="the manifest names member None"):
        _verify_member("t1p0", "unused", entry, config, tmp_path / "tracked")
