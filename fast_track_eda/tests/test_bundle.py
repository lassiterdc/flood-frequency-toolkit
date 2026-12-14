import json
import re
from contextlib import ExitStack
from dataclasses import replace

import netCDF4
import numpy as np
import pandas as pd
import pytest
import zarr

from fast_track_eda.bundle import file_digest, load_bundle, load_network, main, pair_events

from .conftest import COASTAL, CRS, EVENT_IDS, FAMILIES, X


def _edit_manifest(bundle_dir, edit):
    path = bundle_dir / "MANIFEST.json"
    manifest = json.loads(path.read_text())
    edit(manifest)
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize("filename", ["peak_depth.nc", "events.csv", "network.nc"])
def test_refuses_tampered_payload_bytes(bundle_factory, filename):
    _, config = bundle_factory(network=filename == "network.nc")
    with (config.bundle_dir / filename).open("ab") as payload:
        payload.write(b"changed bytes")
    with (
        pytest.raises(ValueError, match=rf"{re.escape(str(config.bundle_dir))}: {re.escape(filename)} sha256"),
        (load_network if filename == "network.nc" else load_bundle)(config),
    ):
        pytest.fail("tampered bundle opened")


@pytest.mark.parametrize("field", ["experiment", "driver_role"])
@pytest.mark.parametrize("value", [None, "unrelated"])
def test_refuses_missing_or_mismatched_identity(bundle_factory, field, value):
    _, config = bundle_factory()

    def change(manifest):
        if value is None:
            del manifest[field]
        else:
            manifest[field] = value

    _edit_manifest(config.bundle_dir, change)
    with (
        pytest.raises(ValueError, match=rf"{re.escape(str(config.bundle_dir))}: {field} expected"),
        load_bundle(config),
    ):
        pytest.fail("bundle with missing or mismatched identity opened")


def test_refuses_other_experiment_even_when_role_grid_and_events_match(bundle_factory):
    _, config = bundle_factory()
    with load_bundle(config) as control:
        assert control.events["event_id"].tolist() == list(EVENT_IDS)
        np.testing.assert_array_equal(control.x, X)
    # Keep role and every payload byte unchanged. A role-only check would still accept this manifest.
    _edit_manifest(config.bundle_dir, lambda manifest: manifest.update(experiment=COASTAL))
    with pytest.raises(ValueError, match=rf"experiment.*{COASTAL}"), load_bundle(config):
        pytest.fail("wrong-experiment bundle opened")


@pytest.mark.parametrize(
    ("source_changes", "message"),
    [
        ({"x": tuple(x + 3.5 for x in X)}, "ordered x coordinates differ"),
        ({"crs": "EPSG:26917"}, "CRS differs"),
    ],
)
def test_refuses_pairing_different_grids(bundle_factory, source_changes, message):
    _, reference = bundle_factory()
    _, other = bundle_factory(
        project="coastal",
        experiment=COASTAL,
        crs=source_changes.get("crs", CRS),
        changes=dict.fromkeys(FAMILIES, source_changes),
    )
    with load_bundle(reference) as left, load_bundle(other) as right, pytest.raises(ValueError, match=message) as exc:
        pair_events(left, right)
    assert str(reference.bundle_dir) in str(exc.value)
    assert str(other.bundle_dir) in str(exc.value)


def test_refuses_pairing_changed_witness(bundle_factory):
    _, reference = bundle_factory()
    _, other = bundle_factory(project="coastal", experiment=COASTAL)
    path = other.bundle_dir / "events.csv"
    changed = pd.read_csv(path)
    changed.loc[0, "event_start"] = "2005-10-05 09:00:00"
    changed.to_csv(path, index=False)
    _edit_manifest(other.bundle_dir, lambda manifest: manifest["sha256"].update({"events.csv": file_digest(path)}))
    with load_bundle(reference) as left, load_bundle(other) as right:
        with pytest.raises(ValueError, match=rf"event_start witness differs for {re.escape(EVENT_IDS[0])}") as exc:
            pair_events(left, right)
    assert str(other.bundle_dir) in str(exc.value)


def test_pairs_reordered_events_by_id(bundle_factory):
    _, reference = bundle_factory()
    _, other = bundle_factory(project="coastal", experiment=COASTAL, event_ids=EVENT_IDS[::-1])
    with load_bundle(reference) as left, load_bundle(other) as right:
        order = pair_events(left, right)
        assert right.events.iloc[order]["event_id"].tolist() == left.events["event_id"].tolist()
        np.testing.assert_array_equal(order, [1, 0])


def test_refuses_pairing_nonidentical_event_sets(bundle_factory):
    _, reference = bundle_factory()
    _, other = bundle_factory(project="coastal", experiment=COASTAL, event_ids=EVENT_IDS[:1])
    with ExitStack() as stack:
        left, right = [stack.enter_context(load_bundle(config)) for config in (reference, other)]
        with pytest.raises(ValueError, match=rf"event_id sets differ.*{re.escape(EVENT_IDS[1])}"):
            pair_events(left, right)


def test_bundle_check_reports_grid_and_coverage(bundle_factory, project_factory, capsys):
    path, _ = bundle_factory(network=True)
    main(["--check", str(path)])
    report = capsys.readouterr().out
    assert f"Events: 2; families: {', '.join(FAMILIES)}; grid shape: 2 × 3" in report
    assert f"CRS: {CRS}; all event years in roster: True" in report
    assert "Network families: tritonswmm, swmm_only; links: 2; nodes: 2" in report
    config = project_factory(network=True, changes={"coverage_years": [2001]})
    main(["--check", str(config)])
    assert "all event years in roster: False" in capsys.readouterr().out


def test_network_refuses_different_families(bundle_factory):
    _, config = bundle_factory(network=True)
    with (
        pytest.raises(ValueError, match="network families"),
        load_network(replace(config, network_families=("tritonswmm",))),
    ):
        pytest.fail("network with different families opened")


def test_network_refuses_different_event_ids_with_valid_digest(bundle_factory):
    _, config = bundle_factory(network=True)
    filename = config.bundle_dir / "network.nc"
    with netCDF4.Dataset(filename, "r+") as dataset:
        dataset["/swmm_only/system/event_id"][:] = np.array(EVENT_IDS[::-1], dtype=object)
    _edit_manifest(
        config.bundle_dir, lambda manifest: manifest["sha256"].update({filename.name: file_digest(filename)})
    )
    with pytest.raises(ValueError, match=r"/swmm_only/system: event_id order"), load_network(config):
        pytest.fail("network with reordered events opened")


def test_check_tree_reads_only_event_id_values(bundle_factory, monkeypatch, capsys):
    path, config = bundle_factory(network=True)
    getitem = zarr.Array.__getitem__

    def require_event_coordinate(array, key):
        assert array.basename == "event_id", f"unexpected result array read: {array.path}"
        return getitem(array, key)

    monkeypatch.setattr(zarr.Array, "__getitem__", require_event_coordinate)
    main(["--check-tree", str(path), str(config.datatree)])
    assert "family set, analysis_id and event_id order match" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "field", "network"),
    [
        ("extra_family", "family set", False),
        ("other_analysis", "analysis_id", False),
        ("depth_event_order", "triton_only/surface/summary/event_id", False),
        ("network_event_order", "swmm_only/system/summary/event_id", True),
    ],
)
def test_check_tree_refuses_manifest_mismatches(bundle_factory, capsys, change, field, network):
    path, config = bundle_factory(network=network)
    root = zarr.open_group(str(config.datatree), mode="r+", use_consolidated=False)
    if change == "extra_family":
        root.create_group("unrelated_family")
    elif change == "other_analysis":
        root.attrs["analysis_id"] = COASTAL
    else:
        coordinates = root[field]
        coordinates[:] = coordinates[:][::-1]
    with pytest.raises(SystemExit) as exc:
        main(["--check-tree", str(path), str(config.datatree)])
    assert exc.value.code == 1
    assert field in capsys.readouterr().err
