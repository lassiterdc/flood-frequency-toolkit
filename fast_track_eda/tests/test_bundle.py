import json
import re
from contextlib import ExitStack

import numpy as np
import pandas as pd
import pytest

from fast_track_eda.bundle import file_digest, load_bundle, main, pair_events

from .conftest import COASTAL, CRS, EVENT_IDS, FAMILIES, X


def _edit_manifest(bundle_dir, edit):
    path = bundle_dir / "MANIFEST.json"
    manifest = json.loads(path.read_text())
    edit(manifest)
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize("filename", ["peak_depth.nc", "events.csv"])
def test_refuses_tampered_payload_bytes(bundle_factory, filename):
    _, config = bundle_factory()
    with (config.bundle_dir / filename).open("ab") as payload:
        payload.write(b"changed bytes")
    with (
        pytest.raises(ValueError, match=rf"{re.escape(str(config.bundle_dir))}: {re.escape(filename)} sha256"),
        load_bundle(config),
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
    _, other = bundle_factory(project="coastal", experiment=COASTAL, changes=dict.fromkeys(FAMILIES, source_changes))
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
    path, _ = bundle_factory()
    main(["--check", str(path)])
    report = capsys.readouterr().out
    assert f"Events: 2; families: {', '.join(FAMILIES)}; grid shape: 2 × 3" in report
    assert f"CRS: {CRS}; all event years in roster: True" in report
    config = project_factory(changes={"coverage_years": [2001]})
    main(["--check", str(config)])
    assert "all event years in roster: False" in capsys.readouterr().out
