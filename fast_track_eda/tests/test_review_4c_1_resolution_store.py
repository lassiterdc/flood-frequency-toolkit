"""Reviewer checks for chunk 4c.1 (C19): delegation of R-c, verifier negative controls, and the diagnostic layout.

The diagnostic copy of member full is read as a layout only. Its real values are never an expectation here: the
copy's reconstructed root is rewritten in a temporary overlay to carry the one stamp a campaign member carries,
and the test asserts only that the reader accepts the layout, not any number the copy holds.
"""

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
import zarr

from fast_track_eda import bottleneck
from fast_track_eda.resolution_store import readiness

from . import test_resolution_store as store_tests
from .test_resolution_store import COMMIT, DIAGNOSTIC, _record, _single

matched = store_tests.matched
inputs = store_tests.inputs


def test_rc_outcome_is_whatever_head_layout_problem_returns(tmp_path, inputs, monkeypatch):
    """R-c is delegated: a sentinel reason from the one implementation reaches the record per family unchanged."""
    monkeypatch.setattr(bottleneck, "head_layout_problem", lambda tree, family: f"sentinel {family}")
    _, entry, _ = _single(tmp_path, inputs)
    assert entry["rows"]["R-c"] == {"tritonswmm": "sentinel tritonswmm", "swmm_only": "sentinel swmm_only"}


def test_verifier_refuses_an_edited_row_outcome(matched, tmp_path):
    copy = matched.copy(tmp_path / "edited_row")
    record = _record(copy)
    record["members"][2]["rows"]["R-b"] = "pass, said the record"
    record["members"][2]["rows"]["R-c"]["tritonswmm"] = "an invented failing check"
    copy.record.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="member t0p1 differs from the fresh evaluation"):
        copy.verify()


def test_verifier_refuses_an_interim_record_whose_members_match(matched, tmp_path):
    copy = matched.copy(tmp_path / "interim_record")
    record = _record(copy)
    record["status"] = "interim"
    copy.record.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="the record reads 'interim'"):
        copy.verify()


def test_verifier_refuses_a_cohort_that_is_not_the_declared_one(matched, tmp_path):
    copy = matched.copy(tmp_path / "cohort")
    record = _record(copy)
    record["cohort"] = record["cohort"][::-1]
    copy.record.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="is not the declared"):
        copy.verify()


def _overlay(destination: Path) -> Path:
    """The diagnostic tree as a symlink farm; its root and stamp arrays are copies, one stamp, the real identity."""
    source = DIAGNOSTIC / "analysis_datatree.zarr"
    tree = destination / "members" / "member_full" / "analysis_datatree.zarr"
    for directory, _, files in os.walk(source):
        target = tree / Path(directory).relative_to(source)
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            (target / name).symlink_to(Path(directory) / name)
    stamped = (
        "tritonswmm/surface/summary",
        "tritonswmm/swmm_node/summary",
        "swmm_only/swmm_node/summary",
    )
    for group in stamped:
        for name in ("hhemt_producing_sha", "hhemt_producing_version"):
            shutil.rmtree(tree / group / name)
            shutil.copytree(source / group / name, tree / group / name, symlinks=False)
    (tree / "zarr.json").unlink()
    shutil.copy(source / "zarr.json", tree / "zarr.json")
    root = zarr.open_group(str(tree), mode="r+", use_consolidated=False)
    for name in ("hhemt_producing_sha_divergent", "hhemt_producing_version_divergent"):
        del root.attrs[name]
    root.attrs["hhemt_producing_sha"], root.attrs["hhemt_producing_version"] = "abcdef123456", "0.1.0+1.gabcdef123456"
    # The real form (DR-52): the root names the member, with no member_id and no adapter_classes attribute.
    root.attrs["analysis_id"] = "member_full"
    for name in ("member_id", "adapter_classes"):
        del root.attrs[name]
    for group in stamped:
        for name, value in (
            ("hhemt_producing_sha", "abcdef123456"),
            ("hhemt_producing_version", "0.1.0+1.gabcdef123456"),
        ):
            zarr.open_array(str(tree / group / name), mode="r+")[:] = value
    return tree


@pytest.mark.skipif(not (DIAGNOSTIC / "analysis_datatree.zarr").is_dir(), reason="no diagnostic copy")
def test_a_member_in_the_diagnostic_layout_with_one_stamp_passes_every_row(tmp_path):
    """The layout, not the values: a single-stamp member shaped like the copy reads pass on R-a to R-e."""
    tree = _overlay(tmp_path / "store")
    events = tmp_path / "events.csv"
    ids = zarr.open_array(str(tree / "tritonswmm/surface/summary/event_id"), mode="r")[:].astype(str)
    pd.DataFrame({"event_id": ids}).to_csv(events, index=False)
    record = readiness(tmp_path / "store", DIAGNOSTIC / "variant_table.csv", COMMIT, events)
    rows = record["members"][0]["rows"]
    assert {row: rows[row] for row in ("R-a", "R-b", "R-d", "R-e")} == dict.fromkeys(
        ("R-a", "R-b", "R-d", "R-e"), "pass"
    )
    assert rows["R-c"] == {"tritonswmm": "pass", "swmm_only": "pass"}
    assert record["status"] == "interim"  # the other five declared members are not in this store
