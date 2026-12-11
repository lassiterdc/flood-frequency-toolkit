"""Reviewer checks for chunk 4c.3 (C38, DR-62): the receipt-free head interface and the record's head digests."""

import json

import numpy as np
import pytest

from fast_track_eda import bottleneck
from fast_track_eda.resolution_store import member_head_difference

from . import test_resolution_store as store_tests
from .test_resolution_store import BIG_BUDGET, LINK_FROM, LINK_TO, _difference, _flip, _head_chunk, _record

matched = store_tests.matched
inputs = store_tests.inputs


def _write(copy, record):
    copy.record.write_text(json.dumps(record), encoding="utf-8")


def _entry(record, member):
    return next(row for row in record["members"] if row["member_id"] == member)


def test_verify_record_refuses_head_digests_recorded_for_a_family_whose_rc_fails(matched, tmp_path):
    """A failing family holds no digests; a record that adds one differs from the fresh evaluation."""
    copy = matched.copy(tmp_path / "extra")
    record = _record(copy)
    entry = _entry(record, "t0p1")
    entry["rows"]["R-c"]["tritonswmm"] = "tritonswmm: T51 row 15 (invented)"
    _write(copy, record)
    with pytest.raises(ValueError, match="member t0p1 differs from the fresh evaluation"):
        copy.verify()


def test_verify_record_refuses_digests_swapped_between_families(matched, tmp_path):
    copy = matched.copy(tmp_path / "swapped")
    record = _record(copy)
    digests = _entry(record, "t0p1")["head_digests"]
    digests["tritonswmm"], digests["swmm_only"] = (
        {path.replace("tritonswmm/", "swmm_only/"): value for path, value in digests["tritonswmm"].items()},
        {path.replace("swmm_only/", "tritonswmm/"): value for path, value in digests["swmm_only"].items()},
    )
    _write(copy, record)
    with pytest.raises(ValueError, match="member t0p1"):
        copy.verify()


def test_member_head_difference_refuses_a_cohort_member_the_record_has_no_entry_for(matched, tmp_path):
    copy = matched.copy(tmp_path / "no_entry")
    record = _record(copy)
    record["members"] = [row for row in record["members"] if row["member_id"] != "t0p1"]
    _write(copy, record)
    with pytest.raises(ValueError, match="holds no entry for member 't0p1'"):
        _difference(copy)


def test_member_head_difference_refuses_a_record_digest_that_differs_from_the_tree(matched, tmp_path):
    copy = matched.copy(tmp_path / "digest")
    record = _record(copy)
    array = "tritonswmm/swmm_node/timeseries/head"
    _entry(record, "t0p1")["head_digests"]["tritonswmm"][array] = "0" * 64
    _write(copy, record)
    with pytest.raises(ValueError, match=f"member t0p1: tritonswmm head array {array} has sha256"):
        _difference(copy)


def test_member_head_difference_refuses_a_missing_tree_without_reading_anything(matched, tmp_path):
    copy = matched.copy(tmp_path / "missing_tree")
    (copy.store / "members" / "member_t0p1" / "analysis_datatree.zarr").rename(copy.root / "moved")
    with pytest.raises(ValueError, match="no member tree"):
        _difference(copy)


def test_a_changed_head_chunk_does_not_change_the_other_members_difference(matched, tmp_path):
    copy = matched.copy(tmp_path / "other_member")
    _flip(_head_chunk(copy.store, "t0p5"))
    np.testing.assert_array_equal(_difference(copy, member="t0p1"), _difference(matched, member="t0p1"))
    with pytest.raises(ValueError, match="member t0p5"):
        _difference(copy, member="t0p5")


def test_head_difference_with_a_receipt_still_refuses_before_the_body_runs(tmp_path, monkeypatch):
    """The combined contract: a receipt that does not check is refused and the receipt-free body is never called."""

    def body(*_, **__):
        raise AssertionError("the body ran without a verified receipt")

    monkeypatch.setattr(bottleneck, "head_difference_from_tree", body)
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}", encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        bottleneck.head_difference(
            tmp_path / "tree", receipt, "tritonswmm", LINK_FROM, LINK_TO, memory_budget_bytes=BIG_BUDGET
        )


def test_member_head_difference_is_exported_with_the_documented_signature():
    import inspect

    parameters = inspect.signature(member_head_difference).parameters
    assert list(parameters) == ["record", "store", "member", "family", "link_from", "link_to", "memory_budget_bytes"]
    assert parameters["memory_budget_bytes"].kind is inspect.Parameter.KEYWORD_ONLY
