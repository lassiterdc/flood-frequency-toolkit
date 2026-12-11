"""Reviewer checks for chunk 3d.1 (C18): resolution config, reducer join, comparisons and notebook checker."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from fast_track_eda.notebook_check import main as check_main
from fast_track_eda.reduce import main as reduce_main
from fast_track_eda.resolution import cross_experiment_difference

from . import test_reduce
from .test_notebook_check import _resolution_notebook, _save
from .test_reduce import MEMBER, _member_args
from .test_resolution import FULL, TARGETS, _depth_bundle
from .test_resolution import MEMBER as MEMBER_DEPTH

# The fixture is the reducer tests' own, re-exported under this module so pytest finds it here.
member_inputs = test_reduce.member_inputs


@pytest.mark.parametrize("threshold", ["nan", "inf"])
def test_member_row_with_a_non_finite_threshold_is_refused(member_inputs, event_index, swmm_model, tmp_path, threshold):
    """A manifest must stay valid JSON: a non-finite threshold_m2 is a bad variant row, refused before writing."""
    source, make_table, _ = member_inputs
    table = make_table()
    frame = pd.read_csv(table, dtype=str)
    frame.loc[frame["member_id"] == MEMBER, "threshold_m2"] = threshold
    frame.to_csv(table, index=False)
    with pytest.raises(SystemExit) as exc:
        reduce_main(_member_args(source, event_index, tmp_path / "bundle", swmm_model, table))
    assert exc.value.code == 1
    assert not (tmp_path / "bundle").exists()


def _cross(reference, other):
    return cross_experiment_difference(
        reference,
        other,
        reference_family="tritonswmm",
        other_family="tritonswmm",
        targets=TARGETS,
        tile_cells=1,
        memory_budget_bytes=10**9,
    )


def test_cross_experiment_difference_is_other_minus_reference_per_target(tmp_path):
    result = _cross(_depth_bundle(tmp_path, "triton_only", FULL), _depth_bundle(tmp_path, "full_member", MEMBER_DEPTH))
    assert not hasattr(result, "lower") and not hasattr(result, "upper")
    np.testing.assert_allclose(result.point, result.other_depth - result.reference_depth, atol=1e-6)
    # Three events in three years: the 2-year target is the middle value of each cell.
    np.testing.assert_allclose(result.reference_depth[1, :, 0], np.median(FULL[:, :, 0], axis=0))
    np.testing.assert_allclose(result.other_depth[1, :, 0], np.median(MEMBER_DEPTH[:, :, 0], axis=0))


def test_cross_experiment_difference_refuses_a_different_coverage_roster(tmp_path):
    reference = _depth_bundle(tmp_path, "triton_only", FULL)
    other = dataclasses.replace(_depth_bundle(tmp_path, "full_member", MEMBER_DEPTH), coverage_years=(2001, 2002, 2004))
    with pytest.raises(ValueError, match="coverage rosters differ"):
        _cross(reference, other)


def test_interim_notebook_is_not_accepted_by_the_command_line_acceptance(tmp_path, capsys):
    """DR-45: an interim notebook is never accepted by C21's acceptance, which runs the command, not the function."""
    notebook, readiness, _ = _resolution_notebook(tmp_path, status="interim", missing=["t0p1"], label=True)
    path = _save(tmp_path, "interim.ipynb", notebook)
    assert json.loads(readiness.read_text())["status"] == "interim"
    with pytest.raises(SystemExit) as exc:
        check_main(["--resolution-products", str(path), "--readiness", str(readiness), "--estate", str(tmp_path)])
    assert exc.value.code not in (None, 0)
    capsys.readouterr()
