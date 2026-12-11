"""Review of 3d.3 (G87 Q1): compare_depth with empty ci_targets, against nonempty ci_targets and the old reshape."""

import numpy as np
import pytest

from .test_resolution import FULL, MEMBER, _compare, _depth_bundle

ARRAYS = ("point", "reference_depth", "member_depth")
TARGETS = (1.0, 2.0)


def test_original_reshape_error_arises_for_an_empty_block_and_explicit_dimensions_accept_it():
    empty = np.empty((0, 3, 1))  # interval.lower[ci_index] when ci_targets is empty, one block of 3 rows, nx=1
    with pytest.raises(ValueError, match="cannot reshape array of size 0"):
        empty.reshape(0, -1, 1)
    assert empty.reshape(0, 3, 1).shape == (0, 3, 1)


@pytest.mark.parametrize("tile_cells", [1, 2, 10])
@pytest.mark.parametrize("ci_targets", [(), (1.0,), (2.0,), (1.0, 2.0)])
def test_every_ci_subset_and_tile_size_matches_the_full_run_bit_for_bit(tmp_path, tile_cells, ci_targets):
    reference = _depth_bundle(tmp_path, "full", FULL)
    member = _depth_bundle(tmp_path, "t0p1", MEMBER)
    full = _compare(reference, member, tile_cells=1)
    result = _compare(reference, member, tile_cells=tile_cells, ci_targets=ci_targets)
    assert result.ci_targets == ci_targets
    assert result.lower.shape == result.upper.shape == (len(ci_targets), 2, 1)
    for name in ARRAYS:
        np.testing.assert_array_equal(getattr(result, name), getattr(full, name))
    for row, target in enumerate(ci_targets):
        source = TARGETS.index(target)
        np.testing.assert_array_equal(result.lower[row], full.lower[source])
        np.testing.assert_array_equal(result.upper[row], full.upper[source])
