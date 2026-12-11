"""Review of chunk 1f.1: events of the real combined tree end before the shared time axis does.

In the real tree each event's flood_depth is NaN after the event's last reported step (probed: event 0 of
triton_only holds data to step 1495 of 2174; its volume there equals final_surface_flood_volume to 1e-7, while
the last step of the axis is all NaN). The final volume must be taken at each event's last valid step.
"""

import numpy as np
import pytest
import zarr

from fast_track_eda.loose_coupling import CELL_AREA_M2, MODELS, read_surface_volumes
from fast_track_eda.tests.test_loose_coupling import (
    EXPECTED_EVENTS,
    TREE_EVENTS,
    build_tree,
    write_receipt,
)

VALID_STEPS = {"e1": 3, "e2": 4, "e3": 2}  # steps holding data per event; the rest is NaN padding


def _pad(tree, scale=1.0):
    root = zarr.open_group(str(tree), mode="r+", use_consolidated=False)
    for family in MODELS:
        depth = root[f"{family}/triton/timeseries/flood_depth"]
        final = root[f"{family}/triton/summary/final_surface_flood_volume"]
        values = np.asarray(final[:])
        for position, event in enumerate(TREE_EVENTS):
            last = VALID_STEPS[event] - 1
            plane = np.asarray(depth[position, last])
            values[position] = float(plane.sum(dtype=np.float64)) * CELL_AREA_M2 * scale
            if VALID_STEPS[event] < depth.shape[1]:
                depth[position, VALID_STEPS[event] :] = np.nan
        final[:] = values


@pytest.mark.parametrize("family", MODELS)
def test_padded_event_final_volume_is_read_at_its_last_valid_step(tmp_path, family):
    tree = build_tree(tmp_path / "analysis_datatree.zarr")
    _pad(tree)
    receipt = write_receipt(tmp_path, tree)
    result = read_surface_volumes(receipt, tree, family, EXPECTED_EVENTS)
    assert result.event_ids.tolist() == list(EXPECTED_EVENTS)
    assert np.all(np.isfinite(result.final)) and np.all(result.final > 0)


def test_padded_event_with_two_percent_mismatch_at_last_valid_step_still_stops(tmp_path):
    tree = build_tree(tmp_path / "analysis_datatree.zarr")
    _pad(tree, scale=1.02)
    receipt = write_receipt(tmp_path, tree)
    with pytest.raises(ValueError, match="triton_only"):
        read_surface_volumes(receipt, tree, "triton_only", EXPECTED_EVENTS)


def test_padded_event_peak_and_step_ignore_padding(tmp_path):
    tree = build_tree(tmp_path / "analysis_datatree.zarr")
    _pad(tree)
    receipt = write_receipt(tmp_path, tree)
    result = read_surface_volumes(receipt, tree, "triton_loose", EXPECTED_EVENTS)
    # triton_loose planes: e3 (0, 2.0) valid to step 2 -> peak at step 1; e1 (0, .5, 1.5) valid to step 3 -> step 2;
    # e2 (0, .3, .2, .2) -> step 1
    cells = 6 * CELL_AREA_M2
    assert result.peak_step.tolist() == [1, 2, 1]
    assert np.allclose(result.peak, np.array([2.0, 1.5, 0.3]) * cells)


def test_event_without_any_finite_step_stops_naming_it(tmp_path):
    tree = build_tree(tmp_path / "analysis_datatree.zarr")
    root = zarr.open_group(str(tree), mode="r+", use_consolidated=False)
    root["triton_only/triton/timeseries/flood_depth"][TREE_EVENTS.index("e2")] = np.nan
    receipt = write_receipt(tmp_path, tree)
    with pytest.raises(ValueError, match="e2"):
        read_surface_volumes(receipt, tree, "triton_only", EXPECTED_EVENTS)
