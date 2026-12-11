"""Reviewer probes of the time-lapse module (chunk 1g.1, DR-32, DR-59)."""

import base64
import dataclasses
import json
import re
import zlib

import numpy as np
import pytest

from fast_track_eda.tests.test_timelapse import EVENT_IDS, INSIDE, THRESHOLD, estate  # noqa: F401, F811
from fast_track_eda.tests.test_timelapse import TEST_FRAME_STEP as FRAME_STEP  # noqa: E402
from fast_track_eda.timelapse import FAMILIES, TIMESERIES, build_player, read_event_series


def _codes(page, family):
    """The family's codes, rebuilt from the payload's segments: a keyframe then modulo-256 differences."""
    data = json.loads(re.search(r'-data">(.*?)</script>', page, re.S).group(1).replace("<\\/", "</"))
    frames = []
    for segment in data["frames"][family]:
        raw = zlib.decompress(base64.b64decode(segment))
        delta = np.frombuffer(raw, dtype=np.uint8).reshape(-1, data["height"], data["width"]).astype(np.int64)
        frames.append((np.cumsum(delta, axis=0) % 256).astype(np.uint8))
    return np.concatenate(frames)


def test_every_array_read_is_digested(estate):
    """DR-32/DR-59: every array the reader opens is digested, y (opened for the orientation) included."""
    series = read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0], frame_step=FRAME_STEP)
    for family in FAMILIES:
        assert f"{family}/{TIMESERIES}/y" in series.digests


@pytest.mark.parametrize("frame_step", [0, -3])
def test_nonpositive_frame_step_is_a_named_value_error(estate, frame_step):
    with pytest.raises(ValueError, match="frame_step"):
        read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0], frame_step=frame_step)


def test_ascending_y_grid_is_drawn_the_same_north_up(estate):
    series = read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0], frame_step=FRAME_STEP)
    reference = _codes(build_player(series, INSIDE, threshold=THRESHOLD), "tritonswmm")
    ascending = dataclasses.replace(
        series,
        y=series.y[::-1],
        frames={family: planes[:, ::-1] for family, planes in series.frames.items()},
        peak_depth={family: plane[::-1] for family, plane in series.peak_depth.items()},
    )
    page = build_player(ascending, INSIDE[::-1], threshold=THRESHOLD)
    assert np.array_equal(_codes(page, "tritonswmm"), reference)
