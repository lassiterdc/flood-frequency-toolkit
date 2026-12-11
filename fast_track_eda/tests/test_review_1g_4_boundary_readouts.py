"""Reviewer probes of the cumulative rain and sea-level readouts (chunk 1g.4) on the real observed-event forcing.

The producer's convention is read from its own code, not from the builder's docstring: the simulations write the
weather series as a SWMM INTENSITY gauge at the modal 120 s step (``swmm_utils``: ``rainfall_units == "mm/hr"`` gives
``INTENSITY``; ``write_swmm_rainfall_dat_files`` writes one date/time/rate row per sample), and SWMM's
``gage_setState`` holds a rate from its time stamp for one interval (``t < endDate``), so a sample rains for 120 s
after its stamp and the last sample of the window rains after the simulation ended. The known values below come from
the six actual notebook-04 events (source files at their recorded sha256) integrated by a loop written here on the raw
netCDF array, with rate x duration (never a bare sum of intensities) and no value invented where there is no sample.
The page check drives headless Chromium over a generated player and skips when none is installed. This probes the
player's page and payload, not a rendered deck; no deck render is claimed.
"""

import dataclasses
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda import timelapse as tl
from fast_track_eda.tests import test_review_1g_3_high_cadence_player as g3
from fast_track_eda.tests.test_timelapse import run_page

DATA = Path(os.path.expanduser("~/data/fft_observed_boundary_inputs"))
WEATHER = DATA / "obs_event_tseries_from_yrs_with_complete_coverage.nc"
WINDOWS = DATA / "event_windows_observed.csv"
SHA = {
    WEATHER.name: "c87a04022954cc9f5078e4666b3ce6975e5c2d314febc04f0bac69ebe09e3536",
    WINDOWS.name: "8d165e6fb924046963cc1dc523c69e8f237d59126bf16adb54747175b41fb704",
}
needs_data = pytest.mark.skipif(
    not (WEATHER.exists() and WINDOWS.exists()), reason="the observed forcing files are local"
)
STEP = tl.WEATHER_STEP_S

# The six named events of notebook 04: (id, samples, rain mm fallen by 6 h, 12 h and 24 h (None where the window is
# shorter), rain mm and level m at the window end, duration h).
SIX = [
    ("year.2_event_type.compound_event_id.1", 1496, (0.381, 0.381, 1.908), 93.688, 0.265, 49.8333),
    ("year.8_event_type.compound_event_id.1", 2174, (4.484, 21.360, 66.551), 217.559, 0.559, 72.4333),
    ("year.9_event_type.compound_event_id.1", 968, (7.050, 33.134, 152.805), 175.101, -0.167, 32.2333),
    ("year.11_event_type.compound_event_id.2", 1315, (6.609, 33.346, 77.562), 79.543, 0.930, 43.8),
    ("year.11_event_type.compound_event_id.3", 1025, (2.359, 5.948, 247.431), 265.322, 0.883, 34.1333),
    ("year.14_event_type.surge_event_id.1", 695, (13.743, 42.529, None), 46.169, 0.505, 23.1333),
]
_ID = re.compile(r"year\.(\d+)_event_type\.(\w+?)_event_id\.(\d+)")


def raw_event(event_id):
    """The event's rain (mm/h) and level (m), one value per 120 s from the window start, read straight from the files."""
    year, kind, number = _ID.match(event_id).groups()
    year, number = int(year), int(number)
    table = pd.read_csv(WINDOWS)
    row = table[(table.year == year) & (table.event_type == kind) & (table.event_id == number)].iloc[0]
    count = int((pd.Timestamp(row.event_end) - pd.Timestamp(row.event_start)).total_seconds() // STEP) + 1
    with xr.open_dataset(WEATHER) as ds:
        picked = ds[["mm_per_hr", "waterlevel_m"]].sel(year=year, event_type=kind, event_id=number)
        return picked.mm_per_hr.values[:count].astype(float), picked.waterlevel_m.values[:count].astype(float)


def fallen_mm(rain, seconds):
    """Rain depth by ``seconds``: each sample falls for one 120 s interval from its stamp, clipped to the elapsed time."""
    return sum(rate * min(max(seconds - k * STEP, 0), STEP) / 3600.0 for k, rate in enumerate(rain))


@needs_data
@pytest.mark.parametrize("event_id, count, early, end_mm, end_m, hours", SIX, ids=[row[0][:16] for row in SIX])
def test_real_event_cumulative_depth_is_rate_times_interval_under_the_producers_convention(
    event_id, count, early, end_mm, end_m, hours
):
    boundary = tl.read_boundary_series(WEATHER, WINDOWS, event_id, expected_digests=SHA)
    assert len(boundary.elapsed_s) == count and boundary.elapsed_s[-1] / 3600 == pytest.approx(hours, abs=1e-3)
    cumulative = tl.cumulative_rain_mm(boundary)
    assert cumulative[0] == 0.0 and np.all(np.diff(cumulative) >= 0)  # nothing has fallen at the start; never decreases
    rain, level = raw_event(event_id)
    assert np.array_equal(boundary.rain_mm_per_hr, rain) and np.array_equal(boundary.waterlevel_m, level)
    for k in np.linspace(0, count - 1, 40).astype(int):  # across the event, against the loop on the raw array
        assert cumulative[k] == pytest.approx(fallen_mm(rain, k * STEP), abs=1e-6), k
    assert cumulative[-1] == pytest.approx(end_mm, abs=2e-3) and boundary.waterlevel_m[-1] == pytest.approx(end_m, abs=6e-4)
    for hour, known in zip((6, 12, 24), early, strict=True):
        if known is not None:
            assert cumulative[hour * 3600 // STEP] == pytest.approx(known, abs=2e-3), hour
    # the last sample's own interval lies after the window, so the total leaves it out
    assert cumulative[-1] == pytest.approx((rain.sum() - rain[-1]) * STEP / 3600, abs=1e-6)


@needs_data
def test_a_sample_adds_its_own_rain_after_its_stamp_not_at_it():
    """Pins the left hold: the depth at a stamp does not yet hold that sample's own rain (a right-hold or
    include-the-step convention would put it there and differ by up to the heaviest interval)."""
    boundary = tl.read_boundary_series(WEATHER, WINDOWS, SIX[1][0], expected_digests=SHA)
    cumulative = tl.cumulative_rain_mm(boundary)
    wet = int(np.argmax(boundary.rain_mm_per_hr))  # the heaviest sample of the nor'easter
    own = boundary.rain_mm_per_hr[wet] * STEP / 3600
    assert own > 0.5 and cumulative[wet + 1] - cumulative[wet] == pytest.approx(own)


_DRIVER = """
const input=root.querySelector('input'),toggle=root.querySelector('.toggle');
const texts=()=>[root.querySelector('[data-role="cumulative-rain"]').textContent,
 root.querySelector('[data-role="sea-level"]').textContent];
out.initial={value:+input.value,texts:texts(),min:+input.min,max:+input.max};
out.steps=[];
const step=async(how,fn)=>{fn();await sleep(60);out.steps.push({how,value:+input.value,texts:texts()});};
for(const v of [%(values)s])await step('drag',()=>{input.value=v;input.dispatchEvent(new Event('input'));});
for(const b of root.querySelectorAll('.jump'))await step('jump',()=>b.click());
toggle.click();await sleep(300);toggle.click();await sleep(60);
out.steps.push({how:'play',value:+input.value,texts:texts()});
"""


def _numbers(state):
    return [float(text.split()[0]) for text in state["texts"]]


@needs_data
def test_browser_readouts_on_the_real_isabel_forcing_follow_every_interaction(tmp_path):
    event_id, _, early, end_mm, end_m, _ = SIX[0]
    boundary = tl.read_boundary_series(WEATHER, WINDOWS, event_id, expected_digests=SHA)
    end_s = int(boundary.elapsed_s[-1])
    times = np.unique(np.concatenate([np.arange(0, end_s, 3 * STEP), [end_s - STEP, end_s]])).astype(np.float64)
    assert times[-1] == end_s and np.diff(times).max() <= 360  # six-minute frames and the last valid frame
    series, inside = g3.make_series(times)  # synthetic frames on the real event's own time axis
    series = dataclasses.replace(series, event_id=event_id)
    output = tl.render_player(series, inside, threshold=g3.THRESHOLD, boundary=boundary)
    rain, level = raw_event(event_id)
    drags = (0, 6 * 3600, 12 * 3600, 24 * 3600, 36000 + 360, end_s)
    out = run_page(tmp_path, output.html, _DRIVER % {"values": ",".join(map(str, drags))}, budget=60000)
    assert out["initial"]["min"] == 0 and out["initial"]["max"] == end_s  # the slider spans the event, no padding
    assert [s["how"] for s in out["steps"]] == ["drag"] * len(drags) + ["jump"] * 3 + ["play"]
    for state in [out["initial"], *out["steps"]]:  # every state's two numbers equal the independent calculation
        shown_mm, shown_m = _numbers(state)
        assert state["texts"][0].endswith(" mm") and state["texts"][1].endswith(" m")
        assert shown_mm == pytest.approx(fallen_mm(rain, state["value"]), abs=0.06), state
        assert shown_m == pytest.approx(float(level[int(state["value"]) // STEP]), abs=0.006), state
    by_drag = {s["value"]: s for s in out["steps"] if s["how"] == "drag"}
    assert by_drag[0]["texts"] == ["0.0 mm", f"{level[0]:.2f} m"]
    assert _numbers(by_drag[6 * 3600])[0] == pytest.approx(early[0], abs=0.06)
    assert _numbers(by_drag[24 * 3600])[0] == pytest.approx(early[2], abs=0.06)
    assert _numbers(by_drag[end_s]) == [pytest.approx(end_mm, abs=0.06), pytest.approx(end_m, abs=0.006)]
    assert len({tuple(s["texts"]) for s in out["steps"]}) >= 6  # the numbers move with the slider and the jumps
