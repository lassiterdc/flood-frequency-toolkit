"""Reviewer probes of the high-cadence player (chunk 1g.3, G89 Q1): event ends, time axis, lossless frames, controls.

Everything is derived here from the series and the page's own numbers, never from a helper the builder wrote for the
same purpose: the codes are rebuilt with an independent decoder, expected pixels come from quantizing the series'
planes again, and every position on the time axis is recomputed from the frames' elapsed seconds. The browser tests
drive headless Chromium over a generated page and skip when none is installed.
"""

import base64
import json
import re
import zlib

import numpy as np
import pytest

from fast_track_eda import timelapse as tl
from fast_track_eda.tests import test_timelapse as tt
from fast_track_eda.tests.test_timelapse import EVENT_IDS, THRESHOLD, make_estate, run_page

HEIGHT, WIDTH = 6, 9
ZERO = tl.WEATHER_STEP_S


def irregular_times(n_grid=70):
    """Six-minute frames from the fourth step on, plus peak frames between grid frames (whole 120 s steps)."""
    begin = 4 * ZERO  # an event that starts late: the slider's axis starts at the first frame, not at zero
    grid = begin + np.arange(n_grid) * 3 * ZERO
    extra = [begin + 5 * 3 * ZERO + ZERO, begin + 40 * 3 * ZERO + 2 * ZERO]
    return np.unique(np.concatenate([grid, extra] if n_grid > 41 else [grid, extra[:1]])).astype(np.float64)


def make_series(times, seed=11):
    """Planes that jump between dry and deep from frame to frame, so the frame differences wrap modulo 256."""
    rng = np.random.default_rng(seed)
    inside = np.ones((HEIGHT, WIDTH), dtype=bool)
    inside[:2, :2] = False
    frames = {
        family: np.stack(
            [np.where(rng.random((HEIGHT, WIDTH)) < 0.5, rng.random((HEIGHT, WIDTH)) * 3.0, 0.0) for _ in times]
        ).astype(np.float32)
        for family in tl.FAMILIES
    }
    volumes = {family: planes.sum(axis=(1, 2)).astype(np.float64) for family, planes in frames.items()}
    last = len(times) - 1
    series = tl.EventSeries(
        event_id="reviewer-event",
        steps=np.arange(len(times)),
        elapsed_s=times,
        frames=frames,
        volumes=volumes,
        peak_steps={"triton_only": 6, "triton_loose": min(41, last), "tritonswmm": last},
        peak_depth={family: planes.max(axis=0) for family, planes in frames.items()},
        y=np.arange(HEIGHT, dtype=float)[::-1],  # descending: already north up, so frames are compared unflipped
        digests={},
    )
    return series, inside


def payload(page):
    raw = re.search(r'<script type="application/json"[^>]*>(.*?)</script>', page, re.S).group(1)
    return json.loads(raw.replace("<\\/", "</"))


def own_decode(segments):
    """Keyframe then modulo-256 differences, written out here and not taken from timelapse.decode_frames."""
    out = []
    for segment in segments:
        delta = np.frombuffer(zlib.decompress(base64.b64decode(segment)), dtype=np.uint8)
        delta = delta.reshape(-1, HEIGHT, WIDTH).astype(np.int64)
        out.append((np.cumsum(delta, axis=0) % 256).astype(np.uint8))
    return np.concatenate(out)


def expected_codes(series, inside, family):
    top = tl.depth_top([series.peak_depth[f] for f in tl.FAMILIES], inside, THRESHOLD)
    return np.stack([tl.quantize(plane, inside, threshold=THRESHOLD, top=top) for plane in series.frames[family]])


def test_cadence_is_inside_the_developers_five_to_ten_minutes():
    assert 5 * 60 <= tl.FRAME_STEP * tl.WEATHER_STEP_S <= 10 * 60


def test_full_resolution_frames_are_lossless_in_every_segment_and_stand_alone_per_segment():
    times = irregular_times()
    series, inside = make_series(times)
    data = payload(tl.render_player(series, inside, threshold=THRESHOLD).html)
    assert (data["width"], data["height"]) == (WIDTH, HEIGHT)  # no spatial reduction
    for family in tl.FAMILIES:
        codes = expected_codes(series, inside, family)
        segments = data["frames"][family]
        assert len(segments) == -(-len(times) // data["keyframe"]) and len(segments) >= 3
        assert np.array_equal(own_decode(segments), codes)
        assert (np.abs(np.diff(codes.astype(int), axis=0)) > 128).any()  # the fixture does wrap differences
        for k in range(len(segments)):  # a segment is decodable with no other segment
            start = k * data["keyframe"]
            assert np.array_equal(own_decode(segments[k : k + 1]), codes[start : start + data["keyframe"]])


def test_slider_marks_and_graph_use_the_actual_elapsed_axis_not_the_frame_index():
    times = irregular_times()
    series, inside = make_series(times)
    first, last = times[0], times[-1]
    stamps = np.arange(first - 2 * ZERO, last + 5 * ZERO + 1, ZERO)  # the forcing window is wider than the frames
    boundary = tl.BoundarySeries(
        event_id=series.event_id,
        window_start="x",
        window_end="y",
        elapsed_s=stamps,
        rain_mm_per_hr=np.linspace(1.0, 5.0, len(stamps)),
        waterlevel_m=np.linspace(0.0, 1.0, len(stamps)),
        digests={},
    )
    html = tl.render_player(series, inside, threshold=THRESHOLD, boundary=boundary).html
    data = payload(html)
    assert data["elapsed_s"] == times.tolist()
    attrs = re.search(r'<input type="range" min="(\d+)" max="(\d+)" step="(\d+)" value="(\d+)"', html).groups()
    assert [int(v) for v in attrs] == [int(first), int(last), ZERO, int(times[series.peak_steps["triton_only"]])]
    span = last - first
    # peak marks sit where the peak's elapsed time stands between the first and last frame
    for family, step in series.peak_steps.items():
        mark = re.search(rf'class="mark" data-family="{family}".*?\* ([0-9.]+)\)"', html).group(1)
        assert float(mark) == pytest.approx((times[step] - first) / span, abs=1e-5)
    gaps = np.diff(times)
    assert gaps.min() < gaps.max()  # the frame index would put these marks elsewhere
    graph = data["boundary"]
    reach = (stamps >= first) & (stamps <= last)
    assert len(graph["x"]) == reach.sum()  # nothing outside the slider's reach is drawn
    assert graph["x"] == pytest.approx(((stamps[reach] - first) / span).tolist(), abs=1e-5)
    for position, name in graph["hour_ticks"]:
        assert position == pytest.approx((float(name) * 3600 - first) / span, abs=1e-5)
        assert 0 <= position <= 1


def test_event_starts_at_the_first_step_every_model_holds_and_every_frame_is_that_steps_own_plane(
    tmp_path, monkeypatch
):
    original = tt.depth_planes

    def planes(family, event):  # the third model holds no value at its first two steps, as a late starter would
        values = original(family, event)
        if family == "tritonswmm":
            values[:2] = np.nan
        return values

    monkeypatch.setattr(tt, "depth_planes", planes)
    estate = make_estate(tmp_path, step_s=ZERO)
    series = tl.read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0])
    assert int(series.steps[0]) == 2  # no frame before every model has a value
    assert int(series.steps[-1]) == tt.N_STEPS - 1
    assert [int(s) for s in series.steps] == sorted({2, 5, 6} | set(series.peak_steps.values()))
    assert series.elapsed_s.tolist() == [int(s) * ZERO for s in series.steps]
    for family in tl.FAMILIES:
        assert np.isfinite(series.frames[family]).any(axis=(1, 2)).all()
        for frame, step in enumerate(series.steps):  # each frame is the plane of its own step, not a neighbour's
            assert np.array_equal(series.frames[family][frame], original(family, 0)[int(step)])


_FINGERPRINT = """
const D=JSON.parse(root.querySelector('script[type="application/json"]').textContent);
const bar=root.querySelector('input'),clock=root.querySelector('.clock'),fams=D.families;
const shot=async()=>{await sleep(150);const o={value:+bar.value,clock:clock.textContent,px:{}};
for(const f of fams){const c=root.querySelector('canvas[data-family="'+f+'"]');
const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let s='';
for(let i=0;i<d.length;i+=8192)s+=String.fromCharCode.apply(null,d.subarray(i,i+8192));o.px[f]=btoa(s);}return o;};
const probes=%(probes)s;out.shots=[];
for(const v of probes){bar.value=v;bar.dispatchEvent(new Event('input'));out.shots.push(await shot());}
"""


def pixels(shot, family):
    return np.frombuffer(base64.b64decode(shot["px"][family]), dtype=np.uint8).reshape(-1, 4)


def test_browser_paints_the_frame_the_elapsed_second_belongs_to_across_segments_and_irregular_gaps(tmp_path):
    times = irregular_times()
    series, inside = make_series(times)
    # on a frame, inside an irregular gap, and at the segment boundaries (frames 31, 32, 33) and the last frame
    probes = [times[0], times[6], times[6] + ZERO, times[7] - ZERO, times[31], times[32], times[33], times[-1]]
    page = tl.render_player(series, inside, threshold=THRESHOLD).html
    out = run_page(tmp_path, page, _FINGERPRINT % {"probes": json.dumps([float(p) for p in probes])})
    palette = np.asarray(tl.palette(), dtype=np.uint8)
    for probe, shot in zip(probes, out["shots"], strict=True):
        frame = max(i for i, t in enumerate(times) if t <= probe)  # the latest frame not after the slider's second
        assert shot["value"] == probe and shot["clock"] == f"{times[frame] / 3600:.1f} h"
        for family in tl.FAMILIES:
            codes = expected_codes(series, inside, family)[frame].reshape(-1)
            assert np.array_equal(pixels(shot, family), palette[codes]), (probe, family)


def test_browser_decodes_nothing_until_the_player_is_in_view(tmp_path):
    times = irregular_times(8)
    series, inside = make_series(times)
    page = tl.render_player(series, inside, threshold=THRESHOLD).html
    driver = """
const painted=f=>{const c=root.querySelector('canvas[data-family="'+f+'"]');
const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;
for(let i=3;i<d.length;i+=4)n+=d[i]?1:0;return n;};
out.painted=['triton_only','triton_loose','tritonswmm'].map(painted);
"""
    below = run_page(tmp_path, page, driver, head='<div style="height:4000px"></div>')
    assert below["painted"] == [0, 0, 0]  # below the fold: no segment was decoded or drawn
    visible = run_page(tmp_path, page, driver)
    assert all(count > 0 for count in visible["painted"])


def test_browser_one_toggle_flips_play_and_pause_and_peak_buttons_jump_to_each_models_peak_second(tmp_path):
    times = irregular_times(30)
    series, inside = make_series(times)
    page = tl.render_player(series, inside, threshold=THRESHOLD).html
    driver = """
const bar=root.querySelector('input'),tg=root.querySelectorAll('.toggle');
out.toggles=tg.length;out.plays=root.querySelectorAll('.play,.pause').length;
const t=tg[0];out.label0=t.textContent;t.click();await sleep(60);out.label1=t.textContent;
await sleep(250);t.click();out.label2=t.textContent;const held=bar.value;await sleep(400);out.held=held===bar.value;
out.jumps={};
for(const b of root.querySelectorAll('.jump')){b.click();await sleep(80);out.jumps[b.dataset.family]=+bar.value;}
"""
    out = run_page(tmp_path, page, driver)
    assert out["toggles"] == 1 and out["plays"] == 0
    assert (out["label0"], out["label1"], out["label2"]) == ("Play", "Pause", "Play") and out["held"]
    assert out["jumps"] == {family: float(times[step]) for family, step in series.peak_steps.items()}
