"""The time-lapse player module on a synthetic three-family series (DR-59, AC-C32-1, G89 Q1)."""

import base64
import glob
import hashlib
import html as htmllib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import zlib

import matplotlib as mpl
import matplotlib.image
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from fast_track_eda import timelapse
from fast_track_eda.raw_tree import array_digest, write_receipt
from fast_track_eda.timelapse import (
    CODE_OUTSIDE,
    CODE_TRANSPARENT,
    FAMILIES,
    FAMILY_COLORS,
    FRAME_STEP,
    KEYFRAME_INTERVAL,
    LEVELS,
    OPENING_FAMILY,
    TEXT_PX,
    WEATHER_STEP_S,
    BoundarySeries,
    build_player,
    decode_frames,
    depth_top,
    dequantize,
    display_player,
    encode_frames,
    frame_image,
    frame_steps,
    opening_index,
    palette,
    peak_step,
    quantize,
    read_boundary_series,
    read_event_series,
    render_player,
)

ANALYSIS_ID = "norfolk_observed_event_v0_3_0"
SHA = "81d02dafd86a"
VERSION = "0.3.0"
EVENT_IDS = ("year.2_event_type.compound_event_id.1", "year.5_event_type.compound_event_id.1")
N_STEPS, HEIGHT, WIDTH = 7, 3, 4
THRESHOLD = 0.05
TEST_FRAME_STEP = 4
# Per family, the surface flood volume profile over the seven steps; the peaks sit at steps 3, 5 and 2.
PROFILES = {
    "triton_only": [0.0, 0.2, 0.6, 1.0, 0.7, 0.3, 0.1],
    "triton_loose": [0.0, 0.1, 0.3, 0.5, 0.8, 1.2, 0.4],
    "tritonswmm": [0.0, 0.4, 1.5, 1.1, 0.9, 0.2, 0.0],
}
PEAKS = {"triton_only": 3, "triton_loose": 5, "tritonswmm": 2}
BASE = 0.2 + 0.1 * np.arange(HEIGHT * WIDTH, dtype=np.float32).reshape(HEIGHT, WIDTH)
INSIDE = np.ones((HEIGHT, WIDTH), dtype=bool)
INSIDE[0, 0] = False  # one cell outside the study area


def depth_planes(family, event):
    scale = 1.0 + 0.5 * event
    return np.stack([PROFILES[family][step] * scale * BASE for step in range(N_STEPS)]).astype(np.float32)


def build_tree(path, *, valid=None, step_s=600):
    """A three-family tree of two events; ``valid`` maps a family to the steps it holds, the rest padded with NaN."""
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    root.attrs.update(analysis_id=ANALYSIS_ID, hhemt_producing_sha=SHA, hhemt_producing_version=VERSION)
    for family in FAMILIES:
        depth = np.stack([depth_planes(family, event) for event in range(len(EVENT_IDS))])
        depth[:, (valid or {}).get(family, N_STEPS) :] = np.nan
        series = root.require_group(f"{family}/triton/timeseries")
        array = series.create_array("flood_depth", shape=depth.shape, dtype="float32", chunks=(1, 2, HEIGHT, WIDTH))
        array[...] = depth
        for name, values in (
            ("elapsed_s", np.arange(N_STEPS, dtype="int64") * step_s),
            ("event_id", np.array(EVENT_IDS)),
            ("y", np.array([207.0, 203.5, 200.0])),  # descending: already north up
        ):
            made = series.create_array(name, shape=values.shape, dtype=values.dtype)
            made[...] = values
        summary = root.require_group(f"{family}/triton/summary")
        peak = summary.create_array("max_flood_depth", shape=(len(EVENT_IDS), HEIGHT, WIDTH), dtype="float32")
        peak[...] = np.nanmax(depth, axis=1)
        ids = summary.create_array("event_id", shape=(len(EVENT_IDS),), dtype=np.array(EVENT_IDS).dtype)
        ids[...] = np.array(EVENT_IDS)
    return path


def make_estate(tmp_path, **tree):
    built = build_tree(tmp_path / "tree" / "analysis_datatree.zarr", **tree)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    validation = tmp_path / "ensemble_validation.md"
    validation.write_text(
        f"role: combined | manifest_sha256: {hashlib.sha256(manifest.read_bytes()).hexdigest()}"
        f" | source: /rivanna/source.zarr | analysis_id: {ANALYSIS_ID}"
        f" | hhemt_producing_sha: {SHA} | hhemt_producing_version: {VERSION}\n",
        encoding="utf-8",
    )
    itemize = tmp_path / "rsync.txt"
    itemize.write_text("", encoding="utf-8")
    receipt = tmp_path / "manifests" / "tree_receipt.json"
    write_receipt("combined", built, manifest, validation, itemize, receipt)
    return {"tree": built, "receipt": receipt}


@pytest.fixture
def estate(tmp_path):
    return make_estate(tmp_path)


@pytest.fixture
def series(estate):
    return read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0], frame_step=TEST_FRAME_STEP)


def decoded_frames(page):
    """The page's payload: the data object and, per family, the codes on (frame, y, x)."""
    data = json.loads(re.search(r'<script type="application/json"[^>]*>(.*?)</script>', page, re.S).group(1))
    codes = {family: decode_frames(data["frames"][family], data["height"], data["width"]) for family in data["frames"]}
    return data, codes


def test_c32_html_three_canvases_range_one_toggle_and_peak_marks(series):
    page = build_player(series, INSIDE, threshold=THRESHOLD)
    assert page.count("<canvas ") == 3
    assert page.count('type="range"') == 1
    assert page.count('class="jump"') == 3
    assert page.count('class="mark"') == 3
    assert page.count('class="toggle"') == 1 and 'class="play"' not in page and 'class="pause"' not in page
    data, _ = decoded_frames(page)
    steps = [int(step) for step in series.steps]
    for family in FAMILIES:
        index = steps.index(PEAKS[family])
        assert data["peak_index"][family] == index
        assert f'data-family="{family}" data-index="{index}"' in page
    assert re.findall(r'<div class="pane"><div>([^<]+)</div>', page) == ["TRITON", "TRITON-loose", "TRITON-SWMM"]
    assert set(re.findall(r'>Peak: ([^<]+)</button>', page)) == {"TRITON", "TRITON-loose", "TRITON-SWMM"}
    # the slider counts the event's true elapsed seconds, not frame numbers
    assert f'min="{int(series.elapsed_s[0])}" max="{int(series.elapsed_s[-1])}" step="{WEATHER_STEP_S}"' in page
    assert "http://" not in page and "https://" not in page and "src=" not in page


def test_c32_frames_round_trip_within_one_step(series):
    page = build_player(series, INSIDE, threshold=THRESHOLD)
    data, codes = decoded_frames(page)
    top = depth_top([series.peak_depth[family] for family in FAMILIES], INSIDE, THRESHOLD)
    assert data["top"] == pytest.approx(top)
    step_size = top / LEVELS
    checked = 0
    for family in FAMILIES:
        for frame, step in enumerate(series.steps):
            truth = depth_planes(family, 0)[step]
            back = dequantize(codes[family][frame], top=top)
            shown = INSIDE & (truth >= THRESHOLD)
            assert np.all(np.abs(back[shown] - np.minimum(truth[shown], top)) <= step_size)
            checked += int(shown.sum())
    assert checked > 0
    assert top < max(depth_planes(family, 0).max() for family in FAMILIES)  # the 99th percentile clips the peak


def test_c32_below_threshold_transparent_outside_mask_grey(series):
    page = build_player(series, INSIDE, threshold=THRESHOLD)
    data, codes = decoded_frames(page)
    for family in FAMILIES:
        for frame, step in enumerate(series.steps):
            truth = depth_planes(family, 0)[step]
            plane = codes[family][frame]
            dry = INSIDE & (truth < THRESHOLD)
            wet = INSIDE & ~dry
            assert np.all(plane[dry] == CODE_TRANSPARENT)
            assert np.all(plane[~INSIDE] == CODE_OUTSIDE)
            assert np.all((plane[wet] >= 1) & (plane[wet] <= LEVELS + 1))
    first = codes["triton_only"][0]  # step 0 is dry everywhere
    assert np.all(first[INSIDE] == CODE_TRANSPARENT)
    assert data["palette"][CODE_TRANSPARENT][3] == 0
    assert data["palette"][CODE_OUTSIDE] == [0x4D, 0x4D, 0x4D, 255]


def test_c32_peak_steps_among_frames(series):
    assert dict(series.peak_steps) == PEAKS
    assert set(PEAKS.values()) <= {int(step) for step in series.steps}
    # the grid from the first step, the last step and the three peaks
    assert {int(step) for step in series.steps} == set(range(0, N_STEPS, TEST_FRAME_STEP)) | {N_STEPS - 1} | set(
        PEAKS.values()
    )
    for family in FAMILIES:
        assert np.array_equal(series.frames[family], depth_planes(family, 0)[list(series.steps)])
    # the peak is of the volume series (the cell-summed depth), at the first of tied steps
    assert peak_step(np.array([1.0, np.nan, 3.0, 3.0, 2.0])) == 2
    with pytest.raises(ValueError, match="finite"):
        peak_step(np.array([np.nan, np.nan]))


def test_g89_default_frames_are_six_minutes_apart_and_keep_peaks_and_the_last_step(tmp_path):
    estate = make_estate(tmp_path, step_s=WEATHER_STEP_S)
    series = read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0])  # the default frame step
    steps = [int(step) for step in series.steps]
    assert steps == sorted({0, 3, 6} | set(PEAKS.values()))  # the 3-step grid, the last step and the peaks
    elapsed = dict(zip(steps, series.elapsed_s.tolist(), strict=True))
    assert elapsed[3] - elapsed[0] == elapsed[6] - elapsed[3] == FRAME_STEP * WEATHER_STEP_S == 360
    assert [int(step) for step in frame_steps(2, 9, 3, [4, 9])] == [2, 4, 5, 8, 9]
    with pytest.raises(ValueError, match="outside the steps"):
        frame_steps(2, 9, 3, [1])


def test_g89_event_ends_at_the_last_step_every_model_holds_and_no_frame_is_padding(tmp_path):
    valid = {"triton_only": 7, "triton_loose": 5, "tritonswmm": 6}  # the two shorter models are NaN-padded
    estate = make_estate(tmp_path, valid=valid, step_s=WEATHER_STEP_S)
    series = read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0])
    last = min(valid.values()) - 1
    assert int(series.steps[-1]) == last  # the actual last valid step is a frame
    for family in FAMILIES:
        assert np.isfinite(series.frames[family]).any(axis=(1, 2)).all()  # no blank frame
    # a peak is found over the valid steps: the loosely coupled model's volume still rises at its last valid step
    assert dict(series.peak_steps) == {"triton_only": 3, "triton_loose": last, "tritonswmm": 2}
    assert [int(step) for step in series.steps] == [0, 2, 3, 4]
    page = build_player(series, INSIDE, threshold=THRESHOLD)
    data, codes = decoded_frames(page)
    assert data["elapsed_s"] == [float(step * WEATHER_STEP_S) for step in series.steps]
    assert all(plane.shape[0] == len(series.steps) for plane in codes.values())


def test_g89_forcing_window_bounds_the_event_and_names_its_own_event(tmp_path):
    estate = make_estate(tmp_path, step_s=WEATHER_STEP_S)
    zeros = np.zeros(5)
    short = BoundarySeries(
        event_id=EVENT_IDS[0],
        window_start="2025-08-31 00:00:00",
        window_end="2025-08-31 00:08:00",
        elapsed_s=np.arange(5) * WEATHER_STEP_S,  # the forcing ends at step 4, before the last valid step 6
        rain_mm_per_hr=zeros,
        waterlevel_m=zeros,
        digests={},
    )
    series = read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0], boundary=short)
    assert int(series.steps[-1]) == 4 and series.elapsed_s[-1] == short.elapsed_s[-1]
    assert max(series.peak_steps.values()) <= 4
    other = BoundarySeries(**{**short.__dict__, "event_id": EVENT_IDS[1]})
    with pytest.raises(ValueError, match="given for the event"):
        read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0], boundary=other)


def test_g89_frames_are_lossless_differences_with_keyframes():
    rng = np.random.default_rng(3)
    frames = [rng.integers(0, 256, size=(5, 7), dtype=np.uint8)]
    for _ in range(69):  # 70 frames: three segments, the last a partial one
        step = frames[-1].copy()
        changed = rng.random(step.shape) < 0.05
        step[changed] = rng.integers(0, 256, size=int(changed.sum()), dtype=np.uint8)  # includes 255 to 0 wraps
        frames.append(step)
    codes = np.stack(frames)
    segments = encode_frames(codes)
    assert len(segments) == -(-len(codes) // KEYFRAME_INTERVAL) == 3
    assert np.array_equal(decode_frames(segments, 5, 7), codes)
    # a segment decodes by itself: its first frame is a keyframe
    assert np.array_equal(decode_frames(segments[2:], 5, 7), codes[2 * KEYFRAME_INTERVAL :])
    # differences make a slowly changing series smaller than the same segments stored whole
    whole = sum(len(zlib.compress(codes[s : s + KEYFRAME_INTERVAL].tobytes(), 6)) for s in range(0, 70, 32))
    assert sum(len(base64.b64decode(segment)) for segment in segments) < whole


def test_g89_oversized_player_is_refused_naming_the_limit(series, monkeypatch):
    assert render_player(series, INSIDE, threshold=THRESHOLD).html  # under the limit it renders
    monkeypatch.setattr(timelapse, "MAX_PLAYER_BYTES", 1000)
    with pytest.raises(ValueError, match="over the 1000 limit"):
        render_player(series, INSIDE, threshold=THRESHOLD)


def test_c32_receipt_failure_refused_before_read(estate, monkeypatch):
    root = zarr.open_group(str(estate["tree"]), mode="r+", use_consolidated=False)
    root.attrs["hhemt_producing_sha"] = "deadbeef0000"

    def forbidden(*args, **kwargs):
        raise AssertionError("an array was read from a tree that fails check_receipt")

    monkeypatch.setattr(timelapse, "_read_family", forbidden)
    monkeypatch.setattr(timelapse, "array_digest", forbidden)
    with pytest.raises(ValueError, match="hhemt_producing_sha"):
        read_event_series(estate["tree"], estate["receipt"], EVENT_IDS[0], frame_step=TEST_FRAME_STEP)


def test_c32_returned_digests_equal_array_digest_of_each_array_read(series, estate):
    assert set(series.digests) >= {f"{family}/triton/timeseries/flood_depth" for family in FAMILIES}
    for path, digest in series.digests.items():
        assert digest == array_digest(estate["tree"], path)


def png_pixels(png):
    """A PNG's RGBA pixels as 8-bit integers."""
    return np.rint(mpl.image.imread(io.BytesIO(png), format="png") * 255).astype(np.uint8)


def test_c42_one_output_html_and_png(series, monkeypatch):
    shown = []
    import IPython.display

    monkeypatch.setattr(IPython.display, "display", lambda *args, **kwargs: shown.append((args, kwargs)))
    output = display_player(series, INSIDE, threshold=THRESHOLD)
    assert len(shown) == 1  # one display_data output, not two
    (bundle,), options = shown[0]
    assert options == {"raw": True}
    assert set(bundle) == {"text/html", "image/png"}
    assert bundle["text/html"] == output.html == build_player(series, INSIDE, threshold=THRESHOLD)
    assert base64.b64decode(bundle["image/png"]) == output.png
    assert output.png.startswith(b"\x89PNG\r\n\x1a\n")


def test_c42_png_is_peak_frame_with_depth_colour_bar(series):
    output = render_player(series, INSIDE, threshold=THRESHOLD)
    pixels = png_pixels(output.png)
    height, width = INSIDE.shape
    assert (
        pixels.shape[1] == max(width, timelapse.MIN_STRIP_WIDTH) and pixels.shape[0] > height
    )  # the map and a strip below it
    data, codes = decoded_frames(output.html)
    peak = [int(step) for step in series.steps].index(PEAKS[OPENING_FAMILY])
    assert np.array_equal(pixels[:height, :width], frame_image(codes[OPENING_FAMILY][peak]))
    strip = pixels[height:]
    assert np.all(strip[..., 3] == 255)  # the strip is opaque
    ramp = np.asarray(palette(), dtype=np.uint8)[1:-1, :3].astype(int)
    row = strip[strip.shape[0] * 3 // 10].astype(int)  # a row through the colour bar
    bar = [x for x in range(strip.shape[1]) if not np.all(row[x, :3] >= 250)]
    assert len(bar) > strip.shape[1] // 2  # the bar spans most of the strip
    left, middle = row[bar[0] + 3, :3], row[bar[len(bar) // 2], :3]
    assert np.abs(left - ramp[0]).max() <= 12  # starts at the threshold's colour
    assert middle.sum() < left.sum()  # and deepens towards the top of scale
    assert np.abs(middle - ramp).sum(axis=1).min() <= 40  # on the player's own ramp


def test_c42_html_colour_bar_coloured_marks_matching_buttons_hour_clock_no_title(series):
    output = render_player(series, INSIDE, threshold=THRESHOLD)
    page = output.html
    data, _ = decoded_frames(page)
    assert 'class="ramp"' in page and "linear-gradient" in page
    assert f'<span data-role="scale-min">{THRESHOLD:g} m</span>' in page
    assert f'<span data-role="scale-max">{data["top"]:.2f} m or deeper</span>' in page
    assert "mark-label" not in page  # no text above the bar: the marks carry their model's colour
    assert len(set(FAMILY_COLORS.values())) == len(FAMILIES)
    for family in FAMILIES:  # a mark and the model's jump button carry the one colour
        colour = FAMILY_COLORS[family]
        assert re.search(rf'class="mark" data-family="{family}"[^>]*style="--c:{colour};', page)
        assert re.search(rf'class="jump" data-family="{family}" style="--c:{colour}">Peak: ', page)
    assert 'class="title"' not in page and not re.search(r"<h[1-6]", page)
    assert "title" not in inspect.signature(build_player).parameters
    script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
    assert "Time" not in script and "Time" not in re.search(r'class="clock">([^<]*)<', page).group(1)
    assert "/3600" in page and 'toFixed(1)+" h"' in page
    assert re.search(r'class="clock">[\d.]+ h<', page)
    assert data["elapsed_s"] == [float(step) * 600 for step in series.steps]


def test_g89_one_text_size_across_css_and_graph(series, forcing):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    output = render_player(series, INSIDE, threshold=THRESHOLD, boundary=boundary)
    page = output.html
    data, _ = decoded_frames(page)
    assert set(re.findall(r"(\d+)px sans-serif", page)) == {str(TEXT_PX)}  # the page's one font declaration
    assert "font-size" not in page and "font:inherit" in page  # buttons take the page's size
    assert data["boundary"]["font"] == TEXT_PX
    assert re.search(r"g\.font=B\.font\+", page)  # the graph's canvas text takes it from the payload


def test_c42_opening_index_equals_range_value_and_png_pixels(series):
    output = render_player(series, INSIDE, threshold=THRESHOLD)
    data, codes = decoded_frames(output.html)
    steps = [int(step) for step in series.steps]
    assert output.opening_index == opening_index(series) == steps.index(PEAKS[OPENING_FAMILY]) != 0
    opening_time = int(series.elapsed_s[output.opening_index])
    assert re.search(r'<input type="range"[^>]* value="(\d+)"', output.html).group(1) == str(opening_time)
    assert data["opening"] == output.opening_index and data["elapsed_s"][data["opening"]] == opening_time
    drawn = png_pixels(output.png)[: INSIDE.shape[0], : INSIDE.shape[1]]
    expected = frame_image(codes[OPENING_FAMILY][output.opening_index])
    assert np.array_equal(drawn, expected)
    # a PNG of another frame or of another top of scale is a different pixel array
    assert not np.array_equal(drawn, frame_image(codes[OPENING_FAMILY][0]))
    frame = series.frames[OPENING_FAMILY][output.opening_index]
    wrong = quantize(frame, INSIDE, threshold=THRESHOLD, top=data["top"] * 2)
    assert not np.array_equal(drawn, frame_image(wrong))


_HARNESS = """
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const uid = input.uid;
const data = {textContent: JSON.stringify(input.data)};
const calls = {cleared: 0, inflated: 0};
const painted = {};
const RealStream = globalThis.DecompressionStream;
globalThis.DecompressionStream = class extends RealStream { constructor(f) { super(f); calls.inflated += 1; } };
const el = () => ({value: 0, textContent: "", dataset: {}, listeners: {},
  addEventListener(t, f) { this.listeners[t] = f; }});
const canvasOf = family => ({getContext: () => ({
  createImageData: (w, h) => ({data: new Uint8ClampedArray(w * h * 4)}),
  putImageData(image) { (painted[family] = painted[family] || []).push(Array.from(image.data)); }})});
const bar = el(), clock = el(), toggle = el();
const jumps = input.families.map(f => Object.assign(el(), {dataset: {family: f}}));
toggle.textContent = "Play";
const canvases = Object.fromEntries(input.families.map(f => [f, canvasOf(f)]));
const root = {
  querySelector(s) {
    if (s === ".bar input") return bar; if (s === ".clock") return clock; if (s === ".toggle") return toggle;
    const m = /data-family="(.*)"/.exec(s); return m ? canvases[m[1]] : null;
  },
  querySelectorAll: () => jumps,
};
globalThis.window = globalThis;
globalThis.document = {getElementById: id => (id === uid ? root : data)};
let observer = null;
globalThis.IntersectionObserver = class { constructor(f) { observer = f; } observe() {} };
let tick = null;
globalThis.setInterval = f => { tick = f; return 1; };
globalThis.clearInterval = () => { calls.cleared += 1; tick = null; };
const settle = () => new Promise(r => setTimeout(r, 60));
const last = f => (painted[f] ? painted[f][painted[f].length - 1] : null);
const shot = () => Object.fromEntries(input.families.map(f => [f, last(f)]));
eval(input.script);
(async () => {
  for (let i = 0; i < 200 && !observer; i++) await new Promise(r => setTimeout(r, 25));
  const out = {observed: observer !== null, inflatedBeforeView: calls.inflated,
    paintedBeforeView: Object.keys(painted).length};
  observer([{isIntersecting: true}]); await settle();
  out.opening = {value: Number(bar.value), clock: clock.textContent, pixels: shot(), inflated: calls.inflated};
  observer([{isIntersecting: true}]); await settle();
  out.inflatedAfterSecondView = calls.inflated;
  toggle.listeners.click(); out.playingLabel = toggle.textContent; out.playing = tick !== null;
  toggle.listeners.click(); out.pausedLabel = toggle.textContent; out.pausedTimer = tick === null;
  bar.value = input.between; bar.listeners.input(); await settle();  // between two frames: the earlier frame is shown
  out.between = {value: Number(bar.value), clock: clock.textContent, pixels: shot()};
  jumps[1].listeners.click(); await settle();
  out.jump = {value: Number(bar.value), pixels: shot()};
  bar.value = input.end; bar.listeners.input(); await settle();
  toggle.listeners.click(); await settle();  // Play at the last frame restarts from the first
  out.restart = {value: Number(bar.value), clock: clock.textContent, pixels: shot(), playing: tick !== null};
  tick(); await settle(); out.afterTick = Number(bar.value);
  for (let i = 0; i < 20 && tick; i++) { tick(); await settle(); }
  out.reachedEnd = Number(bar.value); out.stoppedAtEnd = tick === null; out.endLabel = toggle.textContent;
  toggle.listeners.click(); await settle(); const before = calls.cleared;
  observer([{isIntersecting: true}]); out.stillPlayingInView = tick !== null;
  observer([{isIntersecting: false}]); out.stoppedOutOfView = tick === null && calls.cleared > before;
  out.labelOutOfView = toggle.textContent;
  console.log(JSON.stringify(out));
})();
"""


def expected_pixels(series, family, frame, top):
    """The RGBA bytes the family's canvas holds at a frame, from the series' own depth plane and the palette."""
    codes = quantize(series.frames[family][frame], INSIDE, threshold=THRESHOLD, top=top)
    return frame_image(codes).reshape(-1).tolist()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's script")
def test_c42_script_decodes_at_first_view_and_plays_pauses_and_restarts(series):
    output = render_player(series, INSIDE, threshold=THRESHOLD)
    data, _ = decoded_frames(output.html)
    script = re.search(r"<script>(.*?)</script>", output.html, re.S).group(1)
    uid = re.search(r'<div class="tl" id="([^"]+)"', output.html).group(1)
    elapsed = data["elapsed_s"]
    last = len(series.steps) - 1
    payload = json.dumps(
        {
            "uid": uid,
            "families": list(FAMILIES),
            "data": data,
            "script": script,
            "between": elapsed[1] + WEATHER_STEP_S,
            "end": elapsed[last],
        }
    )
    done = subprocess.run(["node", "-e", _HARNESS], input=payload, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    top = data["top"]
    assert seen["observed"]
    assert seen["inflatedBeforeView"] == 0 and seen["paintedBeforeView"] == 0  # nothing is decoded before it is seen
    opening = output.opening_index
    assert seen["opening"]["value"] == elapsed[opening] and seen["opening"]["clock"].endswith(" h")
    assert not seen["opening"]["clock"].startswith("Time")
    assert seen["opening"]["inflated"] == len(FAMILIES)  # one segment of each model, only when first seen
    assert seen["inflatedAfterSecondView"] == len(FAMILIES)  # a second view decodes nothing again
    for family in FAMILIES:  # the canvases hold the series' own planes: the decode is lossless
        assert seen["opening"]["pixels"][family] == expected_pixels(series, family, opening, top)
    assert seen["playingLabel"] == "Pause" and seen["playing"]  # one button: Play becomes Pause
    assert seen["pausedLabel"] == "Play" and seen["pausedTimer"]
    # the slider stands where it was put, between two frames, and the earlier frame is shown
    assert seen["between"]["value"] == elapsed[1] + WEATHER_STEP_S
    assert seen["between"]["clock"] == f"{elapsed[1] / 3600:.1f} h"
    for family in FAMILIES:
        assert seen["between"]["pixels"][family] == expected_pixels(series, family, 1, top)
    assert seen["jump"]["value"] == elapsed[data["peak_index"][FAMILIES[1]]]
    for family in FAMILIES:
        assert seen["jump"]["pixels"][family] == expected_pixels(series, family, data["peak_index"][FAMILIES[1]], top)
    assert seen["restart"]["value"] == elapsed[0] and seen["restart"]["playing"]  # Play at the end restarts
    assert seen["restart"]["clock"] == f"{elapsed[0] / 3600:.1f} h"
    assert seen["restart"]["pixels"][OPENING_FAMILY] == expected_pixels(series, OPENING_FAMILY, 0, top)
    assert seen["afterTick"] == elapsed[1]
    assert seen["reachedEnd"] == elapsed[last] and seen["stoppedAtEnd"] and seen["endLabel"] == "Play"
    assert seen["stillPlayingInView"] and seen["stoppedOutOfView"] and seen["labelOutOfView"] == "Play"


def test_c42_kit_counts_figure_and_checker_output_kind_figure(series, tmp_path, monkeypatch):
    workspace = os.environ.get("AGENTIC_WORKSPACE")
    if not workspace or not os.path.isdir(os.path.join(workspace, "scripts", "deck")):
        pytest.skip("AGENTIC_WORKSPACE with the deck kit is needed")
    monkeypatch.syspath_prepend(workspace)
    from scripts.deck.check import _embed_cell_outputs, output_kind

    output = render_player(series, INSIDE, threshold=THRESHOLD)
    mixed = {
        "output_type": "display_data",
        "metadata": {},
        "data": {"text/html": [output.html], "image/png": base64.b64encode(output.png).decode("ascii")},
    }
    html_only = {"output_type": "display_data", "metadata": {}, "data": {"text/html": [output.html]}}
    notebook = tmp_path / "nb.ipynb"
    cells = [
        {"cell_type": "code", "id": name, "metadata": {}, "source": "", "outputs": [out], "execution_count": 1}
        for name, out in (("mixed", mixed), ("html-only", html_only))
    ]
    notebook.write_text(
        json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8"
    )
    assert _embed_cell_outputs(notebook, "mixed") == (1, 0)
    assert output_kind(mixed) == "figure"
    assert _embed_cell_outputs(notebook, "html-only") == (0, 0)  # the contrast: the HTML alone counts as nothing


WINDOW_STEPS = int(float(N_STEPS - 1) * 600 // WEATHER_STEP_S)  # the forcing window ends with the last frame, 3600 s


def forcing_values(count):
    steps = np.arange(count, dtype=np.float64)
    return 2.0 + 10.0 * np.sin(steps / 5) ** 2, 0.3 + 0.8 * np.sin(steps / 9)  # mm/h and m


@pytest.fixture
def forcing(tmp_path):
    """A weather file and an event-windows file in the layout the simulations used, for the first synthetic event."""
    start = pd.Timestamp("2025-08-31")
    axis = start + pd.to_timedelta(np.arange(WINDOW_STEPS + 10) * WEATHER_STEP_S, unit="s")
    rain = np.full((1, 1, 2, len(axis)), np.nan)
    level = np.full_like(rain, np.nan)
    rain[0, 0, 0, : WINDOW_STEPS + 1], level[0, 0, 0, : WINDOW_STEPS + 1] = forcing_values(WINDOW_STEPS + 1)
    rain[0, 0, 1, :4], level[0, 0, 1, :4] = 99.0, 9.0  # another event of the same year and type
    dims = ("year", "event_type", "event_id", "timestep")
    dataset = xr.Dataset(
        {"mm_per_hr": (dims, rain), "waterlevel_m": (dims, level)},
        coords={"year": [2], "event_type": ["compound"], "event_id": [1, 2], "timestep": axis},
    )
    weather = tmp_path / "weather.nc"
    dataset.to_netcdf(weather)
    windows = tmp_path / "windows.csv"
    end = start + pd.Timedelta(seconds=WINDOW_STEPS * WEATHER_STEP_S)
    rows = [(2, "compound", 1, "2025-08-31", str(end)), (2, "compound", 2, "2025-08-31", "2025-08-31 00:06:00")]
    pd.DataFrame(rows, columns=["year", "event_type", "event_id", "event_start", "event_end"]).to_csv(
        windows, index=False
    )
    return weather, windows


def test_c42_boundary_reader_returns_the_window_values_and_file_digests(forcing):
    weather, windows = forcing
    boundary = read_boundary_series(weather, windows, EVENT_IDS[0])
    rain, level = forcing_values(WINDOW_STEPS + 1)
    assert np.array_equal(boundary.elapsed_s, np.arange(WINDOW_STEPS + 1) * WEATHER_STEP_S)
    assert np.allclose(boundary.rain_mm_per_hr, rain) and np.allclose(boundary.waterlevel_m, level)
    assert boundary.window_start == "2025-08-31 00:00:00" and boundary.window_end == "2025-08-31 01:00:00"
    assert boundary.digests == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (weather, windows)}
    read_boundary_series(weather, windows, boundary.event_id, expected_digests=boundary.digests)  # accepted
    with pytest.raises(ValueError, match="differs from the recorded"):
        read_boundary_series(weather, windows, boundary.event_id, expected_digests={weather.name: "0" * 64})


def test_c42_boundary_reader_refuses_a_series_that_does_not_fit_its_window(forcing, tmp_path):
    weather, windows = forcing
    with pytest.raises(ValueError, match="expected one window"):
        read_boundary_series(weather, windows, "year.3_event_type.compound_event_id.1")
    with pytest.raises(ValueError, match="year.N_event_type"):
        read_boundary_series(weather, windows, "not-an-event")
    shifted = pd.read_csv(windows)
    shifted.loc[0, "event_end"] = "2025-08-31 00:30:00"  # the file now holds values past the window
    short = tmp_path / "short.csv"
    shifted.to_csv(short, index=False)
    with pytest.raises(ValueError, match="absent after them"):
        read_boundary_series(weather, short, EVENT_IDS[0])
    longer = pd.read_csv(windows)
    longer.loc[0, "event_end"] = "2025-08-31 01:10:00"  # and now values are missing inside it
    long = tmp_path / "long.csv"
    longer.to_csv(long, index=False)
    with pytest.raises(ValueError, match="must be finite"):
        read_boundary_series(weather, long, EVENT_IDS[0])


def test_c42_boundary_row_is_on_the_sliders_true_elapsed_axis(series, forcing):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    output = render_player(series, INSIDE, threshold=THRESHOLD, boundary=boundary)
    data, _ = decoded_frames(output.html)
    graph = data["boundary"]
    first, last = float(series.elapsed_s[0]), float(series.elapsed_s[-1])
    frames = len(series.steps)
    assert last - first == 3600 and frames < 3600 // WEATHER_STEP_S  # frames are not every forcing step
    # a sample stands where the thumb stands at its time: by elapsed seconds, not by frame number
    positions = dict(zip(boundary.elapsed_s.tolist(), graph["x"], strict=False))
    for seconds, position in positions.items():
        assert position == pytest.approx((seconds - first) / (last - first), abs=1e-5)
    # the frames are unevenly spaced here, so a frame's index fraction is not its place on the axis
    assert positions[float(series.elapsed_s[1])] != pytest.approx(1 / (frames - 1), abs=1e-3)
    index = {int(t): k for k, t in enumerate(boundary.elapsed_s)}
    for frame in range(frames):
        k = index[int(series.elapsed_s[frame])]
        assert graph["rain"][k] == pytest.approx(boundary.rain_mm_per_hr[k], abs=1e-3)
        assert graph["level"][k] == pytest.approx(boundary.waterlevel_m[k], abs=1e-3)
    drawn = boundary.elapsed_s <= series.elapsed_s[-1]
    rain, level = boundary.rain_mm_per_hr[drawn], boundary.waterlevel_m[drawn]
    assert graph["rain_axis"][0] == 0 and graph["rain_axis"][1] >= rain.max()
    assert graph["level_axis"][0] <= level.min() and graph["level_axis"][1] >= level.max()
    assert 'class="timeline"' in output.html and 'class="boundary"' in output.html
    assert 'aria-label="rain and sea level"' in output.html and "rain and water level" not in output.html
    opening_time = int(series.elapsed_s[output.opening_index])
    assert re.search(rf'<input type="range"[^>]* value="{opening_time}"', output.html)
    plain = render_player(series, INSIDE, threshold=THRESHOLD)
    assert 'class="boundary"' not in plain.html and plain.png != output.png
    assert png_pixels(output.png).shape[0] > png_pixels(plain.png).shape[0]  # the static form carries the graph


def test_c42_boundary_refuses_another_event_and_frames_off_the_forcing_grid(series, forcing):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    other = EVENT_IDS[1]
    with pytest.raises(ValueError, match="given to the player"):
        render_player(
            series, INSIDE, threshold=THRESHOLD, boundary=boundary.__class__(**{**boundary.__dict__, "event_id": other})
        )
    off_grid = type(series)(**{**series.__dict__, "elapsed_s": series.elapsed_s + 1})
    with pytest.raises(ValueError, match="whole 120 s steps"):
        render_player(off_grid, INSIDE, threshold=THRESHOLD, boundary=boundary)


def test_c42_boundary_samples_after_the_last_frame_are_not_drawn(series, forcing):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    assert boundary.elapsed_s[-1] >= series.elapsed_s[-1]
    longer = BoundarySeries(
        **{
            **boundary.__dict__,
            "elapsed_s": np.append(boundary.elapsed_s, boundary.elapsed_s[-1] + WEATHER_STEP_S),
            "rain_mm_per_hr": np.append(boundary.rain_mm_per_hr, 1.0),
            "waterlevel_m": np.append(boundary.waterlevel_m, 0.0),
        }
    )  # the forcing window runs past the last frame
    graph = decoded_frames(render_player(series, INSIDE, threshold=THRESHOLD, boundary=longer).html)[0]["boundary"]
    assert len(graph["x"]) == int(series.elapsed_s[-1]) // WEATHER_STEP_S + 1 and max(graph["x"]) == 1.0


def _chrome():
    for pattern in (
        "~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell",
        "~/.cache/ms-playwright/chromium-*/*/chrome",
    ):
        found = sorted(glob.glob(os.path.expanduser(pattern)))
        if found:
            return found[-1]
    return shutil.which("chromium") or shutil.which("google-chrome")


# Headless Chromium under virtual time delivers an IntersectionObserver only after a rendered frame, which it does not
# wait for, so the page's first-view decode would race the driver. The stub reports from layout geometry, once, as the
# real observer does at observe(); the observer protocol itself (first view, leaving the view) is run in node above.
_PAGE = """<!doctype html><html><body style='width:%(width)dpx'><script>
window.IntersectionObserver=class{constructor(f){this.f=f}disconnect(){}observe(e){setTimeout(()=>{
const r=e.getBoundingClientRect();
this.f([{isIntersecting:r.bottom>0&&r.top<innerHeight&&r.right>0&&r.left<innerWidth}]);},0);}};</script>
%(head)s%(page)s<pre id="res"></pre><script>
(async()=>{const sleep=ms=>new Promise(r=>setTimeout(r,ms));await sleep(800);const out={};
const root=document.querySelector('.tl');
await sleep(300);
const rect=e=>{const r=e.getBoundingClientRect();return [r.left,r.right,r.top,r.bottom]};
%(driver)s
document.getElementById('res').textContent=JSON.stringify(out);})();</script></body></html>"""


def run_page(tmp_path, page, driver, *, width=1200, height=900, budget=30000, head=""):
    """Load the player in headless Chromium, run ``driver`` (JS filling ``out``) after it settles, return ``out``."""
    executable = _chrome()
    if executable is None:
        pytest.skip("a headless Chromium is needed")
    probe = tmp_path / "probe.html"
    probe.write_text(_PAGE % {"width": width, "head": head, "page": page, "driver": driver}, encoding="utf-8")
    done = subprocess.run(
        [executable, "--no-sandbox", "--disable-gpu", f"--window-size={width + 20},{height}",
         f"--virtual-time-budget={budget}", "--dump-dom", probe.as_uri()],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    found = re.search(r'<pre id="res">(.*?)</pre>', done.stdout, re.S)
    assert found, done.stderr[-500:]
    return json.loads(htmllib.unescape(found.group(1)))


_GRAPH_DRIVER = """
const input=root.querySelector('input'),canvas=root.querySelector('canvas.boundary');
out.rows=[];
for(const frac of [%(fractions)s]){
 input.value=Math.round(frac*(+input.max)/%(step)d)*%(step)d;input.dispatchEvent(new Event('input'));await sleep(50);
 const ir=input.getBoundingClientRect(),cr=canvas.getBoundingClientRect(),w=canvas.width,h=canvas.height;
 const px=canvas.getContext('2d').getImageData(0,0,w,h).data;
 const dark=[];const y=Math.floor(h*0.45);
 for(let x=0;x<w;x++){const o=(y*w+x)*4;if(px[o]<70&&px[o+1]<70&&px[o+2]<70&&px[o+3]>200)dark.push(x);}
 const thumb=ir.left+%(thumb)s/2+((+input.value-(+input.min))/((+input.max)-(+input.min)))*(ir.width-%(thumb)s)-cr.left;
 let rainPx=0,levelPx=0;
 for(let i=0;i<px.length;i+=4){if(px[i]===%(rain)s[0]&&px[i+1]===%(rain)s[1]&&px[i+2]===%(rain)s[2])rainPx++;
  if(px[i]===%(level)s[0]&&px[i+1]===%(level)s[1]&&px[i+2]===%(level)s[2])levelPx++;}
 out.rows.push({index:+input.value,dark,thumb,rainPx,levelPx,canvasLeft:cr.left,barLeft:ir.left,barRight:ir.right,
  canvasW:cr.width,clock:root.querySelector('.clock').textContent});
}
"""


def test_c42_boundary_cursor_stands_at_the_sliders_thumb_in_a_real_browser(series, forcing, tmp_path):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    page = render_player(series, INSIDE, threshold=THRESHOLD, boundary=boundary).html
    fractions = (0, 0.25, 0.5, 1)
    driver = _GRAPH_DRIVER % {
        "fractions": ",".join(map(str, fractions)),
        "thumb": timelapse.THUMB,
        "step": WEATHER_STEP_S,
        "rain": list(bytes.fromhex(timelapse.RAIN_COLOR[1:])),
        "level": list(bytes.fromhex(timelapse.LEVEL_COLOR[1:])),
    }
    rows = run_page(tmp_path, page, driver, height=900)["rows"]
    assert len(rows) == len(fractions)
    for row in rows:
        assert row["rainPx"] > 100 and row["levelPx"] > 20  # both series are drawn in their own colours
        assert row["clock"].endswith(" h") and "Time" not in row["clock"]
        cursor = [x for x in row["dark"]]
        assert cursor, row  # a cursor column is drawn at mid height
        assert min(abs(x + 0.5 - row["thumb"]) for x in cursor) <= 3, (row["index"], row["thumb"], cursor[:5])
    # the plot spans the bar: the graph's margins are the bar's own inset
    assert rows[0]["barLeft"] - rows[0]["canvasLeft"] == pytest.approx(timelapse.GRAPH_MARGIN, abs=1)
    assert rows[0]["canvasLeft"] + rows[0]["canvasW"] - rows[0]["barRight"] == pytest.approx(
        timelapse.GRAPH_MARGIN, abs=1
    )
    assert [row["index"] for row in rows] == sorted(row["index"] for row in rows) and len(
        {r["thumb"] for r in rows}
    ) == 4


_LAYOUT_DRIVER = """
const D=JSON.parse(root.querySelector('script[type="application/json"]').textContent);
const input=root.querySelector('input'),toggle=root.querySelector('.toggle'),clock=root.querySelector('.clock');
const css=e=>getComputedStyle(e);
out.root=rect(root);out.maps=rect(root.querySelector('.maps'));out.scale=rect(root.querySelector('.scale'));
out.canvases=[...root.querySelectorAll('.maps canvas')].map(rect);
out.clock=rect(clock);out.toggle=rect(toggle);out.jumps=[...root.querySelectorAll('.jump')].map(rect);
out.fonts=[...root.querySelectorAll('.pane > div,.scale span,.scale .caption,.clock,button')].map(e=>css(e).fontSize);
out.colours={clock:css(clock).color,toggle:css(toggle).color};
out.marks=[...root.querySelectorAll('.mark')].map(m=>[m.dataset.family,css(m).backgroundColor]);
out.buttons=[...root.querySelectorAll('.jump')].map(b=>[b.dataset.family,css(b).backgroundColor]);
out.labelsAboveBar=root.querySelectorAll('.mark-label').length;
out.aligned=[];
for(const m of root.querySelectorAll('.mark')){
 input.value=D.elapsed_s[+m.dataset.index];input.dispatchEvent(new Event('input'));await sleep(30);
 const ir=input.getBoundingClientRect(),mr=m.getBoundingClientRect();
 const thumb=ir.left+%(thumb)s/2+((+input.value-(+input.min))/((+input.max)-(+input.min)))*(ir.width-%(thumb)s);
 out.aligned.push([m.dataset.family,(mr.left+mr.right)/2-thumb]);}
out.labels=[toggle.textContent];toggle.click();await sleep(50);out.labels.push(toggle.textContent);
toggle.click();await sleep(50);out.labels.push(toggle.textContent);
"""


def test_g89_layout_in_a_real_browser(series, tmp_path):
    page = render_player(series, INSIDE, threshold=THRESHOLD).html
    out = run_page(tmp_path, page, _LAYOUT_DRIVER % {"thumb": timelapse.THUMB})
    left, right, _, _ = out["root"]
    assert out["canvases"][0][0] == pytest.approx(left, abs=2) and out["canvases"][-1][1] == pytest.approx(right, abs=2)
    assert sum(c[1] - c[0] for c in out["canvases"]) > 0.95 * (right - left)  # the maps take the whole width
    assert out["scale"][2] >= out["maps"][3] - 1  # the colour bar is below the maps
    assert out["clock"][1] <= out["toggle"][0] and out["toggle"][0] - out["clock"][1] <= 12  # the clock just left
    controls = (out["clock"][0] + out["jumps"][-1][1]) / 2
    assert controls == pytest.approx((left + right) / 2, abs=3)  # the buttons are centred
    centres = [(c[0] + c[1]) / 2 for c in out["canvases"]]
    assert np.mean(centres) == pytest.approx((left + right) / 2, abs=3)
    assert set(out["fonts"]) == {f"{TEXT_PX}px"}  # one text size across labels, colour bar, clock and buttons
    assert out["colours"] == {"clock": "rgb(0, 0, 0)", "toggle": "rgb(0, 0, 0)"}
    assert out["labelsAboveBar"] == 0
    assert dict(out["marks"]) == dict(out["buttons"]) and len({colour for _, colour in out["marks"]}) == len(FAMILIES)
    for family, offset in out["aligned"]:  # each mark stands where the thumb stands at its frame's time
        assert abs(offset) <= 1.5, (family, offset)
    assert out["labels"] == ["Play", "Pause", "Play"]  # one button, its label following the state


def independent_readout(boundary, seconds):
    """Rain depth (mm) fallen by ``seconds`` and the level (m) at it, by walking the 120 s intervals one by one."""
    depth = 0.0
    for stamp, rate in zip(boundary.elapsed_s.tolist(), boundary.rain_mm_per_hr.tolist(), strict=True):
        depth += rate * min(max(seconds - stamp, 0), WEATHER_STEP_S) / 3600.0  # a value rains for one interval from its stamp
    level = float(boundary.waterlevel_m[boundary.elapsed_s.tolist().index(int(seconds))])
    return depth, level


def test_c42_cumulative_rain_is_rate_times_interval_counted_from_the_window_start():
    # 30, 60 and 120 mm/h for 120 s each fall 1, 2 and 4 mm; the sample at the window's end rains after the window
    boundary = BoundarySeries(
        event_id="e", window_start="", window_end="", digests={}, elapsed_s=np.arange(5) * WEATHER_STEP_S,
        rain_mm_per_hr=np.array([30.0, 60.0, 0.0, 120.0, 90.0]), waterlevel_m=np.zeros(5),
    )  # fmt: skip
    cumulative = timelapse.cumulative_rain_mm(boundary)
    assert cumulative.tolist() == pytest.approx([0.0, 1.0, 3.0, 3.0, 7.0])
    assert cumulative[-1] != pytest.approx(boundary.rain_mm_per_hr.sum())  # not the sum of the intensities
    assert timelapse._readout_text(cumulative[2], 0.846) == ("3.0 mm", "0.85 m")


def test_c42_readouts_match_an_independent_integration_at_every_frame(series, forcing):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    output = render_player(series, INSIDE, threshold=THRESHOLD, boundary=boundary)
    graph = decoded_frames(output.html)[0]["boundary"]
    for seconds in range(0, int(series.elapsed_s[-1]) + 1, WEATHER_STEP_S):  # every slider position, not just frames
        rain, level = timelapse.boundary_readout(graph, seconds)
        expected_rain, expected_level = independent_readout(boundary, seconds)
        assert rain == pytest.approx(expected_rain, abs=2e-3) and level == pytest.approx(expected_level, abs=2e-3)
    opening = float(series.elapsed_s[output.opening_index])
    rain_text, level_text = timelapse._readout_text(*independent_readout(boundary, opening))
    assert f'data-role="cumulative-rain">{rain_text}<' in output.html
    assert f'data-role="sea-level">{level_text}<' in output.html
    assert "Cumulative rainfall" not in render_player(series, INSIDE, threshold=THRESHOLD).html


def test_c42_readouts_count_rain_that_fell_before_the_first_frame(series, forcing):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    late = type(series)(**{**series.__dict__, "elapsed_s": series.elapsed_s + 2 * WEATHER_STEP_S})
    graph = decoded_frames(render_player(late, INSIDE, threshold=THRESHOLD, boundary=boundary).html)[0]["boundary"]
    first = float(late.elapsed_s[0])
    assert first == 2 * WEATHER_STEP_S and graph["first_s"] == first
    rain, _ = timelapse.boundary_readout(graph, first)
    assert rain == pytest.approx(independent_readout(boundary, first)[0], abs=2e-3) and rain > 0.05


_READOUT_DRIVER = """
const input=root.querySelector('input'),toggle=root.querySelector('.toggle');
const texts=()=>[root.querySelector('[data-role="cumulative-rain"]').textContent,
 root.querySelector('[data-role="sea-level"]').textContent];
out.initial={value:+input.value,texts:texts()};
out.steps=[];
const step=async(how,fn)=>{fn();await sleep(60);out.steps.push({how,value:+input.value,texts:texts()});};
for(const v of [%(values)s])await step('drag',()=>{input.value=v;input.dispatchEvent(new Event('input'));});
for(const b of root.querySelectorAll('.jump'))await step('jump',()=>b.click());
toggle.click();await sleep(450);toggle.click();await sleep(60);
out.steps.push({how:'play',value:+input.value,texts:texts()});
const ro=root.querySelector('.readout'),cv=root.querySelector('canvas.boundary'),ir=input.getBoundingClientRect();
out.ro=rect(ro);out.cv=rect(cv);out.bar=[ir.left,ir.right];out.font=getComputedStyle(ro).fontSize;
out.colour=getComputedStyle(ro).color;
"""


def test_c42_readouts_follow_initialization_drag_jumps_and_play_in_a_real_browser(series, forcing, tmp_path):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    output = render_player(series, INSIDE, threshold=THRESHOLD, boundary=boundary)
    values = (0, 1200, 2400, 3600)
    out = run_page(tmp_path, output.html, _READOUT_DRIVER % {"values": ",".join(map(str, values))})
    opening = float(series.elapsed_s[output.opening_index])
    assert out["initial"]["value"] == opening
    assert out["initial"]["texts"] == list(timelapse._readout_text(*independent_readout(boundary, opening)))
    assert [step["how"] for step in out["steps"]] == ["drag"] * 4 + ["jump"] * 3 + ["play"]
    for step in out["steps"]:  # each state's two numbers equal the independent calculation at the thumb's time
        assert step["texts"] == list(timelapse._readout_text(*independent_readout(boundary, step["value"]))), step
    assert out["steps"][0]["texts"][0] == "0.0 mm" and out["steps"][-1]["value"] > 0
    assert len({tuple(step["texts"]) for step in out["steps"]}) >= 4  # the numbers move with the slider
    assert out["ro"][2] >= out["cv"][3] - 1  # below the graph
    assert out["ro"][0] - out["bar"][0] <= 4  # at the lower left, under the bar's own left end
    assert out["font"] == f"{TEXT_PX}px" and out["colour"] == "rgb(0, 0, 0)"


_COMPACT_DRIVER = """
const rects=[...root.querySelectorAll('.pane,.scale,.bar,canvas.boundary,.readout,.controls,button,.clock')].map(rect);
const graph=root.querySelector('canvas.boundary');
const D=JSON.parse(root.querySelector('script[type="application/json"]').textContent);
const m=document.createElement('canvas').getContext('2d');m.font=D.boundary.font+'px sans-serif';
out.root=rect(root);out.maps=rect(root.querySelector('.maps'));out.rects=rects;out.graph=rect(graph);
out.clip=[root.scrollWidth-root.clientWidth,document.documentElement.scrollWidth-document.documentElement.clientWidth];
out.labels=D.boundary.labels.map(t=>m.measureText(t).width);
out.readout=rect(root.querySelector('.readout'));out.controls=rect(root.querySelector('.controls'));
"""


@pytest.mark.parametrize("viewport", [(1280, 720), (1920, 1080)])
def test_g89_compact_player_leaves_the_width_to_the_maps_and_clips_nothing(series, forcing, tmp_path, viewport):
    """The graph, colour bar and rows take little height, so a slide can give the maps the width; nothing clips."""
    width, height = viewport
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    page = render_player(series, INSIDE, threshold=THRESHOLD, boundary=boundary).html
    out = run_page(tmp_path, page, _COMPACT_DRIVER, width=width, height=height)
    left, right, top, bottom = out["root"]
    assert (right - left) == pytest.approx(width, abs=2)
    assert out["clip"] == [0, 0]  # no horizontal overflow of the player or the page
    for rect_ in out["rects"]:  # every row and control lies inside the player
        assert left - 1 <= rect_[0] and rect_[1] <= right + 1 and top - 1 <= rect_[2] and rect_[3] <= bottom + 1
    assert out["graph"][3] - out["graph"][2] == pytest.approx(timelapse.GRAPH_HEIGHT, abs=1)
    plot = timelapse.GRAPH_HEIGHT - timelapse.GRAPH_TOP - timelapse.GRAPH_FOOT
    assert max(out["labels"][:2]) <= plot  # each vertical axis label fits along its axis
    assert out["labels"][2] <= right - left - 2 * timelapse.GRAPH_MARGIN
    assert out["readout"][2] >= out["graph"][3] - 1  # the readouts sit below the graph ...
    assert out["readout"][1] <= out["controls"][0] + 1  # ... at the left of the controls, which they do not touch
    assert out["controls"][2] < out["readout"][3] and out["readout"][2] < out["controls"][3]  # on one row
    below_maps = bottom - out["maps"][3]  # the height the player needs beyond its maps, in px
    assert below_maps <= 240, below_maps  # measured 239.1 at 14 px text (234.0 at 12 px; G96 Q1); earlier layout over 400


def test_g89_narrow_player_stacks_the_readouts_above_the_controls_and_clips_nothing(series, forcing, tmp_path):
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    page = render_player(series, INSIDE, threshold=THRESHOLD, boundary=boundary).html
    out = run_page(tmp_path, page, _COMPACT_DRIVER, width=900, height=800)
    left, right, top, bottom = out["root"]
    assert out["clip"] == [0, 0]
    assert out["readout"][3] <= out["controls"][2] + 1  # no room beside the controls: the readouts sit above them
    assert out["controls"][0] >= left - 1 and out["controls"][1] <= right + 1


def _contrast_on_white(colour: str) -> float:
    """WCAG 2.x contrast ratio of a ``#rrggbb`` colour against white."""
    linear = [c / 255 for c in bytes.fromhex(colour[1:])]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in linear]
    return 1.05 / (0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2] + 0.05)


def test_g96_graph_text_colours_meet_aa_contrast_and_the_datum_stays_visible(series, forcing):
    """The coloured axis labels and tick numbers are text on white: each needs 4.5:1, and the DEM datum stays shown."""
    for colour in (timelapse.RAIN_COLOR, timelapse.LEVEL_COLOR):
        assert _contrast_on_white(colour) > 4.5, colour
    boundary = read_boundary_series(*forcing, EVENT_IDS[0])
    page = render_player(series, INSIDE, threshold=THRESHOLD, boundary=boundary).html
    assert "DEM datum" in page  # the shortened axis label ("Level (m)") leaves the datum in the sea-level readout
    assert 'data-role="sea-level"' in page and TEXT_PX >= 14
