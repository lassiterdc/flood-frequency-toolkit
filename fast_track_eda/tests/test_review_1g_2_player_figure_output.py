"""Reviewer probes of the player repair (chunk 1g.2, C42, DR-59, DR-71; migrated at 1g.3, G89 Q1): the HTML and PNG.

The series is built in memory on a grid wider than the PNG's colour-bar strip, with an ascending y so the north-up
flip is exercised. The browser tests drive headless Chromium over a generated page and skip when none is installed.
The canvases are compared with the series' own planes quantized again here, never with the page's decoded payload, so
the delta-and-deflate encoding and its in-page decoder are tested through what the page paints.
"""

import base64
import io
import json
import re

import matplotlib.image
import numpy as np
import pytest

from fast_track_eda import timelapse as tl
from fast_track_eda.tests.test_timelapse import run_page

FAMS = tl.FAMILIES
HEIGHT, WIDTH, N_FRAMES = 12, 520, 9  # wider than MIN_STRIP_WIDTH, so the strip follows the map's width
THRESHOLD = 0.05
HOURS = 8 * 3600.0


def make_series(peaks, n_frames=N_FRAMES, slope=0.12):
    rng = np.random.default_rng(7)
    base = np.linspace(0.0, 3.0, HEIGHT * WIDTH).reshape(HEIGHT, WIDTH) + rng.random((HEIGHT, WIDTH)) * 0.3
    inside = np.ones((HEIGHT, WIDTH), dtype=bool)
    inside[:3, :6] = False
    frames, volumes = {}, {}
    for family in FAMS:
        scale = np.clip(1.0 - slope * abs(np.arange(n_frames) - peaks[family]), 0.0, None)
        planes = np.stack([np.where(base * s < 0.03, 0.0, base * s) for s in scale]).astype(np.float32)
        frames[family], volumes[family] = planes, planes.sum(axis=(1, 2)).astype(np.float64)
    steps = np.arange(n_frames)
    series = tl.EventSeries(
        event_id="synthetic-event",
        steps=steps,
        elapsed_s=steps * HOURS,
        frames=frames,
        volumes=volumes,
        peak_steps={family: tl.peak_step(volumes[family]) for family in FAMS},
        peak_depth={family: frames[family].max(axis=0) for family in FAMS},
        y=np.arange(HEIGHT, dtype=float),  # ascending: the player flips it north up
        digests={},
    )
    return series, inside


PEAKS = {"triton_only": 4, "triton_loose": 5, "tritonswmm": 3}


@pytest.fixture(scope="module")
def built():
    series, inside = make_series(PEAKS)
    return series, inside, tl.render_player(series, inside, threshold=THRESHOLD)


def payload(page):
    raw = re.search(r'-data">(.*?)</script>', page, re.S).group(1).replace("<\\/", "</")
    data = json.loads(raw)
    codes = {family: tl.decode_frames(data["frames"][family], data["height"], data["width"]) for family in FAMS}
    return data, codes


def png_pixels(png):
    return np.rint(matplotlib.image.imread(io.BytesIO(png), format="png") * 255).astype(np.uint8)


def painted(series, inside, family, frame, top):
    """The RGBA bytes a canvas holds at a frame: the series' plane, north up, quantized and through the palette."""
    codes = tl.quantize(series.frames[family][frame][::-1], inside[::-1], threshold=THRESHOLD, top=top)
    return tl.frame_image(codes).reshape(-1)


def test_png_map_is_the_html_frame_at_the_opening_index_at_the_html_scale(built):
    series, inside, out = built
    data, codes = payload(out.html)
    opening = int(series.steps.tolist().index(PEAKS["triton_only"]))
    shown = int(re.search(r'<input type="range"[^>]* value="(\d+)"', out.html).group(1))
    assert shown == int(series.elapsed_s[opening])  # the slider stands at the opening frame's elapsed seconds
    assert opening == data["opening"] == out.opening_index
    pixels = png_pixels(out.png)
    assert pixels.shape[1] == WIDTH  # the strip follows a map wider than MIN_STRIP_WIDTH
    # the PNG's map is the player's own codes through the player's palette (same index, same top of scale)
    assert np.array_equal(pixels[:HEIGHT], tl.frame_image(codes["triton_only"][opening]))
    # and those codes are the quantization of the series' plane at that top, flipped north up
    plane = series.frames["triton_only"][opening][::-1]
    again = tl.quantize(plane, inside[::-1], threshold=THRESHOLD, top=data["top"])
    assert np.array_equal(codes["triton_only"][opening], again)
    # the player's palette is the one the PNG's map is drawn with
    assert data["palette"] == tl.palette()


def test_display_player_publishes_one_bundle_through_ipython(built, monkeypatch):
    series, inside, out = built
    from IPython.core.interactiveshell import InteractiveShell

    shell = InteractiveShell.instance()
    published = []
    monkeypatch.setattr(shell.display_pub, "publish", lambda data, metadata=None, **kw: published.append(data))
    again = tl.display_player(series, inside, threshold=THRESHOLD)
    assert len(published) == 1
    bundle = published[0]
    assert {"text/html", "image/png"} <= set(bundle)
    assert bundle["text/html"] == out.html == again.html
    assert base64.b64decode(bundle["image/png"]) == out.png == again.png


def test_frame_step_and_title_contracts(built):
    series, inside, _ = built
    with pytest.raises(TypeError):
        tl.build_player(series, inside, threshold=THRESHOLD, title="x")  # the title parameter is gone (DR-71)
    page = tl.build_player(series, inside, threshold=THRESHOLD)
    assert 'class="title"' not in page


_GRAB = """
const D=JSON.parse(root.querySelector('script[type="application/json"]').textContent);
const inp=root.querySelector('input'),toggle=root.querySelector('.toggle'),fams=%(fams)s;
const grab=async()=>{await sleep(120);
const o={index:D.elapsed_s.indexOf(+inp.value),clock:root.querySelector('.clock').textContent,px:{}};
for(const f of fams){const c=root.querySelector('canvas[data-family="'+f+'"]');
const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let s='';
for(let i=0;i<d.length;i+=8192)s+=String.fromCharCode.apply(null,d.subarray(i,i+8192));o.px[f]=btoa(s);}return o;};
"""
_DRIVER = (
    _GRAB
    + """
out.steps={};out.steps.open=await grab();
for(const j of root.querySelectorAll('.jump')){j.click();out.steps['jump '+j.dataset.family]=await grab();}
inp.value=inp.max;inp.dispatchEvent(new Event('input'));out.steps.end=await grab();
toggle.click();await sleep(350);out.steps.restarted=await grab();
toggle.click();const held=(await grab()).index;await sleep(1500);out.heldAfterPause=(await grab()).index===held;
toggle.click();await sleep(6000);out.steps.finished=await grab();
const textRect=e=>{const g=document.createRange();g.selectNodeContents(e);const r=g.getBoundingClientRect();
return [r.left,r.right,r.top,r.bottom]};
out.markLabels=root.querySelectorAll('.mark-label').length;
const texts=root.querySelectorAll('.pane > div,.scale span,.scale .caption,.clock,button');
out.texts=[...texts].map(e=>[e.textContent,...textRect(e)]);
"""
)


def canvas(report_step, family):
    return np.frombuffer(base64.b64decode(report_step["px"][family]), np.uint8)


def test_real_browser_canvases_equal_the_series_planes_at_every_index(built, tmp_path):
    series, inside, out = built
    data, _ = payload(out.html)
    seen = run_page(tmp_path, out.html, _DRIVER % {"fams": json.dumps(list(FAMS))}, height=720)
    last = len(series.steps) - 1
    steps = seen["steps"]
    assert steps["open"]["index"] == out.opening_index
    for name, step in steps.items():
        index = step["index"]
        assert step["clock"] == f"{series.elapsed_s[index] / 3600:.1f} h", name
        for family in FAMS:
            assert np.array_equal(canvas(step, family), painted(series, inside, family, index, data["top"])), (
                name,
                family,
            )
    for family in FAMS:  # a jump button lands on that model's peak-volume frame
        assert steps[f"jump {family}"]["index"] == data["peak_index"][family]
    assert steps["end"]["index"] == last
    assert 0 <= steps["restarted"]["index"] < last  # Play at the last frame restarts from the first
    assert seen["heldAfterPause"]
    assert steps["finished"]["index"] == last  # and runs on to the end


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


@pytest.mark.parametrize("coupled_peak", [1, 2, 3, 6])
def test_real_browser_no_text_overprints_other_text_and_none_stands_above_the_bar(tmp_path, coupled_peak):
    series, inside = make_series({**PEAKS, "tritonswmm": coupled_peak})
    out = tl.render_player(series, inside, threshold=THRESHOLD)
    seen = run_page(tmp_path, out.html, _DRIVER % {"fams": json.dumps(list(FAMS))}, height=720)
    assert seen["markLabels"] == 0  # the peaks are told by colour, so no label can meet another text
    boxes = [(text, *box) for text, *box in seen["texts"] if text.strip()]
    assert len(boxes) >= 3 + 3 + 1 + 4  # model labels, colour bar texts, the clock and the four buttons
    for i, first in enumerate(boxes):
        for second in boxes[i + 1 :]:
            assert not _overlap(first[1:], second[1:]), (first[0], second[0])


_MANY = 70  # frames: three payload segments, the last partial; every segment boundary is crossed below
_MANY_PEAKS = {"triton_only": 40, "triton_loose": 20, "tritonswmm": 65}
_SEGMENT_DRIVER = (
    _GRAB
    + """
out.inflatedAtView=window.__inflated;out.opening=await grab();
out.visited=[];
for(const i of [0,1,31,32,33,63,64,69,40,2]){
inp.value=D.elapsed_s[i];inp.dispatchEvent(new Event('input'));out.visited.push(await grab());}
"""
)
_BELOW_FOLD_DRIVER = """
const c=root.querySelector('canvas');
out.inflated=window.__inflated;out.blank=c.getContext('2d').getImageData(0,0,c.width,c.height).data.every(v=>v===0);
out.below=root.getBoundingClientRect().top>window.innerHeight;
"""
_COUNT_INFLATES = (
    "<script>window.__inflated=0;const Real=window.DecompressionStream;"
    "window.DecompressionStream=class extends Real{constructor(f){super(f);window.__inflated++;}};</script>"
)


def test_real_browser_segments_decode_at_first_view_and_every_frame_is_lossless(tmp_path):
    series, inside = make_series(_MANY_PEAKS, n_frames=_MANY, slope=0.02)
    out = tl.render_player(series, inside, threshold=THRESHOLD)
    data, _ = payload(out.html)
    assert len(data["frames"]["triton_only"]) == 3 and data["opening"] == _MANY_PEAKS["triton_only"]
    page_driver = _SEGMENT_DRIVER % {"fams": json.dumps(list(FAMS))}
    seen = run_page(tmp_path, out.html, page_driver, height=720, head=_COUNT_INFLATES)
    assert seen["inflatedAtView"] == len(FAMS)  # seen: only the opening frame's segment of each model
    assert seen["opening"]["index"] == data["opening"]
    for family in FAMS:
        assert np.array_equal(
            canvas(seen["opening"], family), painted(series, inside, family, data["opening"], data["top"])
        )
    for step in seen["visited"]:  # keyframes, their neighbours and the partial last segment, in and out of order
        for family in FAMS:
            assert np.array_equal(canvas(step, family), painted(series, inside, family, step["index"], data["top"])), (
                step["index"],
                family,
            )
    assert [step["index"] for step in seen["visited"]] == [0, 1, 31, 32, 33, 63, 64, 69, 40, 2]


def test_real_browser_a_player_below_the_fold_decodes_and_draws_nothing(tmp_path):
    series, inside = make_series(_MANY_PEAKS, n_frames=_MANY, slope=0.02)
    out = tl.render_player(series, inside, threshold=THRESHOLD)
    head = _COUNT_INFLATES + '<div style="height:3000px"></div>'
    seen = run_page(tmp_path, out.html, _BELOW_FOLD_DRIVER, height=720, head=head)
    assert seen["below"]  # the player is off the screen, so the page has not been seen
    assert seen["inflated"] == 0 and seen["blank"]  # and no frame is decoded or drawn until it is
