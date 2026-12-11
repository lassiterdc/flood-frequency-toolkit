"""Reviewer probes of the compact player layout (chunk 1g.5, G89 Q1) in headless Chromium on real-sized maps.

The builder's layout test uses a 4 x 3 cell toy map. Here the three canvases carry the real 551 x 537 raster of the
study area (smooth synthetic depths) on the real Isabel event's own time axis (six-minute-class frames, first valid step
to the last valid step), at the viewports the deck is checked at (1280 x 720, 1920 x 1080) and narrower ones.
Everything is read from the browser's own geometry and canvas pixels, and from the PNG's pixels, never from the layout
constants: the graph's plot frame is found as the opaque fill of the canvas, the slider's ends from the range
input's rect. The browser tests skip when no Chromium is installed. This probes the player page and its PNG, not a
rendered deck.
"""

import io
import os
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest

from fast_track_eda import timelapse as tl
from fast_track_eda.tests.test_timelapse import run_page

DATA = Path(os.path.expanduser("~/data/fft_observed_boundary_inputs"))
WEATHER = DATA / "obs_event_tseries_from_yrs_with_complete_coverage.nc"
WINDOWS = DATA / "event_windows_observed.csv"
SHA = {
    WEATHER.name: "c87a04022954cc9f5078e4666b3ce6975e5c2d314febc04f0bac69ebe09e3536",
    WINDOWS.name: "8d165e6fb924046963cc1dc523c69e8f237d59126bf16adb54747175b41fb704",
}
needs_data = pytest.mark.skipif(not (WEATHER.exists() and WINDOWS.exists()), reason="the observed forcing files are local")
ISABEL = "year.2_event_type.compound_event_id.1"
ROWS, COLS = 537, 551  # the study area's raster: 537 y rows by 551 x columns (3.5 m cells), so a map is wider than high
STEP = tl.WEATHER_STEP_S
LEGEND_PX = 120  # the PNG's colour bar strip, 1.2 in at 100 dpi


@pytest.fixture(scope="module")
def isabel_output():
    boundary = tl.read_boundary_series(WEATHER, WINDOWS, ISABEL, expected_digests=SHA)
    end = int(boundary.elapsed_s[-1])
    first = 2 * STEP  # the first valid step of the real event
    times = np.unique(np.concatenate([np.linspace(first, end, 14) // STEP * STEP, [first, end]])).astype(np.float64)
    yy, xx = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    blob = np.exp(-(((yy - 270) / 150) ** 2 + ((xx - 250) / 130) ** 2))
    frames, volumes, peak_depth = {}, {}, {}
    for shift, family in enumerate(tl.FAMILIES):
        frames[family] = np.stack(
            [blob * 2.5 * np.sin(np.pi * (k + 1 + shift) / (len(times) + 2)) for k in range(len(times))]
        ).astype(np.float32)
        volumes[family] = frames[family].sum(axis=(1, 2)).astype(np.float64)
        peak_depth[family] = frames[family].max(axis=0)
    series = tl.EventSeries(
        event_id=ISABEL, steps=np.arange(len(times)), elapsed_s=times, frames=frames, volumes=volumes,
        peak_steps={f: int(np.argmax(volumes[f])) for f in tl.FAMILIES}, peak_depth=peak_depth,
        y=np.arange(ROWS, dtype=float)[::-1], digests={},
    )  # fmt: skip
    output = tl.render_player(series, np.ones((ROWS, COLS), dtype=bool), threshold=0.05, boundary=boundary)
    return output, times, boundary


_DRIVER = """
const bar=root.querySelector('.bar input'),cv=root.querySelector('canvas.boundary'),ctx=cv.getContext('2d');
const all=sel=>[...root.querySelectorAll(sel)].map(rect);
out.root=rect(root);out.bar=rect(bar);out.canvas=rect(cv);out.maps=all('.maps canvas');out.scale=rect(root.querySelector('.scale'));
out.controls=rect(root.querySelector('.controls'));out.buttons=all('button');out.clock=rect(root.querySelector('.clock'));
out.readout=rect(root.querySelector('.readout'));out.lines=all('.readout>span');
out.clip=[root.scrollWidth-root.clientWidth,document.documentElement.scrollWidth-document.documentElement.clientWidth];
out.font=[...root.querySelectorAll('.readout,button,.clock,.ticks,.pane>div')].map(e=>getComputedStyle(e).fontSize);
out.size=[cv.width,cv.height,cv.clientWidth,cv.clientHeight];
const px=ctx.getImageData(0,0,cv.width,cv.height).data,w=cv.width,h=cv.height;
const at=(x,y)=>{const o=(y*w+x)*4;return [px[o],px[o+1],px[o+2],px[o+3]];};
const row=Math.floor(h*0.5);let left=-1,right=-1,run=0,best=0;
for(let x=0;x<=w;x++){if(x<w&&at(x,row)[3]>200)run++;else{if(run>best){best=run;left=x-run;right=x-1;}run=0;}}
out.plot=[left,right];  // the plot's opaque white fill: the longest opaque run of the middle row
const ink=(x,y)=>at(x,y)[3]>40;
out.edgeInk={top:0,bottom:0,left:0,right:0};
for(let x=0;x<w;x++){if(ink(x,0))out.edgeInk.top++;if(ink(x,h-1))out.edgeInk.bottom++;}
for(let y=0;y<h;y++){if(ink(0,y))out.edgeInk.left++;if(ink(w-1,y))out.edgeInk.right++;}
out.cursor=[];
for(const v of [%(lo)d,%(mid)d,%(hi)d]){bar.value=v;bar.dispatchEvent(new Event('input'));await sleep(80);
 const d=ctx.getImageData(0,Math.floor(h*0.5),w,1).data;const cx=[];
 for(let x=0;x<w;x++){const o=x*4;if(d[o]<60&&d[o+1]<60&&d[o+2]<60&&d[o+3]>200)cx.push(x);}
 const b=bar.getBoundingClientRect(),cr=cv.getBoundingClientRect();
 const thumb=b.left+%(thumb)d/2+((v-(+bar.min))/((+bar.max)-(+bar.min)))*(b.width-%(thumb)d)-cr.left;
 out.cursor.push({v,thumb,cx,clock:root.querySelector('.clock').textContent,
  texts:[root.querySelector('[data-role="cumulative-rain"]').textContent,root.querySelector('[data-role="sea-level"]').textContent]});}
"""


def probe(tmp_path, isabel_output, width, height):
    output, times, _ = isabel_output
    driver = _DRIVER % {
        "lo": int(times[0]), "mid": int(times[len(times) // 2]), "hi": int(times[-1]), "thumb": tl.THUMB,
    }  # fmt: skip
    return run_page(tmp_path, output.html, driver, width=width, height=height, budget=60000)


@needs_data
@pytest.mark.parametrize("width, height", [(1280, 720), (1920, 1080), (1100, 800), (900, 800), (600, 800)])
def test_compact_player_geometry_on_real_sized_maps(isabel_output, tmp_path, width, height):
    out = probe(tmp_path, isabel_output, width, height)
    left, right, top, bottom = out["root"]
    assert right - left == pytest.approx(width, abs=2) and out["clip"] == [0, 0]

    def inside(r):
        return left - 1 <= r[0] and r[1] <= right + 1 and top - 1 <= r[2] and r[3] <= bottom + 1

    for name in ("bar", "canvas", "scale", "controls", "readout", "clock"):
        assert inside(out[name]), (name, out[name], out["root"])
    for rect in out["maps"] + out["buttons"] + out["lines"]:
        assert inside(rect), rect
    # three maps side by side across the full width, equal, at the raster's aspect (border-box: no 2 px overflow)
    widths = [r[1] - r[0] for r in out["maps"]]
    assert max(widths) - min(widths) <= 1 and sum(widths) >= width - 2 * 12 - 4
    assert out["maps"][0][1] <= out["maps"][1][0] + 1 and out["maps"][1][1] <= out["maps"][2][0] + 1
    for r in out["maps"]:
        assert (r[3] - r[2]) / (r[1] - r[0]) == pytest.approx(ROWS / COLS, abs=0.01)
    assert set(out["font"]) == {f"{tl.TEXT_PX}px"}  # one text size
    # the controls stay on one row; the clock sits left of the buttons
    tops = [r[2] for r in out["buttons"]]
    assert max(tops) - min(tops) <= 2, out["buttons"]
    assert out["clock"][1] <= out["buttons"][0][0] + 1
    # the graph canvas is the slider's width plus the side margins, and its plot frame spans the slider's thumb centres
    assert out["canvas"][0] == pytest.approx(out["bar"][0] - tl.GRAPH_MARGIN, abs=1)
    assert out["canvas"][1] == pytest.approx(out["bar"][1] + tl.GRAPH_MARGIN, abs=1)
    scale = out["size"][0] / out["size"][2]
    frame_left, frame_right = (x / scale for x in out["plot"])
    assert frame_left == pytest.approx(out["bar"][0] + tl.THUMB / 2 - out["canvas"][0], abs=1.5)
    assert frame_right == pytest.approx(out["bar"][1] - tl.THUMB / 2 - out["canvas"][0], abs=1.5)
    # the cursor stands at the thumb at the first frame, in the middle and at the last frame
    for state in out["cursor"]:
        assert state["cx"], state
        assert np.mean(state["cx"]) / scale == pytest.approx(state["thumb"], abs=2.5), state
    # readouts lie below the graph and at its lower left, under the slider's own left end
    assert out["readout"][2] >= out["canvas"][3] - 1
    assert all(abs(line[0] - out["bar"][0]) <= 4 for line in out["lines"][:1])  # the text starts under the bar's left end
    if width >= 1100:  # beside the controls (the container query stacks them below 1100 px), one row, not touching
        assert out["readout"][1] <= out["controls"][0] + 1
        assert out["controls"][2] < out["readout"][3] and out["readout"][2] < out["controls"][3]
    else:  # stacked above the controls
        assert out["readout"][3] <= out["controls"][2] + 1
    if width >= 1100:  # the stacked narrow form is one readout row taller by design
        assert bottom - out["maps"][0][3] <= 240  # measured 239.1 at 14 px text (G96 Q1)


@needs_data
@pytest.mark.parametrize("width, height", [(1280, 720), (1920, 1080), (600, 800)])
def test_page_graph_text_is_not_cut_at_the_canvas_edges(isabel_output, tmp_path, width, height):
    """A glyph touching the first or last row or column of the canvas is cut: the top ticks and axis label must clear."""
    out = probe(tmp_path, isabel_output, width, height)
    assert out["edgeInk"] == {"top": 0, "bottom": 0, "left": 0, "right": 0}, out["edgeInk"]


@needs_data
def test_cursor_clock_and_readouts_agree_through_the_compact_layout(isabel_output, tmp_path):
    out = probe(tmp_path, isabel_output, 1280, 720)
    _, times, boundary = isabel_output
    cumulative = tl.cumulative_rain_mm(boundary)
    assert out["cursor"][0]["v"] == times[0] and out["cursor"][-1]["v"] == times[-1]  # the event's own bounds
    for state in out["cursor"]:
        k = int(round((state["v"] - boundary.elapsed_s[0]) / STEP))
        shown_mm, shown_m = (float(text.split()[0]) for text in state["texts"])
        assert shown_mm == pytest.approx(cumulative[k], abs=0.051) and shown_m == pytest.approx(boundary.waterlevel_m[k], abs=0.006)
        assert state["texts"][0].endswith(" mm") and state["texts"][1].endswith(" m")
        assert float(state["clock"].split()[0]) == pytest.approx(times[times <= state["v"]].max() / 3600, abs=0.05)


@needs_data
def test_png_form_is_not_clipped_and_has_the_compact_strips(isabel_output):
    output, _, _ = isabel_output
    image = mpimg.imread(io.BytesIO(output.png))
    assert image.shape[0] == ROWS + LEGEND_PX + tl.GRAPH_HEIGHT  # map, colour bar strip, graph strip
    assert image.shape[1] == max(COLS, tl.MIN_STRIP_WIDTH)

    def ink(block):
        return block[..., :3].min(axis=-1) < 0.9

    for name, block in (
        ("legend", ink(image[ROWS : ROWS + LEGEND_PX])),
        ("graph", ink(image[ROWS + LEGEND_PX :])),
    ):
        assert not block[0].any() and not block[-1].any(), f"{name} strip is cut at an edge"
        assert not block[:, 0].any() and not block[:, -1].any(), f"{name} strip is cut at a side"
