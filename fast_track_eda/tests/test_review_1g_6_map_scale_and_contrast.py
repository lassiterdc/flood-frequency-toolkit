"""Reviewer probes of chunk 1g.6 (G96 Q1): equal physical map scale, 14 px text and AA-contrast graph colours.

The study area's raster is 537 y rows by 551 x columns of 3.5 m cells (a map is wider than high). The probes load the
player in headless Chromium on that orientation with synthetic depths and a synthetic forcing, so they need no local data,
and read every number from the browser's own geometry and pixels. They skip when no Chromium is installed.
"""

import numpy as np
import pytest

from fast_track_eda import timelapse as tl
from fast_track_eda.tests.test_timelapse import run_page

ROWS, COLS = 537, 551  # y rows, x columns; dx = dy = 3.5 m
STEP = tl.WEATHER_STEP_S


def _contrast_on_white(colour: str) -> float:
    """WCAG 2.x contrast of ``#rrggbb`` against white, written out here and not borrowed from the builder's test."""
    channels = []
    for byte in bytes.fromhex(colour[1:]):
        c = byte / 255
        channels.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return 1.05 / (luminance + 0.05)


def _page():
    elapsed = np.arange(0, 60 * 3600 + STEP, STEP, dtype=np.float64)
    boundary = tl.BoundarySeries(
        event_id="synthetic", window_start="2000-01-01", window_end="2000-01-03", elapsed_s=elapsed,
        rain_mm_per_hr=np.clip(10 * np.sin(elapsed / 9000), 0, None), waterlevel_m=0.8 * np.sin(elapsed / 20000), digests={},
    )  # fmt: skip
    times = np.linspace(2 * STEP, elapsed[-1], 12) // STEP * STEP
    yy, xx = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    blob = np.exp(-(((yy - 270) / 150) ** 2 + ((xx - 250) / 130) ** 2))
    frames, volumes, peak = {}, {}, {}
    for shift, family in enumerate(tl.FAMILIES):
        frames[family] = np.stack(
            [blob * 2.5 * np.sin(np.pi * (k + 1 + shift) / (len(times) + 2)) for k in range(len(times))]
        ).astype(np.float32)
        volumes[family] = frames[family].sum(axis=(1, 2)).astype(np.float64)
        peak[family] = frames[family].max(axis=0)
    series = tl.EventSeries(
        event_id="synthetic", steps=np.arange(len(times)), elapsed_s=times, frames=frames, volumes=volumes,
        peak_steps={f: int(np.argmax(volumes[f])) for f in tl.FAMILIES}, peak_depth=peak,
        y=np.arange(ROWS, dtype=float)[::-1], digests={},
    )  # fmt: skip
    return tl.render_player(series, np.ones((ROWS, COLS), dtype=bool), threshold=0.05, boundary=boundary)


_DRIVER = """
out.maps=[...root.querySelectorAll('.maps canvas')].map(c=>({rect:rect(c),w:c.width,h:c.height}));
out.root=rect(root);out.clip=[root.scrollWidth-root.clientWidth,document.documentElement.scrollWidth-document.documentElement.clientWidth];
out.font=[...root.querySelectorAll('.readout,button,.clock,.ticks,.pane>div')].map(e=>getComputedStyle(e).fontSize);
out.readout=root.querySelector('.readout').textContent;
const cv=root.querySelector('canvas.boundary'),w=cv.width,h=cv.height,px=cv.getContext('2d').getImageData(0,0,w,h).data;
const ink=(x,y)=>px[(y*w+x)*4+3]>40;out.edge=0;
for(let x=0;x<w;x++){if(ink(x,0)||ink(x,h-1))out.edge++;}for(let y=0;y<h;y++){if(ink(0,y)||ink(w-1,y))out.edge++;}
"""


@pytest.fixture(scope="module")
def output():
    return _page()


@pytest.mark.parametrize("width, height", [(1280, 720), (1920, 1080)])
def test_every_map_shows_one_metre_north_as_wide_as_one_metre_east(output, tmp_path, width, height):
    """The three maps carry the raster 551 wide by 537 high at one equal CSS scale in x and y (dx = dy)."""
    out = run_page(tmp_path, output.html, _DRIVER, width=width, height=height, budget=60000)
    assert len(out["maps"]) == 3
    widths = []
    for m in out["maps"]:
        assert (m["w"], m["h"]) == (COLS, ROWS)  # the real orientation, not the transposed one
        left, right, top, bottom = m["rect"]
        shown_w, shown_h = right - left - 2, bottom - top - 2  # minus the 1 px border on each side
        assert shown_w / COLS == pytest.approx(shown_h / ROWS, rel=0.003), (shown_w, shown_h)
        assert shown_h < shown_w  # wider than high
        widths.append(right - left)
    assert max(widths) - min(widths) <= 1


@pytest.mark.parametrize("width, height", [(1280, 720), (1920, 1080)])
def test_player_text_is_14px_and_the_compact_layout_still_fits(output, tmp_path, width, height):
    out = run_page(tmp_path, output.html, _DRIVER, width=width, height=height, budget=60000)
    assert tl.TEXT_PX == 14 and set(out["font"]) == {"14px"}
    assert out["clip"] == [0, 0] and out["edge"] == 0  # nothing clipped; no graph ink on the canvas edge
    below = out["root"][3] - out["maps"][0]["rect"][3]
    assert below <= 240, below  # the earlier 235 px budget plus the measured cost of 14 px text (G96 Q1)
    assert "DEM datum" in out["readout"]  # the shortened axis label leaves the datum named beside the level


def test_graph_text_colours_meet_aa_contrast_on_white():
    for colour in (tl.RAIN_COLOR, tl.LEVEL_COLOR):
        assert _contrast_on_white(colour) >= 4.5, colour
    assert _contrast_on_white("#6baed6") < 4.5 and _contrast_on_white("#d95f0e") < 4.5  # the measure rejects the old pair
