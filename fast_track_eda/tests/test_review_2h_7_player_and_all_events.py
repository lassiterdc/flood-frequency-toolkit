"""Independent review of chunk 2h.7: the four-map attribution player, its zero-fraction rule and its checker.

The checker must refuse a player in which a zero-fraction (or no-value) cell carries a bin colour in ANY frame, not only
in the opening and role-peak frames, and must pin the order of the two colour bars. Each refusal is a mutation of an
honest player that the checker accepts first.
"""

import json
import re
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from fast_track_eda import timelapse as tl
from fast_track_eda.attribution import fractions
from fast_track_eda.notebook_check import _check_attribution_player
from fast_track_eda.products import ATTRIBUTION_EVENT_LABELS

from .test_attribution_timelapse import EVENT, _cell, _make_inputs

PAYLOAD = re.compile(r'(<script type="application/json"[^>]*>)(.*?)(</script>)')
GRID_SHAPE = (2, 4)  # the fixture's (y, x) grid


@pytest.fixture
def rendered(tmp_path):
    other = tuple(ATTRIBUTION_EVENT_LABELS)[1]
    receipts, bundles, area, _, boundary = _make_inputs(tmp_path, (EVENT, other))
    reader = tl.AttributionReader(receipts, bundles, area)
    series = reader.read(EVENT, boundary=boundary)
    player = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT])
    _check_attribution_player(_cell(player), EVENT, reader, boundary, 3)  # the honest player passes
    return reader, boundary, series, player


def _check(player, reader, boundary):
    _check_attribution_player(_cell(player), EVENT, reader, boundary, 3)


def _with_payload(player, mutate):
    match = PAYLOAD.search(player.html)
    payload = json.loads(match.group(2))
    mutate(payload)
    html = player.html[: match.start(2)] + json.dumps(payload) + player.html[match.end(2):]
    return replace(player, html=html)


def _positions(series):
    steps = [int(step) for step in series.steps]
    return steps, {steps.index(int(step)) for step in series.peak_steps.values()}


def _recolour(player, name, at, code):
    """The player with one gray (zero or no-value) cell of frame ``at`` of map ``name`` drawn in bin colour ``code``."""

    def mutate(payload):
        frames = tl.decode_frames(payload["frames"][name], *GRID_SHAPE).copy()
        gray = np.argwhere(frames[at] == tl.ZERO_CODE)
        assert len(gray), "the frame has a gray cell to colour"
        frames[at][tuple(gray[0])] = code
        payload["frames"][name] = tl.encode_frames(frames)

    return _with_payload(player, mutate)


@pytest.mark.parametrize("name", tl.ATTRIBUTION_COMPONENTS)
def test_checker_refuses_a_gray_cell_drawn_in_a_bin_colour_in_any_frame(rendered, name):
    reader, boundary, series, player = rendered
    steps, peaks = _positions(series)
    with_gray = [i for i in range(len(steps)) if (series.frames[name][i] == tl.ZERO_CODE).any()]
    assert any(i not in peaks for i in with_gray), "the fixture has a gray cell in a frame that is no role's peak"
    for at in with_gray:  # the role-peak frames the checker recomputes, and the frames it does not
        with pytest.raises(ValueError):
            _check(_recolour(player, name, at, 1), reader, boundary)


def test_checker_refuses_a_payload_zero_colour_that_differs_from_the_swatch(rendered):
    reader, boundary, _, player = rendered

    def mutate(payload):
        payload["palette"][tl.ZERO_CODE] = [200, 200, 200, 255]

    with pytest.raises(ValueError):
        _check(_with_payload(player, mutate), reader, boundary)


def test_checker_refuses_the_two_colour_bars_in_the_wrong_order(rendered):
    reader, boundary, _, player = rendered
    html = player.html
    depth = re.search(r'<div class="scale"><span class="caption">Flood depth \(m\)</span>.*?</div></div>', html, re.S)
    fraction = re.search(r'<div class="scale"><span class="caption">Fraction[^<]*</span>.*?fraction-ticks.*?</div></div>', html, re.S)
    assert depth and fraction and depth.end() <= fraction.start()
    swapped = html[: depth.start()] + fraction.group(0) + html[depth.end(): fraction.start()] + depth.group(0) + html[fraction.end():]
    assert swapped != html
    with pytest.raises(ValueError):
        _check(replace(player, html=swapped), reader, boundary)


def test_checker_refuses_the_old_three_map_player(rendered):
    reader, boundary, _, player = rendered
    html = re.sub(r'<div class="pane"><div>Combined depth</div><canvas data-family="depth"[^>]*></canvas></div>', "", player.html)
    assert html != player.html
    with pytest.raises(ValueError):
        _check(replace(player, html=html), reader, boundary)


def test_checker_refuses_a_png_whose_zero_swatch_is_another_gray(rendered):
    reader, boundary, _, player = rendered
    pixels = np.asarray(Image.open(BytesIO(player.png)).convert("RGBA")).copy()
    strip, _ = tl.attribution_png_layout(GRID_SHAPE[1])
    zero = np.asarray(tl.fraction_palette()[tl.ZERO_CODE], dtype=np.uint8)
    top = 46 + GRID_SHAPE[0]
    region = pixels[top: top + tl.ATTRIBUTION_LEGEND_PX, strip // 4:]
    region[(region == zero).all(axis=2)] = [200, 200, 200, 255]
    with BytesIO() as out:
        Image.fromarray(pixels).save(out, format="PNG")
        with pytest.raises(ValueError):
            _check(replace(player, png=out.getvalue()), reader, boundary)


def test_every_frame_draws_exactly_the_zero_and_no_value_cells_in_the_swatch_gray(rendered):
    """Recomputed from the raw role depths of each frame, independent of the reader's own code path."""
    reader, _, series, _ = rendered
    events, _ = reader._aligned_inventory(EVENT)
    domain = np.asarray(reader.domain)
    for at, step in enumerate(series.steps):
        c, p, k = (np.asarray(reader.depths[role][events[role], int(step)], dtype=np.float64) for role in tl.ATTRIBUTION_ROLES)
        eligible = np.isfinite(c) & np.isfinite(p) & np.isfinite(k) & (c >= tl.ATTRIBUTION_THRESHOLD) & domain
        with np.errstate(all="ignore"):
            shares = {"pluvial": p / c, "coastal": k / c, "compound": (c - np.maximum(p, k)) / c}
        for name, share in shares.items():
            gray = series.frames[name][at] == tl.ZERO_CODE
            assert np.array_equal(gray & domain, domain & ~(eligible & (share != 0))), (name, int(step))
            assert (series.frames[name][at][~domain] == 7).all()


def test_exact_and_negative_zero_fractions_are_gray_and_any_nonzero_fraction_has_a_bin_colour():
    c = np.ones((1, 5), dtype=np.float32)
    p = np.array([[0.0, -0.0, 1e-9, 0.5, 2.0]], dtype=np.float32)
    k = np.zeros((1, 5), dtype=np.float32)
    domain = np.ones((1, 5), dtype=bool)
    codes = tl.fraction_codes(fractions(c, p, k, threshold=0.01)[0], domain)[0]
    assert codes[:2].tolist() == [tl.ZERO_CODE] * 2
    assert (codes[2:] < tl.ZERO_CODE).all()
