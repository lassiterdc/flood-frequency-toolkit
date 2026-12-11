"""Instantaneous driver maps on three receipt-bound trees, not three model branches."""

import ast
import base64
import copy
import hashlib
import json
import re
from contextlib import nullcontext
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from PIL import Image
from shapely.geometry import box

from fast_track_eda import notebook_check as nc, timelapse as tl
from fast_track_eda.attribution import fractions
from fast_track_eda.bundle import Bundle, file_digest
from fast_track_eda.figures import fraction_scale
from fast_track_eda.notebook_check import _check_attribution_player
from fast_track_eda.products import (
    ATTRIBUTION_EVENT_LABELS, attribution_timelapse_notebook_products, timelapse_notebook_products,
)

EVENT, OTHER = tuple(ATTRIBUTION_EVENT_LABELS)[:2]
X = np.arange(4) * 3.5
Y = np.array([3.5, 0.0])
ELAPSED = np.arange(8) * 120
PROFILES = {
    "combined": [0.0, 1, 2, 1, 5, 1, 1, 0.0],
    "pluvial-only": [0.0, 0.5, 3, 1, 1, 1, 0.1, 0.0],
    "coastal-only": [0.0, 0.2, 1, 1, 1, 6, 0.1, 0.0],
}


def test_exact_bins_and_greys_match_the_static_fraction_scale():
    values = np.array([-0.1, 0, .249, .25, .5, .75, 1, np.nextafter(np.float32(1), np.float32(2)), np.nan, 0], dtype=np.float32)
    domain = np.ones(values.shape, dtype=bool)
    domain[-1] = False
    codes = tl.fraction_codes(values, domain)
    np.testing.assert_array_equal(codes, [0, 6, 1, 2, 3, 4, 4, 5, 6, 7])  # an exact zero is not colored: no-value gray
    scale = fraction_scale("binned")
    colors = np.asarray(tl.fraction_palette(), dtype=np.uint8)
    colored = np.arange(8) != 1  # the zero takes the no-value gray, not the bin of 0 to 0.25
    np.testing.assert_array_equal(colors[codes[:8]][colored], scale.cmap(scale.norm(values[:8]), bytes=True)[colored])
    np.testing.assert_array_equal(colors[codes[1]], colors[tl.ZERO_CODE])
    np.testing.assert_array_equal(colors[-2:], [[189, 189, 189, 255], [77, 77, 77, 255]])


def test_missing_dry_and_threshold_are_not_zero_fractions():
    c = np.array([[0., .009, .01, 1., 1., 1.]], dtype=np.float32)
    p = np.array([[0., 0., 0., 2., np.nan, 1.]], dtype=np.float32)
    k = np.array([[0., 0., .01, .5, 1., 1.]], dtype=np.float32)
    domain = np.array([[True, True, True, True, True, False]])
    got = [tl.fraction_codes(v, domain) for v in fractions(c, p, k, threshold=.01)]
    np.testing.assert_array_equal(got, [[[6, 6, 6, 5, 6, 7]], [[6, 6, 4, 3, 6, 7]], [[6, 6, 6, 0, 6, 7]]])


def _make_inputs(tmp_path, event_ids):
    receipts, bundles, trees = {}, {}, {}
    for role in tl.ATTRIBUTION_ROLES:
        folder = tmp_path / role
        folder.mkdir()
        manifest = folder / "MANIFEST.json"
        manifest.write_text(json.dumps({"role": role}))
        tree = folder / "analysis_datatree.zarr"
        root = zarr.open_group(str(tree), mode="w", zarr_format=3)
        identity = {"analysis_id": role, "hhemt_producing_sha": "a1234", "hhemt_producing_version": "1.0"}
        root.attrs.update(identity)
        group = root.require_group(f"{tl.ATTRIBUTION_FAMILY}/{tl.TIMESERIES}")
        # The first two events exchange positions in coastal; index is not identity.
        ids = list(event_ids)
        if role == "coastal-only":
            ids[0], ids[1] = ids[1], ids[0]
        depth = np.broadcast_to(
            np.array(PROFILES[role], dtype=np.float32)[None, :, None, None], (len(ids), 8, 2, 4)
        ).copy()
        for i, event in enumerate(ids):
            depth[i] *= 1 + 9 * event_ids.index(event)
        depth[:, [0, 7]] = np.nan
        depth[:, 1, 0, 1] = 0.0
        depth[:, 2, 1, 2] = np.nan
        if role == "pluvial-only":
            depth[:, 2, 1, 1] = 0.0  # the pluvial-only run is dry here while the combined run floods: P/C is exactly zero
        group.create_array("flood_depth", data=depth, chunks=(1, 3, 2, 4), fill_value=float("nan"))
        for name, values in [("event_id", np.asarray(ids)), ("event_iloc", np.arange(len(ids))), ("elapsed_s", ELAPSED), ("x", X), ("y", Y)]:
            group.create_array(name, data=values)
        peak = np.nanmax(depth, axis=1)
        # A peak missing in an OTHER event excludes the cell in every displayed frame.
        if role == "pluvial-only":
            peak[ids.index(OTHER), 1, 3] = np.nan
        array = xr.DataArray(peak[None], dims=("family", "event", "y", "x"), coords={"family": [tl.ATTRIBUTION_FAMILY], "event": np.arange(len(ids)), "y": Y, "x": X})
        events = pd.DataFrame({"event": np.arange(len(ids)), "event_id": ids, "event_start": [ATTRIBUTION_EVENT_LABELS[e].rsplit(" — ", 1)[1] for e in ids]})
        bundles[role] = Bundle(folder, array, events, "EPSG:32147", ())
        receipt = tmp_path / "experiments/fast_track_eda/manifests" / ("norfolk_observed_" + role.replace("-", "_")) / "tree_receipt.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps({"role": role, "manifest_sha256": file_digest(manifest), "source": "/remote/tree", "local_path": str(tree), "rsync_verified": "", "digests": {}, "written_at": "2026-12-08T00:00:00", **identity}))
        receipts[role], trees[role] = receipt, tree
    area = np.ones((2, 4), dtype=bool)
    area[0, 0] = False
    boundary = tl.BoundarySeries(EVENT, "start", "end", ELAPSED[:-1], np.arange(7, dtype=float), .21 + .01 * np.arange(7), {})
    return receipts, bundles, area, trees, boundary


@pytest.fixture
def inputs(tmp_path):
    return _make_inputs(tmp_path, (EVENT, OTHER))


def test_role_pairing_domain_and_peak_steps(inputs):
    receipts, bundles, area, _, boundary = inputs
    reader = tl.AttributionReader(receipts, bundles, area)
    series = reader.read(EVENT, boundary=boundary)
    assert series.peak_steps == {"combined": 4, "pluvial-only": 2, "coastal-only": 5}
    np.testing.assert_array_equal(series.steps, [1, 2, 4, 5, 6])
    assert reader.provenance["domain_sha256"] == hashlib.sha256(reader.domain.tobytes()).hexdigest()
    np.testing.assert_array_equal(reader.domain, [[False, True, True, True], [True, True, True, False]])
    # At combined peak, both single-role depths are 1/5, not the alternate event's 10/5.
    index = list(series.steps).index(4)
    assert [series.frames[k][index, 0, 2] for k in tl.ATTRIBUTION_COMPONENTS] == [1, 1, 4]
    assert [series.frames[k][1, 1, 2] for k in tl.ATTRIBUTION_COMPONENTS] == [6] * 3
    assert all(np.all(series.frames[k][:, ~reader.domain] == 7) for k in tl.ATTRIBUTION_COMPONENTS)


@pytest.mark.parametrize("coordinate", ["x", "y", "elapsed_s"])
def test_axis_mismatch_names_role(inputs, coordinate):
    receipts, bundles, area, trees, _ = inputs
    group = zarr.open_group(str(trees["coastal-only"]), mode="a")[f"{tl.ATTRIBUTION_FAMILY}/{tl.TIMESERIES}"]
    group[coordinate][1] += 1
    with pytest.raises(ValueError, match=f"coastal-only:.*{coordinate}"):
        tl.AttributionReader(receipts, bundles, area)


def test_role_receipt_cannot_be_swapped(inputs):
    receipts, bundles, area, _, _ = inputs
    receipts["pluvial-only"] = receipts["coastal-only"]
    with pytest.raises(ValueError, match="pluvial-only:.*coastal-only"):
        tl.AttributionReader(receipts, bundles, area)


@pytest.mark.parametrize("missing_chunk", [True, False])
def test_interior_missing_time_refused(inputs, missing_chunk):
    receipts, bundles, area, trees, boundary = inputs
    group = zarr.open_group(str(trees["coastal-only"]), mode="a")[f"{tl.ATTRIBUTION_FAMILY}/{tl.TIMESERIES}"]
    depth = group["flood_depth"]
    if missing_chunk:
        (trees["coastal-only"] / tl.ATTRIBUTION_ARRAYS[0] / depth.metadata.encode_chunk_key((1, 1, 0, 0))).unlink()
    else:
        depth[1, 3] = np.nan
    reader = tl.AttributionReader(receipts, bundles, area)
    with pytest.raises(ValueError, match="coastal-only.*(chunk|invalid step)"):
        reader.read(EVENT, boundary=boundary)


def test_player_mixed_output_round_trip_and_checker(inputs, monkeypatch):
    receipts, bundles, area, _, boundary = inputs
    reader = tl.AttributionReader(receipts, bundles, area)
    series = reader.read(EVENT, boundary=boundary)
    player = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT])
    payload = json.loads(re.search(r'<script type="application/json"[^>]*>(.*?)</script>', player.html).group(1))
    assert payload["event_sha256"] == hashlib.sha256(EVENT.encode()).hexdigest()
    assert payload["window"] == [boundary.window_start, boundary.window_end]
    assert payload["opening"] == payload["peak_index"]["combined"] == list(series.steps).index(4)
    assert payload["peak_index"]["pluvial-only"] == list(series.steps).index(2)
    assert payload["peak_index"]["coastal-only"] == list(series.steps).index(5)
    assert "surge" not in player.html.lower()
    assert player.html.count("TRITON-SWMM") == 1
    assert "14px sans-serif" in player.html
    assert payload["families"] == ["depth", *tl.ATTRIBUTION_COMPONENTS]
    assert payload["top"] == series.depth_top == 5.0 and payload["depth_family"] == "depth"
    assert player.html.count('<canvas data-family=') == 4 and player.html.count("<canvas ") == 5
    assert tl.DEPTH_MAP_LABEL in player.html and tl.DEPTH_LABEL in player.html
    assert "ompound depth" not in player.html
    for name in tl.ATTRIBUTION_MAPS:
        np.testing.assert_array_equal(
            tl.decode_frames(payload["frames"][name], 2, 4), series.depth if name == "depth" else series.frames[name]
        )
    assert tl.boundary_readout(payload["boundary"], series.elapsed_s[player.opening_index]) == pytest.approx((.2, .25))
    assert Image.open(BytesIO(player.png)).format == "PNG"
    cell = {"outputs": [{"output_type": "display_data", "data": {"text/html": player.html, "image/png": base64.b64encode(player.png).decode()}}]}
    _check_attribution_player(cell, EVENT, reader, boundary, 3)
    cell["outputs"][0]["data"]["text/html"] = player.html.replace("Pluvial</div>", "Rain</div>")
    with pytest.raises(ValueError, match="labels"):
        _check_attribution_player(cell, EVENT, reader, boundary, 3)
    monkeypatch.setattr(tl, "MAX_PLAYER_BYTES", 100)
    with pytest.raises(ValueError, match="over the 100 limit"):
        tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT])


def _ink_bands(ink_rows):
    edges = np.flatnonzero(np.diff(np.r_[False, ink_rows, False]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def test_static_png_legend_lines_are_separate_bands_with_positive_gaps(inputs):
    receipts, bundles, area, _, boundary = inputs
    series = tl.AttributionReader(receipts, bundles, area).read(EVENT, boundary=boundary)
    png = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT]).png
    pixels = np.asarray(Image.open(BytesIO(png)).convert("RGB"))
    height, width, _ = pixels.shape
    map_rows, head_px, foot_px = series.frames["pluvial"].shape[1], 46, 28  # grid rows; title and readout strip heights
    assert width == 800
    assert height == head_px + map_rows + tl.ATTRIBUTION_LEGEND_PX + tl.GRAPH_HEIGHT + foot_px
    ink = pixels.sum(axis=2) < 735
    black = pixels.sum(axis=2) < 150
    start = head_px + map_rows  # the legend strip's first row
    frame = next(r for r in np.flatnonzero(black[:, 100:-100].mean(axis=1) > 0.9) if r > start + tl.ATTRIBUTION_LEGEND_PX)
    bands = [(a + start, b + start) for a, b in _ink_bands(ink[start : frame + 1].any(axis=1))]
    # caption, bar with its frame, six bin labels, combined-peak line, graph frame: five bands, none merged
    assert len(bands) == 5, bands
    caption, bar, labels, combined, graph = bands
    for text in (caption, labels, combined):
        assert 8 <= text[1] - text[0] + 1 <= 16, text  # one 14 px line, not two merged
    # white rows between the maps and the caption, and between each pair of neighbouring bands
    gaps = [bands[0][0] - start] + [after[0] - before[1] - 1 for before, after in zip(bands, bands[1:])]
    assert min(gaps) >= 8, (bands, gaps)  # the 2h.6 legend-gap convention: 8 clear px between neighbouring bands
    assert not ink[0].any() and not ink[-1].any()


def test_six_stable_attribution_ids_distinct_from_depth_ids():
    parameters = {"named_events": tuple(ATTRIBUTION_EVENT_LABELS)}
    attribution = attribution_timelapse_notebook_products(parameters)
    depth = timelapse_notebook_products(parameters)
    assert len({e.cell_id for e in attribution}) == 6
    assert not {e.cell_id for e in attribution} & {e.cell_id for e in depth}
    assert [e.key[0] for e in attribution] == list(ATTRIBUTION_EVENT_LABELS)
    with pytest.raises(ValueError, match="six approved"):
        attribution_timelapse_notebook_products({"named_events": (*parameters["named_events"][:-1], "wrong")})


def test_actual_browser_peak_jump_scrub_and_keyboard(inputs, tmp_path):
    from fast_track_eda.tests.test_timelapse import run_page

    receipts, bundles, area, _, boundary = inputs
    series = tl.AttributionReader(receipts, bundles, area).read(EVENT, boundary=boundary)
    page = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT]).html
    states = run_page(tmp_path, page, """
const slider=root.querySelector('input');
const snapshot=()=>[+slider.value,root.querySelector('[data-role=cumulative-rain]').textContent,
  root.querySelector('[data-role=sea-level]').textContent,
  [...root.querySelectorAll('.pane canvas')].map(c=>[...c.getContext('2d').getImageData(2,0,1,1).data])];
out.opening=snapshot();
slider.value=360;slider.dispatchEvent(new Event('input'));await sleep(150);out.scrub=snapshot();
slider.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',cancelable:true}));await sleep(150);out.key=snapshot();
root.querySelector('.jump[data-family=coastal-only]').click();await sleep(150);out.jump=snapshot();
out.font=getComputedStyle(root).fontSize;out.clip=root.scrollWidth-root.clientWidth;
""", width=900, height=720, head="<style>body{margin:0}</style>")
    colors, depth_colors = np.asarray(tl.fraction_palette()), np.asarray(tl.palette())
    for key, step in (("opening", 4), ("scrub", 2), ("key", 4), ("jump", 5)):
        at = list(series.steps).index(step)
        assert states[key][0] == step * 120
        expected_rain = sum(boundary.rain_mm_per_hr[:step]) * 120 / 3600
        assert states[key][1:3] == [f"{expected_rain:.1f} mm", f"{boundary.waterlevel_m[step]:.2f} m"]
        # All four maps follow the slider: the depth map in the depth palette, the three fractions in theirs.
        assert states[key][3] == [
            depth_colors[series.depth[at, 0, 2]].tolist(),
            *(colors[series.frames[name][at, 0, 2]].tolist() for name in tl.ATTRIBUTION_COMPONENTS),
        ]
    assert states["font"] == "14px" and states["clip"] == 0


def test_all_four_maps_share_the_grid_and_physical_scale_in_chromium_and_the_png(inputs, tmp_path):
    from fast_track_eda.tests.test_timelapse import run_page

    receipts, bundles, area, _, boundary = inputs
    series = tl.AttributionReader(receipts, bundles, area).read(EVENT, boundary=boundary)
    player = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT])
    boxes = run_page(tmp_path, player.html, """
out.boxes=[...root.querySelectorAll('.pane canvas')].map(c=>{const r=c.getBoundingClientRect(),s=getComputedStyle(c);
 const b=parseFloat(s.borderLeftWidth)+parseFloat(s.borderRightWidth),v=parseFloat(s.borderTopWidth)+parseFloat(s.borderBottomWidth);
 return [r.width-b,r.height-v,c.width,c.height];});
""", width=1280, height=720, head="<style>body{margin:0}</style>")["boxes"]
    assert len(boxes) == 4
    for width, height, grid_width, grid_height in boxes:  # the same grid, drawn at one scale: equal content boxes
        assert (grid_width, grid_height) == (4, 2)
        assert width == pytest.approx(boxes[0][0], rel=0.003) and height == pytest.approx(boxes[0][1], rel=0.003)
        assert width / height == pytest.approx(grid_width / grid_height, rel=0.003)
    strip, lefts = tl.attribution_png_layout(4)
    assert len(set(np.diff(lefts))) == 1 and strip >= lefts[-1] + 4  # equal 4 px pitch of one map width each


def test_depth_map_codes_top_and_dry_cells(inputs):
    receipts, bundles, area, _, boundary = inputs
    reader = tl.AttributionReader(receipts, bundles, area)
    series = reader.read(EVENT, boundary=boundary)
    assert series.depth.shape == series.frames["pluvial"].shape and series.depth.dtype == np.uint8
    assert series.depth_top == reader.depth_range_top(EVENT) == 5.0
    assert reader.depth_range_top(OTHER) == 50.0  # the top follows the event's own peak plane
    outside = ~reader.domain
    assert np.all(series.depth[:, outside] == tl.CODE_OUTSIDE)
    peak = series.depth[list(series.steps).index(4)]
    assert np.all(peak[reader.domain] == 1 + tl.LEVELS)  # depth 5 m at the top of the scale: the last colour code
    first = series.depth[list(series.steps).index(1)]
    assert first[0, 1] == tl.CODE_TRANSPARENT  # a dry cell (0 m) shows nothing, as in notebook 04's players
    assert first[0, 2] == 1 + round(1 / 5 * tl.LEVELS)
    assert series.depth[list(series.steps).index(2)][1, 2] == tl.CODE_TRANSPARENT  # no value


def test_zero_fraction_cells_are_the_no_value_gray_in_every_frame_and_the_legend_says_so(inputs):
    receipts, bundles, area, _, boundary = inputs
    reader = tl.AttributionReader(receipts, bundles, area)
    series = reader.read(EVENT, boundary=boundary)
    at = list(series.steps).index(2)
    # step 2, cell (1, 1): combined 2, pluvial-only 0, coastal-only 1: P/C = 0, K/C = 1/2, (C - max(P, K))/C = 1/2
    assert [series.frames[k][at, 1, 1] for k in tl.ATTRIBUTION_COMPONENTS] == [tl.ZERO_CODE, 3, 3]
    page = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT]).html
    assert "<span>0% attribution</span>" in page and "<span>&gt;0–0.25</span>" in page
    assert "<span>0–0.25</span>" not in page
    grey = tl.fraction_palette()[tl.ZERO_CODE]
    assert page.count(f'<span style="background:rgb({grey[0]},{grey[1]},{grey[2]})"></span>') == 1  # first swatch only


def _cell(player):
    return {"outputs": [{"output_type": "display_data",
                         "data": {"text/html": player.html, "image/png": base64.b64encode(player.png).decode()}}]}


@pytest.mark.parametrize("mutation,match", [
    ("no-depth-canvas", "labels|four equal-grid"),
    ("no-depth-label", "labels"),
    ("no-depth-ramp", "labels"),
    ("compound-depth", "labels"),
    ("depth-after-fractions", "labels"),
    ("depth-top", "depth top"),
    ("depth-palette", "depth top"),
    ("depth-frames", "depth opening PNG differs"),
    ("zero-colored", "fraction is zero"),
    ("zero-swatch-color", "0% attribution. swatch"),
    ("zero-label", "labels"),
    ("zero-swatch-missing", "0% attribution. swatch|labels"),
])
def test_checker_refuses_a_player_that_does_not_show_the_combined_depth(inputs, mutation, match):
    receipts, bundles, area, _, boundary = inputs
    reader = tl.AttributionReader(receipts, bundles, area)
    series = reader.read(EVENT, boundary=boundary)
    player = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT])
    _check_attribution_player(_cell(player), EVENT, reader, boundary, 3)
    page = player.html
    pattern = re.compile(r'(<script type="application/json"[^>]*>)(.*?)(</script>)')
    payload = json.loads(pattern.search(page).group(2))
    if mutation == "no-depth-canvas":
        page = re.sub(r'<canvas data-family="depth"[^>]*></canvas>', "", page)
    elif mutation == "no-depth-ramp":
        page = page.replace('class="ramp"', 'class="not-a-ramp"')
    elif mutation == "no-depth-label":
        page = page.replace(f'<span class="caption">{tl.DEPTH_LABEL}</span>', "")
    elif mutation == "compound-depth":
        page = page.replace(f"<div>{tl.DEPTH_MAP_LABEL}</div>", "<div>Compound depth</div>")
    elif mutation == "depth-after-fractions":
        panes = re.findall(r'<div class="pane">.*?</canvas></div>', page)
        assert len(panes) == 4
        page = page.replace("".join(panes), "".join([*panes[1:], panes[0]]))
    elif mutation == "zero-swatch-color":
        grey = tl.fraction_palette()[tl.ZERO_CODE]
        page = page.replace(f'<span style="background:rgb({grey[0]},{grey[1]},{grey[2]})"></span>',
                            '<span style="background:rgb(255,255,255)"></span>', 1)
    elif mutation == "zero-label":
        page = page.replace("<span>0% attribution</span>", "<span>Zero</span>")
    elif mutation == "zero-swatch-missing":
        page = page.replace('<div class="fraction-ramp"><span', '<div class="fraction-ramp"><span style="display:none"', 1)
    else:
        if mutation == "depth-top":
            payload["top"] = payload["top"] * 2
        elif mutation == "depth-palette":
            payload["depth_palette"] = tl.fraction_palette()
        elif mutation == "zero-colored":
            frames = tl.decode_frames(payload["frames"]["pluvial"], 2, 4).copy()
            frames[list(series.steps).index(2), 1, 1] = 1  # a zero fraction drawn in the 0 to 0.25 bin color
            payload["frames"]["pluvial"] = tl.encode_frames(frames)
        else:
            frames = tl.decode_frames(payload["frames"]["depth"], 2, 4).copy()
            frames[list(series.steps).index(4), 0, 2] = 1  # the opening frame no longer shows the run's depth
            payload["frames"]["depth"] = tl.encode_frames(frames)
        match_payload = pattern.search(page)
        page = page[:match_payload.start(2)] + json.dumps(payload) + page[match_payload.end(2):]
    with pytest.raises(ValueError, match=match):
        _check_attribution_player(_cell(replace(player, html=page)), EVENT, reader, boundary, 3)


def test_checker_refuses_a_png_without_the_depth_map_or_bar(inputs):
    receipts, bundles, area, _, boundary = inputs
    reader = tl.AttributionReader(receipts, bundles, area)
    series = reader.read(EVENT, boundary=boundary)
    player = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[EVENT])
    pixels = np.asarray(Image.open(BytesIO(player.png)).convert("RGBA")).copy()
    strip, lefts = tl.attribution_png_layout(4)
    legend = slice(46 + 2, 46 + 2 + tl.ATTRIBUTION_LEGEND_PX)

    def check(image):
        with BytesIO() as out:
            Image.fromarray(image).save(out, format="PNG")
            _check_attribution_player(_cell(replace(player, png=out.getvalue())), EVENT, reader, boundary, 3)

    blank_map = pixels.copy()
    blank_map[46:48, lefts[0]:lefts[0] + 4] = 255
    with pytest.raises(ValueError, match="opening PNG differs"):
        check(blank_map)
    no_zero_swatch = pixels.copy()
    region = no_zero_swatch[legend, strip // 4:]
    region[(region == np.asarray(tl.fraction_palette()[tl.ZERO_CODE], dtype=np.uint8)).all(axis=2)] = 255
    with pytest.raises(ValueError, match="0% attribution swatch"):
        check(no_zero_swatch)
    no_bar = pixels.copy()
    no_bar[legend, : strip // 4] = 255
    with pytest.raises(ValueError, match="colour bar"):
        check(no_bar)


@dataclass
class _BundleConfig:
    bundle_dir: Path


@pytest.fixture
def executed_notebook(tmp_path, monkeypatch):
    """Six genuinely rendered mixed outputs with matching parameter and provenance rosters."""
    events = tuple(ATTRIBUTION_EVENT_LABELS)
    receipts, bundles, area, _, boundary = _make_inputs(tmp_path, events)
    reader = tl.AttributionReader(receipts, bundles, area)
    outline = box(-1, -1, 12, 5).difference(box(-.2, 3.3, .2, 3.7))
    weather, windows = tmp_path / "weather.nc", tmp_path / "windows.csv"
    weather.write_bytes(b"fixture weather")
    windows.write_bytes(b"fixture windows")
    digests = {p.name: file_digest(p) for p in (weather, windows)}
    params = {"named_events": events, "frame_step": 3, "threshold": .01, "boundary_weather": str(weather),
              "boundary_windows": str(windows), "boundary_sha256": digests}
    provenance = {
        **reader.provenance, "toolkit_commit": "a" * 40, "named_events": list(events),
        "frame_step": 3, "thresholds": {"flooding_m": .01},
        "outline_sha256": hashlib.sha256(outline.wkb).hexdigest(),
        "boundary_inputs": {name: {"path": str(path), "sha256": digests[path.name]}
                            for name, path in (("weather", weather), ("windows", windows))},
    }

    def code(cell_id, source, *, data=None, tags=()):
        return {"id": cell_id, "cell_type": "code", "source": source, "execution_count": 1,
                "metadata": {"tags": list(tags)},
                "outputs": [] if data is None else [{"output_type": "display_data", "data": data}]}

    def forcing(event):
        date = ATTRIBUTION_EVENT_LABELS[event].rsplit(" — ", 1)[1]
        return replace(boundary, event_id=event, window_start=f"{date} 00:00:00",
                       window_end=f"{date} 00:12:00", digests=digests)

    cells = [
        {"cell_type": "markdown", "source": "One-off improvisation; not prior art; no design momentum."},
        code("parameters", "\n".join(f"{k} = {v!r}" for k, v in params.items()), tags=("parameters",)),
        code("witness", "display(provenance)", data={"application/json": provenance}),
    ]
    for i, entry in enumerate(attribution_timelapse_notebook_products(params)):
        event = entry.key[0]
        context = forcing(event)
        series = reader.read(event, boundary=context)
        output = tl.render_attribution_player(series, boundary=context, event_label=ATTRIBUTION_EVENT_LABELS[event])
        cells.append(code(entry.cell_id, f"show_player(named_events[{i}])",
                          data={"text/html": output.html, "image/png": base64.b64encode(output.png).decode()}))

    by_path = {bundle.path: bundle for bundle in bundles.values()}
    by_project = {"norfolk_observed_" + role.replace("-", "_"): bundle for role, bundle in bundles.items()}
    monkeypatch.setattr(nc, "load_config", lambda path: _BundleConfig(by_project[path.stem].path))
    monkeypatch.setattr(nc, "load_bundle", lambda config: nullcontext(by_path[config.bundle_dir]))
    monkeypatch.setattr(nc, "load_outline", lambda estate: (outline, "Synthetic watershed"))
    monkeypatch.setattr(tl, "read_boundary_series", lambda w, win, event, **kw: forcing(event))
    monkeypatch.setattr(nc, "_module_dump", lambda root, commit, module:
                        ast.dump(ast.parse((root / "fast_track_eda" / module).read_text())))
    notebook = tmp_path / "07.ipynb"

    def check(value):
        notebook.write_text(json.dumps({"cells": value}))
        nc.check_attribution_timelapse_notebook(notebook, tmp_path)

    return cells, check


@pytest.mark.parametrize("mutation,match", [
    ("swapped-cells", "named-event order"),
    ("replaced-output", "event identity"),
    ("reordered-ids", "named-event order"),
    ("duplicate", "duplicate cell ID"),
    ("payload-event", "event identity"),
    ("payload-window", "forcing window"),
    ("player-title", "labels"),
])
def test_notebook_refuses_misbound_event_products(executed_notebook, mutation, match):
    cells, check = executed_notebook
    check(cells)
    cells = copy.deepcopy(cells)
    if mutation == "swapped-cells":
        cells[3], cells[4] = cells[4], cells[3]
    elif mutation == "replaced-output":
        cells[3]["outputs"] = copy.deepcopy(cells[4]["outputs"])
    elif mutation == "reordered-ids":
        cells[3]["id"], cells[4]["id"] = cells[4]["id"], cells[3]["id"]
    elif mutation == "duplicate":
        cells.append(copy.deepcopy(cells[3]))
    else:
        data = cells[3]["outputs"][0]["data"]
        if mutation == "player-title":
            data["text/html"] = data["text/html"].replace(ATTRIBUTION_EVENT_LABELS[EVENT], "Wrong event")
        else:
            page = data["text/html"]
            match_payload = re.search(r'<script type="application/json"[^>]*>(.*?)</script>', page)
            payload = json.loads(match_payload[1])
            if mutation == "payload-event":
                payload["event_sha256"] = hashlib.sha256(OTHER.encode()).hexdigest()
            else:
                payload["window"][0] = "different start"
            data["text/html"] = page[:match_payload.start(1)] + json.dumps(payload) + page[match_payload.end(1):]
    with pytest.raises(ValueError, match=match):
        check(cells)
