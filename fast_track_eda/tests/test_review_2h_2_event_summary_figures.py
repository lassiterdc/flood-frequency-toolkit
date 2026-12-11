"""Independent review of the event-summary figures (chunk 2h.2): oracles, drawn-text geometry, checker mutations.

The expected values come from cell loops and direct array reads written here, not from the code under review. The
real-data tests read the three receipt-bound role trees and are skipped where those trees are not on disk.
"""

import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from PIL import Image

from fast_track_eda import figures_event_summary as fes
from fast_track_eda import notebook_check as nc
from fast_track_eda import products
from fast_track_eda import timelapse as tl
from fast_track_eda.products import event_summary_notebook_products

from .test_figures_event_summary import _notebook, _panels, _write

SLIDE_BOX = (1280, 600)  # px: the deck's content box
DR73_FLOOR = 0.84  # figures.TEXT_SIZE: 12 pt text reads on a slide scaled to about 0.84


# --- the compound volume against a cell loop --------------------------------------------------


def test_compound_volume_matches_a_cell_loop_with_every_exclusion_and_negative_terms():
    rng = np.random.default_rng(3)
    shape = (4, 5, 6)
    c, p, k = (rng.uniform(0.0, 1.5, shape).astype(np.float32) for _ in range(3))
    c[rng.random(shape) < 0.15] = np.nan
    p[rng.random(shape) < 0.15] = np.nan
    k[rng.random(shape) < 0.15] = np.nan
    c[rng.random(shape) < 0.15] = 0.005  # below the 0.01 m flooding threshold
    domain = rng.random(shape[1:]) < 0.7
    expected = np.zeros(shape[0])
    negative_terms = 0
    for step in range(shape[0]):
        for y in range(shape[1]):
            for x in range(shape[2]):
                cc, pp, kk = c[step, y, x], p[step, y, x], k[step, y, x]
                if domain[y, x] and np.isfinite([cc, pp, kk]).all() and cc >= 0.01:
                    term = float(cc) - max(float(pp), float(kk))
                    negative_terms += term < 0
                    expected[step] += term * 12.25
    assert negative_terms > 0  # the fixture exercises the signed case
    np.testing.assert_allclose(tl.compound_volumes(c, p, k, domain), expected, rtol=1e-5, atol=1e-4)


# --- drawn text, sizes and geometry -----------------------------------------------------------


def _visible_texts(fig):
    """Text artists that are drawn: not empty, visible, and tick labels only where the tick lies inside its axis."""
    skipped = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            low, high = sorted(lim)
            for label, loc in zip(axis.get_ticklabels(), axis.get_majorticklocs(), strict=False):
                if not low <= loc <= high:
                    skipped.add(id(label))
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in skipped]


def _assert_readable(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()  # constrained layout and the legend place themselves on the first draw
    renderer = canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    boxes = []
    for text in _visible_texts(fig):
        assert text.get_fontsize() >= 12, (text.get_text(), text.get_fontsize())
        box = text.get_window_extent(renderer)
        assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= width + 1 and box.y1 <= height + 1, (text.get_text(), box)
        boxes.append((text.get_text(), box))
    for i, (a, box_a) in enumerate(boxes):
        for b, box_b in boxes[i + 1 :]:
            across = min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0) > 1
            down = min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0) > 1
            assert not (across and down), (a, b)


@pytest.mark.parametrize("layout", ["2x3", "3x2"])
def test_volume_figure_text_is_12_pt_inside_the_canvas_and_overlap_free(layout):
    _assert_readable(fes.volume_timeseries_figure(_panels(np.random.default_rng(5)), layout))


def test_volume_figure_default_layout_scales_into_the_slide_box_above_the_dr73_floor():
    fig = fes.volume_timeseries_figure(_panels(np.random.default_rng(5)))
    assert min(SLIDE_BOX[0] / fig.bbox.width, SLIDE_BOX[1] / fig.bbox.height) >= DR73_FLOOR


def test_scatter_with_71_events_and_the_six_names_is_readable_and_has_71_points_per_panel():
    rng = np.random.default_rng(9)
    count = 71
    precip, level = rng.uniform(0.0, 265.0, count), rng.uniform(0.3, 1.9, count)
    volumes = {m: rng.uniform(2000.0, 250000.0, count) for m in fes.SCATTER_MODELS}
    names = dict(zip(range(6), fes.SHORT_EVENT_NAMES.values(), strict=True))
    fig = fes.event_scatter_figure(precip, level, volumes, named=names)
    panels = [ax for ax in fig.axes if ax.collections and len(ax.collections[0].get_offsets()) > 1]
    assert [len(ax.collections[0].get_offsets()) for ax in panels] == [count] * 3
    _assert_readable(fig)
    fes.check_drawn_text(fes.drawn_text(fig), "event-scatter")


@pytest.mark.parametrize("layout", ["2x3", "3x2"])
def test_volume_figure_drawn_text_names_compound_once_and_never_surge(layout):
    texts = fes.drawn_text(fes.volume_timeseries_figure(_panels(np.random.default_rng(5)), layout))
    fes.check_drawn_text(texts, "event-volume-timeseries")
    assert [t for t in texts if "compound" in t.casefold()] == ["Compound interaction (signed)"]
    assert not any("surge" in t.casefold() for t in texts)
    assert {"Pluvial", "Coastal", "Combined"} <= set(texts)


@pytest.mark.parametrize(
    "extra, kind",
    [
        ("Surge height", "event-volume-timeseries"),
        ("Compound flooding", "event-volume-timeseries"),
        ("peak_volume_m3", "event-volume-timeseries"),
        ("Combined compound run", "event-scatter"),
        ("tritonswmm", "event-scatter"),
    ],
)
def test_drawn_text_rule_refuses_banned_strings(extra, kind):
    good = {
        "event-volume-timeseries": list(fes.LINE_LABELS.values()),
        "event-scatter": ["TRITON", "TRITON-SWMM", "TRITON-loose"],
    }[kind]
    fes.check_drawn_text(good, kind)
    with pytest.raises(ValueError):
        fes.check_drawn_text([*good, extra], kind)


# --- products ---------------------------------------------------------------------------------


def test_event_summary_product_ids_collide_with_no_other_kind_prefix():
    entries = event_summary_notebook_products(("2x3", "3x2"), scatter=True)
    others = [kind for kind in products.KINDS if kind not in {e.kind for e in entries}]
    for entry in entries:
        assert not any(entry.cell_id.startswith(other + "-") or other.startswith(entry.kind + "-") for other in others)
    with pytest.raises(ValueError):
        event_summary_notebook_products(("2x3", "2x3"))


# --- checker mutations ------------------------------------------------------------------------


def _check(tmp_path, cells, layouts=("2x3",), scatter=True):
    nc.check_event_summary_notebook(_write(tmp_path, cells), layouts, scatter=scatter)


def _figure_cell(cells, kind):
    return next(c for c in cells if str(c.get("id", "")).startswith(kind + "-"))


def test_checker_accepts_the_complete_notebook_and_each_single_product(tmp_path):
    _check(tmp_path, _notebook(layouts=("2x3", "3x2")), ("2x3", "3x2"), True)
    _check(tmp_path, _notebook(layouts=("3x2",), scatter=False), ("3x2",), False)
    _check(tmp_path, _notebook(layouts=(), scatter=True), (), True)


def test_checker_refuses_a_missing_volume_figure_and_a_missing_scatter(tmp_path):
    with pytest.raises(ValueError, match="Missing figure"):
        _check(tmp_path, _notebook(layouts=()), ("2x3",))
    with pytest.raises(ValueError, match="Missing figure"):
        _check(tmp_path, _notebook(scatter=False))


def test_checker_refuses_a_duplicated_figure_cell(tmp_path):
    cells = _notebook()
    cells.append(json.loads(json.dumps(_figure_cell(cells, "event-volume-timeseries"))))
    with pytest.raises(ValueError, match="duplicate"):
        _check(tmp_path, cells)


def test_checker_refuses_a_figure_cell_that_was_not_asked_for(tmp_path):
    with pytest.raises(ValueError, match="Unexpected"):
        _check(tmp_path, _notebook(layouts=("2x3", "3x2")))
    with pytest.raises(ValueError, match="Unexpected"):
        _check(tmp_path, _notebook(), ("2x3",), scatter=False)


def test_checker_refuses_a_wrong_layout_id(tmp_path):
    with pytest.raises(ValueError):
        _check(tmp_path, _notebook(layouts=("3x2",)), ("2x3",))
    cells = _notebook()
    _figure_cell(cells, "event-volume-timeseries")["id"] = "event-volume-timeseries-2x2"
    with pytest.raises(ValueError):
        _check(tmp_path, cells)


def test_checker_refuses_two_images_and_a_text_output(tmp_path):
    cells = _notebook()
    cell = _figure_cell(cells, "event-scatter")
    cell["outputs"].append(json.loads(json.dumps(cell["outputs"][0])))
    with pytest.raises(ValueError, match="exactly one"):
        _check(tmp_path, cells)
    for output in (
        {"output_type": "stream", "name": "stdout", "text": "peak 3.2 m\n"},
        {"output_type": "display_data", "data": {"text/markdown": "caption"}, "metadata": {}},
        {"output_type": "display_data", "data": {"text/html": "<b>x</b>"}, "metadata": {}},
    ):
        cells = _notebook()
        _figure_cell(cells, "event-volume-timeseries")["outputs"].append(output)
        with pytest.raises(ValueError):
            _check(tmp_path, cells)


def test_checker_refuses_the_scatter_in_a_volume_cell_and_the_reverse(tmp_path):
    cells = _notebook()
    volume, scatter = _figure_cell(cells, "event-volume-timeseries"), _figure_cell(cells, "event-scatter")
    volume["outputs"], scatter["outputs"] = scatter["outputs"], volume["outputs"]
    with pytest.raises(ValueError, match="line labels|model names"):
        _check(tmp_path, cells)


def test_checker_refuses_a_volume_image_whose_layout_is_not_the_cell_layout(tmp_path):
    rng = np.random.default_rng(11)
    cells = _notebook(layouts=("2x3",))
    wrong = fes.event_figure_png(fes.volume_timeseries_figure(_panels(rng), "3x2"))
    with Image.open(BytesIO(wrong)) as image:  # the wrong image is 3x2: taller than wide
        assert image.height > image.width
    _figure_cell(cells, "event-volume-timeseries")["outputs"][0]["data"]["image/png"] = base64.b64encode(wrong).decode()
    with pytest.raises(ValueError):
        _check(tmp_path, cells)


# --- real data --------------------------------------------------------------------------------

ESTATE = Path.home() / "dev/fft_projects/.claude/worktrees/flood-frequency-toolkit_12-04_1030_fast-track-attribution-and-deck--2h.1"
STASH = Path.home() / "data/bundle_stash_3c1"
WEATHER_DIR = Path.home() / "data/fft_observed_boundary_inputs"
WEATHER, WINDOWS = WEATHER_DIR / "obs_event_tseries_from_yrs_with_complete_coverage.nc", WEATHER_DIR / "event_windows_observed.csv"
ROLES = {
    "combined": "norfolk_observed_combined",
    "pluvial-only": "norfolk_observed_pluvial_only",
    "coastal-only": "norfolk_observed_coastal_only",
}
DORIAN = "year.14_event_type.surge_event_id.1"
real_data = pytest.mark.skipif(
    not (ESTATE.is_dir() and STASH.is_dir() and WEATHER_DIR.is_dir()), reason="the role trees are not on this machine"
)


@real_data
def test_dorian_boundary_definitions_match_a_direct_read_of_the_forcing_files():
    import pandas as pd
    import xarray as xr

    boundary = tl.read_boundary_series(WEATHER, WINDOWS, DORIAN)
    windows = pd.read_csv(WINDOWS)
    row = windows[(windows.year == 14) & (windows.event_type == "surge") & (windows.event_id == 1)].iloc[0]
    with xr.open_dataset(WEATHER) as ds:
        picked = ds.sel(year=14, event_type="surge", event_id=1)
        stamps = pd.DatetimeIndex(picked["timestep"].values)
        inside = (stamps >= pd.Timestamp(row.event_start)) & (stamps <= pd.Timestamp(row.event_end))
        rain, level = picked["mm_per_hr"].values[inside], picked["waterlevel_m"].values[inside]
    # total precipitation: every sample of the window but the last rains for one 120 s step; peak sea level: window maximum
    assert tl.cumulative_rain_mm(boundary)[-1] == pytest.approx(rain[:-1].sum() * 120 / 3600, rel=1e-9)
    assert float(boundary.waterlevel_m.max()) == pytest.approx(float(level.max()), rel=1e-12)


@pytest.fixture(scope="module")
def dorian_reader():
    from contextlib import ExitStack
    from dataclasses import replace

    from fast_track_eda.bundle import load_bundle
    from fast_track_eda.config import load_config
    from fast_track_eda.figures import load_outline, watershed_mask
    from fast_track_eda.hazard import ProjectGrid

    receipts = {r: ESTATE / "experiments/fast_track_eda/manifests" / p / "tree_receipt.json" for r, p in ROLES.items()}
    with ExitStack() as stack:
        bundles = {
            r: stack.enter_context(load_bundle(replace(load_config(ESTATE / "projects" / f"{p}.yaml"), bundle_dir=STASH / p)))
            for r, p in ROLES.items()
        }
        c = bundles["combined"]
        outline, _ = load_outline(ESTATE)
        grid = ProjectGrid(c.events.event_id.to_numpy(), c.coverage_years, c.x, c.y, c.crs, "")
        yield tl.AttributionReader(receipts, bundles, watershed_mask(grid, outline))


@real_data
def test_dorian_volume_lines_equal_a_direct_zarr_recomputation_at_several_steps(dorian_reader):
    import zarr

    reader = dorian_reader
    series = reader.read_volumes(DORIAN)
    assert tuple(series.volumes) == ("pluvial", "coastal", "combined", "compound")
    window = slice(series.first_step, series.first_step + len(series.elapsed_s))
    frames = reader.read(DORIAN, boundary=tl.read_boundary_series(WEATHER, WINDOWS, DORIAN))
    for line, role in (("pluvial", "pluvial-only"), ("coastal", "coastal-only"), ("combined", "combined")):
        np.testing.assert_array_equal(series.volumes[line], frames.volumes[role][window])
    groups = {}
    for role, project in ROLES.items():
        receipt = json.loads((ESTATE / "experiments/fast_track_eda/manifests" / project / "tree_receipt.json").read_text())
        groups[role] = zarr.open_group(receipt["local_path"], mode="r", use_consolidated=False)["tritonswmm/triton/timeseries"]
    position = {r: [str(e) for e in g["event_id"][:]].index(DORIAN) for r, g in groups.items()}
    for step in np.linspace(0, len(series.elapsed_s) - 1, 5).astype(int):
        c, p, k = (np.asarray(groups[r]["flood_depth"][position[r], series.first_step + step]) for r in ROLES)
        eligible = np.isfinite(c) & np.isfinite(p) & np.isfinite(k) & (c >= 0.01) & reader.domain
        compound = float(np.sum(c[eligible].astype(np.float64) - np.maximum(p, k)[eligible].astype(np.float64))) * 12.25
        assert series.volumes["compound"][step] == pytest.approx(compound, rel=1e-6, abs=1e-6)
        for line, plane in (("pluvial", p), ("coastal", k), ("combined", c)):
            assert series.volumes[line][step] == pytest.approx(float(np.nansum(plane.astype(np.float64))) * 12.25, rel=1e-12)
