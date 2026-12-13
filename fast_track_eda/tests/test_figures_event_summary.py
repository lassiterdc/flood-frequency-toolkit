"""The two event-summary figures: the compound volume, the four-line time series and the three-model scatter."""

import base64
import hashlib
import json
from io import BytesIO

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.collections import PathCollection
from matplotlib.text import Text
from PIL import Image

from fast_track_eda import figures_event_summary as fes
from fast_track_eda import notebook_check as nc
from fast_track_eda import timelapse as tl
from fast_track_eda.attribution import fractions
from fast_track_eda.figures import FIGURE_STYLE, MODEL_LABELS
from fast_track_eda.loose_coupling import MODELS, SurfaceVolumes
from fast_track_eda.products import (
    ATTRIBUTION_EVENT_LABELS,
    EVENT_SCATTER_KIND,
    EVENT_VOLUME_TIMESERIES_KIND,
    event_summary_notebook_products,
)

from . import test_loose_coupling
from .test_attribution_timelapse import EVENT, OTHER, _make_inputs
from .test_timelapse import EVENT_IDS, WEATHER_STEP_S, WINDOW_STEPS, forcing, forcing_values  # noqa: F401 (fixture)

EVENTS = tuple(ATTRIBUTION_EVENT_LABELS)


def _panels(rng, steps=40):
    hours = np.arange(steps) * 120.0
    panels = []
    for index, event in enumerate(EVENTS):
        base = rng.random(steps).cumsum() * 100.0 * (index + 1)
        volumes = {"pluvial": base, "coastal": base * 2, "combined": base * 3, "compound": base * 0.5 - 20.0 * index}
        panels.append((ATTRIBUTION_EVENT_LABELS[event], hours, volumes))
    return panels


def _panel_axes(fig):
    return [ax for ax in fig.axes if ax.get_label() != "<legend>"]


# --- the compound volume ----------------------------------------------------------------------


def test_compound_volume_is_the_signed_numerator_of_the_compound_fraction():
    c = np.array([[[2.0, 1.0, 0.005, np.nan, 1.0, 1.0]]], dtype=np.float32)
    p = np.array([[[1.0, 3.0, 0.0, 1.0, np.nan, 0.5]]], dtype=np.float32)  # cell 1: a single run exceeds the combined
    k = np.array([[[0.5, 0.5, 0.0, 1.0, 1.0, 0.25]]], dtype=np.float32)
    domain = np.array([[True, True, True, True, True, False]])  # the last cell lies outside the attribution domain
    got = tl.compound_volumes(c, p, k, domain)
    fraction = fractions(c, p, k, threshold=tl.ATTRIBUTION_THRESHOLD)[2]
    eligible = np.isfinite(fraction) & domain
    expected = float(np.sum((fraction * c)[eligible], dtype=np.float64)) * tl.CELL_AREA
    assert got.shape == (1,)
    assert got[0] == pytest.approx(expected, rel=1e-6)
    # cell 0 adds 2 - 1 = 1 m, cell 1 adds 1 - 3 = -2 m: the interaction is signed, neither clipped nor dropped.
    assert got[0] == pytest.approx(-1.0 * tl.CELL_AREA)
    assert tl.compound_volumes(c, p, k, domain & False)[0] == 0.0


def test_compound_volume_needs_matching_blocks():
    plane = np.zeros((2, 2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="three"):
        tl.compound_volumes(plane, plane[:1], plane, np.ones((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="domain"):
        tl.compound_volumes(plane, plane, plane, np.ones((3, 3), dtype=bool))


def test_read_volumes_returns_four_lines_that_agree_with_the_reader_histories(tmp_path):
    receipts, bundles, area, _, boundary = _make_inputs(tmp_path, (EVENT, OTHER))
    reader = tl.AttributionReader(receipts, bundles, area)
    series = reader.read_volumes(EVENT)
    frames = reader.read(EVENT, boundary=boundary)
    assert tuple(series.volumes) == tl.VOLUME_LINES == ("pluvial", "coastal", "combined", "compound")
    assert series.first_step == 1 and len(series.elapsed_s) == 6
    np.testing.assert_array_equal(np.diff(series.elapsed_s), tl.WEATHER_STEP_S)
    window = slice(series.first_step, series.first_step + len(series.elapsed_s))
    for line, role in (("pluvial", "pluvial-only"), ("coastal", "coastal-only"), ("combined", "combined")):
        np.testing.assert_array_equal(series.volumes[line], frames.volumes[role][window])
    # The compound line is the hand sum of (combined - larger single run) over the eligible cells of the domain.
    positions = reader._aligned_inventory(EVENT)[0]
    depth = {role: np.asarray(reader.depths[role][positions[role]]) for role in tl.ATTRIBUTION_ROLES}
    for index, step in enumerate(range(window.start, window.stop)):
        c, p, k = (depth[role][step] for role in tl.ATTRIBUTION_ROLES)
        eligible = np.isfinite(c) & np.isfinite(p) & np.isfinite(k) & (c >= tl.ATTRIBUTION_THRESHOLD) & reader.domain
        expected = float(np.sum((c - np.maximum(p, k))[eligible], dtype=np.float64)) * tl.CELL_AREA
        assert series.volumes["compound"][index] == pytest.approx(expected, rel=1e-6, abs=1e-9)
    assert (series.volumes["compound"] > 0).any()


# --- the time-series figure -------------------------------------------------------------------


@pytest.mark.parametrize("layout, shape", [("2x3", (2, 3)), ("3x2", (3, 2))])
def test_time_series_figure_has_four_labelled_lines_per_event_in_both_layouts(layout, shape):
    panels = _panels(np.random.default_rng(1))
    fig = fes.volume_timeseries_figure(panels, layout)
    axes = _panel_axes(fig)
    assert len(axes) == 6 and axes[0].get_subplotspec().get_gridspec().get_geometry() == shape
    for ax, (_, hours, volumes) in zip(axes, panels, strict=True):
        lines = [line for line in ax.get_lines() if line.get_label() in fes.LINE_LABELS.values()]
        assert [line.get_label() for line in lines] == list(fes.LINE_LABELS.values())
        for line, name in zip(lines, tl.VOLUME_LINES, strict=True):
            np.testing.assert_allclose(line.get_xdata(), hours / 3600.0)
            np.testing.assert_allclose(line.get_ydata(), volumes[name] / 1000.0)
        assert ax.get_ylim()[0] <= 0  # zero is in view, so the signed compound line and the zero line read
    assert [text.get_text() for text in fig.legends[0].get_texts()] == list(fes.LINE_LABELS.values())


def test_time_series_figure_text_is_plain_and_large_enough():
    fig = fes.volume_timeseries_figure(_panels(np.random.default_rng(2)), "2x3")
    fes.event_figure_png(fig)  # seats the axis names
    texts = fes.drawn_text(fig)
    fes.check_drawn_text(texts, EVENT_VOLUME_TIMESERIES_KIND)
    assert "Hours since event start" in texts and "Total surface flood volume (thousand m³)" in texts
    assert [text for text in texts if "compound" in text.casefold()] == ["Compound interaction (signed)"]
    assert not any("surge" in text.casefold() for text in texts)
    drawn = [artist for artist in fig.findobj(Text) if artist.get_visible() and artist.get_text().strip()]
    sizes = {artist.get_fontsize() for artist in drawn}
    assert min(sizes) >= 12 == FIGURE_STYLE["font.size"]


def test_shared_scale_option_gives_every_panel_one_limit():
    panels = _panels(np.random.default_rng(3))
    shared = fes.volume_timeseries_figure(panels, "2x3", shared_y=True)
    free = fes.volume_timeseries_figure(panels, "2x3")
    assert len({tuple(ax.get_ylim()) for ax in _panel_axes(shared)}) == 1
    assert len({tuple(ax.get_ylim()) for ax in _panel_axes(free)}) > 1


def test_negative_compound_total_stays_negative_and_in_view():
    panels = _panels(np.random.default_rng(4))
    title, hours, volumes = panels[0]
    panels[0] = (title, hours, volumes | {"compound": -np.linspace(1000.0, 5000.0, len(hours))})
    ax = _panel_axes(fes.volume_timeseries_figure(panels, "2x3"))[0]
    compound = next(line for line in ax.get_lines() if line.get_label() == fes.LINE_LABELS["compound"])
    assert compound.get_ydata().max() < 0 and ax.get_ylim()[0] < compound.get_ydata().min()


def test_time_series_figure_refuses_a_wrong_panel_count_layout_or_line_set():
    panels = _panels(np.random.default_rng(5))
    with pytest.raises(ValueError, match="holds 6 panels"):
        fes.volume_timeseries_figure(panels[:5], "2x3")
    with pytest.raises(ValueError, match="layout"):
        fes.volume_timeseries_figure(panels, "1x6")
    title, hours, volumes = panels[0]
    panels[0] = (title, hours, {name: volumes[name] for name in ("pluvial", "coastal", "combined")})
    with pytest.raises(ValueError, match="every panel needs the lines"):
        fes.volume_timeseries_figure(panels, "2x3")


# --- the scatter ------------------------------------------------------------------------------


def _scatter_inputs(count=9):
    rng = np.random.default_rng(7)
    precip = rng.uniform(20.0, 220.0, count)
    level = rng.uniform(0.8, 2.4, count)
    volumes = {model: rng.uniform(0.0, 80000.0, count) * (1 + index) for index, model in enumerate(MODELS)}
    return precip, level, volumes


def _scatter_panels(fig):
    return [ax for ax in fig.axes if ax.collections and isinstance(ax.collections[0], PathCollection)]


def test_scatter_has_one_point_per_event_in_three_model_panels_on_one_colour_scale():
    precip, level, volumes = _scatter_inputs()
    fig = fes.event_scatter_figure(precip, level, volumes)
    panels = _scatter_panels(fig)
    names = [ax.texts[0].get_text() for ax in panels]
    assert names == ["TRITON", "TRITON-SWMM", "TRITON-loose"]
    assert names == [MODEL_LABELS[model] for model in ("triton_only", "tritonswmm", "triton_loose")]
    top = max(v.max() for v in volumes.values()) / 1000.0
    cmap = mpl.colormaps[fes.SCATTER_CMAP]
    for ax, model in zip(panels, fes.SCATTER_MODELS, strict=True):
        points = ax.collections[0]
        offsets = list(map(tuple, points.get_offsets().tolist()))
        assert sorted(offsets) == sorted(zip(level.tolist(), precip.tolist(), strict=True))
        # The colour of every point is that model's peak volume through the one shared norm.
        colors = dict(zip(offsets, points.get_facecolors(), strict=True))
        assert (points.norm.vmin, points.norm.vmax) == (0.0, top)
        for x, y, volume in zip(level, precip, volumes[model] / 1000.0, strict=True):
            np.testing.assert_allclose(colors[(x, y)], cmap(points.norm(volume)), atol=1e-9)
        assert ax.get_xlabel() == "Peak sea level (m, DEM datum)"
    assert panels[0].get_ylabel() == "Total precipitation depth (mm)"
    bars = [ax for ax in fig.axes if ax not in panels]
    assert len(bars) == 1 and bars[0].get_xlabel() == "Peak flood volume (thousand m³)"
    assert len({id(ax.collections[0].norm) for ax in panels}) == 1
    for ax in panels:
        assert ax.get_shared_x_axes().joined(ax, panels[0]) and ax.get_shared_y_axes().joined(ax, panels[0])


def test_scatter_text_is_plain_and_the_names_are_marked_only_when_they_read_clean(monkeypatch):
    precip, level, volumes = _scatter_inputs()
    named = {0: "Isabel", 4: "Dorian"}

    def marks(fig):
        return [t for ax in _scatter_panels(fig) for t in ax.texts if t.get_text() in named.values()]

    spread = fes.event_scatter_figure(precip, level, volumes, named=named)
    assert len(marks(spread)) in (0, 6)  # every panel writes both names, or none writes any
    # two named events on one spot, each name allowed one place only, cannot both be written: none is drawn
    monkeypatch.setattr(fes, "MARK_OFFSETS", ((6, 6, "left"),))
    level[4], precip[4] = level[0], precip[0]
    crowded = fes.event_scatter_figure(precip, level, volumes, named=named)
    assert marks(crowded) == []
    fes.event_figure_png(crowded)
    texts = fes.drawn_text(crowded)
    fes.check_drawn_text(texts, EVENT_SCATTER_KIND)
    assert not any("compound" in text.casefold() or "surge" in text.casefold() for text in texts)


def test_scatter_refuses_a_missing_value_or_model():
    precip, level, volumes = _scatter_inputs()
    bad = {model: v.copy() for model, v in volumes.items()}
    bad["tritonswmm"][2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fes.event_scatter_figure(precip, level, bad)
    with pytest.raises(ValueError, match="volumes of"):
        fes.event_scatter_figure(precip, level, {"triton_only": volumes["triton_only"]})


# --- the data of the scatter --------------------------------------------------------------------


def test_scatter_data_uses_the_players_rain_depth_the_window_peak_level_and_the_models_peak_volume(
    forcing,
    tmp_path,
    monkeypatch,  # noqa: F811
):
    weather, windows = forcing
    tree = test_loose_coupling.build_tree(tmp_path / "analysis_datatree.zarr")
    receipt = test_loose_coupling.write_receipt(tmp_path, tree)
    peaks = {model: np.array([10.0 * (i + 1), 20.0 * (i + 1)]) for i, model in enumerate(MODELS)}
    seen = []

    def fake(receipt_path, tree_path, family, event_ids, **_):
        seen.append((family, tuple(event_ids)))
        zeros = np.zeros(2)
        return SurfaceVolumes(family, np.asarray(event_ids), peaks[family], zeros, zeros, zeros, {"d": family})

    monkeypatch.setattr(fes, "read_surface_volumes", fake)
    ids = (EVENT_IDS[0], "year.2_event_type.compound_event_id.2")
    data = fes.read_event_scatter_data(receipt, ids, weather, windows)
    rain, level = forcing_values(WINDOW_STEPS + 1)
    # rain by the window's end: every sample but the last rains for one 120 s step (the players' last-frame readout)
    assert data.precip_mm[0] == pytest.approx(rain[:-1].sum() * WEATHER_STEP_S / 3600.0)
    assert data.peak_sea_level_m[0] == pytest.approx(level.max())
    assert data.event_ids == ids and all(order == ids for _, order in seen) and {f for f, _ in seen} == set(MODELS)
    for model in MODELS:
        np.testing.assert_array_equal(data.peak_volume_m3[model], peaks[model])
    assert data.digests[weather.name] == hashlib.sha256(weather.read_bytes()).hexdigest()
    assert all(f"{model}/d" in data.digests for model in MODELS)


# --- the products and the notebook checker --------------------------------------------------------


def _notebook(*, layouts=("2x3",), scatter=True, label=None, extra_layout=None, text_output=False, no_record=False):
    rng = np.random.default_rng(11)
    disclaimer = "one-off improvisation, not prior art, no design momentum"
    cells = [{"cell_type": "markdown", "id": "intro", "source": disclaimer}]

    def figure_cell(cell_id, fig):
        png = fes.event_figure_png(fig)
        if no_record:
            with Image.open(BytesIO(png)) as image, BytesIO() as out:
                image.save(out, format="PNG")
                png = out.getvalue()
        data = {"image/png": base64.b64encode(png).decode(), "text/plain": "<Figure>"}
        outputs = [{"output_type": "display_data", "data": data, "metadata": {}}]
        if text_output:
            outputs.append({"output_type": "display_data", "data": {"text/markdown": "a caption"}, "metadata": {}})
        return {"cell_type": "code", "id": cell_id, "execution_count": 1, "source": "", "outputs": outputs}

    for layout in (*layouts, *([extra_layout] if extra_layout else [])):
        (entry,) = event_summary_notebook_products((layout,))
        cells.append(figure_cell(entry.cell_id, fes.volume_timeseries_figure(_panels(rng), layout)))
    if scatter:
        (entry,) = event_summary_notebook_products(scatter=True)
        fig = fes.event_scatter_figure(*_scatter_inputs())
        if label:
            fig.axes[0].set_xlabel(label)
        cells.append(figure_cell(entry.cell_id, fig))
    return cells


def _write(tmp_path, cells):
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps({"cells": cells}))
    return path


def test_products_have_stable_distinct_ids_one_per_layout_and_one_scatter():
    entries = event_summary_notebook_products(("2x3", "3x2"), scatter=True)
    assert [(e.kind, e.key) for e in entries] == [
        (EVENT_VOLUME_TIMESERIES_KIND, ("2x3",)),
        (EVENT_VOLUME_TIMESERIES_KIND, ("3x2",)),
        (EVENT_SCATTER_KIND, ()),
    ]
    assert len({e.cell_id for e in entries}) == 3
    assert entries == event_summary_notebook_products(("2x3", "3x2"), scatter=True)
    assert all(e.cell_id.startswith(e.kind + "-") and len(e.cell_id) <= 64 for e in entries)
    with pytest.raises(ValueError, match="layouts"):
        event_summary_notebook_products(("2x2",))
    with pytest.raises(ValueError, match="at least one"):
        event_summary_notebook_products()


def test_checker_accepts_a_notebook_with_both_figures(tmp_path):
    nc.check_event_summary_notebook(_write(tmp_path, _notebook()), ("2x3",), scatter=True)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"scatter": False}, "Missing figure"),
        ({"extra_layout": "3x2"}, "Unexpected event-summary figure cells"),
        ({"text_output": True}, "text output"),
        ({"no_record": True}, "no drawn-text record"),
    ],
)
def test_checker_refuses_a_missing_extra_captioned_or_unrecorded_figure(tmp_path, kwargs, match):
    path = _write(tmp_path, _notebook(**kwargs))
    with pytest.raises(ValueError, match=match):
        nc.check_event_summary_notebook(path, ("2x3",), scatter=True)


@pytest.mark.parametrize("label", ["Surge height (m)", "tritonswmm peak", "Compound rainfall"])
def test_checker_refuses_banned_words_drawn_in_the_image(tmp_path, label):
    path = _write(tmp_path, _notebook(label=label))
    with pytest.raises(ValueError, match="terminology rule|compound"):
        nc.check_event_summary_notebook(path, ("2x3",), scatter=True)


def test_command_line_runs_the_event_summary_mode(tmp_path, capsys):
    path = _write(tmp_path, _notebook(layouts=("2x3", "3x2")))
    nc.main(["--event-summary", str(path), "--volume-layout", "2x3", "3x2", "--scatter"])
    assert "event-summary figures passed" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        nc.main(["--event-summary", str(path)])


def _restamped(cells, cell_id, **chunks):
    """The notebook cells with the PNG of ``cell_id`` re-saved with these text chunks replaced (None removes one)."""
    from PIL.PngImagePlugin import PngInfo

    cell = next(c for c in cells if c["id"] == cell_id)
    data = cell["outputs"][0]["data"]
    with Image.open(BytesIO(base64.b64decode(data["image/png"]))) as image:
        text = {**image.text, **chunks}
        info = PngInfo()
        for key, value in text.items():
            if value is not None:
                info.add_text(key, value)
        with BytesIO() as out:
            image.save(out, format="PNG", pnginfo=info)
            data["image/png"] = base64.b64encode(out.getvalue()).decode()
    return cells


@pytest.mark.parametrize("layout", ["2x3", "3x2"])
def test_volume_png_records_its_panel_grid(layout):
    png = fes.event_figure_png(fes.volume_timeseries_figure(_panels(np.random.default_rng(11)), layout))
    with Image.open(BytesIO(png)) as image:
        assert image.text[fes.LAYOUT_KEY] == layout


def test_checker_needs_the_layout_record_to_equal_the_cell_layout(tmp_path):
    (entry,) = event_summary_notebook_products(("2x3",))
    cells = _restamped(_notebook(layouts=("2x3",), scatter=False), entry.cell_id, **{fes.LAYOUT_KEY: None})
    with pytest.raises(ValueError, match="no layout record"):
        nc.check_event_summary_notebook(_write(tmp_path, cells), ("2x3",))
    cells = _restamped(_notebook(layouts=("2x3",), scatter=False), entry.cell_id, **{fes.LAYOUT_KEY: "3x2"})
    with pytest.raises(ValueError, match="drawn as layout 3x2"):
        nc.check_event_summary_notebook(_write(tmp_path, cells), ("2x3",))


def test_checker_refuses_pixels_of_another_layout_under_a_truthful_record(tmp_path):
    # A 3x2 image whose record was rewritten to say 2x3: the record alone is satisfied, the pixel shape is not.
    (entry,) = event_summary_notebook_products(("2x3",))
    cells = _notebook(layouts=("3x2",), scatter=False)
    cells[-1]["id"] = entry.cell_id
    cells = _restamped(cells, entry.cell_id, **{fes.LAYOUT_KEY: "2x3"})
    with pytest.raises(ValueError, match="shape of layout 3x2"):
        nc.check_event_summary_notebook(_write(tmp_path, cells), ("2x3",))


def _good_scatter_texts():
    return [MODEL_LABELS[model] for model in fes.SCATTER_MODELS]


@pytest.mark.parametrize(
    "text",
    ["surge", "Surge", "Year 14, surge 1", "2 surge events", "surge event"],
)
def test_the_word_surge_is_admitted_as_the_event_class_word(text):
    assert not fes.surge_outside_class_label(text)
    fes.check_drawn_text([*_good_scatter_texts(), text], EVENT_SCATTER_KIND)


@pytest.mark.parametrize(
    "text",
    [
        "surge (m)",
        "storm surge",
        "Storm-surge event",
        "Volume of surge",
        "surge, rain",
        "Year 14, surge",
        "sea level surge",
    ],
)
def test_the_word_surge_is_refused_as_a_forcing_name_or_inside_other_text(text):
    assert fes.surge_outside_class_label(text)
    with pytest.raises(ValueError, match="surge|storm"):
        fes.check_drawn_text([*_good_scatter_texts(), text], EVENT_SCATTER_KIND)


@pytest.mark.parametrize("layout", fes.EVENT_VOLUME_LAYOUTS)
def test_display_event_figure_carries_one_panel_box_per_panel_as_metadata(layout):
    from unittest.mock import patch

    from fast_track_eda.figures import panel_axes

    figure = fes.volume_timeseries_figure(_panels(np.random.default_rng(3)), layout)
    shown = []
    with patch("IPython.display.display", lambda data, raw=False, metadata=None: shown.append((data, metadata))):
        fes.display_event_figure(figure)
    ((data, metadata),) = shown
    boxes = metadata["image/png"]["panels"]
    assert len(boxes) == len(panel_axes(figure)) == len(EVENTS)
    assert all(0 <= v <= 1 for box in boxes for v in box) and all(b[0] < b[2] and b[1] < b[3] for b in boxes)
    assert list(data) == ["image/png"]
