"""Independent notebook-07 consumer validation for the six mixed player products."""

import ast
import base64
import copy
import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from shapely.geometry import box

from fast_track_eda import notebook_check as nc, timelapse as tl
from fast_track_eda.bundle import Bundle, file_digest
from fast_track_eda.products import ATTRIBUTION_EVENT_LABELS, attribution_timelapse_notebook_products


@dataclass
class Config:
    bundle_dir: Path


def code_cell(cell_id, source, data=None, tags=()):
    return {
        "id": cell_id, "cell_type": "code", "source": source,
        "metadata": {"tags": list(tags)}, "execution_count": 1,
        "outputs": [] if data is None else [{"output_type": "display_data", "data": data}],
    }


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    estate = tmp_path_factory.mktemp("attribution-checker")
    events = tuple(ATTRIBUTION_EVENT_LABELS)
    times = np.arange(8) * 120
    x, y = np.arange(4) * 3.5, np.array([3.5, 0.0])
    outline = box(-1, -1, 12, 5)
    receipts, bundles = {}, {}
    profiles = ([1, 2, 3, 5, 3, 1], [1, 4, 2, 1, 1, 1], [1, 1, 1, 1, 4, 1])
    for role, profile in zip(tl.ATTRIBUTION_ROLES, profiles, strict=True):
        folder = estate / ("norfolk_observed_" + role.replace("-", "_"))
        folder.mkdir()
        manifest = folder / "MANIFEST.json"
        manifest.write_text(json.dumps({"role": role}))
        tree = folder / "analysis_datatree.zarr"
        root = zarr.open_group(str(tree), mode="w", zarr_format=3)
        identity = {"analysis_id": role, "hhemt_producing_sha": "a1234", "hhemt_producing_version": "1.0"}
        root.attrs.update(identity)
        group = root.require_group(f"{tl.ATTRIBUTION_FAMILY}/{tl.TIMESERIES}")
        roster = events[::-1] if role == "coastal-only" else events
        depth = np.broadcast_to(np.array([np.nan, *profile, np.nan], dtype=np.float32)[None, :, None, None], (6, 8, 2, 4)).copy()
        depth[:, 1, 0, 0] = 0.0
        for i, event in enumerate(roster):
            depth[i] *= events.index(event) + 1
        group.create_array("flood_depth", data=depth, chunks=(1, 4, 2, 4), fill_value=float("nan"))
        for name, data in (("event_id", np.array(roster)), ("event_iloc", np.arange(6)), ("elapsed_s", times), ("x", x), ("y", y)):
            group.create_array(name, data=data)
        array = xr.DataArray(np.nanmax(depth, axis=1)[None], dims=("family", "event", "y", "x"), coords={"family": [tl.ATTRIBUTION_FAMILY], "event": np.arange(6), "y": y, "x": x})
        dates = [ATTRIBUTION_EVENT_LABELS[e].rsplit(" — ", 1)[-1] for e in roster]
        table = pd.DataFrame({"event": np.arange(6), "event_id": roster, "event_start": dates})
        bundles[role] = Bundle(folder, array, table, "EPSG:32147", ())
        receipt = estate / "experiments/fast_track_eda/manifests" / folder.name / "tree_receipt.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps({"role": role, "manifest_sha256": file_digest(manifest), "source": "/remote/tree", "local_path": str(tree), "rsync_verified": "", "digests": {}, "written_at": "2026-12-08T00:00:00", **identity}))
        receipts[role] = receipt
    weather, windows = estate / "weather.nc", estate / "windows.csv"
    weather.write_bytes(b"weather fixture")
    windows.write_bytes(b"windows fixture")
    digests = {p.name: file_digest(p) for p in (weather, windows)}
    boundary = tl.BoundarySeries(events[0], "start", "end", times[:-1], np.arange(7, dtype=float), .2 + .01 * np.arange(7), digests)
    reader = tl.AttributionReader(receipts, bundles, np.ones((2, 4), dtype=bool))
    pin = "a" * 40
    params = {"named_events": events, "frame_step": 3, "threshold": .01, "boundary_weather": str(weather), "boundary_windows": str(windows), "boundary_sha256": digests}
    provenance = {**reader.provenance, "toolkit_commit": pin, "named_events": list(events), "frame_step": 3, "thresholds": {"flooding_m": .01}, "outline_sha256": hashlib.sha256(outline.wkb).hexdigest(), "boundary_inputs": {name: {"path": str(path), "sha256": digests[path.name]} for name, path in (("weather", weather), ("windows", windows))}}
    cells = [{"cell_type": "markdown", "source": "One-off improvisation; not prior art; no design momentum."}, code_cell("parameters", "\n".join(f"{key} = {value!r}" for key, value in params.items()), tags=("parameters",)), code_cell("witness", "display(provenance)", {"application/json": provenance})]
    for entry in attribution_timelapse_notebook_products(params):
        event = entry.key[0]
        forcing = replace(boundary, event_id=event)
        series = reader.read(event, boundary=forcing, frame_step=3)
        player = tl.render_attribution_player(series, boundary=forcing, event_label=ATTRIBUTION_EVENT_LABELS[event])
        cells.append(code_cell(entry.cell_id, "show_player()", {"text/html": player.html, "image/png": base64.b64encode(player.png).decode()}))
    return estate, bundles, outline, boundary, pin, cells


@pytest.fixture
def candidate(synthetic, tmp_path, monkeypatch):
    estate, bundles, outline, boundary, pin, cells = synthetic
    by_path = {b.path: b for b in bundles.values()}
    monkeypatch.setattr(nc, "load_config", lambda path: Config(estate / path.stem))
    monkeypatch.setattr(nc, "load_bundle", lambda config: nullcontext(by_path[config.bundle_dir]))
    monkeypatch.setattr(nc, "load_outline", lambda estate: (outline, "Synthetic watershed"))
    monkeypatch.setattr(tl, "read_boundary_series", lambda w, win, event, **kw: replace(boundary, event_id=event))

    def pinned_module(root, commit, module):
        if commit != pin:
            return ast.dump(ast.parse("different = True"))
        return ast.dump(ast.parse((root / "fast_track_eda" / module).read_text()))

    monkeypatch.setattr(nc, "_module_dump", pinned_module)
    notebook = tmp_path / "07.ipynb"

    def check(cells):
        notebook.write_text(json.dumps({"cells": cells}))
        nc.check_attribution_timelapse_notebook(notebook, estate)

    return copy.deepcopy(cells), check


def test_complete_notebook_accepted(candidate):
    cells, check = candidate
    check(cells)


@pytest.mark.parametrize("mutation,match", [
    ("missing-output", "mixed figure outputs"), ("duplicate", "duplicate cell ID"),
    ("wrong-mime", "exactly text/html and image/png"), ("pin-drift", "differs from toolkit commit"),
    ("cadence", "cadence"), ("missing-role", "provenance roles"),
    ("over-cap", "over"), ("wrong-label", "labels"), ("reordered-cells", "order"),
])
def test_bad_notebook_rejected(candidate, monkeypatch, mutation, match):
    cells, check = candidate
    provenance = cells[2]["outputs"][0]["data"]["application/json"]
    output = cells[3]["outputs"][0]["data"]
    if mutation == "missing-output":
        cells[3]["outputs"] = []
    elif mutation == "duplicate":
        cells.append(copy.deepcopy(cells[3]))
    elif mutation == "wrong-mime":
        output["image/jpeg"] = output.pop("image/png")
    elif mutation == "pin-drift":
        provenance["toolkit_commit"] = "b" * 40
    elif mutation == "cadence":
        output["text/html"] = output["text/html"].replace('"frame_step":3', '"frame_step":2')
    elif mutation == "missing-role":
        del provenance["roles"]["coastal-only"]
    elif mutation == "over-cap":
        monkeypatch.setattr(nc, "MAX_PLAYER_BYTES", 100)
    elif mutation == "wrong-label":
        output["text/html"] = output["text/html"].replace("<div>Pluvial</div>", "<div>Rain</div>")
    elif mutation == "reordered-cells":
        cells[3], cells[4] = cells[4], cells[3]
    with pytest.raises(ValueError, match=match):
        check(cells)


@pytest.mark.parametrize("coordinate", ["event_id", "x"])
def test_corrupt_role_axis_named_and_refused(synthetic, coordinate):
    estate, bundles, _, _, _, _ = synthetic
    role = "coastal-only"
    receipts = {
        r: estate / "experiments/fast_track_eda/manifests" / b.path.name / "tree_receipt.json"
        for r, b in bundles.items()
    }
    group = zarr.open_group(str(bundles[role].path / "analysis_datatree.zarr"), mode="a")[
        f"{tl.ATTRIBUTION_FAMILY}/{tl.TIMESERIES}"
    ]
    axis = group[coordinate]
    original = axis[:]
    damaged = original.copy()
    if coordinate == "event_id":
        damaged[:2] = damaged[:2][::-1]
    else:
        damaged[1] += 0.5
    try:
        axis[:] = damaged
        with pytest.raises(ValueError, match=rf"{role}:.*{coordinate} axis"):
            tl.AttributionReader(receipts, bundles, np.ones((2, 4), dtype=bool))
    finally:
        axis[:] = original
