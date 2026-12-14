import hashlib
import base64
import json
import math
import os
import re
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from fast_track_eda import notebook_check
from fast_track_eda.attribution import _manifest
from fast_track_eda.bundle import file_digest
from fast_track_eda.config import EXPERIMENT_ROLES, load_config
from fast_track_eda.ensemble_check import RECORDED_EXCHANGE
from fast_track_eda.captions import TECHNICAL_NOTE, caption_cell_id, header_label, spatial_exposure_caption
from fast_track_eda.exposure_layers import Grid, build_manifest
from fast_track_eda.figures import figure_cell_id, plain_event_id, record_length_caption
from fast_track_eda.hazard import HazardResult, ProjectGrid
from fast_track_eda.network import (
    DEFAULT_PAIRED_COMPARISONS,
    DEFAULT_STATISTICS,
    DEFAULT_THRESHOLD_PAIRS,
)
from fast_track_eda.network_figures import _network_maps
from fast_track_eda.notebook_check import (
    ALL_EVENTS_GRIDS,
    ALL_EVENTS_TEXTS,
    INVENTORY_KEY,
    SPATIAL_EXPOSURE_INVENTORY_KEY,
    TARGETS,
    check_agreement,
    check_attribution_notebook,
    check_hazard_baseline,
    check_hazard_products,
    check_notebook,
    check_resolution_notebook,
    check_no_raw_event_ids,
    check_no_raw_keys,
    check_spatial_exposure_notebook,
    check_timelapse_notebook,
    main,
    notebook_inventory,
    scan_cells,
    spatial_exposure_witness,
)
from fast_track_eda.products import (
    EXCHANGE_STATISTICS,
    NOTEBOOK_01_ONLY_STATISTICS,
    SECTION_HEADINGS,
    SPATIAL_EXPOSURE_TABLE_KINDS,
    ProductEntry,
    attribution_notebook_products,
    hazard_notebook_products,
    parameters_from_cell,
    resolution_notebook_products,
    spatial_exposure_notebook_products,
    timelapse_notebook_products,
)

from .test_figures import _cell, _figure_cell, _output
from .test_network_figures import synthetic_network
from .test_products import LAYERS_06, NB01, NB02, NB03, NB04, NB06, _network_groups
from .test_products import _cell as _parameters_cell

PROJECT = "combined"
YEARS = tuple(range(2001, 2019))
LOOSE_EXPERIMENT = "norfolk_observed_event_loose_v0_3_0"
FAMILIES = ("tritonswmm", "triton_only", "triton_loose")
CONTRASTS = (("tritonswmm", "triton_only"), ("tritonswmm", "triton_loose"), ("triton_loose", "triton_only"))
EXCHANGE_GROUP, EXCHANGE_VARIABLES = next(iter(RECORDED_EXCHANGE[LOOSE_EXPERIMENT].items()))
DISCLAIMER = {
    "cell_type": "markdown",
    "source": "One-off improvisation, not prior art, with no design momentum.",
    "id": "disclaimer",
    "metadata": {},
}


def _code(cell_id, source, *outputs, tags=()):
    cell = _cell(cell_id, *outputs)
    cell["source"] = [source]
    cell["metadata"] = {"tags": list(tags)}
    return cell


def _json(payload):
    return _output(**{"application/json": payload})


def _notebook(*cells):
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": list(cells)}


def _save(tmp_path, name, notebook):
    path = tmp_path / name
    path.write_text(json.dumps(notebook), encoding="utf-8")
    return path


def _write_project(tmp_path, project, experiment, depth_families, network_groups):
    """A project config and its manifest; the checks read only these, never a payload."""
    directory = tmp_path / "experiments" / "fast_track_eda" / "bundles" / project
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": experiment,
        "driver_role": EXPERIMENT_ROLES[experiment],
        "groups": {f"{family}/surface/summary": ["max_flood_depth"] for family in depth_families},
        "network": {"families": ["tritonswmm", "swmm_only"], "groups": network_groups},
    }
    (directory / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = tmp_path / "projects" / f"{project}.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        yaml.safe_dump(
            {
                "project": project,
                "datatree": str(tmp_path / project / "analysis_datatree.zarr"),
                "event_index": str(tmp_path / "events.csv"),
                "expected_experiment": experiment,
                "expected_role": EXPERIMENT_ROLES[experiment],
                "expected_families": list(depth_families),
                "network_families": ["tritonswmm", "swmm_only"],
                "crs": "EPSG:26918",
                "swmm_model": str(tmp_path / "model.inp"),
                "coverage_years": list(YEARS),
                "bundle_dir": f"experiments/fast_track_eda/bundles/{project}",
            }
        ),
        encoding="utf-8",
    )
    return config


def _hazard(contrasts=CONTRASTS):
    grid = ProjectGrid(np.array(["e"]), YEARS, np.arange(2), np.arange(2), "EPSG:26918", "digest")
    return HazardResult(
        TARGETS,
        42,
        500,
        0.1,
        {PROJECT: grid},
        {(PROJECT, family): None for family in FAMILIES},
        {((PROJECT, left), (PROJECT, right)): None for left, right in contrasts},
    )


# --- TO-4: check_notebook is unchanged by the shared scan ---------------------------------------


def test_scan_cells_returns_inventories_figures_and_tables_and_refuses_a_bad_structure():
    table = _code("table", "show()", _output(**{"text/html": "<table></table>"}))
    figure = _figure_cell("binned", ("p", "f"), 1)
    inventory = _code("inventory", "", _json({"key": {"n": 1}, "other": 2}))
    cells = [DISCLAIMER, inventory, table, figure]
    scan = scan_cells(cells, "key")
    assert scan.inventories == [{"n": 1}]
    assert scan.tables == {"table"}
    assert list(scan.figures) == [figure["id"]]
    assert scan_cells(cells, "absent").inventories == []
    with pytest.raises(ValueError, match="disclaimer"):
        scan_cells(cells[1:], "key")
    duplicate = deepcopy(table)
    with pytest.raises(ValueError, match="duplicate cell ID"):
        scan_cells([*cells, duplicate], "key")


# --- TO-7: the attribution check -----------------------------------------------------------------


def _attribution_configs(tmp_path):
    link = {"/tritonswmm/swmm_link": ["max_flow"], "/swmm_only/swmm_link": ["max_flow"]}
    single = ("tritonswmm", "triton_only")
    return {
        "combined": _write_project(tmp_path, "combined", LOOSE_EXPERIMENT, FAMILIES, link),
        "coastal": _write_project(tmp_path, "coastal", "norfolk_observed_event_coastal_only_v0_3_0", single, link),
        "pluvial": _write_project(tmp_path, "pluvial", "norfolk_observed_event_pluvial_only_v0_3_0", single, link),
    }


NETWORK_KEYS = [(PROJECT, family, "link", "max_flow") for family in ("tritonswmm", "swmm_only")]
TABLE_KIND = "attribution-negative-summary"
OUTLINE_RECORD = {"path": "outline.shp", "source": "estate", "label": "watershed", "crs": "EPSG:32147"}


def _nb02(**changes):
    """The tagged parameters cell of notebook 02 (P2 of table T38) for the combined, coastal and pluvial fixtures."""
    values = {
        "combined_project": f'"{PROJECT}"',
        "coastal_project": '"coastal"',
        "pluvial_project": '"pluvial"',
        "targets": "(1, 10)",
        "ci_targets": "(1,)",
        "network_statistics": '(("link", "max_flow"), ("link", "max_velocity"))',
    }
    return _parameters_cell(NB02, **(values | changes))


def all_events_png(kind, *, texts=None, grid=None, size=(504, 591)):
    """A base64 PNG as ``display_event_figure`` stores one: the drawn strings and the panel grid in its text chunks."""
    import io

    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    from fast_track_eda.figures_event_summary import DRAWN_TEXT_KEY, LAYOUT_KEY

    info = PngInfo()
    driver = kind.removeprefix("attribution-all-events-").capitalize()
    info.add_text(DRAWN_TEXT_KEY, json.dumps([*ALL_EVENTS_TEXTS, driver] if texts is None else texts))
    info.add_text(LAYOUT_KEY, grid or ALL_EVENTS_GRIDS[kind])
    with io.BytesIO() as out:
        Image.new("RGB", size).save(out, format="PNG", pnginfo=info)
        return base64.b64encode(out.getvalue()).decode()


def _product_cell(entry):
    """The executed cell a notebook holds for one required product: a table, or a figure that is one image.

    A figure whose entry declares a note (T56) also holds the one markdown note under its image.
    """
    if entry.kind in (TABLE_KIND, "resolution-provenance", "resolution-rank-summary"):
        return _code(entry.cell_id, "show_table()", _output(**{"text/html": "<table></table>"}))
    outputs = [_output(**{"image/png": "cG5n"})]
    if entry.kind in ALL_EVENTS_GRIDS:
        outputs = [_output(**{"image/png": all_events_png(entry.kind)})]
    if entry.note:
        outputs.append(_output(**{"text/markdown": "Positive values are net exchange toward the network."}))
    return _cell(entry.cell_id, *outputs)


def _headings(notebook_number, years=None, *, leave_out=()):
    """The section heading cells of a notebook, each carrying the record statement once (DR-36)."""
    return [
        {
            "cell_type": "markdown",
            "source": f"## Section {section}\n\n{record_length_caption(len(YEARS) if years is None else years)}",
            "id": section,
            "metadata": {},
        }
        for section in SECTION_HEADINGS[notebook_number]
        if section not in leave_out
    ]


def _attribution_entries(tmp_path, source):
    configs = {role: load_config(path) for role, path in _attribution_configs(tmp_path).items()}
    manifests = tuple(_manifest(configs[role]) for role in ("combined", "coastal", "pluvial"))
    return attribution_notebook_products(manifests, parameters_from_cell(source, "02", configs["combined"]))


def _attribution_notebook(tmp_path, source=None):
    """A synthetic executed notebook 02 holding exactly the products of its parameters cell."""
    source = source or _nb02()
    parameters = _code("parameters", source, tags=("parameters",))
    products = [_product_cell(entry) for entry in _attribution_entries(tmp_path, source)]
    # The heading cells follow the products so that the landed reviewer tests, which find a notebook's first
    # product cell by position, keep their indices.
    return _notebook(DISCLAIMER, parameters, *products, *_headings("02"))


def _check_attribution(tmp_path, notebook):
    configs = _attribution_configs(tmp_path)
    path = _save(tmp_path, "attribution.ipynb", notebook)
    check_attribution_notebook(path, configs["combined"], configs["coastal"], configs["pluvial"])


def _without(notebook, cell_ids):
    return {**notebook, "cells": [cell for cell in notebook["cells"] if cell["id"] not in cell_ids]}


def test_attribution_check_passes_a_complete_notebook_with_a_ten_year_point_map_and_no_ten_year_ci_figure(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    ids = {cell["id"] for cell in notebook["cells"]}
    tight = (PROJECT, "tritonswmm")
    assert figure_cell_id("attribution-point", (*tight, "binned"), 10) in ids
    for kind, key in (
        ("attribution-median", (*tight, "binned")),
        ("attribution-spread", tight),
        ("attribution-sensitivity-compound_threshold-any_map", tight),
        ("attribution-t-eligible", tight),
    ):
        assert figure_cell_id(kind, key, 10) not in ids
        assert figure_cell_id(kind, key, 1) in ids
    # triton_loose is held by the combined bundle alone, so no figure of it is required or allowed.
    assert not [cell for cell in notebook["cells"] if "triton_loose" in json.dumps(cell)]
    _check_attribution(tmp_path, notebook)


RAW_ID = "year.2_event_type.compound_event_id.1"


def _markdown(cell_id, source):
    return {"cell_type": "markdown", "id": cell_id, "source": source, "metadata": {}}


def test_attribution_check_accepts_plain_event_ids_and_refuses_a_raw_one_in_any_visible_text(tmp_path):
    plain = f"The coupled model, Isabel ({plain_event_id(RAW_ID)}), drawn binned."
    notebook = _attribution_notebook(tmp_path)
    notebook["cells"] += [_markdown("caption", plain)]
    _check_attribution(tmp_path, notebook)  # a plain id is the display form
    for where, cell in {
        "markdown caption": _markdown("caption-raw", f"The coupled model, Isabel ({RAW_ID}), drawn binned."),
        "lookup table in a markdown output": _code(
            "lookup", "display(Markdown(lookup))", _output(**{"text/markdown": f"| 1 | {RAW_ID} |"})
        ),
        "lookup table in an html output": _code(
            "lookup-html", "display(table)", _output(**{"text/html": _html(["Event"], [RAW_ID])})
        ),
    }.items():
        marked = _attribution_notebook(tmp_path)
        marked["cells"].append(cell)
        with pytest.raises(ValueError, match=rf"1 cells show a raw event id.*first ten: {re.escape(cell['id'])}"):
            _check_attribution(tmp_path, marked)
        assert where  # each case names the surface it covers


def test_the_raw_event_id_check_reads_no_provenance_json_and_counts_cells():
    provenance = _code("provenance-record", "display(w)", _json({"events": [RAW_ID]}))
    check_no_raw_event_ids([provenance])  # the id is the data key of a witness, not display text
    cells = [_markdown(f"text-{n:02d}", RAW_ID) for n in range(12)]
    with pytest.raises(ValueError, match=r"12 cells show a raw event id.*first ten: text-00, .*, text-09$"):
        check_no_raw_event_ids(cells)


@pytest.mark.parametrize("kind", list(ALL_EVENTS_GRIDS))
def test_attribution_check_requires_each_driver_all_events_figure(tmp_path, kind):
    notebook = _attribution_notebook(tmp_path)
    cell_id = figure_cell_id(kind, ())
    assert cell_id in {cell["id"] for cell in notebook["cells"]}
    with pytest.raises(ValueError, match=f"Missing figure for {kind} .*{cell_id}"):
        _check_attribution(tmp_path, _without(notebook, {cell_id}))


@pytest.mark.parametrize("problem", ["swap", "move-first", "move-last", "duplicate", "two-images"])
def test_attribution_check_refuses_displaced_or_damaged_all_events_figures(tmp_path, problem):
    notebook = _attribution_notebook(tmp_path)
    cells = notebook["cells"]
    first_id, *_, last_id = (figure_cell_id(kind, ()) for kind in ALL_EVENTS_GRIDS)
    first_at = next(i for i, cell in enumerate(cells) if cell["id"] == first_id)
    last_at = next(i for i, cell in enumerate(cells) if cell["id"] == last_id)
    if problem == "swap":
        cells[first_at], cells[last_at] = cells[last_at], cells[first_at]
        message = "first 3 required figure products in order"
    elif problem in ("move-first", "move-last"):
        cells.append(cells.pop(first_at if problem == "move-first" else last_at))
        message = "first 3 required figure products in order"
    elif problem == "duplicate":
        cells.append(cells[last_at].copy())
        message = "invalid or duplicate cell ID"
    else:
        cells[first_at]["outputs"].append(cells[first_at]["outputs"][0])
        message = "exactly one executed image"
    with pytest.raises(ValueError, match=message):
        _check_attribution(tmp_path, notebook)


@pytest.mark.parametrize("kind", list(ALL_EVENTS_GRIDS))
@pytest.mark.parametrize("problem", [
    "no-depth-heading", "no-depth-bar", "no-fraction-bar", "no-zero-swatch", "no-driver", "compound-depth", "old-grid", "too-wide", "too-tall", "no-record",
])
def test_attribution_check_refuses_an_all_events_figure_without_the_combined_depth_maps_and_bar(tmp_path, kind, problem):
    notebook = _attribution_notebook(tmp_path)
    cell = next(c for c in notebook["cells"] if c["id"] == figure_cell_id(kind, ()))
    _check_attribution(tmp_path, notebook)
    driver = kind.removeprefix("attribution-all-events-").capitalize()
    texts, grid, size = [*ALL_EVENTS_TEXTS, driver], ALL_EVENTS_GRIDS[kind], (504, 591)
    if problem == "no-depth-heading":
        texts.remove("Combined depth")
    elif problem == "no-depth-bar":
        texts.remove("Peak flood depth (m)")
    elif problem == "no-fraction-bar":
        texts.remove("Fraction of combined depth (unitless)")
    elif problem == "no-zero-swatch":
        texts.remove("0% attribution")
    elif problem == "no-driver":
        texts.remove(driver)
    elif problem == "compound-depth":
        texts[0] = "Compound depth"
    elif problem == "old-grid":
        grid = "6x4"  # the layout that drew all three drivers in one figure
    elif problem == "too-wide":
        size = (1101, 600)
    elif problem == "too-tall":
        size = (600, 651)
    if problem == "no-record":
        import io

        from PIL import Image

        with io.BytesIO() as out:
            Image.new("RGB", (504, 591)).save(out, format="PNG")  # an image displayed with display_figure: no record
            cell["outputs"] = [_output(**{"image/png": base64.b64encode(out.getvalue()).decode()})]
        match = "drawn-text record"
    else:
        cell["outputs"] = [_output(**{"image/png": all_events_png(kind, texts=texts, grid=grid, size=size)})]
        match = "does not draw the labels|never the combined depth|panel grid|over 1100"
    with pytest.raises(ValueError, match=match):
        _check_attribution(tmp_path, notebook)


def test_attribution_check_ignores_exploration_and_existing_product_order(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    cells = notebook["cells"]
    rows_id = figure_cell_id("attribution-all-events-pluvial", ())
    rows_at = next(i for i, cell in enumerate(cells) if cell["id"] == rows_id)
    # Exploration before and between the new figure products must not affect required figure order.
    cells.insert(rows_at, _cell("explore-first", _output(**{"image/png": "cG5n"})))
    cells.insert(rows_at + 2, _cell("explore-second", _output(**{"image/png": "cG5n"})))
    # Existing products still have no ordering requirement.
    cells[rows_at + 5], cells[rows_at + 6] = cells[rows_at + 6], cells[rows_at + 5]
    _check_attribution(tmp_path, notebook)


def test_attribution_check_no_longer_requires_a_phase_and_ignores_a_withdrawn_one(tmp_path):
    notebook = _attribution_notebook(tmp_path, _nb02(phase='"distributions"'))
    _check_attribution(tmp_path, notebook)


def test_attribution_check_derives_its_requirements_from_the_manifests_not_the_notebook(tmp_path):
    notebook = _attribution_notebook(tmp_path, _nb02(network_statistics="DEFAULT_STATISTICS"))
    _check_attribution(tmp_path, notebook)
    assert ("link", "max_velocity") in {tuple(item) for item in DEFAULT_STATISTICS}  # absent from the manifests
    extra = _figure_cell("attribution-network-point", (PROJECT, "tritonswmm", "link", "max_velocity"), 1)
    notebook["cells"].append(extra)
    with pytest.raises(ValueError, match="Unexpected figure cell IDs"):
        _check_attribution(tmp_path, notebook)


def test_attribution_check_accepts_exploration_views_and_refuses_other_extra_figures(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    explore = _figure_cell("attribution-point", (PROJECT, "tritonswmm"), 5)
    explore["id"] = "explore-0"
    notebook["cells"].append(explore)
    _check_attribution(tmp_path, notebook)
    # A CI figure at a target outside ci_targets is no product, so it is refused as an extra figure.
    ten_year = _figure_cell("attribution-spread", (PROJECT, "tritonswmm"), 10)
    with pytest.raises(ValueError, match="Unexpected figure cell IDs: " + ten_year["id"]):
        _check_attribution(tmp_path, {**notebook, "cells": [*notebook["cells"], ten_year]})


def test_attribution_check_refuses_a_notebook_missing_any_one_product(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    entries = _attribution_entries(tmp_path, _nb02())
    assert len(entries) == len(notebook["cells"]) - 3  # beside the disclaimer, the parameters and q3 heading cells
    assert {entry.kind for entry in entries if "sensitivity" in entry.kind} and TABLE_KIND in {
        entry.kind for entry in entries
    }
    for entry in entries:
        what = "table" if entry.kind == TABLE_KIND else "figure"
        with pytest.raises(ValueError, match=f"Missing {what} for {re.escape(entry.kind)}.*{entry.cell_id}"):
            _check_attribution(tmp_path, _without(notebook, {entry.cell_id}))


@pytest.mark.parametrize("problem", ["text-output", "no-image", "table-without-html", "two-images"])
def test_attribution_check_refuses_a_damaged_product_cell(tmp_path, problem):
    notebook = _attribution_notebook(tmp_path)
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    ten_year = figure_cell_id("attribution-point", (PROJECT, "tritonswmm", "binned"), 10)
    table = next(cell_id for cell_id in cells if cell_id.startswith(TABLE_KIND))
    if problem == "text-output":
        cells[ten_year]["outputs"].append(_output(**{"text/markdown": "tritonswmm - point attribution"}))
        message = f"required figure cell {ten_year} carries a text output"
    elif problem == "no-image":
        cells[ten_year]["outputs"] = [_output(**{"text/plain": "Figure(1000x500)"})]
        message = "Missing figure for attribution-point.*" + ten_year
    elif problem == "table-without-html":
        cells[table]["outputs"] = [_output(**{"text/plain": "dataframe"})]
        message = "Missing table for " + TABLE_KIND
    else:
        cells[ten_year]["outputs"].append(cells[ten_year]["outputs"][0])
        message = "exactly one executed image"
    with pytest.raises(ValueError, match=message):
        _check_attribution(tmp_path, notebook)


def test_attribution_check_refuses_a_table_that_sits_in_another_cell(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    table = next(cell for cell in notebook["cells"] if cell["id"].startswith(TABLE_KIND))
    table["id"] = "some-other-cell"
    with pytest.raises(ValueError, match="Missing table for " + TABLE_KIND):
        _check_attribution(tmp_path, notebook)


def test_attribution_check_reads_its_parameters_only_through_the_dr39_contract(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    parameters = notebook["cells"][1]
    parameters["source"] = [_nb02(network_statistics="SOME_OTHER_NAME")]
    with pytest.raises(ValueError, match="network_statistics"):
        _check_attribution(tmp_path, notebook)
    parameters["source"] = [_nb02(ci_targets=None)]
    with pytest.raises(ValueError, match="ci_targets"):
        _check_attribution(tmp_path, notebook)
    notebook["cells"].insert(2, _code("again", "x = 1\n", tags=("parameters",)))
    with pytest.raises(ValueError, match="exactly one parameters cell, found 2"):
        _check_attribution(tmp_path, notebook)


def test_both_product_checks_refuse_an_entry_kind_outside_products_kinds(tmp_path, monkeypatch):
    bogus = ProductEntry("bogus-cell", "no-such-kind", (PROJECT,))
    notebook = _attribution_notebook(tmp_path)
    real = notebook_check.attribution_notebook_products
    monkeypatch.setattr(notebook_check, "attribution_notebook_products", lambda *a: (*real(*a), bogus))
    with pytest.raises(ValueError, match="no-such-kind.*products.KINDS"):
        _check_attribution(tmp_path, notebook)
    path, config, _ = _rescoped(tmp_path / "hazard")
    real_hazard = notebook_check.hazard_notebook_products
    monkeypatch.setattr(notebook_check, "hazard_notebook_products", lambda *a: (*real_hazard(*a), bogus))
    with pytest.raises(ValueError, match="no-such-kind.*products.KINDS"):
        check_hazard_products(path, config, tmp_path / "hazard")


# --- DR-36: the hazard product check on a rescoped notebook 01 -------------------------------------

FULL_GROUPS = _network_groups(exchange=True)


def _nb01(**changes):
    """The tagged parameters cell of notebook 01 (P1 of table T38) for the combined fixture."""
    contrasts = ", ".join(f'(("{PROJECT}", "{left}"), ("{PROJECT}", "{right}"))' for left, right in CONTRASTS)
    values = {
        "projects": f'("{PROJECT}",)',
        "contrasts": f"({contrasts})",
        "network_contrasts": f'((("{PROJECT}", "tritonswmm"), ("{PROJECT}", "swmm_only")),)',
    }
    return _parameters_cell(NB01, **(values | changes))


def _write_estate(root, head):
    """The combined identity receipt and the watershed record the checker reads below the estate root."""
    receipt = {
        "role": "combined",
        "manifest_sha256": "0" * 64,
        "source": "ssh",
        "local_path": "/data/tree",
        "analysis_id": "a",
        "hhemt_producing_sha": "b" * 12,
        "hhemt_producing_version": "1",
        "rsync_verified": "",
        "digests": {},
        "head_difference": head,
        "written_at": "2026-12-05T00:00:00",
    }
    folder = root / "experiments" / "fast_track_eda"
    (folder / "manifests" / PROJECT).mkdir(parents=True, exist_ok=True)
    (folder / "manifests" / PROJECT / "tree_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    (folder / "watershed").mkdir(parents=True, exist_ok=True)
    (folder / "watershed" / "OUTLINE.json").write_text(json.dumps(OUTLINE_RECORD), encoding="utf-8")


def _hazard_entries(config, source, head):
    parameters = parameters_from_cell(source, "01", config)
    return hazard_notebook_products(_manifest(config), parameters, {"head_difference": head}, OUTLINE_RECORD)


def _rescoped(root, *, head="available", source=None):
    """A synthetic executed rescoped notebook 01: its G6 witnesses, its parameters cell, every product of it.

    Returns the notebook path, the combined config path and the entries; ``root`` is also the estate root.
    """
    path, config_path = _baseline(root, groups=FULL_GROUPS)
    _write_estate(root, head)
    source = source or _nb01()
    entries = _hazard_entries(load_config(config_path), source, head)
    witnesses = json.loads(path.read_text())["cells"][:3]  # the disclaimer, the provenance and the inventory
    cells = [
        *witnesses,
        _code("parameters", source, tags=("parameters",)),
        *map(_product_cell, entries),
        *_headings("01"),
    ]
    return _save(root, "rescoped.ipynb", _notebook(*cells)), config_path, entries


def _full_sequence(path, config, estate):
    """The AC-C15-1 sequence: the shared scan, the G6 claims, then the product table."""
    scan_cells(json.loads(path.read_text())["cells"], INVENTORY_KEY)
    check_hazard_baseline(path, config)
    check_hazard_products(path, config, estate)


def test_a_complete_rescoped_notebook_01_passes_the_full_sequence_under_both_head_states(tmp_path):
    kinds = {}
    for head in ("available", "unavailable: no head series"):
        root = tmp_path / head[:5]
        path, config, entries = _rescoped(root, head=head)
        _full_sequence(path, config, root)
        main(["--hazard-products", str(path), "--combined", str(config), "--estate", str(root)])
        kinds[head] = {entry.kind for entry in entries}
    available, unavailable = kinds["available"], kinds["unavailable: no head series"]
    assert {"head-difference", "head-difference-contrast"} <= available - unavailable
    assert "duration-proxy" in available & unavailable  # the proxy products are required either way
    assert not {"contrast", "area", "network-contrast"} & available  # the replaced cells are not products


def test_a_rescoped_notebook_01_is_refused_when_any_one_product_is_removed(tmp_path):
    path, config, entries = _rescoped(tmp_path)
    notebook = json.loads(path.read_text())
    for entry in entries:
        broken = _save(tmp_path, "broken.ipynb", _without(notebook, {entry.cell_id}))
        with pytest.raises(ValueError, match=f"Missing figure for {re.escape(entry.kind)}.*{entry.cell_id}"):
            check_hazard_products(broken, config, tmp_path)


def test_a_rescoped_notebook_01_is_refused_when_a_replaced_per_target_cell_is_added(tmp_path):
    path, config, _ = _rescoped(tmp_path)
    notebook = json.loads(path.read_text())
    pair = ((PROJECT, "tritonswmm"), (PROJECT, "triton_only"))
    for replaced in (
        _figure_cell("contrast", pair, 1),
        _figure_cell("area", (PROJECT, "tritonswmm"), None, 18),
        _figure_cell("network-contrast", (PROJECT, "tritonswmm", "swmm_only", "link", "max_flow"), 1),
    ):
        padded = _save(tmp_path, "padded.ipynb", {**notebook, "cells": [*notebook["cells"], replaced]})
        with pytest.raises(ValueError, match="Unexpected figure cell IDs: " + replaced["id"]):
            check_hazard_products(padded, config, tmp_path)


def test_the_head_state_of_the_receipt_decides_between_the_head_difference_and_the_proxy_products(tmp_path):
    path, config, _ = _rescoped(tmp_path, head="available")
    _write_estate(tmp_path, "unavailable: the series was not recorded")
    with pytest.raises(ValueError, match="Unexpected figure cell IDs: head-difference"):
        check_hazard_products(path, config, tmp_path)
    path, config, _ = _rescoped(tmp_path, head="unavailable: the series was not recorded")
    _write_estate(tmp_path, "available")
    with pytest.raises(ValueError, match="Missing figure for head-difference"):
        check_hazard_products(path, config, tmp_path)


def test_p1_gives_the_six_exchange_small_multiples_and_the_g6_products_and_each_dr27_one_is_required(tmp_path):
    path, config_path, entries = _rescoped(tmp_path)
    config = load_config(config_path)
    mapping = parameters_from_cell(_nb01(), "01", config)  # the cell as C15 writes it, read as source
    assert mapping["network_statistics"] == (*DEFAULT_STATISTICS, *NOTEBOOK_01_ONLY_STATISTICS)
    exchange = [entry for entry in entries if entry.kind == "exchange-magnitude"]
    assert [entry.key[2] for entry in exchange] == [tuple(item) for item in EXCHANGE_STATISTICS]
    assert len(EXCHANGE_STATISTICS) == 6 and len(NOTEBOOK_01_ONLY_STATISTICS) == 4  # two landed and four of DR-27
    kinds = [entry.kind for entry in entries]
    # G6: one paired comparison per default and per target, the threshold pairs and the threshold products.
    assert kinds.count("network-paired-comparison") == len(DEFAULT_PAIRED_COMPARISONS) * len(mapping["targets"])
    assert {"network-threshold-agreement", "network-minimum-exceedance", "network-bounds"} <= set(kinds)
    assert len(DEFAULT_THRESHOLD_PAIRS) <= kinds.count("network-threshold-agreement")
    notebook = json.loads(path.read_text())
    for statistic in NOTEBOOK_01_ONLY_STATISTICS:
        (entry,) = (e for e in exchange if e.key[2] == tuple(statistic))
        broken = _save(tmp_path, "broken.ipynb", _without(notebook, {entry.cell_id}))
        with pytest.raises(ValueError, match=f"Missing figure for exchange-magnitude.*{statistic.variable}"):
            check_hazard_products(broken, config_path, tmp_path)


def test_a_cell_assigning_a_t36_key_any_other_non_literal_name_is_refused_naming_the_key(tmp_path):
    path, config, _ = _rescoped(tmp_path)
    notebook = json.loads(path.read_text())
    parameters = next(cell for cell in notebook["cells"] if cell["id"] == "parameters")
    for key, value in (
        ("network_thresholds", "THRESHOLDS_OF_MINE"),
        ("network_paired_comparisons", "DEFAULT_THRESHOLDS"),
    ):
        parameters["source"] = [_nb01(**{key: value})]
        with pytest.raises(ValueError, match=key):
            check_hazard_products(_save(tmp_path, "named.ipynb", notebook), config, tmp_path)
    parameters["source"] = [_nb01(network_statistics="DEFAULT_STATISTICS")]
    with pytest.raises(ValueError, match="coupling_exchange_peak_to_network"):
        check_hazard_products(_save(tmp_path, "named.ipynb", notebook), config, tmp_path)


def test_the_hazard_products_check_names_a_missing_receipt_or_outline(tmp_path):
    path, config, _ = _rescoped(tmp_path)
    receipt = tmp_path / "experiments" / "fast_track_eda" / "manifests" / PROJECT / "tree_receipt.json"
    data = json.loads(receipt.read_text())
    del data["role"]
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="role: missing field"):
        check_hazard_products(path, config, tmp_path)
    _write_estate(tmp_path, "available")
    outline = tmp_path / "experiments" / "fast_track_eda" / "watershed" / "OUTLINE.json"
    outline.write_text(json.dumps({"path": "x", "source": "y", "crs": "EPSG:32147"}))
    with pytest.raises(ValueError, match="OUTLINE.json lacks label"):
        check_hazard_products(path, config, tmp_path)


def test_check_notebook_still_passes_the_landed_notebook_01_of_estate_3c76e78(tmp_path):
    estate = os.environ.get("FFT_PROJECTS")
    if not estate:
        pytest.skip("FFT_PROJECTS names no estate checkout")
    shown = subprocess.run(
        [
            "git",
            "-C",
            estate,
            "show",
            "3c76e78:experiments/fast_track_eda/notebooks/01_hazard_and_infrastructure.ipynb",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if shown.returncode:
        pytest.skip(f"estate commit 3c76e78 is not available in {estate}")
    path = tmp_path / "landed.ipynb"
    path.write_text(shown.stdout, encoding="utf-8")
    check_notebook(path)
    main([str(path)])


# --- DR-21: the hazard baseline check -------------------------------------------------------------


def _baseline(tmp_path, *, exchange=True, contrasts=CONTRASTS, drop_paired=False, manifest_exchange=True, groups=None):
    """Notebook 01 on the four-model baseline; returns (notebook path, combined config path)."""
    groups = groups or {EXCHANGE_GROUP: ["max_depth", *(EXCHANGE_VARIABLES if manifest_exchange else ())]}
    config = _write_project(tmp_path, PROJECT, LOOSE_EXPERIMENT, FAMILIES, groups)
    digest = file_digest(tmp_path / "experiments" / "fast_track_eda" / "bundles" / PROJECT / "MANIFEST.json")
    hazard = _hazard(contrasts)
    network = synthetic_network(PROJECT, YEARS, exchange=exchange)
    if drop_paired:
        del network.paired_comparisons[PROJECT, DEFAULT_PAIRED_COMPARISONS[0]]
    inventory = notebook_inventory(hazard, network)
    provenance = {
        "toolkit_commit": "0" * 40,
        "bundles": {PROJECT: {"manifest_sha256": digest, "coverage_years": list(YEARS)}},
        "seed": 42,
    }
    cells = [DISCLAIMER, _code("provenance", "", _json(provenance)), _code("inventory", "", _json(inventory))]
    for key in hazard.families:
        for target in TARGETS:
            for kind in ("binned", "continuous", "ci-width"):
                cells.append(_figure_cell(kind, key, target, 18 if target == 10 else None))
        cells.append(_figure_cell("area", key, None, 18))
    for pair in hazard.contrasts:
        cells.extend(_figure_cell("contrast", pair, target, 18 if target == 10 else None) for target in TARGETS)
    for spec in _network_maps(inventory[INVENTORY_KEY]["network"]):
        cells.append(_figure_cell(spec.kind, spec.key, spec.target, 18 if spec.needs_caption else None))
    return _save(tmp_path, "01.ipynb", _notebook(*cells)), config


def test_notebook_01_result_is_unchanged_on_a_complete_notebook_and_on_one_missing_a_figure(tmp_path):
    path, _ = _baseline(tmp_path)
    check_notebook(path)
    main([str(path)])
    notebook = json.loads(path.read_text())
    area = figure_cell_id("area", (PROJECT, "triton_loose"))
    notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"] != area]
    missing = _save(tmp_path, "missing.ipynb", notebook)
    with pytest.raises(ValueError, match="Missing figure image for area"):
        check_notebook(missing)
    with pytest.raises(SystemExit) as exit_info:
        main([str(missing)])
    assert exit_info.value.code == 1


def test_baseline_check_passes_a_complete_four_model_notebook(tmp_path):
    path, config = _baseline(tmp_path)
    check_notebook(path)
    check_hazard_baseline(path, config)
    main(["--hazard-baseline", str(path), "--combined", str(config)])


def test_baseline_check_refuses_a_notebook_bound_to_another_manifest(tmp_path):
    path, config = _baseline(tmp_path)
    notebook = json.loads(path.read_text())
    notebook["cells"][1]["outputs"][0]["data"]["application/json"]["bundles"][PROJECT]["manifest_sha256"] = "0" * 64
    path.write_text(json.dumps(notebook))
    check_notebook(path)  # the figure scan cannot see which manifest the notebook was bound to
    with pytest.raises(ValueError, match="another manifest"):
        check_hazard_baseline(path, config)


def test_baseline_check_refuses_exchange_deleted_from_the_inventory_and_the_cells_together(tmp_path):
    path, config = _baseline(tmp_path, exchange=False)
    check_notebook(path)  # coordinated deletion: the notebook is internally complete
    with pytest.raises(ValueError, match="coupling_exchange_peak_to_surface"):
        check_hazard_baseline(path, config)


def test_baseline_check_refuses_a_manifest_without_the_recorded_exchange_variables(tmp_path):
    path, config = _baseline(tmp_path, exchange=False, manifest_exchange=False)
    check_notebook(path)
    with pytest.raises(ValueError, match="manifest group /tritonswmm/swmm_node lacks.*coupling_exchange_peak"):
        check_hazard_baseline(path, config)


def test_baseline_check_refuses_a_missing_loose_contrast(tmp_path):
    path, config = _baseline(tmp_path, contrasts=(CONTRASTS[0], CONTRASTS[2]))
    check_notebook(path)  # every family is still contrasted with another
    with pytest.raises(ValueError, match="lacks the contrast tritonswmm minus triton_loose"):
        check_hazard_baseline(path, config)


def test_baseline_check_refuses_a_missing_paired_comparison(tmp_path):
    path, config = _baseline(tmp_path, drop_paired=True)
    check_notebook(path)
    with pytest.raises(ValueError, match="paired comparison coupling_exchange_volume_to_surface"):
        check_hazard_baseline(path, config)


# --- DR-16: the agreement check -------------------------------------------------------------------


def _git(root, *args):
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.org",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _toolkit(tmp_path, edits):
    """A temporary git repository with the producer modules; one commit per edit, the first of them plain."""
    root = tmp_path / "toolkit"
    package = root / "fast_track_eda"
    package.mkdir(parents=True)
    _git(root, "init", "-q")
    commits = []
    sources = {
        "config.py": "ROLES = {}\n",
        "bundle.py": "def load():\n    return 1\n",
        "hazard.py": "def rank(values):\n    return sorted(values)\n",
        "bootstrap.py": "SEED = 1\n",
        "network.py": "class Plan:\n    def run(self):\n        return 2\n",
    }
    for module, source in sources.items():
        (package / module).write_text(source)
    for message, changes in [("producers", {}), *edits]:
        for module, source in changes.items():
            (package / module).write_text(source)
        (root / "note.txt").write_text(message)
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", message)
        commits.append(_git(root, "rev-parse", "HEAD"))
    return root, commits


ROW = [PROJECT, "tritonswmm", ["link", "max_flow"]]


def _agreement(tmp_path, first_commit, second_commit, *, edit=lambda one, two: None, rows=()):
    one = {
        "toolkit_commit": first_commit,
        "bundles": {PROJECT: {"manifest_sha256": "a" * 64, "coverage_years": list(YEARS)}},
        "seed": 42,
        "samples": 500,
        "ci_alpha": 0.1,
    }
    two = {
        **one,
        "toolkit_commit": second_commit,
        "targets": [1, 2, 5, 10],
        "network_statistics_present": [ROW, [PROJECT, "swmm_only", ["link", "max_flow"]]],
        "bundles": {
            PROJECT: dict(one["bundles"][PROJECT]),
            "coastal": {"manifest_sha256": "b" * 64, "coverage_years": list(YEARS)},
        },
    }
    statistics = [ROW, ["other", "x", ["link", "y"]], [PROJECT, "swmm_only", ["link", "max_flow"]], *rows]
    inventory = {INVENTORY_KEY: {"network": {"targets": [1, 2, 5, 10], "statistics": statistics}}}
    edit(one, two)
    parameters = _code("parameters", _parameters_cell(NB02, combined_project=f'"{PROJECT}"'), tags=("parameters",))
    first = _notebook(_code("provenance", "", _json(one)), _code("inventory", "", _json(inventory)))
    second = _notebook(parameters, _code("provenance", "", _json(two)))
    return _save(tmp_path, "01.ipynb", first), _save(tmp_path, "02.ipynb", second)


def test_agreement_admits_an_identical_producer_and_a_blank_line_only_delta(tmp_path):
    root, commits = _toolkit(
        tmp_path,
        [
            (
                "blank lines and a comment",
                {"network.py": "class Plan:\n\n    def run(self):\n        # same\n        return 2\n"},
            ),
            ("another file", {"config.py": "ROLES = {'x': 1}\n"}),
        ],
    )
    for second in (commits[0], commits[1]):
        first_path, second_path = _agreement(tmp_path, commits[0], second)
        check_agreement(first_path, second_path, toolkit=root)
    # config.py changed in the last commit: that is a producer delta, refused below.
    first_path, second_path = _agreement(tmp_path, commits[0], commits[2])
    with pytest.raises(ValueError, match="config.py differs"):
        check_agreement(first_path, second_path, toolkit=root)


def test_agreement_refuses_a_changed_method_body(tmp_path):
    root, commits = _toolkit(
        tmp_path, [("changed body", {"network.py": "class Plan:\n    def run(self):\n        return 3\n"})]
    )
    first_path, second_path = _agreement(tmp_path, commits[0], commits[1])
    with pytest.raises(ValueError, match="network.py differs"):
        check_agreement(first_path, second_path, toolkit=root)
    # The same notebooks agree when both name the commit before the change.
    first_path, second_path = _agreement(tmp_path, commits[0], commits[0])
    check_agreement(first_path, second_path, toolkit=root)


def test_agreement_refuses_a_missing_witness(tmp_path):
    root, commits = _toolkit(tmp_path, [])
    first_path, second_path = _agreement(tmp_path, commits[0], commits[0], edit=lambda one, two: two.pop("seed"))
    with pytest.raises(ValueError, match="missing witness seed"):
        check_agreement(first_path, second_path, toolkit=root)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("seed", lambda one, two: two.update(seed=43)),
        ("samples", lambda one, two: two.update(samples=100)),
        ("ci_alpha", lambda one, two: two.update(ci_alpha=0.05)),
        ("targets", lambda one, two: two.update(targets=[1, 2, 5])),
        (
            "manifest_sha256",
            lambda one, two: two["bundles"][PROJECT].update(manifest_sha256="c" * 64),
        ),
        ("coverage_years", lambda one, two: two["bundles"][PROJECT].update(coverage_years=[2001])),
        ("network statistic rows", lambda one, two: two.update(network_statistics_present=[ROW])),
    ],
)
def test_agreement_refuses_a_disagreeing_input(tmp_path, name, change):
    root, commits = _toolkit(tmp_path, [])
    first_path, second_path = _agreement(tmp_path, commits[0], commits[0], edit=change)
    with pytest.raises(ValueError, match=f"disagree on {name}"):
        check_agreement(first_path, second_path, toolkit=root)


ONLY_ROWS = [[PROJECT, "tritonswmm", ["node", item.variable]] for item in NOTEBOOK_01_ONLY_STATISTICS]


def test_agreement_passes_a_pair_differing_only_in_the_notebook_01_only_rows(tmp_path):
    root, commits = _toolkit(tmp_path, [])
    one, two = _agreement(tmp_path, commits[0], commits[0], rows=ONLY_ROWS)
    assert all(
        row
        in json.loads(one.read_text())["cells"][1]["outputs"][0]["data"]["application/json"][INVENTORY_KEY]["network"][
            "statistics"
        ]
        for row in ONLY_ROWS
    )
    check_agreement(one, two, toolkit=root)


def test_agreement_refuses_a_pair_missing_a_shared_row_or_differing_in_another_row(tmp_path):
    root, commits = _toolkit(tmp_path, [])
    # Notebook 02 lacks a row both notebooks share: refused although notebook 01's extra rows are declared.
    one, two = _agreement(
        tmp_path,
        commits[0],
        commits[0],
        rows=ONLY_ROWS,
        edit=lambda a, b: b.update(network_statistics_present=[ROW]),
    )
    with pytest.raises(ValueError, match="disagree on network statistic rows"):
        check_agreement(one, two, toolkit=root)
    # An extra row of notebook 01 outside the declared four is a disagreement.
    other = [PROJECT, "tritonswmm", ["node", "hours_flooded"]]
    one, two = _agreement(tmp_path, commits[0], commits[0], rows=[*ONLY_ROWS, other])
    with pytest.raises(ValueError, match="disagree on network statistic rows"):
        check_agreement(one, two, toolkit=root)


# --- the command line -----------------------------------------------------------------------------


def test_the_command_line_takes_exactly_one_mode(tmp_path, capsys):
    path, config = _baseline(tmp_path)
    for argv in (
        [],
        [str(path), "--hazard-baseline", str(path), "--combined", str(config)],
        ["--hazard-baseline", str(path)],
        ["--hazard-products", str(path), "--combined", str(config)],
        ["--hazard-products", str(path), "--estate", str(tmp_path)],
        ["--hazard-products", str(path), "--hazard-baseline", str(path), "--combined", str(config)],
    ):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 2
    main([str(path)])
    main(["--hazard-baseline", str(path), "--combined", str(config)])
    assert capsys.readouterr().out.splitlines() == [
        f"{path}: TO-4 notebook structure passed",
        f"{path}: G6 baseline obligations passed",
    ]


def test_the_command_line_reports_a_refusal_with_status_1(tmp_path, capsys):
    path, config = _baseline(tmp_path, exchange=False)
    with pytest.raises(SystemExit) as exit_info:
        main(["--hazard-baseline", str(path), "--combined", str(config)])
    assert exit_info.value.code == 1
    assert "coupling_exchange_peak_to_surface" in capsys.readouterr().err


def test_the_command_line_reports_a_hazard_products_refusal_with_status_1(tmp_path, capsys):
    path, config, entries = _rescoped(tmp_path)
    broken = _save(tmp_path, "broken.ipynb", _without(json.loads(path.read_text()), {entries[0].cell_id}))
    with pytest.raises(SystemExit) as exit_info:
        main(["--hazard-products", str(broken), "--combined", str(config), "--estate", str(tmp_path)])
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith(f"{broken}: Missing figure for {entries[0].kind}")


def test_the_command_line_runs_the_attribution_and_agreement_modes(tmp_path, capsys, monkeypatch):
    configs = _attribution_configs(tmp_path)
    notebook = _save(tmp_path, "attribution.ipynb", _attribution_notebook(tmp_path))
    main(
        [
            "--attribution",
            str(notebook),
            "--combined",
            str(configs["combined"]),
            "--coastal",
            str(configs["coastal"]),
            "--pluvial",
            str(configs["pluvial"]),
        ]
    )
    root, commits = _toolkit(tmp_path, [])
    first_path, second_path = _agreement(tmp_path, commits[0], commits[0])
    monkeypatch.setattr(notebook_check, "TOOLKIT_ROOT", root)
    main(["--agreement", str(first_path), str(second_path)])
    assert capsys.readouterr().out.splitlines() == [f"{notebook}: TO-7 notebook structure passed", "agreement passed"]


# --- DR-45: notebook 03 and the resolution checker -------------------------------------------------------

RESOLUTION_MEMBERS = ("full", "t0p05")
INTERIM_LABEL = "interim: members or families missing"


def _write_resolution_estate(root):
    """One member config and one manifest per resolution member below an estate root."""
    for member in RESOLUTION_MEMBERS:
        project = f"norfolk_resolution_{member}"
        directory = root / "experiments" / "fast_track_eda" / "bundles" / project
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {
            "experiment": f"member_{member}",
            "driver_role": "resolution",
            "member": member,
            "groups": {"tritonswmm/surface/summary": ["max_flood_depth"]},
            "network": {"families": ["tritonswmm", "swmm_only"], "groups": _network_groups(exchange=True)},
        }
        (directory / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
        config = root / "projects" / f"{project}.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            yaml.safe_dump(
                {
                    "project": project,
                    "datatree": f"/rivanna/{project}/analysis_datatree.zarr",
                    "event_index": "/rivanna/events.csv",
                    "expected_experiment": f"member_{member}",
                    "expected_role": "resolution",
                    "expected_families": ["tritonswmm"],
                    "network_families": ["tritonswmm", "swmm_only"],
                    "crs": "EPSG:26918",
                    "swmm_model": f"/rivanna/{project}.inp",
                    "coverage_years": list(YEARS),
                    "bundle_dir": f"experiments/fast_track_eda/bundles/{project}",
                    "member": member,
                    "variant_table": "/rivanna/variant_table.csv",
                }
            ),
            encoding="utf-8",
        )


def _resolution_notebook(root, *, status="full", missing=(), label=False):
    """A synthetic executed notebook 03 holding exactly the products of its record, the record path and the entries."""
    _write_resolution_estate(root)
    rows = {"R-c": {"tritonswmm": "pass"}}
    record = {
        "status": status,
        "missing": list(missing),
        "members": [{"member_id": member, "manifest_sha256": "0" * 64, "rows": rows} for member in RESOLUTION_MEMBERS],
    }
    readiness = root / "readiness.json"
    readiness.write_text(json.dumps(record), encoding="utf-8")
    source = _parameters_cell(NB03)
    manifests = [_manifest(load_config(root / "projects" / f"norfolk_resolution_{m}.yaml")) for m in RESOLUTION_MEMBERS]
    entries = resolution_notebook_products(
        manifests, record, parameters_from_cell(source, "03", SimpleNamespace(coverage_years=YEARS))
    )
    first = dict(DISCLAIMER)
    if label:
        first["source"] = f"{DISCLAIMER['source']} {INTERIM_LABEL}: {', '.join(missing)}"
    cells = [first, _code("parameters", source, tags=("parameters",)), *map(_product_cell, entries), *_headings("03")]
    return _notebook(*cells), readiness, entries


def _spatial_exposure_notebook(root):
    """A synthetic executed NB06, with independently pinned fixture inputs (no source feature data)."""
    _write_resolution_estate(root)
    grid = Grid([0, 3.5], [3.5, 0])
    event_id = "year.1_event_type.compound_event_id.1"
    event_csv = f"event,event_id,year,event_type,event_start\n0,{event_id},2001,compound,2001-01-01T00:00:00\n"
    events_sha = hashlib.sha256(event_csv.encode()).hexdigest()
    rows = []
    manifests = []
    for member in RESOLUTION_MEMBERS:
        config_path = root / "projects" / f"norfolk_resolution_{member}.yaml"
        config = yaml.safe_load(config_path.read_text())
        config["crs"] = "EPSG:32147"
        config_path.write_text(yaml.safe_dump(config))
        bundle_dir = load_config(config_path).bundle_dir
        manifest_path = bundle_dir / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(
            grid={"x": grid.x.tolist(), "y": grid.y.tolist(), "crs": config["crs"]},
            event_ids=[event_id],
            sha256={"events.csv": events_sha},
        )
        manifest_path.write_text(json.dumps(manifest))
        (bundle_dir / "events.csv").write_text(event_csv)
        rows.append({"member_id": member, "manifest_sha256": file_digest(manifest_path)})
        manifests.append(manifest)
    record = {
        "status": "full",
        "missing": [],
        "members": rows,
        "cohort": list(RESOLUTION_MEMBERS),
        "event_count": 1,
        "events_sha256": events_sha,
    }
    readiness = root / "readiness.json"
    readiness.write_text(json.dumps(record))
    outline_folder = root / "experiments" / "fast_track_eda" / "watershed"
    outline_folder.mkdir()
    outline_path = outline_folder / "outline.gpkg"
    outline_path.write_bytes(b"pinned study polygon fixture")
    (outline_folder / "OUTLINE.json").write_text(json.dumps({"path": "outline.gpkg", "label": "watershed"}))
    layers = {}
    for layer in LAYERS_06:
        unit = layer if layer.startswith("tiger_2020_") else "tiger_2020_blocks"
        layers[layer] = {
            "url": "https://example.invalid/0",
            "service_name": layer,
            "service_layer_id": "0",
            "raw_geojson_sha256": "1" * 64,
            "gpkg_sha256": "2" * 64,
            "pages_sha256": ["3" * 64],
            "stored_crs": "EPSG:32147",
            "target_crs": "EPSG:32147",
            "declared_service_transformation": {"pipeline": "fixture"},
            "product_date": None if layer == "vgin_road_centerlines" else "2026-01-01",
            "counts": {
                "n_total": 2,
                "n_empty": 0,
                "n_repaired": 0,
                "n_intersect": 2,
                "n_kept": 1,
                "n_zero_measure_dropped": 1,
                "n_centroid_inside": None if "road" in layer else 1,
                "equivalent_count": 0.8,
            },
            "n_zero_measure_dropped": 1,
            "incidence": {
                "unit_layer": unit,
                "domain_pin": "4" * 64,
                "unit_pin": "5" * 64,
                "domain_centre_outside_weight_share": 0.05,
                "unit_centre_outside_weight_share": 0.04,
                "unit_unassigned_measure": 2.8188973193430797e-10 if layer == "vgin_building_footprints" else 0.0,
            },
        }
    exposure = build_manifest(
        layers,
        grid,
        file_digest(outline_path),
        retrieved_utc="2026-12-08T00:00:00Z",
        transformation={"pipeline": "fixture"},
    )
    exposure_path = root / "exposure.json"
    exposure_path.write_text(json.dumps(exposure))
    source = _parameters_cell(NB06, members=repr(RESOLUTION_MEMBERS))
    parameters = parameters_from_cell(source, "06", SimpleNamespace(coverage_years=YEARS))
    entries = spatial_exposure_notebook_products(manifests, record, exposure, parameters)
    headings = {cell["id"]: cell for cell in _headings("06")}
    note = {"cell_type": "markdown", "id": "technical-note", "source": TECHNICAL_NOTE, "metadata": {}}
    cells = [DISCLAIMER, _code("parameters", source, tags=("parameters",)), headings["spatial"]]
    section = "spatial"
    table_columns = {
        "spatial-stratum-table": ("n_valid",),
        "exposure-layer-summary": ("n_features",),
        "exposure-unit-summary": ("unit_area_clipped_m2",),
        "exposure-event-totals": ("n_features", "event_id"),
        "exposure-frequency-table": ("point",),
        "exposure-provenance": ("n_kept",),
    }
    table_hashes = {}
    for entry in entries:
        if section == "spatial" and entry.kind.startswith("exposure-"):
            cells.extend([note, headings["exposure"]])
            section = "exposure"
        elif section == "exposure" and entry.kind == "exposure-event-frequency":
            cells.append(headings["event-frequency"])
            section = "event-frequency"
        elif entry.kind == "exposure-provenance":
            cells.append({"id": "provenance", "cell_type": "markdown", "source": "## Provenance", "metadata": {}})
        # The caption above every product, a table's included, is the toolkit template of the entry.
        cells.append(
            {
                "cell_type": "markdown",
                "id": caption_cell_id(entry),
                "source": spatial_exposure_caption(entry, parameters),
                "metadata": {},
            }
        )
        if entry.kind in SPATIAL_EXPOSURE_TABLE_KINDS:
            columns = table_columns[entry.kind]
            headers = "".join(f"<th>{header_label(entry.kind, column)}</th>" for column in columns)
            values = "".join(f"<td>{plain_event_id(event_id) if c == 'event_id' else 1}</td>" for c in columns)
            html = f"<table><thead><tr>{headers}</tr></thead><tbody><tr>{values}</tr></tbody></table>"
            table_hashes[entry.cell_id] = hashlib.sha256(html.encode()).hexdigest()
            cells.append(_code(entry.cell_id, "show_table()", _output(**{"text/html": html})))
        else:
            cells.append(_cell(entry.cell_id, _output(**{"image/png": "cG5n"})))
    payload = spatial_exposure_witness(readiness, root, exposure_path, parameters, table_hashes)
    cells.append(_code("provenance-record", "display(witness)", _json(payload)))
    return _notebook(*cells), readiness, exposure_path, entries


def test_spatial_exposure_notebook_accepts_complete_inventory_and_cli(tmp_path, capsys):
    notebook, readiness, exposure, _ = _spatial_exposure_notebook(tmp_path)
    path = _save(tmp_path, "06.ipynb", notebook)
    check_spatial_exposure_notebook(path, readiness, tmp_path, exposure)
    main(
        [
            "--spatial-exposure-products",
            str(path),
            "--readiness",
            str(readiness),
            "--estate",
            str(tmp_path),
            "--exposure-manifest",
            str(exposure),
        ]
    )
    assert "spatial and exposure product set passed" in capsys.readouterr().out


def test_spatial_exposure_accepts_nested_aggregate_header_rowspan_and_scalar_progress(tmp_path):
    notebook, readiness, exposure, _ = _spatial_exposure_notebook(tmp_path)
    cells = notebook["cells"]
    table = next(cell for cell in cells if cell["id"].startswith("exposure-layer-summary-"))
    provenance = _heading(notebook, "provenance-record")
    html = (
        "<table><thead><tr><th><b>Unit</b></th><th>Features</th></tr></thead>"
        "<tbody><tr><td rowspan='2'>all</td><td>2</td></tr><tr><td>1</td></tr></tbody></table>"
    )
    table["outputs"][0]["data"]["text/html"] = html
    witness = provenance["outputs"][0]["data"]["application/json"][SPATIAL_EXPOSURE_INVENTORY_KEY]
    witness["table_sha256"][table["id"]] = hashlib.sha256(html.encode()).hexdigest()
    cells.insert(
        2,
        _code(
            "analysis-incidence",
            "print(progress)",
            {"output_type": "stream", "name": "stdout", "text": "NB06 progress: analysis-incidence 1/8\n"},
        ),
    )
    check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("missing_figure", "Missing figure"),
        ("missing_table", "Missing table"),
        ("wrong_product", "Missing figure"),
        ("duplicate", "duplicate cell ID"),
        ("reorder", "required product order"),
        ("heading_reorder", "section headings are out of order"),
        ("wrong_section", "outside its required section"),
        ("late_provenance", "final section"),
        ("two_images", "exactly one executed image"),
        ("extra_figure", "Unexpected figure"),
        ("extra_table", "Unexpected table"),
        ("extra_rich", "Unexpected rich output"),
        ("unexecuted", "has not executed"),
        ("mixed_table", "HTML-only"),
        ("raw_feature", "publishes per-feature"),
        ("raw_header", "publishes per-feature"),
        ("unknown_source_header", "publishes per-feature"),
        ("raw_geometry_body", "publishes source geometry"),
        ("unlabelled_body_field", "row that does not match"),
        ("raw_stream", "Unexpected stream output"),
        ("raw_figure_text", "exactly one executed image"),
        ("technical_note", "technical-note"),
        ("late_technical_note", "technical-note must precede"),
        ("caption", "Missing preceding caption"),
        ("present_stock", "differs from its template"),
        ("caption_cover", "differs from its template"),
        ("caption_interval", "differs from its template"),
        ("table_caption", "differs from its template"),
        ("plain_header_dropped", "publishes per-feature"),
        ("event_column_wrong", "Event column differs"),
        ("raw_table_value", "show a raw key"),
        ("technical_note_british", "show a raw key"),
        ("wrong_digest", "exposure_manifest_sha256"),
        ("wrong_grid", "manifest grid differs"),
        ("wrong_incidence_unit", "invalid incidence pins"),
        ("wrong_table_digest", "table_sha256"),
        ("no_witness", "one spatial exposure inventory"),
        ("extra_witness_keys", "one spatial exposure inventory"),
        ("wrong_cover", "cover_values"),
        ("wrong_cohort", "members"),
    ],
)
def test_spatial_exposure_notebook_refuses_independent_mutations(tmp_path, mutation, error):
    notebook, readiness, exposure, entries = _spatial_exposure_notebook(tmp_path)
    cells = notebook["cells"]
    figure = next(cell for cell in cells if cell["id"] == entries[0].cell_id)
    table = next(cell for cell in cells if cell["id"].startswith("exposure-layer-summary-"))
    exposure_figure = next(cell for cell in cells if cell["id"].startswith("exposure-layer-shares-"))
    provenance = next(cell for cell in cells if cell["id"] == "provenance-record")
    witness = provenance["outputs"][0]["data"]["application/json"][SPATIAL_EXPOSURE_INVENTORY_KEY]
    if mutation == "missing_figure":
        cells.remove(figure)
    elif mutation == "missing_table":
        cells.remove(table)
    elif mutation == "wrong_product":
        figure["id"] = "spatial-depth-class-incorrect"
    elif mutation == "reorder":
        second = next(cell for cell in cells if cell["id"] == entries[1].cell_id)
        i, j = cells.index(figure), cells.index(second)
        cells[i - 1 : j + 1] = [*cells[j - 1 : j + 1], *cells[i - 1 : i + 1]]
    elif mutation == "heading_reorder":
        i, j = cells.index(_heading(notebook, "spatial")), cells.index(_heading(notebook, "exposure"))
        cells[i], cells[j] = cells[j], cells[i]
    elif mutation == "wrong_section":
        heading = _heading(notebook, "event-frequency")
        cells.remove(heading)
        cells.insert(cells.index(exposure_figure) - 1, heading)
    elif mutation == "late_provenance":
        heading = _heading(notebook, "provenance")
        cells.remove(heading)
        cells.append(heading)
    elif mutation == "duplicate":
        cells.append(deepcopy(figure))
    elif mutation == "two_images":
        figure["outputs"][0]["data"]["image/svg+xml"] = "<svg/>"
    elif mutation == "extra_figure":
        cells.append(_cell("not-a-product", _output(**{"image/png": "cG5n"})))
    elif mutation == "extra_table":
        cells.append(_code("raw-layer", "display(raw)", _output(**{"text/html": "<table></table>"})))
    elif mutation == "extra_rich":
        cells.append(_code("raw-layer", "display(raw)", _json({"feature_id": [1]})))
    elif mutation == "unexecuted":
        figure["execution_count"] = None
    elif mutation == "mixed_table":
        table["outputs"].append(_output(**{"image/png": "cG5n"}))
    elif mutation == "raw_feature":
        table["outputs"][0]["data"]["text/html"] = "<table><thead><tr><th>feature_id</th></tr></thead></table>"
    elif mutation in ("raw_header", "unknown_source_header", "raw_geometry_body", "unlabelled_body_field"):
        html = {
            "raw_header": "<table><thead><tr><th><b>geometry</b></th></tr></thead>"
            "<tbody><tr><td>POINT (1 2)</td></tr></tbody></table>",
            "unknown_source_header": "<table><thead><tr><th>POP100</th></tr></thead>"
            "<tbody><tr><td>42</td></tr></tbody></table>",
            "raw_geometry_body": "<table><thead><tr><th>Unit</th></tr></thead>"
            "<tbody><tr><td><b>POINT</b> (1 2)</td></tr></tbody></table>",
            "unlabelled_body_field": "<table><thead><tr><th>Features</th></tr></thead>"
            "<tbody><tr><td>1</td><td>42</td></tr></tbody></table>",
        }[mutation]
        table["outputs"][0]["data"]["text/html"] = html
        witness["table_sha256"][table["id"]] = hashlib.sha256(html.encode()).hexdigest()
    elif mutation == "raw_stream":
        cells.insert(
            2,
            _code(
                "analysis-incidence",
                "print(clipped)",
                {"output_type": "stream", "name": "stdout", "text": "feature_id geometry\n42 POINT (1 2)\n"},
            ),
        )
    elif mutation == "raw_figure_text":
        figure["outputs"][0]["data"]["text/plain"] = "feature_id geometry\n42 POINT (1 2)\n"
    elif mutation == "technical_note":
        _heading(notebook, "technical-note")["source"] = "Exposure only."
    elif mutation == "late_technical_note":
        note = _heading(notebook, "technical-note")
        cells.remove(note)
        cells.append(note)
    elif mutation == "caption":
        cells.remove(cells[cells.index(figure) - 1])
    elif mutation == "present_stock":
        caption = cells[cells.index(exposure_figure) - 1]
        caption["source"] = caption["source"].replace("present mapped stock", "stock")
    elif mutation == "caption_cover":
        caption = cells[cells.index(exposure_figure) - 1]
        caption["source"] = caption["source"].replace("any covered cell, ", "")
    elif mutation == "caption_interval":
        frequency = next(cell for cell in cells if cell["id"].startswith("exposure-event-frequency-"))
        caption = cells[cells.index(frequency) - 1]
        caption["source"] = caption["source"].replace("point only at 5/10 years", "intervals")
    elif mutation == "table_caption":
        caption = cells[cells.index(table) - 1]
        caption["source"] = caption["source"].replace("All members", "All the members")
    elif mutation in ("plain_header_dropped", "event_column_wrong", "raw_table_value"):
        totals = next(cell for cell in cells if cell["id"].startswith("exposure-event-totals-"))
        html = {
            # The snake_case source column is no display header of the table.
            "plain_header_dropped": "<table><thead><tr><th>n_features</th><th>Event</th></tr></thead>"
            "<tbody><tr><td>1</td><td>Year 1, combined 1</td></tr></tbody></table>",
            "event_column_wrong": "<table><thead><tr><th>Features</th><th>Event</th></tr></thead>"
            "<tbody><tr><td>1</td><td>Year 1, rain 1</td></tr></tbody></table>",
            "raw_table_value": "<table><thead><tr><th>Features</th><th>Event</th></tr></thead>"
            "<tbody><tr><td>norfolk_resolution_full</td><td>Year 1, combined 1</td></tr></tbody></table>",
        }[mutation]
        totals["outputs"][0]["data"]["text/html"] = html
        witness["table_sha256"][totals["id"]] = hashlib.sha256(html.encode()).hexdigest()
    elif mutation == "technical_note_british":
        _heading(notebook, "technical-note")["source"] += " Cell centres are meant."
    elif mutation == "wrong_digest":
        witness["exposure_manifest_sha256"] = "0" * 64
    elif mutation == "wrong_grid":
        manifest = json.loads(exposure.read_text())
        manifest["grid"]["x_sha256"] = "0" * 64
        exposure.write_text(json.dumps(manifest))
    elif mutation == "wrong_incidence_unit":
        manifest = json.loads(exposure.read_text())
        manifest["layers"]["vgin_building_footprints"]["incidence"]["unit_layer"] = "tiger_2020_tracts"
        exposure.write_text(json.dumps(manifest))
    elif mutation == "wrong_table_digest":
        table["outputs"][0]["data"]["text/html"] = table["outputs"][0]["data"]["text/html"].replace("1", "2")
    elif mutation == "no_witness":
        cells.remove(provenance)
    elif mutation == "extra_witness_keys":
        provenance["outputs"][0]["data"]["application/json"]["feature_id"] = [1]
    elif mutation == "wrong_cover":
        _heading(notebook, "parameters")["source"] = [
            _parameters_cell(NB06, members=repr(RESOLUTION_MEMBERS), cover_values="(0., 0.5)")
        ]
    elif mutation == "wrong_cohort":
        _heading(notebook, "parameters")["source"] = [_parameters_cell(NB06, members="('full',)")]
    with pytest.raises(ValueError, match=error):
        check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)


def _html(headers, *rows):
    head = "".join(f"<th>{header}</th>" for header in headers)
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


@pytest.mark.parametrize(
    ("mutation", "cell_of"),
    [
        ("figure_caption_member_key", lambda cells: cells[cells.index(_cell_after(cells, "spatial-depth-class-")) - 1]),
        (
            "table_caption_cover_key",
            lambda cells: cells[cells.index(_cell_after(cells, "exposure-layer-summary-")) - 1],
        ),
        ("table_value_norfolk_name", lambda cells: _cell_after(cells, "spatial-stratum-table-")),
        ("technical_note_british", lambda cells: _heading({"cells": cells}, "technical-note")),
        ("event_table_raw_id", lambda cells: _cell_after(cells, "exposure-event-totals-")),
    ],
)
def test_no_raw_keys_refuses_each_leftover_and_names_the_cell(tmp_path, mutation, cell_of):
    notebook, *_ = _spatial_exposure_notebook(tmp_path)
    cells = notebook["cells"]
    check_no_raw_keys(cells)  # the synthetic notebook is clean
    cell = cell_of(cells)
    if cell["cell_type"] == "markdown":
        cell["source"] += {
            "figure_caption_member_key": " Member t0p05.",
            "table_caption_cover_key": " Cover f_min=0.",
            "technical_note_british": " Cell centres are meant.",
        }[mutation]
    else:
        value = {
            "table_value_norfolk_name": "norfolk_resolution_full",
            "event_table_raw_id": "year.2_event_type.surge_event_id.1",
        }
        cell["outputs"][0]["data"]["text/html"] = _html(["Features"], [value[mutation]])
    with pytest.raises(ValueError, match=rf"1 cells show a raw key.*first ten: {re.escape(cell['id'])}"):
        check_no_raw_keys(cells)


def _cell_after(cells, prefix):
    return next(cell for cell in cells if cell.get("id", "").startswith(prefix))


@pytest.mark.parametrize("word", ["centre", "centres", "grey", "Grey", "colour", "licence", "labelled"])
def test_no_raw_keys_refuses_each_british_spelling_in_markdown_and_in_a_table(word):
    for cell in (
        _markdown("note", f"Cells are {word} here."),
        _code("table", "display(t)", _output(**{"text/html": _html(["Note"], [f"a {word} cell"])})),
    ):
        with pytest.raises(ValueError, match=rf"1 cells show.*first ten: {cell['id']}"):
            check_no_raw_keys([cell])
    for american in ("center", "gray", "color", "license", "labeled"):
        check_no_raw_keys([_markdown("ok", f"The {american} is American.")])


@pytest.mark.parametrize("value", ["equivalent_count", "exposed_measure", "tiger_2020_blocks", "n_valid"])
def test_no_raw_keys_refuses_a_snake_case_table_value_but_not_prose_or_markdown(value):
    table = _code("table", "display(t)", _output(**{"text/html": _html(["Quantity"], [value])}))
    with pytest.raises(ValueError, match="snake_case table value"):
        check_no_raw_keys([table])
    check_no_raw_keys([_markdown("prose", value)])  # only a table cell is display text of one value
    check_no_raw_keys(
        [_code("ok", "display(t)", _output(**{"text/html": _html(["Quantity"], ["Exposed equivalent count"])}))]
    )


def test_no_raw_keys_exempts_only_the_four_manifest_text_columns_of_a_table():
    exempt = ["License statement", "Uncertainty notes", "Transformation", "Transformation provenance"]
    manifest_words = "f_min and centre-in-polygon"
    table = _html(["Layer ID", *exempt], ["parcels", *[manifest_words] * len(exempt)])
    check_no_raw_keys([{"cell_type": "code", "id": "provenance", "outputs": [{"data": {"text/html": table}}]}])
    for column in ("Layer ID", "Grid edge convention"):  # any other column that carries a raw key is refused
        other = _html([column, *exempt], [manifest_words, *["plain"] * len(exempt)])
        with pytest.raises(ValueError, match="1 cells show a raw key"):
            check_no_raw_keys([{"cell_type": "code", "id": "provenance", "outputs": [{"data": {"text/html": other}}]}])


def test_no_raw_keys_reports_the_count_and_only_the_first_ten_cells():
    cells = [{"cell_type": "markdown", "id": f"text-{n:02d}", "source": "t0p05"} for n in range(12)]
    with pytest.raises(ValueError, match=r"12 cells show a raw key.*first ten: text-00, .*, text-09$"):
        check_no_raw_keys(cells)


def test_no_raw_keys_reads_the_drawn_text_record_of_a_figure_that_carries_one():
    import base64
    import io

    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    from fast_track_eda.figures_event_summary import DRAWN_TEXT_KEY

    def figure(texts):
        info = PngInfo()
        info.add_text(DRAWN_TEXT_KEY, json.dumps(texts))
        with io.BytesIO() as out:
            Image.new("RGB", (2, 2)).save(out, format="PNG", pnginfo=info)
            return {
                "cell_type": "code",
                "id": "fig",
                "outputs": [{"data": {"image/png": base64.b64encode(out.getvalue()).decode()}}],
            }

    check_no_raw_keys([figure(["0.05 m²"])])
    with pytest.raises(ValueError, match="1 cells show a raw key.*fig"):
        check_no_raw_keys([figure(["t0p05"])])


@pytest.mark.parametrize(
    ("group", "field"),
    [
        ("counts", "equivalent_count"),
        ("incidence", "domain_centre_outside_weight_share"),
        ("incidence", "unit_centre_outside_weight_share"),
        ("incidence", "unit_unassigned_measure"),
    ],
)
def test_spatial_exposure_derived_float_witness_tolerance(tmp_path, group, field):
    notebook, readiness, exposure, _ = _spatial_exposure_notebook(tmp_path)
    witness = _heading(notebook, "provenance-record")["outputs"][0]["data"]["application/json"][
        SPATIAL_EXPOSURE_INVENTORY_KEY
    ]
    pins = witness["layers"]["vgin_building_footprints"][group]
    value = pins[field]
    pins[field] = math.nextafter(value, math.inf)
    check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)

    pins[field] = value * (1 + 1e-6)
    with pytest.raises(ValueError, match="inventory layers differs"):
        check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)


@pytest.mark.parametrize(
    ("group", "field", "error"),
    [
        ("counts", "equivalent_count", "invalid equivalent count"),
        ("incidence", "domain_centre_outside_weight_share", "invalid incidence domain_centre_outside_weight_share"),
        ("incidence", "unit_centre_outside_weight_share", "invalid incidence unit_centre_outside_weight_share"),
        ("incidence", "unit_unassigned_measure", "invalid unit_unassigned_measure"),
    ],
)
def test_spatial_exposure_boolean_reference_is_not_a_derived_float(tmp_path, group, field, error):
    notebook, readiness, exposure, _ = _spatial_exposure_notebook(tmp_path)
    witness = _heading(notebook, "provenance-record")["outputs"][0]["data"]["application/json"][
        SPATIAL_EXPOSURE_INVENTORY_KEY
    ]
    manifest = json.loads(exposure.read_text())
    layer = "vgin_building_footprints"
    manifest["layers"][layer][group][field] = True
    exposure.write_text(json.dumps(manifest))
    witness["exposure_manifest_sha256"] = file_digest(exposure)
    witness["layers"][layer][group][field] = math.nextafter(1.0, 0.0)
    with pytest.raises(ValueError, match=error):
        check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)


def test_spatial_exposure_zero_derived_float_has_no_absolute_tolerance(tmp_path):
    notebook, readiness, exposure, _ = _spatial_exposure_notebook(tmp_path)
    witness = _heading(notebook, "provenance-record")["outputs"][0]["data"]["application/json"][
        SPATIAL_EXPOSURE_INVENTORY_KEY
    ]
    witness["layers"]["tiger_2020_tracts"]["incidence"]["unit_unassigned_measure"] = math.nextafter(0.0, math.inf)
    with pytest.raises(ValueError, match="inventory layers differs"):
        check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)


@pytest.mark.parametrize(
    ("group", "field", "value"),
    [
        (None, "gpkg_sha256", "0" * 64),
        ("counts", "n_kept", 2),
        ("incidence", "domain_pin", "0" * 64),
        ("incidence", "unit_pin", "0" * 64),
        ("incidence", "unit_layer", "tiger_2020_tracts"),
        ("incidence", "unit_unassigned_measure", "2.8188973193430797e-10"),
    ],
)
def test_spatial_exposure_non_float_layer_witnesses_stay_exact(tmp_path, group, field, value):
    notebook, readiness, exposure, _ = _spatial_exposure_notebook(tmp_path)
    witness = _heading(notebook, "provenance-record")["outputs"][0]["data"]["application/json"][
        SPATIAL_EXPOSURE_INVENTORY_KEY
    ]
    pins = witness["layers"]["vgin_building_footprints"]
    (pins if group is None else pins[group])[field] = value
    with pytest.raises(ValueError, match="inventory layers differs"):
        check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)


def test_spatial_exposure_checker_reads_actual_input_digests_not_witness(tmp_path):
    notebook, readiness, exposure, _ = _spatial_exposure_notebook(tmp_path)
    path = _save(tmp_path, "06.ipynb", notebook)
    manifest = load_config(tmp_path / "projects" / "norfolk_resolution_full.yaml").bundle_dir / "MANIFEST.json"
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest_sha256 differs from readiness"):
        check_spatial_exposure_notebook(path, readiness, tmp_path, exposure)


def test_resolution_notebook_complete_synthetic_accepted(tmp_path, capsys):
    notebook, readiness, entries = _resolution_notebook(tmp_path)
    path = _save(tmp_path, "nb03.ipynb", notebook)
    assert check_resolution_notebook(path, readiness, tmp_path) is True
    main(["--resolution-products", str(path), "--readiness", str(readiness), "--estate", str(tmp_path)])
    assert capsys.readouterr().out.splitlines() == [f"{path}: DR-45 product set passed"]
    assert {entry.kind for entry in entries} >= {"resolution-provenance", "resolution-metric-difference"}


def test_resolution_notebook_missing_one_product_refused(tmp_path, capsys):
    notebook, readiness, entries = _resolution_notebook(tmp_path)
    figures = [entry for entry in entries if entry.kind not in {"resolution-provenance", "resolution-rank-summary"}]
    broken = _save(tmp_path, "broken.ipynb", _without(notebook, {figures[-1].cell_id}))
    with pytest.raises(ValueError, match=f"^missing required product {figures[-1].cell_id}$"):
        check_resolution_notebook(broken, readiness, tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main(["--resolution-products", str(broken), "--readiness", str(readiness), "--estate", str(tmp_path)])
    assert exit_info.value.code == 1
    assert capsys.readouterr().err == f"{broken}: missing required product {figures[-1].cell_id}\n"
    # A required table is as required as a figure.
    table = next(entry for entry in entries if entry.kind == "resolution-provenance")
    no_table = _save(tmp_path, "no_table.ipynb", _without(notebook, {table.cell_id}))
    with pytest.raises(ValueError, match=f"missing required product {table.cell_id}"):
        check_resolution_notebook(no_table, readiness, tmp_path)


def test_resolution_notebook_requires_rank_summary_as_html_and_disagreement_as_figure(tmp_path):
    notebook, readiness, entries = _resolution_notebook(tmp_path)
    for kind, wrong_type in (("resolution-rank-summary", "image/png"), ("resolution-rank-disagreement", "text/html")):
        entry = next(item for item in entries if item.kind == kind)
        broken = _save(tmp_path, "missing.ipynb", _without(notebook, {entry.cell_id}))
        with pytest.raises(ValueError, match=f"missing required product {entry.cell_id}"):
            check_resolution_notebook(broken, readiness, tmp_path)
        malformed = _without(notebook, {entry.cell_id})
        malformed["cells"].append(_code(entry.cell_id, "show_product()", _output(**{wrong_type: "wrong"})))
        broken = _save(tmp_path, "wrong-type.ipynb", malformed)
        with pytest.raises(ValueError, match=f"missing required product {entry.cell_id}"):
            check_resolution_notebook(broken, readiness, tmp_path)


def test_resolution_notebook_missing_head_or_proxy_difference_refused(tmp_path):
    notebook, readiness, entries = _resolution_notebook(tmp_path)
    differences = [entry for entry in entries if entry.kind == "resolution-metric-difference"]
    # One required cell per pruned member and family: a head pair in tritonswmm, a proxy pair in swmm_only.
    assert {entry.key for entry in differences} == {
        ("t0p05", "tritonswmm", "head difference"),
        ("t0p05", "swmm_only", "duration proxy"),
    }
    for entry in differences:
        broken = _save(tmp_path, "pair.ipynb", _without(notebook, {entry.cell_id}))
        with pytest.raises(ValueError, match=f"missing required product {entry.cell_id}"):
            check_resolution_notebook(broken, readiness, tmp_path)


def test_resolution_interim_record_without_label_refused(tmp_path, capsys):
    notebook, readiness, _ = _resolution_notebook(tmp_path, status="interim", missing=["t0p1", "t0p2"])
    unlabelled = _save(tmp_path, "unlabelled.ipynb", notebook)
    with pytest.raises(ValueError, match="interim: members or families missing"):
        check_resolution_notebook(unlabelled, readiness, tmp_path)
    partial, readiness, _ = _resolution_notebook(tmp_path, status="interim", missing=["t0p1", "t0p2"], label=True)
    partial["cells"][0]["source"] = partial["cells"][0]["source"].replace("t0p2", "")
    with pytest.raises(ValueError, match="every missing key"):
        check_resolution_notebook(_save(tmp_path, "partial.ipynb", partial), readiness, tmp_path)
    labelled, readiness, _ = _resolution_notebook(tmp_path, status="interim", missing=["t0p1", "t0p2"], label=True)
    path = _save(tmp_path, "labelled.ipynb", labelled)
    # The label admits the notebook to the function, which reports that it is not a delivery; the command,
    # which is C21's acceptance, refuses it and prints no pass line.
    assert check_resolution_notebook(path, readiness, tmp_path) is False
    with pytest.raises(SystemExit) as exit_info:
        main(["--resolution-products", str(path), "--readiness", str(readiness), "--estate", str(tmp_path)])
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == f"{path}: interim record, not full delivery\n"
    assert "passed" not in captured.out
    readiness.write_text(json.dumps({"status": "partial", "members": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="status 'partial' must be 'full' or 'interim'"):
        check_resolution_notebook(path, readiness, tmp_path)


# --- T59 rows 13 and 14: the section statement and the image-only figure cells ----------------------------


def _heading(notebook, section):
    return next(cell for cell in notebook["cells"] if cell["id"] == section)


def test_t59_row_13_arm(tmp_path):
    # The record statement sits once in each 10-year section heading of each notebook, and each notebook passes.
    notebook = _attribution_notebook(tmp_path)
    assert record_length_caption(len(YEARS)) in _heading(notebook, "q3")["source"]
    _check_attribution(tmp_path, notebook)
    path, config, _ = _rescoped(tmp_path / "hazard")
    assert {cell["id"] for cell in json.loads(path.read_text())["cells"]} >= {"q1", "q2"}
    check_hazard_products(path, config, tmp_path / "hazard")
    resolution, readiness, _ = _resolution_notebook(tmp_path / "resolution")
    assert check_resolution_notebook(_save(tmp_path, "nb03.ipynb", resolution), readiness, tmp_path / "resolution")
    # A notebook whose targets stop short of 10 years has no 10-year product, so its headings need no statement.
    short = _attribution_notebook(tmp_path / "short", _nb02(targets="(1,)"))
    short["cells"] = [cell for cell in short["cells"] if cell["id"] != "q3"]
    _check_attribution(tmp_path / "short", short)


def test_t59_row_13_negative_control(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    statement = record_length_caption(len(YEARS))
    _heading(notebook, "q3")["source"] = "## Q3\n\nThe attribution of flooding."
    with pytest.raises(ValueError, match="Section heading cell q3 lacks the record statement: " + re.escape(statement)):
        _check_attribution(tmp_path, notebook)
    with pytest.raises(ValueError, match="Missing section heading cell q3"):
        _check_attribution(tmp_path, _without(_attribution_notebook(tmp_path), {"q3"}))
    # The statement in a figure's own cell, as the landed caption check required, is no substitute.
    captioned = _attribution_notebook(tmp_path)
    _heading(captioned, "q3")["source"] = "## Q3"
    _cell_of(captioned, "attribution-point").setdefault("outputs", []).append(_output(**{"text/markdown": statement}))
    with pytest.raises(ValueError, match="Section heading cell q3 lacks the record statement"):
        _check_attribution(tmp_path, captioned)
    # Each of the other two checks refuses its own headings the same way.
    path, config, _ = _rescoped(tmp_path / "hazard")
    broken = json.loads(path.read_text())
    _heading(broken, "q2")["source"] = "## Q2"
    with pytest.raises(ValueError, match="Section heading cell q2 lacks the record statement"):
        check_hazard_products(_save(tmp_path, "q2.ipynb", broken), config, tmp_path / "hazard")
    resolution, readiness, _ = _resolution_notebook(tmp_path / "resolution")
    resolution["cells"] = [cell for cell in resolution["cells"] if cell["id"] != "network"]
    with pytest.raises(ValueError, match="Missing section heading cell network"):
        check_resolution_notebook(_save(tmp_path, "nb03.ipynb", resolution), readiness, tmp_path / "resolution")


def _cell_of(notebook, kind):
    return next(cell for cell in notebook["cells"] if cell["id"].startswith(kind))


def test_t59_row_14_arm(tmp_path):
    # A required figure cell that is one image passes, and so does the one declared note under its image.
    _check_attribution(tmp_path, _attribution_notebook(tmp_path))
    path, config, entries = _rescoped(tmp_path / "hazard")
    (noted,) = (entry for entry in entries if entry.note)
    assert noted.kind == "exchange-magnitude" and noted.key[-1] == ("node", "coupling_exchange_volume_net")
    notebook = json.loads(path.read_text())
    held = [next(iter(output["data"])) for output in _cell_of(notebook, noted.cell_id)["outputs"]]
    assert held == ["image/png", "text/markdown"]
    check_hazard_products(path, config, tmp_path / "hazard")
    scan = scan_cells(notebook["cells"], INVENTORY_KEY)
    assert scan.texts[noted.cell_id] == ("text/markdown",)
    assert all(not texts for cell_id, texts in scan.texts.items() if cell_id != noted.cell_id)


def test_t59_row_14_negative_control(tmp_path, capsys):
    notebook = _attribution_notebook(tmp_path)
    label = "tritonswmm - point attribution by return period. EPSG:32147"
    figure = _cell_of(notebook, "attribution-point")
    figure["outputs"].append(_output(**{"text/markdown": label}))
    configs = _attribution_configs(tmp_path)
    path = _save(tmp_path, "labelled.ipynb", notebook)
    with pytest.raises(ValueError, match=f"^required figure cell {figure['id']} carries a text output$"):
        check_attribution_notebook(path, configs["combined"], configs["coastal"], configs["pluvial"])
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "--attribution",
                str(path),
                "--combined",
                str(configs["combined"]),
                "--coastal",
                str(configs["coastal"]),
                "--pluvial",
                str(configs["pluvial"]),
            ]
        )
    assert exit_info.value.code == 1
    assert capsys.readouterr().err == f"{path}: required figure cell {figure['id']} carries a text output\n"
    # The same notebook with the label removed passes.
    figure["outputs"].pop()
    _check_attribution(tmp_path, notebook)
    # A stream (a print or a warning), a second note, or a note on a figure that declares none are all refused.
    for extra in (
        {"output_type": "stream", "name": "stdout", "text": ["drawn\n"]},
        _output(**{"text/plain": "<Figure size 1000x500>"}),
    ):
        figure["outputs"].append(extra)
        with pytest.raises(ValueError, match="carries a text output"):
            _check_attribution(tmp_path, notebook)
        figure["outputs"].pop()
    hazard, config, entries = _rescoped(tmp_path / "hazard")
    broken = json.loads(hazard.read_text())
    (noted,) = (entry for entry in entries if entry.note)
    _cell_of(broken, noted.cell_id)["outputs"].append(_output(**{"text/markdown": "a second note"}))
    with pytest.raises(ValueError, match=f"required figure cell {noted.cell_id} carries a text output"):
        check_hazard_products(_save(tmp_path, "two.ipynb", broken), config, tmp_path / "hazard")
    other = next(entry for entry in entries if entry.kind == "exchange-magnitude" and not entry.note)
    broken = json.loads(hazard.read_text())
    _cell_of(broken, other.cell_id)["outputs"].append(_output(**{"text/markdown": "an undeclared note"}))
    with pytest.raises(ValueError, match=f"required figure cell {other.cell_id} carries a text output"):
        check_hazard_products(_save(tmp_path, "other.ipynb", broken), config, tmp_path / "hazard")


# --- DR-59: notebook 04 and the time-lapse checker -------------------------------------------------------------

FRAME_EVENTS = ("E1", "E2", "E3", "E4", "E5", "E6")


def _nb04_notebook(estate, *, html="<div>player</div>", players=None, digests="all", receipt="passed", project=PROJECT):
    """A synthetic executed notebook 04: the parameters cell, one player per named event and the provenance output."""
    _write_estate(estate, "available")
    source = _parameters_cell(NB04)
    entries = timelapse_notebook_products(parameters_from_cell(source, "04", None))
    cells = [_code(entry.cell_id, "show_player()", _output(**{"text/html": html})) for entry in entries]
    if players is not None:
        cells = players(cells)
    series = {
        f"{family}/{event}": "0123456789abcdef" * 4
        for event in FRAME_EVENTS
        for family in notebook_check.TIMELAPSE_FAMILIES
    }
    if digests != "all":
        series.pop(next(iter(series)))
    provenance = _code(
        "provenance",
        "record()",
        _json({"project": project, "receipt_check": receipt, "array_digests": series, "toolkit_commit": "0" * 40}),
    )
    return _notebook(DISCLAIMER, _code("parameters", source, tags=("parameters",)), *cells, provenance)


def test_c29_timelapse_check_passes_six_player_cells(tmp_path, capsys):
    notebook = _nb04_notebook(tmp_path)
    path = _save(tmp_path, "04_time_lapses.ipynb", notebook)
    check_timelapse_notebook(path, tmp_path)
    # A player of exactly the largest size passes, and the command line runs the same check.
    exact = _nb04_notebook(tmp_path, html="x" * notebook_check.MAX_PLAYER_BYTES)
    check_timelapse_notebook(_save(tmp_path, "exact.ipynb", exact), tmp_path)
    main(["--timelapse", str(path), "--estate", str(tmp_path)])
    assert capsys.readouterr().out == f"{path}: DR-59 time-lapse notebook passed\n"
    with pytest.raises(SystemExit):
        main(["--timelapse", str(path)])  # --estate is needed
    from fast_track_eda.timelapse import MAX_PLAYER_BYTES  # the limit render_player enforces is the one checked

    assert notebook_check.MAX_PLAYER_BYTES == MAX_PLAYER_BYTES == 32 * 1024 * 1024


def test_c29_timelapse_check_refuses_seventh_cell_missing_digest_and_oversize(tmp_path):
    def check(notebook, name="n.ipynb"):
        check_timelapse_notebook(_save(tmp_path, name, notebook), tmp_path)

    base = _nb04_notebook(tmp_path)
    with pytest.raises(ValueError, match="Unexpected player cells"):
        extra = deepcopy(base["cells"][2])
        extra["id"] = figure_cell_id("timelapse-player", ("E7",))
        check({**base, "cells": [*base["cells"], extra]})
    with pytest.raises(ValueError, match="Missing player cell .* of event 'E6'"):
        check(_nb04_notebook(tmp_path, players=lambda cells: cells[:-1]))
    with pytest.raises(ValueError, match="digest for the series triton_only/E1"):
        check(_nb04_notebook(tmp_path, digests="one-short"))
    with pytest.raises(ValueError, match="above the limit of 33554432"):
        check(_nb04_notebook(tmp_path, html="x" * (notebook_check.MAX_PLAYER_BYTES + 1)))
    with pytest.raises(ValueError, match="exactly one text/html output, found 2"):

        def two_outputs(cells):
            cells[0]["outputs"].append(deepcopy(cells[0]["outputs"][0]))
            return cells

        check(_nb04_notebook(tmp_path, players=two_outputs))
    with pytest.raises(ValueError, match="exactly one text/html output, found 1"):

        def image_only(cells):
            cells[0]["outputs"] = [_output(**{"image/png": "cG5n"})]
            return cells

        check(_nb04_notebook(tmp_path, players=image_only))
    with pytest.raises(ValueError, match="receipt_check must be 'passed'"):
        check(_nb04_notebook(tmp_path, receipt="failed"))
    with pytest.raises(ValueError, match="tree_receipt.json"):
        check(_nb04_notebook(tmp_path, project="other_project"))
