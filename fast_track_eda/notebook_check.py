"""Check the executed fast-track EDA notebooks.

Display ``{"application/json": notebook_inventory(result)}`` with IPython's
``display(..., raw=True)`` after computing the hazard and optional network.
Give each figure cell its ``figure_cell_id(kind, key, target)`` (for network
maps, use the IDs yielded by ``network_figures``) and call ``display_figure``.

One command line, exactly one mode per call:

``python -m fast_track_eda.notebook_check PATH``
    TO-4: the hazard notebook carries a figure for every product its inventory claims.
``python -m fast_track_eda.notebook_check --attribution NOTEBOOK --combined C --coastal K --pluvial P``
    TO-7: the attribution notebook carries every product of products.attribution_notebook_products.
``python -m fast_track_eda.notebook_check --agreement NB01 NB02``
    DR-16: notebook 02's inputs agree with notebook 01's stored witnesses.
``python -m fast_track_eda.notebook_check --hazard-baseline NB01 --combined C``
    DR-21: notebook 01 meets the G6 obligations derived from the combined bundle's manifest.
``python -m fast_track_eda.notebook_check --hazard-products NB01 --combined C --estate E``
    DR-36: notebook 01 carries every product of products.hazard_notebook_products.
``python -m fast_track_eda.notebook_check --resolution-products NB03 --readiness R --estate E``
    DR-45: notebook 03 carries every product of products.resolution_notebook_products for the members
    the readiness record names.
``python -m fast_track_eda.notebook_check --timelapse NB04 --estate E``
    DR-59: notebook 04 holds one player cell per named event, each one text/html output of at most 32 MB, and a
    provenance digest for every series it read.
``python -m fast_track_eda.notebook_check --attribution-timelapse NB07 --estate E``
    The six simultaneous driver-attribution players, their mixed outputs and receipt-bound provenance.
``python -m fast_track_eda.notebook_check --event-summary NB [--volume-layout 2x3 3x2] [--scatter]``
    The event volume time-series figure of each named layout and the event scatter: exact cell ids, one image
    each, and the plain labels drawn in the image.
``python -m fast_track_eda.notebook_check --spatial-exposure-products NB06 --readiness R --estate E
    --exposure-manifest M``
    G96–G100: notebook 06's complete spatial and exposure products, captions and input/output provenance.
"""

import argparse
import ast
import base64
import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from html import escape
from html.parser import HTMLParser
from io import BytesIO
from itertools import islice
from pathlib import Path
from re import IGNORECASE, findall, fullmatch
from re import compile as re_compile
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from PIL import Image

from . import timelapse as tl
from .attribution import _depth_families, _manifest, fractions
from .bundle import EVENTS_FILE, MANIFEST_FILE, _check_digests, _load_events, file_digest, load_bundle
from .captions import (
    PROVENANCE_EXEMPT_COLUMNS,
    TECHNICAL_NOTE,
    caption_cell_id,
    header_label,
    spatial_exposure_caption,
)
from .config import load_config
from .ensemble_check import RECORDED_EXCHANGE
from .figures import (
    OUTLINE_FILE,
    OUTLINE_FOLDER,
    figure_cell_id,
    load_outline,
    plain_event_id,
    record_length_caption,
    watershed_mask,
)
from .figures_event_summary import DRAWN_TEXT_KEY, LAYOUT_KEY, VOLUME_FIGSIZE, check_drawn_text
from .hazard import HazardResult, ProjectGrid
from .network import (
    _RULES,
    DEFAULT_PAIRED_COMPARISONS,
    DEFAULT_THRESHOLD_PAIRS,
    NetworkResult,
    Statistic,
)
from .network_figures import _network_inventory, _network_maps, _tuples
from .products import (
    ATTRIBUTION_EVENT_LABELS,
    ATTRIBUTION_TIMELAPSE_KIND,
    DRIVERS,
    EVENT_SCATTER_KIND,
    EVENT_VOLUME_LAYOUTS,
    EVENT_VOLUME_TIMESERIES_KIND,
    FULL_DELIVERY,
    INTERIM_LABEL,
    KINDS,
    NOTEBOOK_01_ONLY_STATISTICS,
    SECTION_HEADINGS,
    SPATIAL_EXPOSURE_LAYERS,
    SPATIAL_EXPOSURE_TABLE_KINDS,
    TIMELAPSE_KIND,
    attribution_notebook_products,
    attribution_timelapse_notebook_products,
    event_summary_notebook_products,
    hazard_notebook_products,
    parameters_from_cell,
    resolution_notebook_products,
    spatial_exposure_notebook_products,
    timelapse_notebook_products,
)
from .raw_tree import read_receipt
from .timelapse import MAX_PLAYER_BYTES

INVENTORY_KEY = "fast_track_eda_hazard_inventory"
TARGETS = (1, 2, 5, 10)
TOOLKIT_ROOT = Path(__file__).resolve().parents[1]
# The modules whose behaviour decides the numbers both notebooks compute (DR-16).
_PRODUCER_MODULES = ("config.py", "bundle.py", "hazard.py", "bootstrap.py", "network.py")
# The combined project's loose-coupling contrasts of DR-15, as (left, right) family names.
_LOOSE = "triton_loose"
_LOOSE_CONTRASTS = (("tritonswmm", "triton_only"), ("tritonswmm", _LOOSE), (_LOOSE, "triton_only"))
# DR-36: where the estate keeps the combined identity receipt, below its root, beside the project's name.
_RECEIPT_PATH = ("experiments", "fast_track_eda", "manifests")
_RECEIPT_FILE = "tree_receipt.json"
# The product kinds whose cell holds a table, an HTML output, and not a figure.
_TABLE_KINDS = frozenset(
    {"attribution-negative-summary", "resolution-provenance", "resolution-rank-summary", *SPATIAL_EXPOSURE_TABLE_KINDS}
)
SPATIAL_EXPOSURE_INVENTORY_KEY = "fast_track_eda_spatial_exposure_inventory"
# DR-59: the depth families whose flood_depth series each player reads. The most one player cell may hold is
# timelapse.MAX_PLAYER_BYTES (32 MB, G89 Q1), the limit render_player enforces on the page it writes.
TIMELAPSE_FAMILIES = ("triton_only", "triton_loose", "tritonswmm")
# check_agreement reads only combined_project from notebook 02's parameters cell; the coverage roster
# products.parameters_from_cell takes from a config is compared there from the notebooks' own witnesses.
_NO_COVERAGE = SimpleNamespace(coverage_years=())


def notebook_inventory(result: HazardResult, network: NetworkResult | None = None) -> dict:
    """JSON witness of the hazard and, when supplied, network analyses."""
    inventory = {
        "coverage_lengths": {project: len(grid.coverage_years) for project, grid in result.projects.items()},
        "families": [list(key) for key in result.families],
        "contrasts": [[list(left), list(right)] for left, right in result.contrasts],
    }
    if network is not None:
        inventory["network"] = _network_inventory(network)
        inventory["network"]["exchange_projects"] = sorted(
            {project for project, _, item in network.frequency if _is_exchange(item)}
        )
    return {INVENTORY_KEY: inventory}


def _is_exchange(item: Statistic) -> bool:
    return item in _RULES and _RULES[item].absent == "exchange"


def _check_absences(inventory: dict, projects: set[str]) -> None:
    exchange_projects = set(inventory["exchange_projects"])
    seen = set()
    for absence in inventory["absent"]:
        project, collection, variable = (absence[name] for name in ("project", "collection", "variable"))
        item = _tuples(absence["item"])
        key = (project, "tritonswmm", item)
        statistic = None
        if collection == "statistics" and len(item) == 2:
            statistic = Statistic(*item)
        elif collection == "thresholds" and len(item) == 5:
            statistic = Statistic(*item[:2])
        elif collection == "paired_comparisons" and item in DEFAULT_PAIRED_COMPARISONS:
            key = (project, item)
            statistic = Statistic("node", item[0])
        elif collection == "threshold_pairs" and item in DEFAULT_THRESHOLD_PAIRS:
            statistic = Statistic(*item[2][:2])
        identity = (collection, key)
        if (
            statistic is None
            or statistic.variable != variable
            or not _is_exchange(statistic)
            or project not in projects
            or project in exchange_projects
            or identity in seen
            or any(_tuples(row) == key for row in inventory[collection])
        ):
            raise ValueError(f"Invalid recorded network absence for {project}: {collection} {item!r} ({variable})")
        seen.add(identity)


def _add_network_figures(expected: dict, inventory: dict, hazard_lengths: dict) -> None:
    families = [tuple(key) for key in inventory["families"]]
    family_set = set(families)
    lengths = inventory["coverage_lengths"]
    if (
        len(family_set) != len(families)
        or lengths.keys() != {project for project, _ in families}
        or any(type(length) is not int or hazard_lengths.get(project) != length for project, length in lengths.items())
    ):
        raise ValueError("Network inventory families and coverage lengths must match their hazard projects")
    targets = inventory["targets"]
    if len(targets) != len(TARGETS) or set(targets) != set(TARGETS):
        raise ValueError("Network inventory must name the 1-, 2-, 5- and 10-year targets")
    _check_absences(inventory, set(lengths))

    for spec in _network_maps(inventory):
        project, *details = spec.key
        if spec.kind == "network-paired-comparison":
            participating = ("tritonswmm", "swmm_only")
        elif spec.kind in ("network-contrast", "network-threshold-comparison"):
            participating = details[:2]
        else:
            participating = details[:1]
        label = f"{spec.kind} {spec.key!r}" + ("" if spec.target is None else f" at {spec.target:g} years")
        if any((project, family) not in family_set for family in participating):
            raise ValueError(f"Unknown network family in {label}")
        cell_id = spec.cell_id
        if cell_id in expected:
            raise ValueError(f"Duplicate figure in network inventory: {label}")
        expected[cell_id] = label, record_length_caption(lengths[project]) if spec.needs_caption else None


def _expected_figures(inventory: dict) -> dict[str, tuple[str, str | None]]:
    families = [tuple(key) for key in inventory["families"]]
    lengths = inventory["coverage_lengths"]
    if not families or len(families) != len(set(families)):
        raise ValueError("Hazard inventory must name at least one family and must not repeat families")
    if set(lengths) != {project for project, _ in families} or any(
        type(n_years) is not int or n_years <= 0 for n_years in lengths.values()
    ):
        raise ValueError("Hazard inventory must give a positive coverage length for each project")
    expected = {}

    def add(kind, key, target, project):
        label = f"{kind} {key!r}" + ("" if target is None else f" at {target:g} years")
        caption = record_length_caption(lengths[project]) if target == 10 or kind == "area" else None
        cell_id = figure_cell_id(kind, key, target)
        if cell_id in expected:
            raise ValueError(f"Duplicate figure in hazard inventory: {label}")
        expected[cell_id] = (label, caption)

    for key in families:
        for target in TARGETS:
            for kind in ("binned", "continuous", "ci-width"):
                add(kind, key, target, key[0])
        add("area", key, None, key[0])
    contrasted = set()
    for pair in inventory["contrasts"]:
        left, right = map(tuple, pair)
        if left[0] != right[0]:
            raise ValueError(f"Cross-project contrast refused: {left!r} minus {right!r}")
        if left == right or left not in families or right not in families:
            raise ValueError(f"Contrast must name two distinct inventory families: {left!r} minus {right!r}")
        contrasted.update((left, right))
        for target in TARGETS:
            add("contrast", (left, right), target, left[0])
    projects_with_multiple_families = {project for project in lengths if sum(key[0] == project for key in families) > 1}
    missing_contrasts = [key for key in families if key[0] in projects_with_multiple_families and key not in contrasted]
    if missing_contrasts:
        raise ValueError(f"Hazard inventory lacks contrasts for {missing_contrasts!r}")
    if "network" in inventory:
        _add_network_figures(expected, inventory["network"], lengths)
    return expected


def _text(value: str | list[str]) -> str:
    return "".join(value)


class CellScan(NamedTuple):
    """What every notebook check reads from the cells: inventories, figure cells and table cells.

    ``figures`` maps each figure cell to the markdown outputs it carries (the historical caption check reads
    them); ``texts`` maps it to the kind of every output that is not an image, which DR-48 forbids in a required
    figure cell beyond one declared note.
    """

    inventories: list[dict]
    figures: dict[str, set[str]]
    tables: set[str]
    texts: dict[str, tuple[str, ...]]


def scan_cells(cells: list[dict], inventory_key: str) -> CellScan:
    """Check the notebook-agnostic structure and return what the cells carry.

    Raises ValueError unless the first cell is the not-prior-art disclaimer, cell ids are valid and
    unique, every non-empty code cell has executed, no cell has an error output, and each figure cell
    has an id and exactly one image. Returns the inventories captured under ``inventory_key``, the
    markdown captions of each figure cell by id, and the ids of cells with a text/html output.
    """
    if (
        not cells
        or cells[0]["cell_type"] != "markdown"
        or not all(
            phrase in " ".join(_text(cells[0]["source"]).casefold().split())
            for phrase in ("one-off improvisation", "not prior art", "no design momentum")
        )
    ):
        raise ValueError("The first cell must be markdown with the not-prior-art disclaimer")

    inventories = []
    figure_cells = {}
    table_cells = set()
    figure_texts = {}
    seen_ids = set()
    for index, cell in enumerate(cells):
        cell_id = cell.get("id")
        if cell_id is not None:
            if not isinstance(cell_id, str) or not fullmatch(r"[A-Za-z0-9_-]{1,64}", cell_id) or cell_id in seen_ids:
                raise ValueError(f"Cell {index} has an invalid or duplicate cell ID: {cell_id!r}")
            seen_ids.add(cell_id)
        if cell["cell_type"] != "code":
            continue
        if _text(cell["source"]).strip() and cell.get("execution_count") is None:
            raise ValueError(f"Cell {index} has not executed")
        images, captions, texts = 0, set(), []
        for output in cell["outputs"]:
            if output["output_type"] == "error":
                raise ValueError(f"Cell {index} failed: {output['ename']}: {output['evalue']}")
            data = output.get("data", {})
            payload = data.get("application/json")
            if isinstance(payload, dict) and inventory_key in payload:
                inventories.append(payload[inventory_key])
            has_image = any(mime.startswith("image/") and content for mime, content in data.items())
            images += has_image
            if "text/markdown" in data:
                captions.add(_text(data["text/markdown"]).strip())
            if has_image:
                # The text/plain repr every matplotlib image carries is no text output; any other mime beside the
                # image, a markdown caption above all, is (DR-48).
                texts.extend(mime for mime in data if not mime.startswith("image/") and mime != "text/plain")
            elif output["output_type"] == "stream":
                if _text(output.get("text", "")).strip():
                    texts.append("stream")
            elif "text/markdown" in data:
                texts.append("text/markdown")
            else:
                texts.append(next(iter(data), "empty output"))
            if data.get("text/html") and cell_id is not None:
                table_cells.add(cell_id)
        if images:
            if cell_id is None or cell.get("execution_count") is None or images != 1:
                raise ValueError(f"Figure cell {index} needs a cell ID and exactly one executed image output")
            figure_cells[cell_id] = captions
            figure_texts[cell_id] = tuple(texts)
    return CellScan(inventories, figure_cells, table_cells, figure_texts)


def _load_cells(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cells"]


def check_notebook(path: str | Path) -> None:
    """Raise ValueError unless the executed notebook has the complete figure set."""
    inventories, figure_cells, _, _ = scan_cells(_load_cells(path), INVENTORY_KEY)
    if len(inventories) != 1 or not isinstance(inventories[0], dict):
        raise ValueError("The executed notebook must emit exactly one hazard inventory")
    expected = _expected_figures(inventories[0])
    for cell_id, (label, caption) in expected.items():
        if cell_id not in figure_cells:
            raise ValueError(f"Missing figure image for {label} in cell {cell_id}")
        if caption is not None and caption not in figure_cells[cell_id]:
            raise ValueError(f"Missing record-length caption for {label} in cell {cell_id}: {caption}")
    if unexpected := figure_cells.keys() - expected.keys():
        raise ValueError(f"Unexpected figure cell IDs: {', '.join(sorted(unexpected))}")


def _parameters_source(cells: list[dict]) -> str:
    """The source of the notebook's one parameters cell; products.parameters_from_cell reads its assignments."""
    tagged = [
        cell
        for cell in cells
        if cell["cell_type"] == "code" and "parameters" in cell.get("metadata", {}).get("tags", ())
    ]
    if len(tagged) != 1:
        raise ValueError(f"The notebook must have exactly one parameters cell, found {len(tagged)}")
    return _text(tagged[0]["source"])


def _json_outputs(cells: list[dict]) -> list[dict]:
    return [
        payload
        for cell in cells
        if cell["cell_type"] == "code"
        for output in cell["outputs"]
        if isinstance(payload := output.get("data", {}).get("application/json"), dict)
    ]


def _provenance(cells: list[dict], label: str) -> dict:
    """The first JSON output that records toolkit commit and bundles, the notebook's provenance witness."""
    for payload in _json_outputs(cells):
        if INVENTORY_KEY not in payload and "bundles" in payload and "toolkit_commit" in payload:
            return payload
    raise ValueError(f"{label}: missing provenance output")


def _inventory(cells: list[dict], label: str) -> dict:
    for payload in _json_outputs(cells):
        if INVENTORY_KEY in payload:
            return payload[INVENTORY_KEY]
    raise ValueError(f"{label}: missing hazard inventory output")


def _check_sections(cells: list[dict], notebook: str, parameters: dict) -> None:
    """Raise ValueError unless each 10-year section heading cell carries the record statement.

    The statement is figures.record_length_caption of the combined project's record length, written once in the
    markdown text of the heading cell of each section (products.SECTION_HEADINGS); a figure carries none (DR-36).
    """
    if 10 not in tuple(parameters["targets"]):
        return
    statement = " ".join(record_length_caption(len(parameters["coverage_years"])).split())
    by_id = {cell.get("id"): cell for cell in cells}
    for section in SECTION_HEADINGS[notebook]:
        cell = by_id.get(section)
        if cell is None or cell["cell_type"] != "markdown":
            raise ValueError(f"Missing section heading cell {section}")
        if statement not in " ".join(_text(cell["source"]).split()):
            raise ValueError(f"Section heading cell {section} lacks the record statement: {statement}")


def _check_products(entries, scan: CellScan) -> None:
    """Raise ValueError unless every required product is in the notebook and no figure cell is left over.

    ``entries`` are the ProductEntry values a product table returns; an entry whose kind is outside
    products.KINDS is refused. A table kind needs an HTML output in its cell. Any other kind needs one image
    and nothing else: a text output is refused, except the one markdown note of an entry that declares a note
    (DR-48). Figure cells whose id starts with "explore-" are exploration views and are not checked.
    """
    figure_cells, tables = scan.figures, scan.tables
    required = {}
    for entry in entries:
        if entry.kind not in KINDS:
            raise ValueError(f"Product kind {entry.kind!r} of cell {entry.cell_id} is not in products.KINDS")
        required[entry.cell_id] = entry
    for cell_id, entry in required.items():
        what = f"{entry.kind} {entry.key!r}"
        if entry.kind in _TABLE_KINDS:
            if cell_id not in tables:
                raise ValueError(f"Missing table for {what} in cell {cell_id}")
        elif cell_id not in figure_cells:
            raise ValueError(f"Missing figure for {what} in cell {cell_id}")
        elif scan.texts[cell_id] not in ((), ("text/markdown",) if entry.note else ()):
            raise ValueError(f"required figure cell {cell_id} carries a text output")
    unexpected = {cell_id for cell_id in figure_cells.keys() - required.keys() if not cell_id.startswith("explore-")}
    if unexpected:
        raise ValueError(f"Unexpected figure cell IDs: {', '.join(sorted(unexpected))}")


def check_attribution_notebook(
    path: str | Path, combined: str | Path, coastal: str | Path, pluvial: str | Path
) -> None:
    """Raise ValueError unless the executed notebook carries every product of products.attribution_notebook_products.

    The products come from the three manifests and the parameters cell, which products.parameters_from_cell
    reads; the notebook's own outputs never decide what is required (DR-13, DR-36, DR-39). Its 10-year section
    heading carries the record statement and each required figure cell holds one image (DR-36, DR-48).
    The three six-event coupled-model driver figures must be the first three required figure products, in order.
    Exploration views do not take a position in that ordering.
    """
    cells = _load_cells(path)
    scan = scan_cells(cells, INVENTORY_KEY)
    configs = tuple(load_config(config) for config in (combined, coastal, pluvial))
    manifests = tuple(_manifest(config) for config in configs)
    parameters = parameters_from_cell(_parameters_source(cells), "02", configs[0])
    _check_sections(cells, "02", parameters)
    _check_products(attribution_notebook_products(manifests, parameters), scan)
    all_events_ids = tuple(figure_cell_id(kind, ()) for kind in ALL_EVENTS_GRIDS)
    first = tuple(islice((cell_id for cell_id in scan.figures if not cell_id.startswith("explore-")), len(DRIVERS)))
    if first != all_events_ids:
        raise ValueError(
            f"The all-events figures must be the first {len(DRIVERS)} required figure products in order: "
            f"{', '.join(all_events_ids)}"
        )
    for cell_id, kind in zip(all_events_ids, ALL_EVENTS_GRIDS, strict=True):
        _check_all_events_figure(next(cell for cell in cells if cell.get("id") == cell_id), kind)
    check_no_raw_event_ids(cells)


# The all-events figures (notebook 02), one per driver: the panel grid (rows x columns), the strings every one draws
# (beside its driver's name) and the most a full-panel slide figure may measure. A figure is displayed with ``display_event_figure``, which stores
# the drawn strings and the grid in the PNG, so that the label checks do not read pixels.
ALL_EVENTS_GRIDS = {f"attribution-all-events-{driver}": "2x6" for driver in DRIVERS}
ALL_EVENTS_TEXTS = ("Combined depth", "Peak flood depth (m)", "Fraction of combined depth (unitless)", "0% attribution")
ALL_EVENTS_MAX_PX = (1100, 650)


def _check_all_events_figure(cell: dict, kind: str) -> None:
    """Raise ValueError unless the cell's image is an all-events figure of the combined depth and the three fractions.

    The panel grid is that of the kind (the combined depth over one driver's fraction, for each of six events), the
    drawn strings hold the labels, the driver's name included, and name no compound depth (compound is only the interaction), and the image is at
    most ``ALL_EVENTS_MAX_PX``.
    """
    what = f"{kind} figure {cell['id']}"
    record, size = _event_png(cell, what)
    texts = [" ".join(text.split()) for text in _drawn_texts(record, what)]
    driver = kind.removeprefix("attribution-all-events-").capitalize()
    if missing := [label for label in (*ALL_EVENTS_TEXTS, driver) if label not in texts]:
        raise ValueError(f"{what}: the figure does not draw the labels {missing}")
    if any("compound depth" in text.casefold() for text in texts):
        raise ValueError(f"{what}: compound names only the interaction, never the combined depth")
    if record.get(LAYOUT_KEY) != ALL_EVENTS_GRIDS[kind]:
        raise ValueError(f"{what}: the panel grid is {record.get(LAYOUT_KEY)}, expected {ALL_EVENTS_GRIDS[kind]}")
    if size[0] > ALL_EVENTS_MAX_PX[0] or size[1] > ALL_EVENTS_MAX_PX[1]:
        raise ValueError(f"{what}: the image is {size[0]} x {size[1]} px, over {ALL_EVENTS_MAX_PX[0]} x {ALL_EVENTS_MAX_PX[1]}")


def check_hazard_products(path: str | Path, combined: str | Path, estate: str | Path) -> None:
    """Raise ValueError unless notebook 01 carries every product of products.hazard_notebook_products.

    The products come from the combined manifest, the parameters cell (products.parameters_from_cell), the
    combined identity receipt's head_difference field and the estate's OUTLINE.json, the last two read below
    ``estate``; the notebook's own inventory never decides what is required (DR-21, DR-36, DR-39).
    """
    cells = _load_cells(path)
    scan = scan_cells(cells, INVENTORY_KEY)
    config = load_config(combined)
    parameters = parameters_from_cell(_parameters_source(cells), "01", config)
    _check_sections(cells, "01", parameters)
    root = Path(estate)
    receipt = read_receipt(root.joinpath(*_RECEIPT_PATH, config.project, _RECEIPT_FILE))
    outline = json.loads(root.joinpath(*OUTLINE_FOLDER, OUTLINE_FILE).read_text(encoding="utf-8"))
    entries = hazard_notebook_products(_manifest(config), parameters, receipt, outline)
    _check_products(entries, scan)


def check_resolution_notebook(path: str | Path, readiness: str | Path, estate: str | Path) -> bool:
    """Raise ValueError unless notebook 03 carries every product of products.resolution_notebook_products.

    The products come from the readiness record, the member manifests the estate's member configs
    (``projects/norfolk_resolution_{member}.yaml`` below ``estate``) point to, and the parameters cell
    (products.parameters_from_cell), never from what the notebook emits (DR-45). A record that does not read
    full delivery is refused unless the notebook's first markdown cell carries ``INTERIM_LABEL`` and every
    missing key the record lists. Returns True for full delivery and False for an interim notebook, which is
    never delivery: the caller that accepts a delivery requires True.
    """
    cells = _load_cells(path)
    scan = scan_cells(cells, INVENTORY_KEY)
    record = json.loads(Path(readiness).read_text(encoding="utf-8"))
    status = record.get("status")
    if status not in (FULL_DELIVERY, "interim"):
        raise ValueError(f"{readiness}: status {status!r} must be {FULL_DELIVERY!r} or 'interim'")
    if status != FULL_DELIVERY:
        first = " ".join(_text(cells[0]["source"]).split())
        missing = record.get("missing")
        if not isinstance(missing, list) or not missing:
            raise ValueError(f"{readiness}: an interim record must list its missing keys")
        if INTERIM_LABEL not in first or any(str(key) not in first for key in missing):
            raise ValueError(
                f"{readiness} reads {status!r}: the first markdown cell must carry {INTERIM_LABEL!r} "
                "and every missing key"
            )
    parameters = parameters_from_cell(_parameters_source(cells), "03", _NO_COVERAGE)
    root = Path(estate)
    configs = {
        member: load_config(root / "projects" / f"norfolk_resolution_{member}.yaml") for member in parameters["members"]
    }
    if parameters["reference_member"] not in configs:
        raise ValueError(f"reference_member {parameters['reference_member']!r} is not one of the members")
    parameters["coverage_years"] = tuple(configs[parameters["reference_member"]].coverage_years)
    manifests = [_manifest(config) for config in configs.values()]
    entries = resolution_notebook_products(manifests, record, parameters)
    for entry in entries:
        if entry.cell_id not in (scan.tables if entry.kind in _TABLE_KINDS else scan.figures):
            raise ValueError(f"missing required product {entry.cell_id}")
    _check_sections(cells, "03", parameters)
    _check_products(entries, scan)
    return status == FULL_DELIVERY


def _sha256(value) -> bool:
    return isinstance(value, str) and fullmatch(r"[0-9a-f]{64}", value) is not None


def _exposure_manifest_layers(manifest: dict) -> dict:
    """Validate aggregate provenance; raw staged layers are deliberately not notebook inputs to this checker."""
    from .exposure_layers import LICENCE_STATEMENT, TARGET_CRS, UNCERTAINTY_NOTES

    if manifest.get("licence_statement") != LICENCE_STATEMENT or manifest.get("uncertainty_notes") != list(
        UNCERTAINTY_NOTES
    ):
        raise ValueError("exposure manifest lacks the agreed licence and uncertainty statements")
    if not manifest.get("retrieved_utc") or not manifest.get("transformation"):
        raise ValueError("exposure manifest lacks retrieval or transformation provenance")
    result = {}
    for layer, (measure, unit) in SPATIAL_EXPOSURE_LAYERS.items():
        row = manifest["layers"][layer]
        for key in ("url", "service_layer_id", "service_name", "retrieved_utc"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{layer}: missing manifest {key}")
        if "product_date" not in row or (layer != "vgin_road_centerlines" and not row["product_date"]):
            raise ValueError(f"{layer}: missing manifest product_date")
        for key in ("raw_geojson_sha256", "gpkg_sha256"):
            if not _sha256(row.get(key)):
                raise ValueError(f"{layer}: invalid {key}")
        pages = row.get("pages_sha256")
        if not isinstance(pages, list) or not pages or not all(map(_sha256, pages)):
            raise ValueError(f"{layer}: invalid pages_sha256")
        if (
            row.get("target_crs") != TARGET_CRS
            or not row.get("stored_crs")
            or not row.get("declared_service_transformation")
        ):
            raise ValueError(f"{layer}: missing verified CRS or transformation provenance")
        counts = row.get("counts", {})
        count_keys = ("n_total", "n_empty", "n_repaired", "n_intersect", "n_kept", "n_zero_measure_dropped")
        if set(counts) != {*count_keys, "n_centroid_inside", "equivalent_count"}:
            raise ValueError(f"{layer}: missing or extra aggregate clip count keys")
        for key in count_keys:
            if type(counts.get(key)) is not int or counts[key] < 0:
                raise ValueError(f"{layer}: invalid clip count {key}")
        if not (
            counts["n_kept"] + counts["n_zero_measure_dropped"] == counts["n_intersect"] <= counts["n_total"]
            and row.get("n_zero_measure_dropped") == counts["n_zero_measure_dropped"]
        ):
            raise ValueError(f"{layer}: clip counts do not conserve features")
        centroid = counts.get("n_centroid_inside")
        if measure == "area":
            if type(centroid) is not int or not 0 <= centroid <= counts["n_kept"]:
                raise ValueError(f"{layer}: invalid centroid count")
        elif centroid is not None:
            raise ValueError(f"{layer}: lines cannot have a polygon centroid count")
        equivalent = counts.get("equivalent_count")
        if type(equivalent) not in (int, float) or not 0 <= equivalent <= counts["n_kept"]:
            raise ValueError(f"{layer}: invalid equivalent count")
        incidence = row.get("incidence", {})
        if set(incidence) != {
            "unit_layer",
            "domain_pin",
            "unit_pin",
            "domain_centre_outside_weight_share",
            "unit_centre_outside_weight_share",
            "unit_unassigned_measure",
        }:
            raise ValueError(f"{layer}: missing or extra aggregate incidence keys")
        if incidence.get("unit_layer") != unit or not all(
            _sha256(incidence.get(k)) for k in ("domain_pin", "unit_pin")
        ):
            raise ValueError(f"{layer}: missing or invalid incidence pins")
        for key in ("domain_centre_outside_weight_share", "unit_centre_outside_weight_share"):
            value = incidence.get(key)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{layer}: invalid incidence {key}")
        unassigned = incidence.get("unit_unassigned_measure")
        if type(unassigned) not in (int, float) or not 0 <= unassigned < float("inf"):
            raise ValueError(f"{layer}: invalid unit_unassigned_measure")
        result[layer] = {"counts": counts, "incidence": incidence, "gpkg_sha256": row["gpkg_sha256"]}
    return result


def _match_derived_fields(actual, expected, float_fields):
    """Allow serialization rounding only in the named derived numeric fields."""
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        return False
    return all(
        (type(actual[key]) in (int, float) and math.isclose(actual[key], value, rel_tol=1e-12, abs_tol=0))
        if key in float_fields
        else actual[key] == value
        for key, value in expected.items()
    )


def _match_exposure_layers(actual, expected):
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        return False
    for layer, pins in expected.items():
        row = actual[layer]
        if not isinstance(row, dict) or row.keys() != pins.keys():
            return False
        if (
            row["gpkg_sha256"] != pins["gpkg_sha256"]
            or not _match_derived_fields(row["counts"], pins["counts"], {"equivalent_count"})
            or not _match_derived_fields(
                row["incidence"],
                pins["incidence"],
                {"domain_centre_outside_weight_share", "unit_centre_outside_weight_share", "unit_unassigned_measure"},
            )
        ):
            return False
    return True


def _spatial_exposure_inputs(readiness, estate, exposure_manifest, parameters):
    """Read the independent, small input records, not depth arrays or feature layers.

    The reducer's verified bundle manifests pin the depth grid and event files; the staged
    layer file hashes and incidence pins are recorded by the producer in the exposure manifest.
    """
    from .exposure_layers import TARGET_CRS, Grid
    from .products import _member_rows

    root = Path(estate)
    readiness_path, manifest_path = Path(readiness), Path(exposure_manifest)
    record = json.loads(readiness_path.read_text(encoding="utf-8"))
    exposure = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = _member_rows(record)
    configs = {member: load_config(root / "projects" / f"norfolk_resolution_{member}.yaml") for member in rows}
    reference = configs["full"]
    coverage = tuple(reference.coverage_years)
    if parameters.get("coverage_years") and tuple(parameters["coverage_years"]) != coverage:
        raise ValueError("coverage_years differ from the full member config")
    parameters = {**parameters, "coverage_years": coverage}
    manifests = {member: _manifest(config) for member, config in configs.items()}
    entries = spatial_exposure_notebook_products(tuple(manifests.values()), record, exposure, parameters)
    grid = Grid(manifests["full"]["grid"]["x"], manifests["full"]["grid"]["y"])
    grid_metadata = {
        "digest": grid.digest,
        "x_sha256": hashlib.sha256(grid.x.astype("<f8").tobytes()).hexdigest(),
        "y_sha256": hashlib.sha256(grid.y.astype("<f8").tobytes()).hexdigest(),
        "shape": list(grid.shape),
        "spacing_m": [grid.dx, grid.dy],
        "edge_convention": "cell centre plus or minus half spacing",
    }
    if exposure.get("grid") != grid_metadata:
        raise ValueError("exposure manifest grid differs from the full bundle grid")
    bundles = {}
    roster = None
    for member, config in configs.items():
        manifest = manifests[member]
        digest = file_digest(config.bundle_dir / MANIFEST_FILE)
        if digest != rows[member].get("manifest_sha256"):
            raise ValueError(f"{member}: bundle manifest_sha256 differs from readiness")
        if record.get("events_sha256") != manifest.get("sha256", {}).get(EVENTS_FILE):
            raise ValueError(f"{member}: bundle events_sha256 differs from readiness")
        if tuple(config.coverage_years) != coverage:
            raise ValueError(f"{member}: coverage_years differ from full")
        member_grid = manifest["grid"]
        if (
            member_grid["crs"] != TARGET_CRS
            or config.crs != TARGET_CRS
            or Grid(member_grid["x"], member_grid["y"]).digest != grid.digest
        ):
            raise ValueError(f"{member}: grid or CRS differs from the full bundle")
        _check_digests(config.bundle_dir, manifest, EVENTS_FILE)
        events = _load_events(config.bundle_dir, manifest)
        if len(events) != record.get("event_count") or not events["year"].isin(coverage).all() or events.empty:
            raise ValueError(f"{member}: event roster differs from readiness or config")
        if member == "full":
            roster = events[["event_id", "year", "event_start"]].to_dict(orient="records")
        bundles[member] = {"manifest_sha256": digest, "events_sha256": manifest["sha256"][EVENTS_FILE]}
    # All member event files are pinned to the same readiness digest. The full roster is canonical.
    outline_folder = root.joinpath(*OUTLINE_FOLDER)
    outline = json.loads((outline_folder / OUTLINE_FILE).read_text(encoding="utf-8"))
    outline_digest = file_digest(outline_folder / outline["path"])
    if outline.get("label") != "watershed" or exposure.get("study_polygon_sha256") != outline_digest:
        raise ValueError("exposure manifest study polygon differs from the pinned watershed outline")
    pins = {
        "readiness_sha256": file_digest(readiness_path),
        "bundle_manifests": bundles,
        "exposure_manifest_sha256": file_digest(manifest_path),
        "study_polygon_sha256": outline_digest,
        "grid": grid_metadata,
        "layers": _exposure_manifest_layers(exposure),
        "parameters": json.loads(json.dumps(parameters)),
        "event_roster": roster,
    }
    return entries, parameters, pins


def spatial_exposure_witness(readiness, estate, exposure_manifest, parameters, table_sha256) -> dict:
    """Build the one JSON provenance output for notebook 06 after the aggregate tables have been displayed.

    ``table_sha256`` maps each required HTML product cell ID to the digest of its exact UTF-8 HTML.
    The checker reconstructs this mapping from executed outputs, and reconstructs all input pins
    from the readiness, member configs, bundle manifests, event files, outline and exposure manifest.
    """
    entries, _, pins = _spatial_exposure_inputs(readiness, estate, exposure_manifest, parameters)
    expected = {entry.cell_id for entry in entries if entry.kind in SPATIAL_EXPOSURE_TABLE_KINDS}
    if set(table_sha256) != expected or not all(map(_sha256, table_sha256.values())):
        raise ValueError("table_sha256 must name exactly the required aggregate table IDs and their SHA-256 digests")
    return {SPATIAL_EXPOSURE_INVENTORY_KEY: {**pins, "table_sha256": dict(table_sha256)}}


def _spatial_aggregate_columns() -> dict[str, set[str]]:
    """Allowed output fields, not a list of source fields that happen to be known today."""
    from .exposure_layers import KEYS, TOTAL_COLUMNS
    from .spatial_eda import TABLE_COLUMNS

    aggregate = {
        "unit",
        "member",
        "target",
        "threshold_m",
        "cover",
        "n_features",
        "n_exposed",
        "n_not_exposed",
        "n_unknown",
        "equivalent_count",
        "equivalent_exposed_count",
        "measure_clipped",
        "exposed_measure_any_cell",
        "exposed_measure",
        "valid_measure",
        "share_any_cell",
        "share_weighted",
        "valid_share",
        "interpret",
    }
    return {
        "spatial-stratum-table": set(TABLE_COLUMNS),
        "exposure-layer-summary": aggregate,
        "exposure-unit-summary": aggregate
        | {
            "unit_area_full_m2",
            "unit_area_clipped_m2",
            "unit_clipped_fraction",
            "unit_unassigned_measure",
        },
        "exposure-event-totals": {
            "member",
            "event_id",
            "n_features",
            "measure_clipped",
            *KEYS,
            *TOTAL_COLUMNS,
            *(f"{name}_diff" for name in TOTAL_COLUMNS),
        },
        "exposure-frequency-table": {
            "quantity",
            "member",
            "kind",
            "group",
            "threshold_m",
            "cover",
            "return_period_years",
            "point",
            "lower",
            "upper",
            "interval",
        },
        "exposure-provenance": {
            "layer",
            "layer_id",
            "url",
            "service_layer_id",
            "service_name",
            "retrieved_utc",
            "product_date",
            "gpkg_sha256",
            "raw_geojson_sha256",
            "pages_sha256",
            "source_crs_wkid",
            "crs",
            "stored_crs",
            "target_crs",
            "as_served_crs",
            "staging_transformation",
            "declared_service_transformation",
            "applied_transformation",
            "transformation",
            "transformation_provenance",
            "exposure_manifest_sha256",
            "manifest_sha256",
            "study_polygon_sha256",
            "grid_digest",
            "grid_x_sha256",
            "grid_y_sha256",
            "grid_shape",
            "grid_spacing_m",
            "grid_edge_convention",
            "n_total",
            "n_empty",
            "n_repaired",
            "n_intersect",
            "n_kept",
            "n_zero_measure_dropped",
            "n_centroid_inside",
            "equivalent_count",
            "unit_layer",
            "domain_pin",
            "unit_pin",
            "domain_centre_outside_weight_share",
            "unit_centre_outside_weight_share",
            "unit_unassigned_measure",
            "licence_statement",
            "uncertainty_notes",
        },
    }


_GEOMETRY_TEXT = re_compile(
    r"\b(?:multi)?(?:point|linestring|polygon|geometrycollection)\s*(?:z|m|zm)?\s*(?:\(|empty\b)"
    r"|[\"'](?:coordinates|geometries|geometry)[\"']\s*:",
    flags=IGNORECASE,
)


class _AggregateTable(HTMLParser):
    """Read nested HTML header text and refuse uncontracted columns or embedded geometry.

    ``columns`` are the allowed header names, each the display header with its words joined by underscores in lower
    case (``plain_header_names``). The header texts and the body rows are kept for the checks that read cell values.
    """

    _TAGS = frozenset(
        {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "b", "strong", "span", "i", "em", "br", "div"}
    )

    def __init__(self, columns: set[str], label: str):
        super().__init__()
        self.columns = columns
        self.label = label
        self.tables = 0
        self.header = False
        self.headers = 0
        self.seen_columns: set[str] = set()
        self.cell: list[str] | None = None
        self.in_table = False
        self.row_width: int | None = None
        self.spans: list[tuple[int, int]] = []
        self.header_texts: list[str] = []
        self.rows: list[list[str]] = []
        self.row: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag not in self._TAGS:
            raise ValueError(f"Table {self.label} contains unexpected HTML element {tag}")
        if any(
            name not in {"class", "id", "style", "scope", "rowspan", "colspan", "border"}
            or (value is not None and _GEOMETRY_TEXT.search(value))
            for name, value in attrs
        ):
            raise ValueError(f"Table {self.label} contains an uncontracted HTML attribute")
        if tag == "table":
            self.tables += 1
            self.in_table = True
        elif tag == "thead":
            self.header = True
        elif tag == "tr":
            if not self.in_table or self.row_width is not None:
                raise ValueError(f"Table {self.label} has an improperly nested row")
            self.row_width = sum(width for _, width in self.spans)
            self.spans = [(remaining - 1, width) for remaining, width in self.spans if remaining > 1]
            self.row = []
        elif tag in ("td", "th"):
            if self.row_width is None or self.cell is not None:
                raise ValueError(f"Table {self.label} has improperly nested cells")
            width = height = 1
            if attrs:
                attributes = dict(attrs)
                width, height = (int(attributes.get(name, "1")) for name in ("colspan", "rowspan"))
            if width < 1 or height < 1 or (self.header and (width != 1 or height != 1)):
                raise ValueError(f"Table {self.label} has an invalid cell span")
            self.row_width += width
            if height > 1:
                self.spans.append((height - 1, width))
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        elif data.strip():
            raise ValueError(f"Table {self.label} publishes uncontracted text outside a table cell")

    def handle_comment(self, data):
        raise ValueError(f"Table {self.label} contains an uncontracted HTML comment")

    def handle_endtag(self, tag):
        if tag == "thead":
            self.header = False
        elif tag == "table":
            self.in_table = False
        elif tag == "tr":
            if self.row_width != self.headers or self.cell is not None:
                raise ValueError(f"Table {self.label} has a row that does not match its aggregate columns")
            if not self.header:
                self.rows.append(self.row)
            self.row_width = None
        elif tag in ("td", "th") and self.cell is not None:
            value = "".join(self.cell).strip()
            if self.header:
                name = "_".join(value.casefold().split())
                if name not in self.columns:
                    raise ValueError(f"Table {self.label} publishes per-feature or uncontracted field {value!r}")
                if name in self.seen_columns:
                    raise ValueError(f"Table {self.label} has duplicate aggregate column {value!r}")
                self.seen_columns.add(name)
                self.headers += 1
                self.header_texts.append(value)
            elif _GEOMETRY_TEXT.search(value):
                raise ValueError(f"Table {self.label} publishes source geometry")
            else:
                self.row.append(value)
            self.cell = None

    def check(self, html):
        self.feed(html)
        self.close()
        if self.tables != 1 or self.headers == 0 or self.in_table or self.row_width is not None or self.spans:
            raise ValueError(f"Table {self.label} needs one aggregate HTML table with named columns")


def _check_spatial_product_order(cells, entries):
    positions = {cell.get("id"): index for index, cell in enumerate(cells)}
    expected = [entry.cell_id for entry in entries]
    required = set(expected)
    if [cell.get("id") for cell in cells if cell.get("id") in required] != expected:
        raise ValueError("Notebook 06 required product order differs from the independent inventory")
    spatial, exposure, frequency = (positions[section] for section in SECTION_HEADINGS["06"])
    note = positions["technical-note"]
    if not spatial < exposure < frequency:
        raise ValueError("Notebook 06 section headings are out of order")
    if not spatial < note < exposure:
        raise ValueError("technical-note must precede the exposure section and follow spatial results")
    provenance = positions[expected[-1]]
    provenance_heading = positions.get("provenance", provenance)
    if not frequency < provenance_heading <= provenance:
        raise ValueError("Notebook 06 provenance product must be in the final section")
    for entry in entries[:-1]:
        index = positions[entry.cell_id]
        if entry.kind.startswith("spatial-"):
            in_section = spatial < index < note
        elif entry.kind in ("exposure-event-frequency", "exposure-event-totals", "exposure-frequency-table"):
            in_section = frequency < index < provenance_heading
        else:
            in_section = exposure < index < frequency
        if not in_section:
            raise ValueError(f"Notebook 06 product {entry.cell_id} is outside its required section")
    if positions.get("provenance-record", -1) <= provenance:
        raise ValueError("Notebook 06 requires one spatial exposure inventory in provenance-record after the products")


def _png_only(cell):
    outputs = cell["outputs"]
    data = _single_display_data(outputs)
    if set(data) != {"image/png"} or not data["image/png"]:
        raise ValueError(f"Figure {cell.get('id')} needs exactly one executed image (PNG only)")


def _single_display_data(outputs):
    if len(outputs) == 1 and outputs[0].get("output_type") in ("display_data", "execute_result"):
        return outputs[0].get("data", {})
    return {}


def plain_header_names(kind: str, columns) -> set[str]:
    """The header names a table of ``kind`` may carry: the display header of each contracted column."""
    return {"_".join(header_label(kind, column).casefold().split()) for column in columns}


def _spatial_exposure_product_outputs(cells, entries, parameters, event_roster) -> dict:
    """Inspect each required product and its adjacent caption, and hash only the HTML aggregate tables.

    The caption above every product, a table's included, is compared exactly with ``captions.spatial_exposure_caption``;
    every table's headers are the plain headers of ``captions.header_label``, and the Event column of the event totals
    holds the plain display id of each event of ``event_roster``.
    """
    by_id = {cell.get("id"): index for index, cell in enumerate(cells)}
    table_hashes = {}
    columns_by_kind = _spatial_aggregate_columns()
    plain_events = {plain_event_id(row["event_id"]) for row in event_roster}
    for entry in entries:
        index = by_id[entry.cell_id]
        cell = cells[index]
        caption = cells[index - 1] if index else {}
        if caption.get("cell_type") != "markdown" or caption.get("id") != caption_cell_id(entry):
            raise ValueError(f"Missing preceding caption text for {entry.cell_id}")
        expected = spatial_exposure_caption(entry, parameters)
        if _text(caption.get("source", "")) != expected:
            raise ValueError(f"Caption for {entry.cell_id} differs from its template: {expected!r}")
        if entry.kind in SPATIAL_EXPOSURE_TABLE_KINDS:
            data = _single_display_data(cell["outputs"])
            if set(data) != {"text/html"} or not data["text/html"]:
                raise ValueError(f"Table {entry.cell_id} must have exactly one HTML-only output")
            html = _text(data["text/html"])
            table = _AggregateTable(plain_header_names(entry.kind, columns_by_kind[entry.kind]), entry.cell_id)
            table.check(html)
            if entry.kind == "exposure-event-totals":
                column = table.header_texts.index(header_label(entry.kind, "event_id"))
                if {row[column] for row in table.rows} != plain_events:
                    raise ValueError(f"Table {entry.cell_id} Event column differs from the event roster's display ids")
            table_hashes[entry.cell_id] = hashlib.sha256(html.encode("utf-8")).hexdigest()
            continue
        _png_only(cell)
    return table_hashes


_RAW_EVENT_ID = r"year\.\d+_event_type\.\w+_event_id\.\d+"
# Raw keys and British spellings a reader must not see: a member key, f_min, a norfolk_resolution_ name, a raw event
# id, and the spellings centre, grey, colour and licence (plural too) and labelled.
_RAW_KEYS = re_compile(
    r"\bt\d+p\d+\b|\bf_min\b|norfolk_resolution_|event_type\.\w+_event_id\.\d+"
    r"|\b(?:centre|grey|colour|licence)s?\b|\blabelled\b",
    IGNORECASE,
)
# A table cell that is a bare snake_case word (an identifier such as ``equivalent_count``) is never display text.
_SNAKE_VALUE = re_compile(r"[a-z]+(?:_[a-z0-9]+)+")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_drawn_texts(encoded) -> list[str]:
    """The strings of a PNG's drawn-text record, read from its tEXt chunks without decoding; none if absent."""
    data = base64.b64decode(_text(encoded))
    if not data.startswith(_PNG_SIGNATURE):
        return []
    offset = len(_PNG_SIGNATURE)
    while offset + 8 <= len(data):
        size, kind = int.from_bytes(data[offset : offset + 4], "big"), data[offset + 4 : offset + 8]
        body = data[offset + 8 : offset + 8 + size]
        if kind == b"tEXt" and body.split(b"\x00", 1)[0].decode("latin-1") == DRAWN_TEXT_KEY:
            return json.loads(body.split(b"\x00", 1)[1].decode("latin-1"))
        if kind == b"IEND":
            break
        offset += 12 + size
    return []


def _visible_texts(cell: dict):
    """The (text, is_table_text) strings a reader sees in a cell: markdown, table headers and values, drawn text."""
    if cell["cell_type"] == "markdown":
        yield _text(cell.get("source", "")), False
        return
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        if markdown := data.get("text/markdown"):
            yield _text(markdown), False
        if html := data.get("text/html"):
            parser = _TableText()
            parser.feed(_text(html))
            yield from ((text, True) for text in parser.texts)
        if png := data.get("image/png"):
            yield from ((text, False) for text in _png_drawn_texts(png))


class _TableText(HTMLParser):
    """Every header and cell text of an HTML table, but the text of the provenance table's pinned-manifest columns."""

    def __init__(self):
        super().__init__()
        self.texts: list[str] = []
        self.columns: list[str] = []
        self.header = False
        self.column = 0
        self.cell: list[str] | None = None
        self.exempt = {
            "_".join(header_label("exposure-provenance", column).casefold().split())
            for column in PROVENANCE_EXEMPT_COLUMNS
        }

    def handle_starttag(self, tag, attrs):
        if tag == "thead":
            self.header = True
        elif tag == "tr":
            self.column = 0
        elif tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "thead":
            self.header = False
        elif tag in ("td", "th") and self.cell is not None:
            value = "".join(self.cell).strip()
            if self.header:
                self.columns.append("_".join(value.casefold().split()))
                self.texts.append(value)
            elif self.column >= len(self.columns) or self.columns[self.column] not in self.exempt:
                self.texts.append(value)
            self.column += 1
            self.cell = None


def check_no_raw_keys(cells: list[dict]) -> None:
    """Raise ValueError if any text a reader sees still holds a raw key.

    Scope: every markdown cell, every HTML table's headers and cell values, and the drawn-text record of every figure
    that carries one. Refused: a member key (``t0p05``), ``f_min``, British ``centre``/``centres``, a
    ``norfolk_resolution_`` name and a raw event id. The one exemption is the provenance table's four pinned-manifest
    text columns (``captions.PROVENANCE_EXEMPT_COLUMNS``), whose words are the manifest's own. The error names the
    count and the first ten cell ids.
    """
    refused = [
        cell.get("id") or f"cell {index}"
        for index, cell in enumerate(cells)
        if any(_RAW_KEYS.search(text) or (in_table and _SNAKE_VALUE.fullmatch(text)) for text, in_table in _visible_texts(cell))
    ]
    if refused:
        raise ValueError(
            f"{len(refused)} cells show a raw key (member key, f_min, norfolk_resolution_, event id, snake_case table "
            f"value) or a British spelling (centre, grey, colour, licence, labelled); first ten: {', '.join(refused[:10])}"
        )


def check_no_raw_event_ids(cells: list[dict]) -> None:
    """Raise ValueError if any markdown cell or table a reader sees holds a raw event id (``year.2_event_type.…``).

    Notebook 02's captions and its event lookup table show ``figures.plain_event_id`` (``Year 2, combined 1``); the
    id stays the data key in the provenance JSON, which is not read. The error names the count and the first ten
    cell ids.
    """
    pattern = re_compile(_RAW_EVENT_ID)
    refused = [
        cell.get("id") or f"cell {index}"
        for index, cell in enumerate(cells)
        if any(pattern.search(text) for text, _ in _visible_texts(cell))
    ]
    if refused:
        raise ValueError(
            f"{len(refused)} cells show a raw event id (year.N_event_type.T_event_id.M; use figures.plain_event_id); "
            f"first ten: {', '.join(refused[:10])}"
        )


def check_spatial_exposure_notebook(
    path: str | Path, readiness: str | Path, estate: str | Path, exposure_manifest: str | Path
) -> None:
    """Verify notebook 06's independently derived product set, captions and provenance (G96–G100)."""
    cells = _load_cells(path)
    scan = scan_cells(cells, SPATIAL_EXPOSURE_INVENTORY_KEY)
    parameters = parameters_from_cell(_parameters_source(cells), "06", _NO_COVERAGE)
    entries, parameters, expected = _spatial_exposure_inputs(readiness, estate, exposure_manifest, parameters)
    _check_sections(cells, "06", parameters)
    _check_products(entries, scan)
    by_id = {cell.get("id"): cell for cell in cells}
    technical = by_id.get("technical-note", {})
    if technical.get("cell_type") != "markdown" or " ".join(TECHNICAL_NOTE.split()) not in " ".join(
        _text(technical.get("source", "")).split()
    ):
        raise ValueError("Missing technical-note with licence, vintage uncertainty and no-raw-input statement")
    _check_spatial_product_order(cells, entries)
    if unexpected := scan.tables - {entry.cell_id for entry in entries if entry.kind in SPATIAL_EXPOSURE_TABLE_KINDS}:
        raise ValueError(f"Unexpected table cell IDs: {', '.join(sorted(unexpected))}")
    expected["table_sha256"] = _spatial_exposure_product_outputs(cells, entries, parameters, expected["event_roster"])
    # No uncontracted rich output may accidentally publish a source frame or
    # a feature array. Only the aggregate products, exploratory images and
    # the single JSON witness are publication outputs.
    product_ids = {entry.cell_id for entry in entries}
    for cell in cells:
        cell_id = cell.get("id") or ""
        if cell.get("attachments"):
            raise ValueError(f"Unexpected attachment in cell {cell_id}")
        if cell["cell_type"] != "code" or cell_id in product_ids or cell_id == "provenance-record":
            continue
        if cell_id.startswith("explore-") and cell_id in scan.figures:
            _png_only(cell)
            continue
        for output in cell["outputs"]:
            if output.get("output_type") == "stream" and not output.get("data"):
                text = _text(output.get("text", "")).strip()
                if not text:
                    continue
                if output.get("name") == "stdout" and all(
                    fullmatch(
                        r"NB06 progress: (?:analysis-spatial|analysis-incidence|analysis-exposure|analysis-frequency"
                        r"|products|figure-display|figure-completeness) \d+/\d+",
                        line,
                    )
                    for line in text.splitlines()
                ):
                    continue
                raise ValueError(f"Unexpected stream output in cell {cell_id}: only NB06 aggregate progress is allowed")
            raise ValueError(f"Unexpected rich output in cell {cell_id}")
    provenance = by_id.get("provenance-record", {})
    data = _single_display_data(provenance.get("outputs", []))
    payload = data.get("application/json")
    if (
        len(scan.inventories) != 1
        or set(data) != {"application/json"}
        or not isinstance(payload, dict)
        or set(payload) != {SPATIAL_EXPOSURE_INVENTORY_KEY}
        or payload[SPATIAL_EXPOSURE_INVENTORY_KEY] != scan.inventories[0]
    ):
        raise ValueError("Notebook 06 requires one spatial exposure inventory in provenance-record")
    witness = scan.inventories[0]
    if not isinstance(witness, dict) or set(witness) != set(expected):
        raise ValueError("Spatial exposure inventory has missing or extra witness keys")
    for key, value in expected.items():
        matches = _match_exposure_layers(witness[key], value) if key == "layers" else witness[key] == value
        if not matches:
            raise ValueError(
                f"Spatial exposure inventory {key} differs from the independently read input or output pins"
            )
    check_no_raw_keys(cells)


def check_timelapse_notebook(path: str | Path, estate: str | Path) -> None:
    """Raise ValueError unless notebook 04 meets DR-59.

    The notebook holds exactly one player cell per named event of its parameters cell
    (``products.timelapse_notebook_products``, cell id ``figure_cell_id("timelapse-player", (event_id,))``) and no other
    cell of that kind. Each player cell has one output and that output is one text/html string of at most
    ``MAX_PLAYER_BYTES`` bytes. The provenance output, the first JSON output holding ``receipt_check`` and
    ``array_digests``, records ``receipt_check`` as "passed" for a ``project`` whose identity receipt the estate holds,
    and a sha256 digest in ``array_digests["{family}/{event_id}"]`` for every one of ``TIMELAPSE_FAMILIES`` and every
    named event, the series the players read.
    """
    cells = _load_cells(path)
    scan_cells(cells, INVENTORY_KEY)
    parameters = parameters_from_cell(_parameters_source(cells), "04", None)
    entries = timelapse_notebook_products(parameters)
    required = {entry.cell_id: entry for entry in entries}
    prefix = f"{TIMELAPSE_KIND}-"
    players = {}
    for cell in cells:
        cell_id = cell.get("id")
        if isinstance(cell_id, str) and cell_id.startswith(prefix):
            if cell["cell_type"] != "code":
                raise ValueError(f"Player cell {cell_id} must be a code cell")
            players[cell_id] = cell
    if extra := sorted(players.keys() - required.keys()):
        raise ValueError(f"Unexpected player cells: {', '.join(extra)}; the notebook holds one per named event")
    for cell_id, entry in required.items():
        what = f"player cell {cell_id} of event {entry.key[0]!r}"
        cell = players.get(cell_id)
        if cell is None:
            raise ValueError(f"Missing {what}")
        outputs = cell["outputs"]
        html = [output.get("data", {}).get("text/html") for output in outputs]
        if len(outputs) != 1 or not html[0]:
            raise ValueError(f"The {what} must hold exactly one text/html output, found {len(outputs)} outputs")
        size = len(_text(html[0]).encode("utf-8"))
        if size > MAX_PLAYER_BYTES:
            raise ValueError(f"The {what} holds {size} bytes of text/html, above the limit of {MAX_PLAYER_BYTES}")
    provenance = next(
        (payload for payload in _json_outputs(cells) if "receipt_check" in payload and "array_digests" in payload),
        None,
    )
    if provenance is None:
        raise ValueError("Notebook 04: missing provenance output with receipt_check and array_digests")
    if provenance["receipt_check"] != "passed":
        raise ValueError(f"Notebook 04: receipt_check must be 'passed', got {provenance['receipt_check']!r}")
    project = provenance.get("project")
    if not isinstance(project, str) or not project:
        raise ValueError("Notebook 04: the provenance names no project")
    receipt = Path(estate).joinpath(*_RECEIPT_PATH, project, _RECEIPT_FILE)
    if not receipt.is_file():
        raise ValueError(f"Notebook 04: the estate holds no identity receipt {receipt}")
    read_receipt(receipt)
    digests = provenance["array_digests"]
    if not isinstance(digests, dict):
        raise ValueError("Notebook 04: array_digests must map each series to its digest")
    for event in parameters["named_events"]:
        for family in TIMELAPSE_FAMILIES:
            digest = digests.get(f"{family}/{event}")
            if not isinstance(digest, str) or not fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Notebook 04: no sha256 digest for the series {family}/{event} it read")


def _check_attribution_player(cell, event, reader, boundary, frame_step):
    """Check one mixed output, its exact retained-frame grid, shared colours and opening image."""
    what = f"Notebook 07 {event}"
    outputs = cell.get("outputs", [])
    if len(outputs) != 1 or outputs[0].get("output_type") != "display_data":
        raise ValueError(f"{what}: expected one mixed display_data output")
    data = outputs[0].get("data", {})
    if set(data) != {"text/html", "image/png"} or not all(data.values()):
        raise ValueError(f"{what}: expected exactly text/html and image/png in the same output")
    page = _text(data["text/html"])
    size = len(page.encode("utf-8"))
    if size > MAX_PLAYER_BYTES:
        raise ValueError(f"{what}: player holds {size} bytes, over {MAX_PLAYER_BYTES}")
    matches = findall(r'<script type="application/json"[^>]*>(.*?)</script>', page)
    if len(matches) != 1:
        raise ValueError(f"{what}: expected one player payload")
    payload = json.loads(matches[0])
    event_sha256 = hashlib.sha256(event.encode("utf-8")).hexdigest()
    uid = "atl-" + event_sha256[:10]
    if (
        payload.get("event_sha256") != event_sha256
        or payload.get("window") != [boundary.window_start, boundary.window_end]
        or f'<div class="tl attribution" id="{uid}">' not in page
        or f'<script type="application/json" id="{uid}-data">' not in page
    ):
        raise ValueError(f"{what}: player event identity or forcing window differs from its product ID")
    label = escape(ATTRIBUTION_EVENT_LABELS[event])
    visible = page.split('<script type="application/json"', 1)[0]
    threshold = tl.ATTRIBUTION_THRESHOLD
    expected_top = reader.depth_range_top(event)
    map_names = {tl.DEPTH_MAP: tl.DEPTH_MAP_LABEL, **tl.ATTRIBUTION_LABELS}
    pane_heads = [f'<div class="pane"><div>{name}</div>' for name in map_names.values()]
    if (
        "surge" in visible.casefold() or visible.count("TRITON-SWMM") != 1
        or "compound depth" in visible.casefold()
        or f'<div class="player-title">{label} — TRITON-SWMM</div>' not in visible
        or visible.count(tl.FRACTION_LABEL) != 1
        or visible.count(f'<span class="caption">{tl.DEPTH_LABEL}</span>') != 1
        or visible.count('class="ramp"') != 1 or visible.count('class="fraction-ramp"') != 1
        or f'<div class="scales"><div class="scale"><span class="caption">{tl.DEPTH_LABEL}</span>' not in visible
        or visible.count('<span>0–0.25</span>') != 0
        or visible.count(f'<span data-role="scale-min">{threshold:g} m</span>') != 1
        or visible.count(f'<span data-role="scale-max">{expected_top:.2f} m or deeper</span>') != 1
        or any(visible.count(head) != 1 for head in pane_heads)
        or [visible.find(head) for head in pane_heads] != sorted(visible.find(head) for head in pane_heads)
        or any(f"Peak: {name}</button>" not in visible for name in tl.ROLE_LABELS.values())
        or any(escape(name) not in visible for name in tl.LEGEND_LABELS)
        or visible.count('class="boundary"') != 1
        or visible.count('type="range"') != 1
        or visible.count('class="toggle"') != 1
        or "Cumulative rainfall:" not in visible or "Sea level, DEM datum:" not in visible
    ):
        raise ValueError(f"{what}: missing or non-plain map, context, or control labels")
    ramp_html = visible.split('<div class="fraction-ramp">', 1)[1].split("</div>", 1)[0]
    swatches = [tuple(map(int, rgb)) for rgb in findall(r'<span style="background:rgb\((\d+),(\d+),(\d+)\)"></span>', ramp_html)]
    ticks_html = visible.split('<div class="fraction-ticks">', 1)[1].split("</div>", 1)[0]
    zero_color = tuple(tl.fraction_palette()[tl.ZERO_CODE][:3])
    if (
        swatches != [tuple(tl.fraction_palette()[code][:3]) for code in (tl.ZERO_CODE, *range(6))]
        or swatches[0] != zero_color or payload["palette"][tl.ZERO_CODE][:3] != list(zero_color)
        or findall(r"<span>(.*?)</span>", ticks_html) != [escape(name) for name in tl.LEGEND_LABELS]
    ):
        raise ValueError(f"{what}: fraction colour bar lacks the '{tl.ZERO_LABEL}' swatch in the zero-fraction color first")
    height, width = len(reader.y), len(reader.x)
    if any(
        visible.count(f'<canvas data-family="{name}" width="{width}" height="{height}"></canvas>') != 1
        for name in tl.ATTRIBUTION_MAPS
    ) or visible.count("<canvas ") != 5:
        raise ValueError(f"{what}: expected four equal-grid maps (combined depth first) and one context canvas")
    if (
        payload["kind"] != "attribution" or payload["families"] != list(tl.ATTRIBUTION_MAPS)
        or payload["width"] != width or payload["height"] != height
        or payload["grid"] != {"x": reader.x.tolist(), "y": reader.y.tolist()}
        or payload["palette"] != tl.fraction_palette() or payload["threshold"] != threshold
        or payload["depth_family"] != tl.DEPTH_MAP or payload["depth_palette"] != tl.palette()
        or payload["top"] != expected_top
        or payload["keyframe"] != tl.KEYFRAME_INTERVAL or payload["frame_step"] != frame_step
        or set(payload["frames"]) != set(tl.ATTRIBUTION_MAPS)
    ):
        raise ValueError(f"{what}: depth or fraction palette, depth top, grid, cadence or panel payload differs")
    times = np.asarray(payload["elapsed_s"])
    peaks = payload["peak_index"]
    if (
        times.ndim != 1 or not times.size or not np.isfinite(times).all()
        or times[0] != tl.WEATHER_STEP_S or times[-1] != boundary.elapsed_s[-1]
        or np.any(times % tl.WEATHER_STEP_S)
        or set(peaks) != set(tl.ATTRIBUTION_ROLES)
        or any(type(i) is not int or not 0 <= i < len(times) for i in peaks.values())
        or payload["opening"] != peaks["combined"]
    ):
        raise ValueError(f"{what}: invalid elapsed endpoints, role peaks or opening step")
    steps = times.astype(np.int64) // tl.WEATHER_STEP_S
    expected = tl.frame_steps(int(steps[0]), int(steps[-1]), frame_step, [steps[i] for i in peaks.values()])
    if not np.array_equal(steps, expected):
        raise ValueError(f"{what}: retained frames differ from the cadence, endpoints and role peaks")
    layout = tl._graph_layout(SimpleNamespace(event_id=event, elapsed_s=times), boundary)
    layout["labels"][1] = "Sea level (m)"
    if payload["boundary"] != json.loads(json.dumps(layout)):
        raise ValueError(f"{what}: prescribed forcing graph or readouts differ from source")
    image = np.asarray(Image.open(BytesIO(base64.b64decode(_text(data["image/png"]), validate=True))).convert("RGBA"))
    strip, lefts = tl.attribution_png_layout(width)
    if image.shape[1] != strip or image.shape[0] < 46 + height + tl.ATTRIBUTION_LEGEND_PX:
        raise ValueError(f"{what}: opening PNG does not hold four native-grid maps and both colour bars")
    flip_y = len(reader.y) > 1 and reader.y[0] < reader.y[-1]
    flip_x = len(reader.x) > 1 and reader.x[0] > reader.x[-1]

    def oriented(plane):
        return plane[::-1 if flip_y else 1, ::-1 if flip_x else 1]

    domain = oriented(reader.domain)
    palette = np.asarray(tl.fraction_palette(), dtype=np.uint8)
    opening = payload["opening"]
    decoded = {}
    for i, name in enumerate(tl.ATTRIBUTION_MAPS):
        codes = decoded[name] = tl.decode_frames(payload["frames"][name], height, width)
        if codes.shape != (len(times), height, width):
            raise ValueError(f"{what}: {name} code frames differ in shape")
        if name == tl.DEPTH_MAP:
            if np.any(codes[:, domain] == tl.CODE_OUTSIDE) or np.any(codes[:, ~domain] != tl.CODE_OUTSIDE):
                raise ValueError(f"{what}: {name} code frames or domain mismatch")
            shown = tl.map_image(name, codes[opening])
        else:
            if np.any(codes[:, domain] > tl.ZERO_CODE) or np.any(codes[:, ~domain] != 7):
                raise ValueError(f"{what}: {name} code frames or domain mismatch")
            shown = tl.map_image(name, codes[opening])
        if not np.array_equal(image[46:46 + height, lefts[i]:lefts[i] + width], shown):
            raise ValueError(f"{what}: {name} opening PNG differs from the player frame")
    # EVERY frame is recomputed from the receipt-bound role trees: the depth codes at the recomputed top and the
    # fraction codes, where a cell whose fraction is exactly zero is not colored. The stored chunks are read once each
    # (a frame read alone would decompress its whole chunk), and the frames of a chunk are checked from that block.
    members = {role: tl._event_index(reader.groups[role], event, role) for role in tl.ATTRIBUTION_ROLES}
    block, count = reader.depths["combined"].chunks[1], len(reader.elapsed_s)
    by_chunk = {}
    for at, step in enumerate(steps):
        by_chunk.setdefault(int(step) // block, []).append((at, int(step)))
    for chunk, frames in sorted(by_chunk.items()):
        start, stop = chunk * block, min((chunk + 1) * block, count)
        blocks = [np.asarray(reader.depths[role][members[role], start:stop]) for role in tl.ATTRIBUTION_ROLES]
        for at, step in frames:
            planes = [stored[step - start] for stored in blocks]
            for name, plane in zip(tl.ATTRIBUTION_COMPONENTS, fractions(*planes, threshold=threshold), strict=True):
                zero = oriented(np.asarray(reader.domain) & (plane == 0))
                if np.any(decoded[name][at][zero] != tl.ZERO_CODE):
                    raise ValueError(f"{what}: {name} frame {at} colors a cell whose fraction is zero")
            expected_codes = tl._codes_of_depths(planes, reader.domain, expected_top)
            for name, expected_plane in zip(tl.ATTRIBUTION_MAPS, expected_codes, strict=True):
                if not np.array_equal(decoded[name][at], oriented(expected_plane)):
                    raise ValueError(f"{what}: {name} frame {at} differs from the receipt-bound role depths")
    # Both colour bars are drawn under the maps: the depth ramp's pale end and its deep end under the first quarter
    # (the drawn bar is resampled, so a colour within 8 levels counts), the six fraction classes under the rest.
    legend = image[46 + height:46 + height + tl.ATTRIBUTION_LEGEND_PX]
    ramp = np.asarray(tl.palette(), dtype=np.uint8)
    quarter = strip // 4

    def near(region, color, tolerance):
        return (np.abs(region.astype(int) - color.astype(int)).max(axis=2) <= tolerance).any()

    if (
        not all(near(legend[:, :quarter], ramp[code], 8) for code in (1, tl.LEVELS + 1))
        or not all(near(legend[:, quarter:], color, 0) for color in palette[:6])
        or (legend[:, quarter:] == palette[tl.ZERO_CODE]).all(axis=2).sum() < 100  # the 0% attribution swatch
    ):
        raise ValueError(f"{what}: opening PNG lacks the depth colour bar, the fraction colour bar or its 0% attribution swatch")


def check_attribution_timelapse_notebook(path: str | Path, estate: str | Path) -> None:
    """Check notebook 07 independently of notebook 04, including live source drift."""
    estate = Path(estate)
    cells = _load_cells(path)
    scan = scan_cells(cells, INVENTORY_KEY)
    parameters = parameters_from_cell(_parameters_source(cells), "07", None)
    entries = attribution_timelapse_notebook_products(parameters)
    frame_step, threshold = parameters["frame_step"], parameters["threshold"]
    if type(frame_step) is not int or frame_step < 1 or threshold != tl.ATTRIBUTION_THRESHOLD:
        raise ValueError("Notebook 07: invalid frame_step or flooding threshold")
    required = {entry.cell_id: entry.key[0] for entry in entries}
    players = {
        cell["id"]: cell for cell in cells
        if str(cell.get("id", "")).startswith(ATTRIBUTION_TIMELAPSE_KIND + "-")
    }
    if set(players) != set(required) or set(scan.figures) != set(required) or set(scan.tables) != set(required):
        raise ValueError("Notebook 07: player cells and mixed figure outputs must match the six named products")
    if tuple(players) != tuple(required):
        raise ValueError("Notebook 07: player cell IDs must follow approved named-event order")
    witnesses = [p for p in _json_outputs(cells) if "roles" in p and "domain_sha256" in p]
    if len(witnesses) != 1:
        raise ValueError("Notebook 07: expected one attribution provenance witness")
    provenance = witnesses[0]
    if (
        set(provenance["roles"]) != set(tl.ATTRIBUTION_ROLES)
        or provenance["named_events"] != list(parameters["named_events"])
        or provenance["frame_step"] != frame_step
        or provenance["thresholds"] != {"flooding_m": threshold}
    ):
        raise ValueError("Notebook 07: provenance roles, event roster, cadence or threshold differs from parameters")
    pin = provenance["toolkit_commit"]
    if not isinstance(pin, str) or not fullmatch(r"[0-9a-f]{40}", pin):
        raise ValueError("Notebook 07: invalid toolkit commit pin")
    for module in ("timelapse.py", "attribution.py", "figures.py", "bundle.py", "raw_tree.py", "products.py"):
        if _module_dump(TOOLKIT_ROOT, pin, module) != ast.dump(ast.parse((TOOLKIT_ROOT / "fast_track_eda" / module).read_text())):
            raise ValueError(f"Notebook 07: {module} differs from toolkit commit {pin}")
    weather, windows = (Path(parameters[name]).expanduser() for name in ("boundary_weather", "boundary_windows"))
    expected = parameters["boundary_sha256"]
    boundary_inputs = {
        name: {"path": parameters[f"boundary_{name}"], "sha256": file_digest(source)}
        for name, source in (("weather", weather), ("windows", windows))
    }
    if (
        provenance["boundary_inputs"] != boundary_inputs
        or expected != {weather.name: boundary_inputs["weather"]["sha256"], windows.name: boundary_inputs["windows"]["sha256"]}
    ):
        raise ValueError("Notebook 07: boundary input digest or path drift")
    outline, _ = load_outline(estate)
    if provenance["outline_sha256"] != hashlib.sha256(outline.wkb).hexdigest():
        raise ValueError("Notebook 07: watershed outline digest drift")
    projects = {r: f"norfolk_observed_{r.replace('-', '_')}" for r in tl.ATTRIBUTION_ROLES}
    receipts = {r: estate.joinpath(*_RECEIPT_PATH, p, _RECEIPT_FILE) for r, p in projects.items()}
    with ExitStack() as stack:
        bundles = {
            r: stack.enter_context(load_bundle(replace(
                load_config(estate / "projects" / f"{project}.yaml"),
                bundle_dir=Path(provenance["roles"][r]["bundle_path"]),
            )))
            for r, project in projects.items()
        }
        c = bundles["combined"]
        grid = ProjectGrid(c.events.event_id.to_numpy(), c.coverage_years, c.x, c.y, c.crs, "")
        reader = tl.AttributionReader(receipts, bundles, watershed_mask(grid, outline))
        actual = reader.provenance
        for role in tl.ATTRIBUTION_ROLES:
            if provenance["roles"][role] != actual["roles"][role]:
                raise ValueError(f"Notebook 07: {role} receipt, consumed array or bundle witness drift")
        for name in ("domain_sha256", "grid"):
            if provenance[name] != actual[name]:
                raise ValueError(f"Notebook 07: {name} witness drift")
        event_dates = c.events.set_index("event_id")["event_start"]
        for cell_id, event in required.items():
            if str(pd.Timestamp(event_dates[event]).date()) != ATTRIBUTION_EVENT_LABELS[event].rsplit(" — ", 1)[1]:
                raise ValueError(f"Notebook 07: event date differs for {event}")
            boundary = tl.read_boundary_series(weather, windows, event, expected_digests=expected)
            _check_attribution_player(players[cell_id], event, reader, boundary, frame_step)


def _event_png(cell: dict, what: str) -> tuple[dict[str, str], tuple[int, int]]:
    """The text chunks and the pixel size (width, height) of the cell's one PNG."""
    images = [data["image/png"] for output in cell["outputs"] if (data := output.get("data", {})).get("image/png")]
    if len(images) != 1:
        raise ValueError(f"{what}: expected exactly one image output, found {len(images)}")
    with Image.open(BytesIO(base64.b64decode(_text(images[0])))) as png:
        return dict(png.text), png.size


def _drawn_texts(record: dict[str, str], what: str) -> list[str]:
    """The strings the PNG says: the JSON list ``figures_event_summary.event_figure_png`` stores in it."""
    chunk = record.get(DRAWN_TEXT_KEY)
    if chunk is None:
        raise ValueError(f"{what}: the image carries no drawn-text record; display it with display_event_figure")
    texts = json.loads(chunk)
    if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
        raise ValueError(f"{what}: the drawn-text record is not a list of strings")
    return texts


def _check_volume_layout(record: dict[str, str], size: tuple[int, int], layout: str) -> None:
    """Refuse a volume image whose panel grid is not the cell id's layout.

    Two witnesses must agree with the id: the layout the figure recorded, and the shape of the pixels, which must be
    nearer the aspect of the id's figure size than to that of any other layout's (a 3x2 image is taller than wide).
    """
    recorded = record.get(LAYOUT_KEY)
    if recorded is None:
        raise ValueError("the image carries no layout record; display it with display_event_figure")
    if recorded != layout:
        raise ValueError(f"the image was drawn as layout {recorded}, not the cell's layout {layout}")
    aspect = math.log(size[0] / size[1])
    nearest = min(
        VOLUME_FIGSIZE,
        key=lambda name: abs(aspect - math.log(VOLUME_FIGSIZE[name][0] / VOLUME_FIGSIZE[name][1])),
    )
    if nearest != layout:
        raise ValueError(f"the image is {size[0]} x {size[1]} px, the shape of layout {nearest}, not of {layout}")


def check_event_summary_notebook(
    path: str | Path, volume_layouts: Sequence[str] = (), *, scatter: bool = False
) -> None:
    """Raise ValueError unless the notebook holds the event-summary figures ``products`` derives, and no other.

    The required cells are ``products.event_summary_notebook_products(volume_layouts, scatter=scatter)``: each holds
    exactly one image and no text output (``scan_cells``, DR-48), and the strings drawn in the image follow the
    terminology and label rules of ``figures_event_summary.check_drawn_text``. A cell of either kind outside the
    required set is refused, so a layout or figure that was not asked for cannot ride along.
    """
    cells = _load_cells(path)
    scan = scan_cells(cells, INVENTORY_KEY)
    entries = event_summary_notebook_products(volume_layouts, scatter=scatter)
    required = {entry.cell_id: entry for entry in entries}
    prefixes = tuple(f"{kind}-" for kind in (EVENT_VOLUME_TIMESERIES_KIND, EVENT_SCATTER_KIND))
    held = {cell_id for cell_id in scan.figures if cell_id.startswith(prefixes)}
    if extra := sorted(held - required.keys()):
        raise ValueError(f"Unexpected event-summary figure cells: {', '.join(extra)}")
    by_id = {cell.get("id"): cell for cell in cells}
    for cell_id, entry in required.items():
        what = f"{entry.kind} {entry.key!r} in cell {cell_id}"
        if cell_id not in scan.figures:
            raise ValueError(f"Missing figure for {what}")
        if scan.texts[cell_id]:
            raise ValueError(f"The figure for {what} carries a text output")
        try:
            record, size = _event_png(by_id[cell_id], what)
            check_drawn_text(_drawn_texts(record, what), entry.kind)
            if entry.kind == EVENT_VOLUME_TIMESERIES_KIND:
                _check_volume_layout(record, size, entry.key[0])
        except ValueError as exc:
            raise ValueError(f"{what}: {exc}") from exc


def _witness(payload: dict, name: str, label: str) -> Any:
    if name not in payload:
        raise ValueError(f"{label}: missing witness {name}")
    return payload[name]


def _module_dump(root: Path, commit: str, module: str) -> str:
    try:
        source = subprocess.run(
            ["git", "-C", str(root), "show", f"{commit}:fast_track_eda/{module}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Cannot read {module} at toolkit commit {commit}: {exc}") from exc
    return ast.dump(ast.parse(source))


def check_agreement(first: str | Path, second: str | Path, *, toolkit: str | Path | None = None) -> None:
    """Raise ValueError unless notebook 02's inputs agree with notebook 01's stored witnesses.

    Compares the combined project's manifest digest and coverage years, the ordered targets, the seed,
    the sample count, the confidence level and the combined project's network statistic rows. Where
    the two toolkit commits differ, the producer modules must have identical syntax trees at both.
    ``toolkit`` is the checkout those commits are read from; it defaults to the checkout this module
    is imported from.

    Notebook 01 alone requests the exchange statistics of products.NOTEBOOK_01_ONLY_STATISTICS, so their
    rows are left out of its side of the comparison (DR-37); a shared row missing from either notebook
    is still refused.
    """
    first_cells, second_cells = _load_cells(first), _load_cells(second)
    project = parameters_from_cell(_parameters_source(second_cells), "02", _NO_COVERAGE)["combined_project"]
    before, after = _provenance(first_cells, str(first)), _provenance(second_cells, str(second))
    network = _inventory(first_cells, str(first)).get("network")
    if network is None:
        raise ValueError(f"{first}: missing witness network inventory")
    bundles = []
    for payload, label in ((before, first), (after, second)):
        bundle = _witness(payload, "bundles", str(label)).get(project)
        if bundle is None:
            raise ValueError(f"{label}: missing witness bundles for {project}")
        bundles.append(bundle)
    compared = {
        "manifest_sha256": [_witness(bundle, "manifest_sha256", f"{project} bundle") for bundle in bundles],
        "coverage_years": [list(_witness(bundle, "coverage_years", f"{project} bundle")) for bundle in bundles],
        "targets": [list(_witness(network, "targets", str(first))), list(_witness(after, "targets", str(second)))],
    }
    for name in ("seed", "samples", "ci_alpha"):
        compared[name] = [_witness(before, name, str(first)), _witness(after, name, str(second))]
    rows = (
        {
            _tuples(row)
            for row in _witness(network, "statistics", str(first))
            if row[0] == project and _tuples(row)[2] not in NOTEBOOK_01_ONLY_STATISTICS
        },
        {_tuples(row) for row in _witness(after, "network_statistics_present", str(second)) if row[0] == project},
    )
    compared["network statistic rows"] = [sorted(map(repr, row)) for row in rows]
    for name, (left, right) in compared.items():
        if left != right:
            raise ValueError(f"Notebooks disagree on {name}: {left!r} against {right!r}")
    if (commits := (before["toolkit_commit"], after["toolkit_commit"]))[0] != commits[1]:
        root = Path(TOOLKIT_ROOT if toolkit is None else toolkit)
        for module in _PRODUCER_MODULES:
            if _module_dump(root, commits[0], module) != _module_dump(root, commits[1], module):
                raise ValueError(f"{module} differs between toolkit commits {commits[0]} and {commits[1]}")


def check_hazard_baseline(path: str | Path, combined: str | Path) -> None:
    """Raise ValueError unless notebook 01 meets the G6 obligations derived from the combined manifest.

    The obligations come from the combined bundle's MANIFEST.json and the combined config, never from
    the notebook's inventory: the notebook is bound to that manifest's digest, carries the loose family
    and its contrasts when the manifest has it, and carries the recorded-exchange products when the
    combined experiment's identity records exchange. check_hazard_products then requires the figure for
    each claim, which it derives from the manifest.
    """
    cells = _load_cells(path)
    config = load_config(combined)
    manifest = _manifest(config)
    project = config.project
    bundle = _provenance(cells, str(path))["bundles"].get(project)
    if bundle is None:
        raise ValueError(f"G6: the provenance bundles do not hold the combined project {project}")
    if bundle.get("manifest_sha256") != (digest := file_digest(config.bundle_dir / MANIFEST_FILE)):
        raise ValueError(f"G6: the notebook is bound to another manifest than {project}'s current one ({digest})")
    if manifest.get("experiment") != config.expected_experiment:
        raise ValueError(
            f"G6: manifest experiment {manifest.get('experiment')!r} is not {config.expected_experiment!r}"
        )
    inventory = _inventory(cells, str(path))
    if _LOOSE in _depth_families(manifest):
        if (project, _LOOSE) not in {tuple(key) for key in inventory["families"]}:
            raise ValueError(f"G6: the inventory lacks the family ({project}, {_LOOSE})")
        contrasts = {_tuples(pair) for pair in inventory["contrasts"]}
        for left, right in _LOOSE_CONTRASTS:
            if ((project, left), (project, right)) not in contrasts:
                raise ValueError(f"G6: the inventory lacks the contrast {left} minus {right}")
    exchange = RECORDED_EXCHANGE.get(config.expected_experiment, {})
    if not exchange:
        return
    groups = manifest.get("network", {}).get("groups", {})
    network = inventory.get("network", {})
    statistics = {_tuples(row) for row in network.get("statistics", ())}
    for group, variables in exchange.items():
        family, kind = group.strip("/").split("/")[0], group.rsplit("swmm_", 1)[-1]
        for variable in variables:
            if variable not in groups.get(group, ()):
                raise ValueError(f"G6: the manifest group {group} lacks the recorded-exchange variable {variable}")
            if (project, family, (kind, variable)) not in statistics:
                raise ValueError(f"G6: the inventory lacks the network statistic {variable} for {project} {family}")
    if project not in network.get("exchange_projects", ()):
        raise ValueError(f"G6: the inventory does not list {project} among its exchange projects")
    comparisons = {_tuples(row) for row in network.get("paired_comparisons", ())}
    for item in DEFAULT_PAIRED_COMPARISONS:
        if _tuples((project, item)) not in comparisons:
            raise ValueError(f"G6: the inventory lacks the paired comparison {item.tight} against {item.loose}")
    pairs = {_tuples(row) for row in network.get("threshold_pairs", ())}
    for pair in DEFAULT_THRESHOLD_PAIRS:
        if _tuples((project, pair.family, pair)) not in pairs:
            raise ValueError(
                f"G6: the inventory lacks the threshold pair {pair.first.variable} with {pair.second.variable}"
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", type=Path, nargs="?")
    parser.add_argument("--attribution", type=Path, metavar="NOTEBOOK")
    parser.add_argument("--agreement", type=Path, nargs=2, metavar=("NB01", "NB02"))
    parser.add_argument("--hazard-baseline", type=Path, metavar="NB01")
    parser.add_argument("--hazard-products", type=Path, metavar="NB01")
    parser.add_argument("--estate", type=Path)
    parser.add_argument("--combined", type=Path)
    parser.add_argument("--coastal", type=Path)
    parser.add_argument("--pluvial", type=Path)
    parser.add_argument("--resolution-products", type=Path, metavar="NB03")
    parser.add_argument("--readiness", type=Path)
    parser.add_argument("--spatial-exposure-products", type=Path, metavar="NB06")
    parser.add_argument("--exposure-manifest", type=Path)
    parser.add_argument("--timelapse", type=Path, metavar="NB04")
    parser.add_argument("--attribution-timelapse", type=Path, metavar="NB07")
    parser.add_argument("--event-summary", type=Path, metavar="NB")
    parser.add_argument("--volume-layout", choices=EVENT_VOLUME_LAYOUTS, nargs="+")
    parser.add_argument("--scatter", action="store_true")
    args = parser.parse_args(argv)
    modes = [
        args.notebook,
        args.attribution,
        args.agreement,
        args.hazard_baseline,
        args.hazard_products,
        args.resolution_products,
        args.spatial_exposure_products,
        args.timelapse,
        args.attribution_timelapse,
        args.event_summary,
    ]
    if sum(mode is not None for mode in modes) != 1:
        parser.error(
            "give exactly one of NOTEBOOK, --attribution, --agreement, --hazard-baseline, --hazard-products "
            "--resolution-products, --spatial-exposure-products, --timelapse, --attribution-timelapse or "
            "--event-summary"
        )
    needed = {
        "--attribution": (args.attribution, ("combined", "coastal", "pluvial")),
        "--hazard-baseline": (args.hazard_baseline, ("combined",)),
        "--hazard-products": (args.hazard_products, ("combined", "estate")),
        "--resolution-products": (args.resolution_products, ("readiness", "estate")),
        "--spatial-exposure-products": (args.spatial_exposure_products, ("readiness", "estate", "exposure_manifest")),
        "--timelapse": (args.timelapse, ("estate",)),
        "--attribution-timelapse": (args.attribution_timelapse, ("estate",)),
    }
    for mode, (value, options) in needed.items():
        if value is not None and (missing := [name for name in options if getattr(args, name) is None]):
            parser.error(f"{mode} needs " + ", ".join(f"--{name.replace('_', '-')}" for name in missing))
    if args.event_summary is not None and not (args.volume_layout or args.scatter):
        parser.error("--event-summary needs --volume-layout, --scatter or both")
    errors = (OSError, ValueError, KeyError, TypeError, SyntaxError)
    if args.agreement is not None:
        try:
            check_agreement(*args.agreement)
        except errors as exc:
            parser.exit(1, f"agreement: {exc}\n")
        print("agreement passed")
    elif args.attribution is not None:
        try:
            check_attribution_notebook(args.attribution, args.combined, args.coastal, args.pluvial)
        except errors as exc:
            parser.exit(1, f"{args.attribution}: {exc}\n")
        print(f"{args.attribution}: TO-7 notebook structure passed")
    elif args.hazard_baseline is not None:
        try:
            check_hazard_baseline(args.hazard_baseline, args.combined)
        except errors as exc:
            parser.exit(1, f"{args.hazard_baseline}: {exc}\n")
        print(f"{args.hazard_baseline}: G6 baseline obligations passed")
    elif args.resolution_products is not None:
        try:
            full = check_resolution_notebook(args.resolution_products, args.readiness, args.estate)
        except errors as exc:
            parser.exit(1, f"{args.resolution_products}: {exc}\n")
        if not full:
            parser.exit(1, f"{args.resolution_products}: interim record, not full delivery\n")
        print(f"{args.resolution_products}: DR-45 product set passed")
    elif args.spatial_exposure_products is not None:
        try:
            check_spatial_exposure_notebook(
                args.spatial_exposure_products, args.readiness, args.estate, args.exposure_manifest
            )
        except errors as exc:
            parser.exit(1, f"{args.spatial_exposure_products}: {exc}\n")
        print(f"{args.spatial_exposure_products}: G96–G100 spatial and exposure product set passed")
    elif args.timelapse is not None:
        try:
            check_timelapse_notebook(args.timelapse, args.estate)
        except errors as exc:
            parser.exit(1, f"{args.timelapse}: {exc}\n")
        print(f"{args.timelapse}: DR-59 time-lapse notebook passed")
    elif args.attribution_timelapse is not None:
        try:
            check_attribution_timelapse_notebook(args.attribution_timelapse, args.estate)
        except errors as exc:
            parser.exit(1, f"{args.attribution_timelapse}: {exc}\n")
        print(f"{args.attribution_timelapse}: attribution time-lapse notebook passed")
    elif args.event_summary is not None:
        try:
            check_event_summary_notebook(args.event_summary, args.volume_layout or (), scatter=args.scatter)
        except errors as exc:
            parser.exit(1, f"{args.event_summary}: {exc}\n")
        print(f"{args.event_summary}: event-summary figures passed")
    elif args.hazard_products is not None:
        try:
            check_hazard_products(args.hazard_products, args.combined, args.estate)
        except errors as exc:
            parser.exit(1, f"{args.hazard_products}: {exc}\n")
        print(f"{args.hazard_products}: DR-36 product set passed")
    else:
        try:
            check_notebook(args.notebook)
        except errors as exc:
            parser.exit(1, f"{args.notebook}: {exc}\n")
        print(f"{args.notebook}: TO-4 notebook structure passed")


if __name__ == "__main__":
    main()
