"""Independent review of chunk 2h.4: event-class words, plain event ids, plain captions and tables, the checker.

Real-data tests skip when the bundle stash, the estate or the notebook-06 file is absent. The caption test derives the
expected text from the OLD captions stored in notebook 06 by substitutions written here from the contract, never from
``captions.py``. A test marked ``xfail(strict=True)`` would pin an open finding and turn red (XPASS) when repaired.
"""

import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg as Canvas
from matplotlib.text import Text
from shapely.geometry import box

from fast_track_eda import captions, figures, loose_coupling, spatial_eda
from fast_track_eda.figures_attribution import event_lookup_table, negative_by_event_type_figure
from fast_track_eda.figures_event_summary import SCATTER_MODELS, check_drawn_text
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.notebook_check import check_no_raw_keys, check_spatial_exposure_notebook
from fast_track_eda.products import parameters_from_cell, spatial_exposure_notebook_products

from .test_notebook_check import _save, _spatial_exposure_notebook

BUNDLES = Path("/home/dcl3nd/data/bundle_stash_3c1")
STASH = Path("/home/dcl3nd/data/bundle_stash_5a4/experiments/fast_track_eda/bundles")
ESTATE = Path("/home/dcl3nd/dev/fft_projects/.claude/worktrees/run-12-04_1030_fast-track-attribution-and-deck")
NOTEBOOK_06 = ESTATE / "experiments/fast_track_eda/notebooks/06_spatial_and_exposure.ipynb"
LEGACY_TYPES = ["compound", "surge", "rain"]  # the bundle's own event_type words
TABLE_KINDS = (
    "spatial-stratum-table",
    "exposure-layer-summary",
    "exposure-unit-summary",
    "exposure-event-totals",
    "exposure-frequency-table",
    "exposure-provenance",
)
PLAIN_EVENT = r"Year \d+, (combined|surge|rain) \d+"


def _texts(figure):
    Canvas(figure).draw()
    return {t.get_text() for t in figure.findobj(Text) if t.get_visible() and t.get_text().strip()}


# --- (a) event class words ------------------------------------------------------------------------------------


def test_legacy_event_types_read_combined_surge_rain_in_every_event_class_site():
    ids = [f"year.{y}_event_type.{t}_event_id.1" for y, t in ((2, "compound"), (5, "surge"), (7, "rain"))]
    table = event_lookup_table(ids, ["2003-01-01", "2005-01-01", "2007-01-01"], LEGACY_TYPES, {})
    assert sorted(table["event_type"]) == ["combined", "rain", "surge"]
    bars = negative_by_event_type_figure(LEGACY_TYPES, [1, 2, 3], [3, 2, 1], [10, 10, 10], label="x")
    assert [t.get_text() for t in bars.axes[0].get_xticklabels()] == ["combined", "surge", "rain"]
    grid = ProjectGrid(np.array(ids), (1,), np.arange(3.0), np.arange(2.0), "EPSG:32147", "0" * 64)
    planes = loose_coupling.type_mean_difference(np.ones((3, 2, 3)), np.zeros((3, 2, 3)), LEGACY_TYPES)
    heads = loose_coupling.loose_minus_plain_map_figure(
        planes, grid, outline=box(-1, -1, 4, 3), study_area=np.ones((2, 3), dtype=bool)
    )
    scatter = loose_coupling.flooding_inflow_figure(np.array([3.0, 2.0, 1.0]), np.array([1.0, 1.0, 0.5]), LEGACY_TYPES)
    legend = [t.get_text() for t in scatter.legends[0].get_texts()]
    assert sorted(legend) == ["combined", "rain", "surge"] and {"combined", "surge", "rain"} <= _texts(heads)
    for text in (*_texts(bars), *_texts(heads), *table["event_type"], *legend):
        assert "compound" not in text.casefold()
    # The interaction legends still say compound.
    assert figures.plain_label("compound") == "compound"


def test_the_forcing_word_is_sea_level_and_only_the_event_class_reads_surge():
    assert figures.plain_label("surge") == "sea level"
    assert figures.event_type_label("surge") == "surge"
    assert figures.event_type_label("compound") == "combined"


def test_the_event_summary_admits_surge_only_as_the_event_class_word():
    # O-1 repaired: a drawn "Year 14, surge 1" and the bare class label pass; the forcing words still raise.
    base = [figures.MODEL_LABELS[m] for m in SCATTER_MODELS]
    check_drawn_text([*base, "Year 14, surge 1", "surge"], "event-scatter")
    for forcing in ("storm surge", "surge (m)", "Surge level", "storm-surge peak"):
        with pytest.raises(ValueError, match="terminology rule"):
            check_drawn_text([*base, forcing], "event-scatter")


# --- (b) plain event ids on the real events --------------------------------------------------------------------


@pytest.mark.skipif(not BUNDLES.exists(), reason="bundle stash absent")
def test_plain_event_ids_are_unique_formatted_and_leave_the_data_ids_alone():
    frames = [pd.read_csv(path) for path in sorted(BUNDLES.glob("*/events.csv"))]
    assert frames and all(f.event_id.tolist() == frames[0].event_id.tolist() for f in frames)
    ids = frames[0].event_id.tolist()
    plain = [figures.plain_event_id(i) for i in ids]
    assert len(ids) == len(set(ids)) == len(set(plain))
    assert all(re.fullmatch(PLAIN_EVENT, p) for p in plain)
    counted = pd.Series(plain).str.extract(r", (\w+) ")[0].value_counts().to_dict()
    assert counted == frames[0].event_type.replace({"compound": "combined"}).value_counts().to_dict()
    assert all("_" not in p and "compound" not in p for p in plain)


# --- (c) captions and tables on the real notebook-06 product entries -------------------------------------------


@pytest.fixture(scope="module")
def real():
    if not (NOTEBOOK_06.exists() and STASH.exists()):
        pytest.skip("notebook 06 or the member bundles are absent")
    from fast_track_eda.config import load_config

    cells = json.loads(NOTEBOOK_06.read_text(encoding="utf-8"))["cells"]
    full = load_config(ESTATE / "projects/norfolk_resolution_full.yaml")
    parameters = parameters_from_cell(
        "".join(cells[2]["source"]), "06", SimpleNamespace(coverage_years=tuple(full.coverage_years))
    )
    base = ESTATE / "experiments/fast_track_eda"
    readiness = json.loads((base / "manifests/resolution/readiness.json").read_text())
    exposure = json.loads((base / "exposure_inputs/manifest.json").read_text())
    manifests = [
        json.loads((STASH / f"norfolk_resolution_{m}" / "MANIFEST.json").read_text()) for m in parameters["members"]
    ]
    entries = spatial_exposure_notebook_products(manifests, readiness, exposure, parameters)
    return SimpleNamespace(by_id={c["id"]: c for c in cells}, parameters=parameters, entries=entries)


def _first_rows(html: str, rows: int = 300) -> str:
    cut = [m.end() for m in re.finditer("</tr>", html)][rows]
    return html[:cut] + "</tbody></table>"


@pytest.fixture(scope="module")
def real_tables(real):
    seen = {}
    for entry in real.entries:
        if entry.kind in TABLE_KINDS:
            output = next(o for o in real.by_id[entry.cell_id]["outputs"] if o["output_type"] == "display_data")
            html = "".join(output["data"]["text/html"])
            if html.count("</tr>") > 300:
                html = _first_rows(html)
            seen.setdefault(entry.kind, []).append((entry, pd.read_html(io.StringIO(html))[0]))
    return seen


def test_frequency_table_quantity_values_are_plain_words(real_tables):
    entry, frame = real_tables["exposure-frequency-table"][0]
    plain = captions.plain_table(entry.kind, frame)
    assert not plain["Quantity"].astype(str).str.contains("_").any()


def test_the_event_totals_table_reads_one_plain_display_id_per_real_event(real_tables):
    entry, frame = real_tables["exposure-event-totals"][0]
    plain = captions.plain_table(entry.kind, frame)
    assert plain["Event"].map(lambda v: bool(re.fullmatch(PLAIN_EVENT, v))).all() and plain["Event"].nunique() == 71


def test_kind_text_names_the_reference_full_network_never_the_bare_key():
    # Contract section 3 reads "full network" in running prose; section 4 item 8 and the brief say KIND_TEXT stays
    # unchanged, but the unchanged text holds the bare key "full". The builder followed section 3.
    for kind, text in captions.KIND_TEXT.items():
        assert not re.search(r"\bfull\b(?! network)", text), (kind, text)


def test_plain_table_labels_a_sensitivity_band_with_the_base_edges_unless_told_otherwise():
    # Observation R-2h4-04: edges_m defaults to the BASE edge set and no check compares band values.
    frame = pd.DataFrame({"member": ["t0p05"], "reference": ["full"], "band": [1], "ref_class": [0]})
    base = captions.plain_table("spatial-stratum-table", frame)["Distance band"][0]
    sensitivity = captions.plain_table("spatial-stratum-table", frame, edges_m=(5, 15, 30, 60))["Distance band"][0]
    assert (base, sensitivity) == ("10 to < 25 m", "5 to < 15 m") and spatial_eda.DISTANCE_EDGES_M[0] == 10


# --- (d) the notebook checker ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "token", ["t0p05", "f_min=0", "norfolk_resolution_full", "centre", "year.2_event_type.surge_event_id.1"]
)
def test_each_raw_token_is_refused_in_a_caption_a_table_cell_and_a_section_note(tmp_path, token):
    notebook, *_ = _spatial_exposure_notebook(tmp_path)
    cells = notebook["cells"]
    check_no_raw_keys(cells)
    table_html = f"<table><thead><tr><th>Features</th></tr></thead><tbody><tr><td>{token}</td></tr></tbody></table>"

    def add(cell):
        cell["source"] = cell["source"] + f" {token}"

    def replace_table(cell):
        cell["outputs"][0]["data"]["text/html"] = table_html

    caption = next(c for c in cells if c.get("id", "").startswith("text-"))
    note = next(c for c in cells if c.get("id") == "technical-note")
    table = next(c for c in cells if c.get("id", "").startswith("exposure-layer-summary-"))
    for cell, edit in ((caption, add), (note, add), (table, replace_table)):
        mutated = json.loads(json.dumps(cells))
        edit(next(c for c in mutated if c["id"] == cell["id"]))
        with pytest.raises(ValueError, match=rf"1 cells show a raw key.*{re.escape(cell['id'])}"):
            check_no_raw_keys(mutated)


def test_a_wrong_caption_is_refused_by_the_exact_comparison(tmp_path):
    notebook, readiness, exposure, entries = _spatial_exposure_notebook(tmp_path)
    caption = next(c for c in notebook["cells"] if c.get("id") == captions.caption_cell_id(entries[0]))
    caption["source"] += " t0p05"
    with pytest.raises(ValueError, match="differs from its template"):
        check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)


def test_the_synthetic_complete_notebook_is_accepted(tmp_path):
    notebook, readiness, exposure, entries = _spatial_exposure_notebook(tmp_path)
    assert entries and any(e.kind in TABLE_KINDS for e in entries)
    check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)


def test_the_raw_key_scan_does_not_read_a_bare_reference_key_in_a_table_cell_as_raw():
    # Observation R-2h4-05: _RAW_KEYS has no pattern for the bare reference key "full".
    table = "<table><thead><tr><th>Reference</th></tr></thead><tbody><tr><td>full</td></tr></tbody></table>"
    check_no_raw_keys([{"cell_type": "code", "id": "t", "outputs": [{"data": {"text/html": table}}]}])


# --- round 2: the repairs ---------------------------------------------------------------------------------------

RAW_ID = "year.2_event_type.surge_event_id.1"


def _html_cell(cell_id, *rows, header="Features"):
    body = "".join(f"<tr><td>{value}</td></tr>" for value in rows)
    html = f"<table><thead><tr><th>{header}</th></tr></thead><tbody>{body}</tbody></table>"
    return {"cell_type": "code", "id": cell_id, "outputs": [{"data": {"text/html": html}}]}


@pytest.mark.parametrize("word", ["centre", "Centres", "grey", "Greys", "colour", "colours", "licence", "labelled"])
def test_each_british_spelling_is_refused_in_markdown_and_table_text_but_the_american_one_is_not(word):
    american = {"centre": "center", "grey": "gray", "colour": "color", "licence": "license", "labelled": "labeled"}
    base = word.casefold().removesuffix("s") if word.casefold().endswith("s") else word.casefold()
    with pytest.raises(ValueError, match="British spelling"):
        check_no_raw_keys([{"cell_type": "markdown", "id": "m", "source": f"A {word} here."}])
    with pytest.raises(ValueError, match="British spelling"):
        check_no_raw_keys([_html_cell("t", word)])
    check_no_raw_keys([{"cell_type": "markdown", "id": "m", "source": f"A {american[base]} here."}])


def test_a_snake_case_table_value_is_refused_but_a_snake_case_header_cell_text_in_prose_is_not_a_value():
    with pytest.raises(ValueError, match="snake_case table value"):
        check_no_raw_keys([_html_cell("t", "equivalent_count")])
    check_no_raw_keys([_html_cell("t", "Exposed equivalent count", "tiger blocks")])
    check_no_raw_keys([{"cell_type": "markdown", "id": "m", "source": "equivalent_count in prose"}])


def test_the_exempt_provenance_columns_keep_manifest_words_including_license_statement_header():
    exempt = ["License statement", "Uncertainty notes", "Transformation", "Transformation provenance"]
    words = "Licence: centre-in-polygon and f_min"
    table = "<table><thead><tr><th>Layer</th>{}</tr></thead><tbody><tr><td>Parcels</td>{}</tr></tbody></table>".format(
        "".join(f"<th>{h}</th>" for h in exempt), "".join(f"<td>{words}</td>" for _ in exempt)
    )
    check_no_raw_keys([{"cell_type": "code", "id": "p", "outputs": [{"data": {"text/html": table}}]}])


def test_frequency_and_provenance_tables_print_plain_quantity_and_layer_names(real_tables):
    entry, frame = real_tables["exposure-frequency-table"][0]
    plain = captions.plain_table(entry.kind, frame)
    names = {n.capitalize() for n in captions.QUANTITY_NAMES.values()}
    assert set(plain["Quantity"]) and set(plain["Quantity"]) <= names
    entry, frame = real_tables["exposure-provenance"][0]
    plain = captions.plain_table(entry.kind, frame)
    assert not plain["Layer ID"].astype(str).str.contains("_").any()


@pytest.mark.parametrize("where", ["markdown", "html", "markdown_output"])
def test_a_raw_event_id_is_refused_in_each_place_a_reader_sees_it_and_names_the_cell(where):
    from fast_track_eda.notebook_check import check_no_raw_event_ids

    clean = [
        {"cell_type": "markdown", "id": "ok", "source": "Isabel (Year 2, combined 1)"},
        _html_cell("table", "Year 2, combined 1"),
    ]
    check_no_raw_event_ids(clean)
    bad = {
        "markdown": {"cell_type": "markdown", "id": "bad", "source": f"Isabel ({RAW_ID})"},
        "html": _html_cell("bad", RAW_ID),
        "markdown_output": {
            "cell_type": "code",
            "id": "bad",
            "outputs": [{"data": {"text/markdown": f"| 1 | {RAW_ID} |"}}],
        },
    }[where]
    with pytest.raises(ValueError, match=r"1 cells show a raw event id.*first ten: bad"):
        check_no_raw_event_ids([*clean, bad])
