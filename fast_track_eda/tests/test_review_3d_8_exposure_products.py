"""3d.8: independent Cartesian inventory and executed-output mutation controls."""

import hashlib
import json
from collections import Counter
from itertools import product

import pytest

from fast_track_eda.figures import figure_cell_id
from fast_track_eda.notebook_check import check_spatial_exposure_notebook
from fast_track_eda.products import SECTION_HEADINGS, spatial_exposure_notebook_products

from . import test_notebook_check as fixtures
from .test_products import _spatial_exposure_inputs

MEMBERS = ("full", "t0p05", "t0p1", "t0p2", "t0p5", "t1p0")
LAYERS = (
    "vgin_building_footprints",
    "vgin_parcels",
    "vgin_road_centerlines",
    "tiger_local_roads",
    "tiger_secondary_roads",
    "tiger_2020_blocks",
    "tiger_2020_block_groups",
    "tiger_2020_tracts",
)
TARGETS = (1, 2, 5, 10)
THRESHOLDS = (0.01, 0.03, 0.1, 0.3)
BANDS = ("base", "sensitivity")
METRICS = ("material", "crossing", "depth", "coverage")
PRIMARY = "f_min=0"
TABLE_KINDS = {
    "spatial-stratum-table", "exposure-layer-summary", "exposure-unit-summary",
    "exposure-event-totals", "exposure-frequency-table", "exposure-provenance",
}


def oracle():
    """Contract v2 subjects, independently enumerated, using the shared stable ID function only."""
    def target_rows(kind, subjects):
        return [(kind, s, t) for s, t in product(subjects, TARGETS)]

    pruned = MEMBERS[1:]
    rows = target_rows("spatial-depth-class", [(m,) for m in pruned])
    rows += [("spatial-distance-bands", (b, *batch), None) for b, batch in product(BANDS, (pruned[:3], pruned[3:]))]
    rows += target_rows("spatial-class-confusion", [(m,) for m in pruned])
    for m, b in product(pruned, BANDS):
        rows += target_rows("spatial-stratum-statistics", [(m, b, q) for q in METRICS])
        rows += [("spatial-stratum-table", (m, b), None)]
    for layer in LAYERS:
        unit = layer if layer.startswith("tiger_2020_") else "tiger_2020_blocks"
        covers = (PRIMARY, "f_min=0.5") if "road" in layer else (PRIMARY, "f_min=0.5", "centre")
        rows += target_rows("exposure-layer-shares", [(layer, PRIMARY)])
        rows += target_rows("exposure-layer-counts", [(layer, c) for c in covers])
        for m, t in product(MEMBERS, TARGETS):
            rows += [("exposure-cover-sensitivity", (layer, m), t),
                     ("exposure-unit-map", (layer, unit, m, 0.01, PRIMARY), t)]
        rows += [("exposure-layer-summary", (layer,), None), ("exposure-unit-summary", (layer, unit), None)]
    for layer in LAYERS:
        pairs = [*product(("equivalent_count", "exposed_measure"), THRESHOLDS), ("valid_measure", 0.01)]
        rows += [("exposure-event-frequency", (layer, quantity, threshold, PRIMARY), None)
                 for quantity, threshold in pairs]
        rows += [("exposure-event-totals", (layer,), None), ("exposure-frequency-table", (layer,), None)]
    rows += [("exposure-provenance", ("full",), None)]
    return [(figure_cell_id(kind, subject, target), kind, subject if target is None else (*subject, float(target)))
            for kind, subject, target in rows]


def test_inventory_matches_every_contract_subject_in_order():
    expected = oracle()
    actual = spatial_exposure_notebook_products(*_spatial_exposure_inputs())
    assert [(e.cell_id, e.kind, e.key) for e in actual] == expected
    assert Counter(kind for _, kind, _ in expected) == {
        "spatial-depth-class": 20, "spatial-distance-bands": 4, "spatial-class-confusion": 20,
        "spatial-stratum-statistics": 160, "spatial-stratum-table": 10,
        "exposure-layer-shares": 32, "exposure-layer-counts": 84, "exposure-cover-sensitivity": 192,
        "exposure-unit-map": 192, "exposure-layer-summary": 8, "exposure-unit-summary": 8,
        "exposure-event-frequency": 72, "exposure-event-totals": 8, "exposure-frequency-table": 8,
        "exposure-provenance": 1,
    }
    assert len({cid for cid, _, _ in expected}) == 819
    assert sum(kind in TABLE_KINDS for _, kind, _ in expected) == 43
    assert SECTION_HEADINGS["06"] == ("spatial", "exposure", "event-frequency")


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    # Reuse synthetic estate files and the witness but independently enumerate
    # all required products and arrange the section headings as v2 specifies.
    monkeypatch.setattr(fixtures, "RESOLUTION_MEMBERS", MEMBERS)
    nb, readiness, exposure, entries = fixtures._spatial_exposure_notebook(tmp_path)
    by_id = {cell["id"]: cell for cell in nb["cells"]}
    expected = oracle()
    assert {e.cell_id for e in entries} == {cid for cid, _, _ in expected}
    result = [by_id["disclaimer"], by_id["parameters"], by_id["spatial"]]
    for cid, kind, key in expected:
        if kind == "exposure-layer-shares" and key[0] == LAYERS[0] and key[-1] == 1:
            result.extend([by_id["technical-note"], by_id["exposure"]])
        elif kind == "exposure-event-frequency" and key[:3] == (LAYERS[0], "equivalent_count", 0.01):
            result.append(by_id["event-frequency"])
        caption = by_id["text-" + hashlib.md5(cid.encode()).hexdigest()[:16]]
        caption["source"] = caption["source"].replace("full, t0p05", ", ".join(MEMBERS))
        result.append(caption)
        result.append(by_id[cid])
    result.append(by_id["provenance-record"])
    nb["cells"] = result
    return nb, readiness, exposure, by_id


def validate(tmp_path, candidate):
    nb, readiness, exposure, _ = candidate
    return check_spatial_exposure_notebook(fixtures._save(tmp_path, "06.ipynb", nb), readiness, tmp_path, exposure)


def test_full_synthetic_candidate_and_independently_hashed_inputs(tmp_path, candidate):
    _, readiness, exposure, by_id = candidate
    witness = by_id["provenance-record"]["outputs"][0]["data"]["application/json"]
    pins = witness["fast_track_eda_spatial_exposure_inventory"]
    assert pins["readiness_sha256"] == hashlib.sha256(readiness.read_bytes()).hexdigest()
    assert pins["exposure_manifest_sha256"] == hashlib.sha256(exposure.read_bytes()).hexdigest()
    for member in MEMBERS:
        directory = tmp_path / "experiments" / "fast_track_eda" / "bundles" / f"norfolk_resolution_{member}"
        assert pins["bundle_manifests"][member] == {
            "manifest_sha256": hashlib.sha256((directory / "MANIFEST.json").read_bytes()).hexdigest(),
            "events_sha256": hashlib.sha256((directory / "events.csv").read_bytes()).hexdigest(),
        }
    validate(tmp_path, candidate)


@pytest.mark.parametrize("mutation", [
    "missing", "extra", "duplicate", "reorder", "heading_missing", "heading_reorder", "two_images", "table_image",
    "raw_header", "raw_stream", "raw_figure_text", "wrong_threshold", "wrong_unit", "wrong_cover", "wrong_grid",
    "wrong_cohort", "unexecuted", "changed_manifest", "changed_events", "changed_outline", "changed_exposure",
])
def test_validator_refuses_single_contract_mutation(tmp_path, candidate, mutation):
    nb, _, exposure, by_id = candidate
    cells = nb["cells"]
    first, second = [by_id[cid] for cid, _, _ in oracle()[:2]]
    table = next(c for c in cells if c["id"].startswith("exposure-layer-summary-"))
    if mutation == "missing":
        cells.remove(first)
    elif mutation == "extra":
        cells.append(fixtures._code("unexpected-product", "show_product()", fixtures._output(**{"image/png": "cG5n"})))
    elif mutation == "duplicate":
        cells.append(first.copy())
    elif mutation == "reorder":
        i, j = cells.index(first), cells.index(second)
        cells[i - 1:j + 1] = [*cells[j - 1:j + 1], *cells[i - 1:i + 1]]
    elif mutation == "heading_missing":
        cells.remove(by_id["exposure"])
    elif mutation == "heading_reorder":
        i, j = cells.index(by_id["spatial"]), cells.index(by_id["exposure"])
        cells[i], cells[j] = cells[j], cells[i]
    elif mutation == "two_images":
        first["outputs"][0]["data"]["image/jpeg"] = "cG5n"
    elif mutation == "table_image":
        table["outputs"][0]["data"]["image/png"] = "cG5n"
    elif mutation == "raw_header":
        # Styled HTML frame headers can contain nested markup.
        html = "<table><thead><tr><th><b>geometry</b></th></tr></thead><tbody><tr><td>POINT (1 2)</td></tr></tbody></table>"
        table["outputs"][0]["data"]["text/html"] = html
        pins = by_id["provenance-record"]["outputs"][0]["data"]["application/json"]["fast_track_eda_spatial_exposure_inventory"]
        pins["table_sha256"][table["id"]] = hashlib.sha256(html.encode()).hexdigest()
    elif mutation == "raw_stream":
        cells.insert(2, fixtures._code("analysis-incidence", "print(clipped)", {
            "output_type": "stream", "name": "stdout", "text": "feature_id geometry\n42 POINT (1 2)\n",
        }))
    elif mutation == "raw_figure_text":
        first["outputs"][0]["data"]["text/plain"] = "feature_id geometry\n42 POINT (1 2)\n"
    elif mutation == "unexecuted":
        first["execution_count"] = None
    elif mutation in ("wrong_threshold", "wrong_unit", "wrong_cover", "wrong_cohort"):
        overrides = {
            "wrong_threshold": {"map_threshold": "0.03"}, "wrong_unit": {"unit_assignment": "'largest-overlap'"},
            "wrong_cover": {"map_cover": "'centre'"}, "wrong_cohort": {"members": repr(MEMBERS[::-1])},
        }[mutation]
        params = {"members": repr(MEMBERS), **overrides}
        by_id["parameters"]["source"] = [fixtures._parameters_cell(fixtures.NB06, **params)]
    elif mutation == "wrong_grid":
        manifest = json.loads(exposure.read_text())
        manifest["grid"]["shape"] = [3, 2]
        exposure.write_text(json.dumps(manifest))
    else:
        bundle = tmp_path / "experiments" / "fast_track_eda" / "bundles" / "norfolk_resolution_full"
        file = {
            "changed_manifest": bundle / "MANIFEST.json", "changed_events": bundle / "events.csv",
            "changed_outline": tmp_path / "experiments" / "fast_track_eda" / "watershed" / "outline.gpkg",
            "changed_exposure": exposure,
        }[mutation]
        file.write_bytes(file.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        validate(tmp_path, candidate)
