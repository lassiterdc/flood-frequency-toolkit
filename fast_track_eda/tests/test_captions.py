"""Notebook 06's plain words: captions, table text and headers hold no raw member, cover or event key."""

import re
from types import SimpleNamespace

import pandas as pd
import pytest

from fast_track_eda import captions, figures_exposure
from fast_track_eda.captions import (
    PROVENANCE_EXEMPT_COLUMNS,
    class_labels,
    header_label,
    plain_table,
    spatial_exposure_caption,
)
from fast_track_eda.notebook_check import _RAW_KEYS, _spatial_aggregate_columns
from fast_track_eda.products import ProductEntry, parameters_from_cell

from .test_notebook_check import RESOLUTION_MEMBERS, YEARS, _spatial_exposure_notebook
from .test_notebook_check import _parameters_cell as _cell
from .test_products import NB06

LAYER = "vgin_building_footprints"
ROAD = "vgin_road_centerlines"


@pytest.fixture(scope="module")
def parameters():
    return parameters_from_cell(
        _cell(NB06, members=repr(RESOLUTION_MEMBERS)), "06", SimpleNamespace(coverage_years=YEARS)
    )


@pytest.fixture(scope="module")
def entries(tmp_path_factory):
    return _spatial_exposure_notebook(tmp_path_factory.mktemp("estate"))[3]


def test_no_caption_of_any_product_holds_a_raw_key_and_each_names_its_target(entries, parameters):
    captions_by_id = {entry.cell_id: spatial_exposure_caption(entry, parameters) for entry in entries}
    assert len(captions_by_id) == len(entries) > 0
    assert {entry.kind for entry in entries} >= {"spatial-depth-class", "exposure-unit-map", "exposure-provenance"}
    for entry in entries:
        text = captions_by_id[entry.cell_id]
        assert not _RAW_KEYS.search(text), (entry.kind, text)
        if entry.kind.startswith("spatial-") and entry.kind not in ("spatial-distance-bands", "spatial-stratum-table"):
            assert f"{entry.key[-1]:g}-year" in text
        if entry.kind.startswith("exposure-") and entry.kind != "exposure-provenance":
            assert captions.layer_label(entry.key[0]) in text


def test_member_and_cover_words_replace_the_keys_in_a_spatial_and_an_exposure_caption(parameters):
    statistics = ProductEntry("c1", "spatial-stratum-statistics", ("t0p05", "sensitivity", "crossing", 2.0))
    assert spatial_exposure_caption(statistics, parameters) == (
        "TRITON-SWMM: 0.05 m² against full network, 2-year point depths; study area cell centers, unknown depth "
        "counted separately. sensitivity distance bands, threshold crossing metric. Point only."
    )
    cover = ProductEntry("c2", "exposure-cover-sensitivity", (LAYER, "t0p05", 1.0))
    text = spatial_exposure_caption(cover, parameters)
    assert "0.05 m²; any covered cell, at least half cell cover, cell center in polygon, all four thresholds" in text
    # A line layer has no cell-center rule.
    road = ProductEntry("c3", cover.kind, (ROAD, "full", 1.0))
    assert "cell center in polygon" not in spatial_exposure_caption(road, parameters)


def test_the_distance_edge_set_follows_the_band_set(parameters):
    base = spatial_exposure_caption(ProductEntry("c", "spatial-distance-bands", ("base", "t0p05")), parameters)
    other = ProductEntry("c", "spatial-distance-bands", ("sensitivity", "t0p05"))
    assert "(10, 25, 50 and 100 m)" in base
    assert "(5, 15, 30 and 60 m)" in spatial_exposure_caption(other, parameters)


def test_the_material_interval_sentence_is_for_the_ci_targets_of_the_material_metric_only(parameters):
    def caption(metric, target):
        entry = ProductEntry("c", "spatial-stratum-statistics", ("t0p05", "base", metric, float(target)))
        return spatial_exposure_caption(entry, parameters)

    ci = tuple(parameters["ci_targets"])
    assert ci and all("Paired bootstrap material-share bounds" in caption("material", t) for t in ci)
    assert all("Point only." in caption("material", t) for t in parameters["targets"] if t not in ci)
    assert all("Point only." in caption("depth", t) for t in parameters["targets"])


def test_headers_of_every_table_are_unique_plain_words_without_a_snake_case_column():
    for kind, columns in _spatial_aggregate_columns().items():
        headers = [header_label(kind, column) for column in sorted(columns)]
        assert len(set(headers)) == len(headers), kind
        assert not [h for h in headers if re.search(r"[a-z0-9]_[a-z0-9]", h) or _RAW_KEYS.search(h)], (kind, headers)
    assert header_label("spatial-stratum-table", "member") == "Pruned member"
    assert header_label("exposure-layer-summary", "member") == "Member"
    assert header_label("exposure-event-totals", "n_exposed_diff") == (
        "Features exposed difference (member minus full network)"
    )


def test_plain_table_labels_members_bands_and_classes_and_leaves_the_input_untouched():
    frame = pd.DataFrame(
        {
            "member": ["norfolk_resolution_t0p05", "norfolk_resolution_full"],
            "reference": ["norfolk_resolution_full"] * 2,
            "target": [1, 2],
            "ref_class": [-1, 0],
            "band": [0, 4],
            "n_valid": [3, 4],
        }
    )
    before = frame.copy()
    table = plain_table("spatial-stratum-table", frame)
    pd.testing.assert_frame_equal(frame, before)
    assert list(table.columns) == [
        "Pruned member",
        "Reference",
        "Target return period (years)",
        "Reference depth class",
        "Distance band",
        "Valid cells",
    ]
    assert list(table["Pruned member"]) == ["0.05 m²", "Full network"]
    assert list(table["Reference depth class"]) == ["Unknown reference", "< 0.01 m"]
    assert list(table["Distance band"]) == ["< 10 m", "≥ 100 m"]
    sensitivity = plain_table("spatial-stratum-table", frame, edges_m=(5, 15, 30, 60))
    assert list(sensitivity["Distance band"]) == ["< 5 m", "≥ 60 m"]


def test_plain_table_labels_covers_and_event_ids_of_the_event_totals():
    totals = pd.DataFrame(
        {
            "member": ["t1p0", "full"],
            "cover": ["f_min=0", "centre"],
            "event_id": ["year.14_event_type.surge_event_id.1", "year.2_event_type.compound_event_id.1"],
            "n_exposed_diff": [0, 1],
        }
    )
    table = plain_table("exposure-event-totals", totals)
    assert list(table["Member"]) == ["1.00 m²", "Full network"]
    assert list(table["Cell cover rule"]) == ["Any covered cell", "Cell center in polygon"]
    assert list(table["Event"]) == ["Year 14, surge 1", "Year 2, combined 1"]
    assert not any(_RAW_KEYS.search(str(value)) for value in table.to_numpy().ravel())
    assert not any(_RAW_KEYS.search(header) for header in table.columns)


def test_plain_table_keeps_the_pinned_manifest_text_and_rewords_the_one_convention_text():
    manifest_words = "f_min and centre-in-polygon"
    frame = pd.DataFrame(
        {
            "layer_id": ["parcels"],
            **{column: [manifest_words] for column in PROVENANCE_EXEMPT_COLUMNS},
            "grid_edge_convention": ["cell centre plus or minus half spacing"],
            "grid_spacing_m": ["[3.5, 3.5]"],
        }
    )
    table = plain_table("exposure-provenance", frame)
    assert list(table["Grid edge convention"]) == ["cell center plus or minus half spacing"]
    assert list(table["Grid spacing (m)"]) == ["[3.5, 3.5]"]
    assert list(table["Layer ID"]) == ["parcels"]
    assert all(
        table[header_label("exposure-provenance", c)].iloc[0] == manifest_words for c in PROVENANCE_EXEMPT_COLUMNS
    )


def test_a_cover_key_the_table_does_not_know_is_refused_not_passed_through():
    with pytest.raises(KeyError):
        plain_table("exposure-layer-summary", pd.DataFrame({"cover": ["f_min=0.25"]}))


def test_class_labels_match_the_legend_the_figures_draw():
    assert class_labels((10, 25, 50, 100), "m") == (
        "< 10 m",
        "10 to < 25 m",
        "25 to < 50 m",
        "50 to < 100 m",
        "≥ 100 m",
    )
    assert [name for name, _ in figures_exposure._classes((0.01, 0.1), ("a", "b", "c"), "m")] == [
        "< 0.01 m",
        "0.01 to < 0.1 m",
        "≥ 0.1 m",
    ]


def test_the_section_notes_say_center_and_the_figures_module_still_exports_them():
    for name in ("SPATIAL_NOTE", "EXPOSURE_NOTE", "TECHNICAL_NOTE"):
        text = getattr(captions, name)
        assert getattr(figures_exposure, name) is text
        assert not _RAW_KEYS.search(text), name
    assert "any-touch versus center" in captions.TECHNICAL_NOTE


def test_plain_table_reads_the_exposure_quantity_and_the_provenance_layer_ids_as_plain_words():
    frame = pd.DataFrame({"quantity": ["equivalent_count", "exposed_measure", "valid_measure"], "kind": ["member"] * 3})
    table = plain_table("exposure-frequency-table", frame)
    assert list(table["Quantity"]) == [captions.QUANTITY_NAMES[q].capitalize() for q in frame["quantity"]]
    assert not table["Quantity"].str.contains("_").any()
    provenance = pd.DataFrame({"layer_id": [LAYER], "unit_layer": ["tiger_2020_blocks"], "n_kept": [1]})
    shown = plain_table("exposure-provenance", provenance)
    assert (shown["Layer ID"][0], shown["Unit layer"][0]) == ("Building footprints", "Census blocks")
    with pytest.raises(KeyError):
        plain_table("exposure-frequency-table", pd.DataFrame({"quantity": ["new_quantity"]}))


def test_the_notes_and_captions_use_american_spellings():
    from fast_track_eda.notebook_check import _RAW_KEYS

    for text in (*captions.KIND_TEXT.values(), captions.SPATIAL_NOTE, captions.TECHNICAL_NOTE):
        assert not _RAW_KEYS.search(text), text
    assert "Light gray" in captions.SPATIAL_NOTE and "labeled alternative" in captions.TECHNICAL_NOTE
    assert header_label("exposure-provenance", "licence_statement") == "License statement"
