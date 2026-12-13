"""Reviewer checks for chunk 3b.1 (DR-12, DR-13, DR-16, DR-21; AC-C6-1): every product kind, every refusal edge.

The figure-function tests are migrated by chunk 1b.2 (DR-38, DR-47 to DR-49): a map takes the study area, the greys
have no legend entry, and a figure is an image with no caption or record caveat, so the guarantee kept is that the
display emits the image alone and that the extent, panel, refusal-by-name and legend guarantees hold.
"""

import json
from copy import deepcopy
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from matplotlib.collections import LineCollection, QuadMesh
from matplotlib.figure import Figure
from shapely import box

from fast_track_eda import figures_attribution, notebook_check
from fast_track_eda.attribution import NetworkAttribution
from fast_track_eda.bundle import file_digest
from fast_track_eda.figures import display_figure, figure_cell_id
from fast_track_eda.figures_attribution import (
    attribution_any_map,
    attribution_driver_map,
    attribution_eligible_map,
    attribution_median_map,
    attribution_network_point_map,
    attribution_point_map,
    attribution_share_map,
    attribution_spread_map,
)
from fast_track_eda.hazard import HazardResult, ProjectGrid
from fast_track_eda.notebook_check import (
    INVENTORY_KEY,
    check_agreement,
    check_attribution_notebook,
    check_hazard_baseline,
    check_hazard_products,
    main,
    notebook_inventory,
    scan_cells,
)
from fast_track_eda.notebook_check import TARGETS as HAZARD_TARGETS

from .test_figures import _cell, _output
from .test_figures_attribution import ELIGIBLE, FAMILIES, GRID, PROJECT, TARGETS, YEARS, result  # noqa: F401  (fixture)
from .test_network_figures import LINK, synthetic_network
from .test_notebook_check import (
    DISCLAIMER,
    ROW,
    TABLE_KIND,
    _agreement,
    _attribution_configs,
    _attribution_entries,
    _attribution_notebook,
    _baseline,
    _code,
    _json,
    _nb02,
    _notebook,
    _rescoped,
    _save,
    _toolkit,
    _without,
    _write_project,
)

from . import captions

OUTLINE = box(-5, -5, 35, 15)
THRESHOLD = 0.01
# DR-23: the point and median maps are drawn binned or continuous; every map takes the threshold and the outline.
_KEYWORDS = {"threshold": THRESHOLD, "outline": OUTLINE, "study_area": np.ones((2, 4), dtype=bool)}
DEPTH_BUILDERS = {
    "point": partial(attribution_point_map, rendering="binned", **_KEYWORDS),
    "median": partial(attribution_median_map, rendering="binned", **_KEYWORDS),
    "spread": partial(attribution_spread_map, **_KEYWORDS),
    "eligible": partial(attribution_eligible_map, **_KEYWORDS),
    "any": partial(attribution_any_map, **_KEYWORDS),
    "share": partial(attribution_share_map, **_KEYWORDS),
    "driver": partial(attribution_driver_map, **_KEYWORDS),
}


def _targets(kind):
    """A point kind is drawn at any hazard target; a CI kind only at a CI target of DR-11 (1 or 2)."""
    return TARGETS if kind == "point" else (1,)


def _panels(fig):
    return [ax for ax in fig.axes if ax.get_xlabel() == "Easting"]


# --- the figures: every product kind, not one sample ----------------------------------------------


@pytest.mark.parametrize("kind", DEPTH_BUILDERS)
def test_every_depth_map_kind_labels_frames_and_captions_itself(result, kind):  # noqa: F811
    for family in FAMILIES:
        for target in _targets(kind):
            fig = DEPTH_BUILDERS[kind](result, (PROJECT, family), target, GRID)
            assert isinstance(fig, Figure)
            label = fig.get_label()
            assert label.startswith(f"{PROJECT} / {family} — {target:g}-year")
            assert "EPSG:26918" in label
            # Present-only legends (DR-23, DR-47 (5)): every panel here shares its classes, so there is at most one
            # figure legend, no per-panel legend, and no grey class or the label "unclassified" in it.
            assert len(fig.legends) <= 1
            assert not [ax for ax in fig.axes if ax.get_legend()]
            listed = [text.get_text() for legend in fig.legends for text in legend.get_texts()]
            assert "unclassified" not in listed and "outside domain" not in listed
            assert bool(fig.legends) == (kind in ("any", "share", "driver"))
            # The combined grid's extent: half a cell beyond the outermost centres on both axes.
            assert _panels(fig)
            for ax in _panels(fig):
                assert ax.get_xlim() == (-5.0, 35.0)
                assert ax.get_ylim() == (-5.0, 15.0)
            assert not captions(fig)


@pytest.mark.parametrize(("kind", "panels"), [("point", 3), ("median", 3), ("spread", 3), ("eligible", 1)])
def test_the_value_maps_have_the_panels_the_design_names(result, kind, panels):  # noqa: F811
    assert len(_panels(DEPTH_BUILDERS[kind](result, (PROJECT, FAMILIES[0]), 1, GRID))) == panels


@pytest.mark.parametrize("kind", DEPTH_BUILDERS)
def test_an_unattributed_family_or_target_is_refused_by_name(result, kind):  # noqa: F811
    with pytest.raises(ValueError, match="No attribution for .*unknown.* at 1 years"):
        DEPTH_BUILDERS[kind](result, (PROJECT, "unknown"), 1, GRID)
    with pytest.raises(ValueError, match=r"No attribution for .* at 5 years"):
        DEPTH_BUILDERS[kind](result, (PROJECT, FAMILIES[0]), 5, GRID)


def test_a_result_without_any_value_still_draws_every_value_map(result):  # noqa: F811
    nan = np.full((3, 2, 4), np.nan, dtype=np.float32)
    entry = result.families[FAMILIES[0], 1]
    zeros = np.zeros((2, 4), "u1")
    family = replace(
        entry, median=nan, spread=nan, point=nan, eligible=zeros, variants=entry.variants | {ELIGIBLE: zeros}
    )
    bare = replace(
        result,
        families={(name, target): family for name in FAMILIES for target in TARGETS},
        domains={name: np.zeros((2, 4), bool) for name in FAMILIES},
    )
    for kind in ("point", "median", "spread", "eligible"):
        fig = DEPTH_BUILDERS[kind](bare, (PROJECT, FAMILIES[0]), _targets(kind)[-1], GRID)
        for ax in _panels(fig):
            meshes = [c for c in ax.collections if isinstance(c, QuadMesh)]
            assert len(meshes) == 2  # the value mesh and the dark-grey outside layer still paint
    spread = figures_attribution._spread_scale(bare)
    assert (spread.norm.vmin, spread.norm.vmax) == (0, 1.0)
    eligible = figures_attribution._eligible_scale(bare)
    assert (eligible.norm.vmin, eligible.norm.vmax) == (0, 1)


def test_the_network_point_map_places_each_fraction_on_its_own_element_by_id(result):  # noqa: F811
    network = synthetic_network(PROJECT, YEARS, exchange=False)
    # The result's element order is ("second", "first"); fractions are in that order.
    fractions = np.array([[0.5, 0.25], [0.125, 0.75], [0.0, -0.5]], dtype=np.float32)
    shaped = replace(result, network={(FAMILIES[0], LINK, 1): NetworkAttribution(fractions, np.zeros(2, dtype=int))})
    key = (PROJECT, FAMILIES[0], "link", "max_flow")
    fig = attribution_network_point_map(shaped, network, key, 1, GRID, outline=OUTLINE)
    assert len(_panels(fig)) == 3
    assert not captions(fig)
    second_link = np.array([[1, 0], [1.5, 1.0], [2, 0]], dtype=float)  # node b, the vertex, node c
    first_link = np.array([[0, 0], [1, 0]], dtype=float)  # node a, node b
    for ax, plane in zip(_panels(fig), fractions, strict=True):
        (collection,) = (c for c in ax.collections if isinstance(c, LineCollection) and c.get_array() is not None)
        assert collection.get_array().tolist() == pytest.approx(plane.tolist())
        shapes = [np.asarray(segment, dtype=float) for segment in collection.get_segments()]
        np.testing.assert_allclose(shapes[0], second_link)
        np.testing.assert_allclose(shapes[1], first_link)


def test_the_network_point_map_refuses_fractions_that_do_not_cover_the_elements(result):  # noqa: F811
    network = synthetic_network(PROJECT, YEARS, exchange=False)
    short = NetworkAttribution(np.zeros((3, 1), dtype=np.float32), np.zeros(1, dtype=int))
    shaped = replace(result, network={(FAMILIES[0], LINK, 1): short})
    with pytest.raises(ValueError, match="1 fractions for 2 elements"):
        attribution_network_point_map(
            shaped, network, (PROJECT, FAMILIES[0], "link", "max_flow"), 1, GRID, outline=OUTLINE
        )


def test_display_emits_the_image_alone_for_a_ten_year_point_map(result):  # noqa: F811
    fig = DEPTH_BUILDERS["point"](result, (PROJECT, FAMILIES[0]), 10, GRID)
    shown = []
    with patch("IPython.display.display", lambda data, raw=False, metadata=None: shown.append(data)):
        display_figure(fig)
    assert [list(item) for item in shown] == [["image/png"]]


# --- DR-13, DR-36: the attribution check ----------------------------------------------------------


def _drop(notebook, cell_ids):
    notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"] not in cell_ids]


def _check(tmp_path, notebook, configs=None):
    configs = configs or _attribution_configs(tmp_path)
    path = _save(tmp_path, "attribution.ipynb", notebook)
    check_attribution_notebook(path, configs["combined"], configs["coastal"], configs["pluvial"])


def test_the_targets_come_from_the_parameters_cell_and_no_ten_year_target_needs_no_caption(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    source = _nb02(targets="(1,)")
    notebook["cells"][1]["source"] = [source]
    kept = {entry.cell_id for entry in _attribution_entries(tmp_path, source)}
    ten = {cell["id"] for cell in notebook["cells"][2:]} - kept
    assert ten
    with pytest.raises(ValueError, match="Unexpected figure cell IDs"):
        _check(tmp_path, deepcopy(notebook))
    _drop(notebook, ten)
    _check(tmp_path, notebook)
    # The summary table is required whatever the targets are.
    _drop(notebook, {cell["id"] for cell in notebook["cells"] if cell["id"].startswith(TABLE_KIND)})
    with pytest.raises(ValueError, match="Missing table for " + TABLE_KIND):
        _check(tmp_path, notebook)


def test_a_network_key_missing_from_one_of_the_three_manifests_is_not_required(tmp_path):
    notebook = _attribution_notebook(tmp_path)  # built from the three complete manifests
    configs = _attribution_configs(tmp_path)
    configs["pluvial"] = _write_project(
        tmp_path,
        "pluvial",
        "norfolk_observed_event_pluvial_only_v0_3_0",
        ("tritonswmm", "triton_only"),
        {"/swmm_only/swmm_link": ["max_flow"]},
    )
    with pytest.raises(ValueError, match="Unexpected figure cell IDs"):
        _check(tmp_path, deepcopy(notebook), configs)
    gone = {
        figure_cell_id("attribution-network-point", (PROJECT, "tritonswmm", "link", "max_flow"), target)
        for target in (1, 10)
    }
    assert gone <= {cell["id"] for cell in notebook["cells"]}
    _drop(notebook, gone)
    _check(tmp_path, notebook, configs)


def test_a_figure_with_the_right_id_but_no_image_is_a_missing_figure(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    target = figure_cell_id("attribution-t-eligible", (PROJECT, "triton_only"), 1)
    cell = next(c for c in notebook["cells"] if c["id"] == target)
    cell["outputs"] = [_output(**{"text/plain": "Figure(1000x500)"})]
    with pytest.raises(ValueError, match="Missing figure for attribution-t-eligible.*in cell " + target):
        _check(tmp_path, notebook)


def test_the_table_must_be_a_html_output_of_the_named_cell(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    table = next(c for c in notebook["cells"] if c["id"].startswith(TABLE_KIND))
    table["outputs"] = [_output(**{"text/plain": "dataframe"})]
    with pytest.raises(ValueError, match="Missing table for " + TABLE_KIND):
        _check(tmp_path, notebook)
    table["id"] = "some-other-cell"
    table["outputs"] = [_output(**{"text/html": "<table></table>"})]
    with pytest.raises(ValueError, match="Missing table for " + TABLE_KIND):
        _check(tmp_path, notebook)


def test_a_notebook_with_two_parameters_cells_is_refused(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    notebook["cells"].insert(2, _code("again", "x = 1\n", tags=("parameters",)))
    with pytest.raises(ValueError, match="exactly one parameters cell, found 2"):
        _check(tmp_path, notebook)


def _damageable(tmp_path, kind):
    """A notebook of the kind, the index of its first product cell and a check of any notebook of that kind."""
    if kind == "attribution":
        return _attribution_notebook(tmp_path), 2, lambda notebook: _check(tmp_path, notebook)
    path, config, _ = _rescoped(tmp_path)

    def check(notebook):
        check_hazard_products(_save(tmp_path, "damaged.ipynb", notebook), config, tmp_path)

    return json.loads(path.read_text()), 4, check


@pytest.mark.parametrize("kind", ["attribution", "hazard"])
@pytest.mark.parametrize(
    "damage",
    ["error-output", "unexecuted-code", "no-disclaimer", "duplicate-id", "invalid-id", "figure-without-id"],
)
def test_the_shared_scan_refuses_a_broken_structure_for_both_notebook_kinds(tmp_path, kind, damage):
    notebook, first, check = _damageable(tmp_path, kind)
    cells = notebook["cells"]
    if damage == "error-output":
        cells[first]["outputs"].append({"output_type": "error", "ename": "KeyError", "evalue": "'x'", "traceback": []})
    elif damage == "unexecuted-code":
        cells[first]["execution_count"] = None
    elif damage == "no-disclaimer":
        cells.pop(0)
    elif damage == "duplicate-id":
        cells[first + 1]["id"] = cells[first]["id"]
    elif damage == "invalid-id":
        cells[first]["id"] = "has space"
    else:
        del cells[first]["id"]
    with pytest.raises(ValueError):
        scan_cells(cells, INVENTORY_KEY)
    with pytest.raises(ValueError):
        check(notebook)


def test_the_scan_counts_a_table_only_when_the_cell_has_an_id():
    unnamed = _cell("x", _output(**{"text/html": "<table></table>"}))
    del unnamed["id"]
    assert scan_cells([DISCLAIMER, unnamed], INVENTORY_KEY).tables == set()
    named = deepcopy(unnamed)
    named["id"] = "table"
    assert scan_cells([DISCLAIMER, named], INVENTORY_KEY).tables == {"table"}


# --- DR-21: the hazard baseline -------------------------------------------------------------------


def _edit_notebook(path, cell_id, change):
    notebook = json.loads(path.read_text())
    cell = next(c for c in notebook["cells"] if c["id"] == cell_id)
    change(cell["outputs"][0]["data"]["application/json"])
    path.write_text(json.dumps(notebook), encoding="utf-8")


def test_the_baseline_needs_the_project_listed_among_the_exchange_projects(tmp_path):
    path, config = _baseline(tmp_path)
    check_hazard_baseline(path, config)
    _edit_notebook(path, "inventory", lambda payload: payload[INVENTORY_KEY]["network"].update(exchange_projects=[]))
    with pytest.raises(ValueError, match="exchange projects"):
        check_hazard_baseline(path, config)


@pytest.mark.parametrize("collection", ["paired_comparisons", "threshold_pairs"])
def test_the_baseline_needs_every_default_comparison_and_pair(tmp_path, collection):
    path, config = _baseline(tmp_path)
    _edit_notebook(path, "inventory", lambda payload: payload[INVENTORY_KEY]["network"][collection].pop())
    with pytest.raises(ValueError, match="G6: the inventory lacks the"):
        check_hazard_baseline(path, config)


def test_the_baseline_needs_the_project_in_the_provenance_bundles(tmp_path):
    path, config = _baseline(tmp_path)
    _edit_notebook(path, "provenance", lambda payload: payload["bundles"].clear())
    with pytest.raises(ValueError, match="provenance bundles do not hold the combined project"):
        check_hazard_baseline(path, config)


def _plain_baseline(tmp_path, *, manifest_families, inventory_families):
    """A notebook 01 of a combined project whose experiment records no exchange."""
    config = _write_project(tmp_path, PROJECT, "norfolk_observed_event_v0_3_0", manifest_families, {})
    digest = file_digest(tmp_path / "experiments" / "fast_track_eda" / "bundles" / PROJECT / "MANIFEST.json")
    grid = ProjectGrid(np.array(["e"]), YEARS, np.arange(2), np.arange(2), "EPSG:26918", "digest")
    loose_contrasts = (("tritonswmm", "triton_only"), ("tritonswmm", "triton_loose"), ("triton_loose", "triton_only"))
    contrasts = {
        ((PROJECT, left), (PROJECT, right)): None
        for left, right in loose_contrasts
        if left in inventory_families and right in inventory_families
    }
    hazard = HazardResult(
        HAZARD_TARGETS, 42, 500, 0.1, {PROJECT: grid}, {(PROJECT, name): None for name in inventory_families}, contrasts
    )
    provenance = {
        "toolkit_commit": "0" * 40,
        "bundles": {PROJECT: {"manifest_sha256": digest, "coverage_years": list(YEARS)}},
    }
    cells = [
        DISCLAIMER,
        _code("provenance", "", _json(provenance)),
        _code("inventory", "", _json(notebook_inventory(hazard))),
    ]
    return _save(tmp_path, "01.ipynb", _notebook(*cells)), config


def test_an_experiment_without_recorded_exchange_or_loose_family_has_only_the_digest_obligation(tmp_path):
    path, config = _plain_baseline(
        tmp_path, manifest_families=("tritonswmm", "triton_only"), inventory_families=("tritonswmm", "triton_only")
    )
    check_hazard_baseline(path, config)


def test_the_loose_family_obligation_follows_the_manifest_not_the_experiment_name(tmp_path):
    path, config = _plain_baseline(
        tmp_path,
        manifest_families=("tritonswmm", "triton_only", "triton_loose"),
        inventory_families=("tritonswmm", "triton_only"),
    )
    with pytest.raises(ValueError, match=r"inventory lacks the family \(combined, triton_loose\)"):
        check_hazard_baseline(path, config)


def test_a_manifest_of_another_experiment_is_refused(tmp_path):
    path, config = _baseline(tmp_path)
    manifest = tmp_path / "experiments" / "fast_track_eda" / "bundles" / PROJECT / "MANIFEST.json"
    data = json.loads(manifest.read_text())
    data["experiment"] = "norfolk_observed_event_v0_3_0"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    # The digest changed too; rebind the notebook to isolate the experiment refusal.
    _edit_notebook(path, "provenance", lambda p: p["bundles"][PROJECT].update(manifest_sha256=file_digest(manifest)))
    with pytest.raises(ValueError, match="manifest experiment 'norfolk_observed_event_v0_3_0' is not"):
        check_hazard_baseline(path, config)


# --- DR-16: the agreement check -------------------------------------------------------------------


def test_the_targets_must_agree_in_order(tmp_path):
    root, commits = _toolkit(tmp_path, [])
    one, two = _agreement(tmp_path, commits[0], commits[0], edit=lambda a, b: b.update(targets=[10, 5, 2, 1]))
    with pytest.raises(ValueError, match="disagree on targets"):
        check_agreement(one, two, toolkit=root)


def test_a_commit_the_checkout_does_not_hold_is_refused_not_a_traceback(tmp_path, capsys):
    root, commits = _toolkit(tmp_path, [])
    one, two = _agreement(tmp_path, commits[0], "f" * 40)
    with pytest.raises(ValueError, match="Cannot read"):
        check_agreement(one, two, toolkit=root)
    with patch.object(notebook_check, "TOOLKIT_ROOT", root), pytest.raises(SystemExit) as exit_info:
        main(["--agreement", str(one), str(two)])
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith("agreement: Cannot read")


def test_notebook_01_must_carry_its_network_inventory(tmp_path):
    root, commits = _toolkit(tmp_path, [])
    one, two = _agreement(tmp_path, commits[0], commits[0])
    _edit_notebook(one, "inventory", lambda payload: payload[INVENTORY_KEY].pop("network"))
    with pytest.raises(ValueError, match="missing witness network inventory"):
        check_agreement(one, two, toolkit=root)


def test_rows_of_other_projects_in_either_notebook_do_not_fail_the_agreement(tmp_path):
    root, commits = _toolkit(tmp_path, [])
    extra = ["coastal", "tritonswmm", ["link", "max_flow"]]
    one, two = _agreement(
        tmp_path, commits[0], commits[0], edit=lambda a, b: b["network_statistics_present"].append(extra)
    )
    _edit_notebook(
        one, "inventory", lambda payload: payload[INVENTORY_KEY]["network"]["statistics"].append(["third", *extra[1:]])
    )
    assert (
        ROW
        in json.loads(two.read_text())["cells"][1]["outputs"][0]["data"]["application/json"][
            "network_statistics_present"
        ]
    )
    check_agreement(one, two, toolkit=root)


def test_the_default_toolkit_is_the_checkout_that_holds_this_module():
    assert (notebook_check.TOOLKIT_ROOT / "fast_track_eda" / "notebook_check.py").is_file()


# --- the command line -----------------------------------------------------------------------------


def test_the_attribution_mode_names_every_missing_option_and_reports_a_refusal(tmp_path, capsys):
    configs = _attribution_configs(tmp_path)
    notebook = _save(tmp_path, "attribution.ipynb", _attribution_notebook(tmp_path))
    with pytest.raises(SystemExit) as exit_info:
        main(["--attribution", str(notebook), "--combined", str(configs["combined"])])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "--coastal" in err
    assert "--pluvial" in err
    entry = _attribution_entries(tmp_path, _nb02())[0]
    path = _save(tmp_path, "broken.ipynb", _without(_attribution_notebook(tmp_path), {entry.cell_id}))
    argv = ["--attribution", str(path)]
    for role in ("combined", "coastal", "pluvial"):
        argv += [f"--{role}", str(configs[role])]
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.startswith(f"{path}: Missing figure for {entry.kind}")


def test_a_third_agreement_path_is_a_usage_error(tmp_path):
    root, commits = _toolkit(tmp_path, [])
    one, two = _agreement(tmp_path, commits[0], commits[0])
    with pytest.raises(SystemExit) as exit_info:
        main(["--agreement", str(one), str(two), str(one)])
    assert exit_info.value.code == 2
