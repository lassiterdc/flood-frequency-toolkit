"""Reviewer checks for chunk 2a.1: role contract, exchange fates and ensemble_check edge contracts."""

import json
import shutil

import pytest
import zarr

from fast_track_eda.bundle import MANIFEST_FILE
from fast_track_eda.config import EXPERIMENT_ROLES, analysis_role, load_config
from fast_track_eda.network import _RULES, Statistic
from fast_track_eda.reduce import reduce_datatree

from .conftest import COASTAL, COMBINED, surface_analysis
from .test_ensemble_check import _rewrite

PLUVIAL = "norfolk_observed_event_pluvial_only_v0_3_0"
LOOSE = "norfolk_observed_event_loose_v0_3_0"
HECRAS = "norfolk_observed_event_hecras_v0_3_0"
RESOLUTION = "norfolk_observed_event_swmm_resolution_v0_3_0"
NODE_GROUP = "/tritonswmm/swmm_node"


def _main(argv):
    from fast_track_eda.ensemble_check import main

    main(argv)


def _build(project_factory, datatree_factory, project, experiment):
    config_path = project_factory(project=project, experiment=experiment, network=True)
    config = load_config(config_path)
    tree = datatree_factory(name=project, analysis_id=experiment, network=True)
    reduce_datatree(
        tree,
        config.event_index,
        config.bundle_dir,
        config.expected_families,
        analysis=surface_analysis(tree),
        crs=config.crs,
        network_families=config.network_families,
        swmm_model=config.swmm_model,
    )
    return config_path, config, tree


@pytest.fixture
def builds(project_factory, datatree_factory):
    return {
        project: _build(project_factory, datatree_factory, project, experiment)
        for project, experiment in (("combined", COMBINED), ("coastal", COASTAL), ("pluvial", PLUVIAL))
    }


def _validate_args(builds, report, *extra):
    return [
        "--validate",
        "--combined",
        str(builds["combined"][0]),
        "--coastal",
        str(builds["coastal"][0]),
        "--pluvial",
        str(builds["pluvial"][0]),
        "--report",
        str(report),
        *extra,
    ]


def _historical(builds, tree, report):
    _main(["--historical", str(tree), "--combined", str(builds["combined"][0]), "--report", str(report)])


def _refused(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        _main(argv)
    assert exc.value.code == 1
    return capsys.readouterr().err


def test_role_table_and_exchange_fates():
    landed = {
        HECRAS: "combined",
        LOOSE: "combined",
        COMBINED: "combined",
        COASTAL: "coastal-only",
        PLUVIAL: "pluvial-only",
    }
    assert landed.items() <= EXPERIMENT_ROLES.items()
    # The resolution role is a rule (analysis_role admits member_{id}), not a table entry, and the old entry is gone.
    assert set(EXPERIMENT_ROLES) == set(landed)
    assert RESOLUTION not in EXPERIMENT_ROLES
    assert analysis_role("member_t1p0") == "resolution"
    assert "loose" not in EXPERIMENT_ROLES.values()

    def rule(variable):
        return _RULES[Statistic("node", variable)]

    assert rule("coupling_exchange_duration_to_surface").fate == "frequency"
    assert rule("coupling_exchange_duration_to_surface").absent == "exchange"
    for variable in (
        "coupling_exchange_time_of_peak_to_surface",
        "coupling_exchange_time_of_peak_to_network",
        "is_coupling_node",
    ):
        assert rule(variable).fate == "excluded"


def test_probe_of_a_missing_tree_is_a_refusal_not_a_crash(project_factory, tmp_path, capsys):
    config_path = project_factory(project="combined", experiment=COMBINED, network=True)
    assert _refused(["--probe-source", str(config_path), str(tmp_path / "absent.zarr")], capsys).strip()


def test_probe_refuses_a_missing_event_index(project_factory, datatree_factory, capsys):
    config_path = project_factory(project="combined", experiment=COMBINED, network=True)
    tree = datatree_factory(name="good", analysis_id=COMBINED, network=True)
    load_config(config_path).event_index.unlink()
    assert "event_index" in _refused(["--probe-source", str(config_path), str(tree)], capsys)


def test_historical_of_an_absent_tree_is_unavailable_and_exits_zero(builds, tmp_path):
    report = tmp_path / "report.md"
    report.write_text("existing line\n")
    _historical(builds, tmp_path / "absent.zarr", report)
    lines = report.read_text().splitlines()
    assert lines[0] == "existing line"
    assert len(lines) == 2 and lines[1].startswith("historical: unavailable:")


@pytest.mark.parametrize("damage", ["missing_group", "missing_variable", "other_events"])
def test_historical_of_a_damaged_previous_tree_is_unavailable_and_exits_zero(
    builds, datatree_factory, tmp_path, damage
):
    if damage == "other_events":
        options = {"event_ids": ("e9", "e8")}
    else:
        options = {"changes": {"triton_only": {damage: True}}}
    previous = datatree_factory(name="previous", analysis_id="norfolk_observed_event_v0_3_0", **options)
    report = tmp_path / "report.md"
    _historical(builds, previous, report)
    lines = report.read_text().splitlines()
    assert len(lines) == 1 and lines[0].startswith("historical: unavailable:")


def test_historical_of_a_tree_without_one_family_is_unavailable(builds, datatree_factory, tmp_path):
    previous = datatree_factory(name="previous", analysis_id="norfolk_observed_event_v0_3_0")
    shutil.rmtree(previous / "triton_only")
    zarr.consolidate_metadata(str(previous))
    report = tmp_path / "report.md"
    _historical(builds, previous, report)
    lines = report.read_text().splitlines()
    assert len(lines) == 1 and lines[0].startswith("historical: unavailable:")


def test_validation_names_a_source_that_differs_from_the_manifest(builds, tmp_path, capsys):
    report = tmp_path / "report.md"
    message = _refused(_validate_args(builds, report, "--source", "combined=/not/the/datatree"), capsys)
    assert "combined" in message and "source" in message
    manifest = json.loads((builds["combined"][1].bundle_dir / MANIFEST_FILE).read_text())
    _main(_validate_args(builds, report, "--source", f"combined={manifest['datatree']}"))
    assert f"source: {manifest['datatree']}" in report.read_text()


def test_validation_refuses_a_combined_bundle_lacking_a_required_statistic(builds, tmp_path, capsys):
    _rewrite(
        builds["combined"][1],
        lambda summaries: summaries.__setitem__(NODE_GROUP, summaries[NODE_GROUP].drop_vars("hours_surcharged")),
    )
    assert "hours_surcharged" in _refused(_validate_args(builds, tmp_path / "report.md"), capsys)


def test_verify_report_refuses_a_source_that_differs_from_the_manifest(builds, tmp_path, capsys):
    report = tmp_path / "report.md"
    _main(_validate_args(builds, report))
    _historical(builds, tmp_path / "absent.zarr", report)
    args = [
        "--verify-report",
        str(report),
        "--combined",
        str(builds["combined"][0]),
        "--coastal",
        str(builds["coastal"][0]),
        "--pluvial",
        str(builds["pluvial"][0]),
    ]
    _main(args)
    text = report.read_text()
    source = json.loads((builds["pluvial"][1].bundle_dir / MANIFEST_FILE).read_text())["datatree"]
    report.write_text(text.replace(f"source: {source}", "source: /elsewhere", 1))
    assert "source" in _refused(args, capsys)
    report.write_text(text + "historical: unavailable: again\n")
    assert _refused(args, capsys).strip()
