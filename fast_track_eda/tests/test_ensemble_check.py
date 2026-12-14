"""Tests for the ensemble source probe, cross-ensemble validation and report verification."""

import json
import shutil

import netCDF4
import numpy as np
import pytest
import zarr

from fast_track_eda.bundle import MANIFEST_FILE, NETWORK_FILE, file_digest, load_network
from fast_track_eda.config import load_config
from fast_track_eda.ensemble_check import main
from fast_track_eda.reduce import _write_network, reduce_datatree

from .conftest import COASTAL, COMBINED, EVENT_IDS, FAMILIES, NETWORK_FAMILIES, X, surface_analysis

PLUVIAL = "norfolk_observed_event_pluvial_only_v0_3_0"
LOOSE = "norfolk_observed_event_loose_v0_3_0"
COUPLING = "/tritonswmm/swmm_node_coupling"
NODE_GROUP = "/tritonswmm/swmm_node"


def _build(project_factory, datatree_factory, project, experiment, *, network_families=None, source_changes=None):
    changes = None if network_families is None else {"network_families": list(network_families)}
    config_path = project_factory(project=project, experiment=experiment, network=True, changes=changes)
    config = load_config(config_path)
    tree = datatree_factory(name=project, analysis_id=experiment, network=True, **(source_changes or {}))
    if network_families is not None:
        for family in set(NETWORK_FAMILIES) - set(network_families):
            shutil.rmtree(tree / family)
        zarr.consolidate_metadata(tree)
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
def ensembles(project_factory, datatree_factory):
    def make(**overrides):
        builds = {}
        for project, experiment in (("combined", COMBINED), ("coastal", COASTAL), ("pluvial", PLUVIAL)):
            options = overrides.get(project, {})
            builds[project] = _build(
                project_factory,
                datatree_factory,
                project,
                options.get("experiment", experiment),
                network_families=options.get("network_families"),
                source_changes=options.get("source_changes"),
            )
        return builds

    return make


def _rewrite(config, mutate):
    with load_network(config) as bundle:
        summaries = {group: dataset.load() for group, dataset in bundle.groups.items()}
        geometry = bundle.geometry.load()
    mutate(summaries)
    _write_network(config.bundle_dir / NETWORK_FILE, summaries, geometry)
    manifest_path = config.bundle_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"][NETWORK_FILE] = file_digest(config.bundle_dir / NETWORK_FILE)
    with netCDF4.Dataset(config.bundle_dir / NETWORK_FILE) as written:
        manifest["network"]["families"] = [name for name in written.groups if name != "geometry"]
    manifest["network"]["groups"] = {
        group: list(dataset.variables) for group, dataset in summaries.items() if group != COUPLING
    }
    manifest_path.write_text(json.dumps(manifest) + "\n")


def _run_validate(builds, report, *extra):
    main(
        [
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
    )


def _verify_args(builds, report):
    return [
        "--verify-report",
        str(report),
        "--combined",
        str(builds["combined"][0]),
        "--coastal",
        str(builds["coastal"][0]),
        "--pluvial",
        str(builds["pluvial"][0]),
    ]


def _copy_tree(source, target):
    shutil.copytree(source, target)
    return target


def _reverse_events(tree):
    root = zarr.open_group(str(tree), mode="a")
    for family in FAMILIES:
        group = root[f"{family}/surface/summary"]
        events = np.array(group["event_id"][:])[::-1].copy()
        depth = np.array(group["max_flood_depth"][:])[::-1].copy()
        group["event_id"][:] = events
        group["max_flood_depth"][:] = depth
    zarr.consolidate_metadata(str(tree))
    return tree


def _compared_report(ensembles, tmp_path):
    builds = ensembles()
    report = tmp_path / "ensemble_validation.md"
    _run_validate(builds, report)
    previous = _reverse_events(_copy_tree(builds["combined"][2], tmp_path / "previous"))
    main(["--historical", str(previous), "--combined", str(builds["combined"][0]), "--report", str(report)])
    return builds, report


def test_validation_accepts_matching_ensembles(ensembles, tmp_path):
    builds = ensembles()
    report = tmp_path / "ensemble_validation.md"
    _run_validate(builds, report)
    text = report.read_text()
    assert text.count("role: ") == 3
    assert "note: event_start is a shared external index and not a store witness" in text


def test_validation_refuses_a_differing_event_set(ensembles, tmp_path, capsys):
    builds = ensembles(coastal={"source_changes": {"event_ids": (EVENT_IDS[0],)}})
    with pytest.raises(SystemExit) as exc:
        _run_validate(builds, tmp_path / "report.md")
    assert exc.value.code == 1
    assert "event_id set" in capsys.readouterr().err


def test_validation_refuses_a_shifted_grid(ensembles, tmp_path, capsys):
    shifted = {family: {"x": tuple(value + 3.5 for value in X)} for family in FAMILIES}
    builds = ensembles(coastal={"source_changes": {"changes": shifted}})
    with pytest.raises(SystemExit) as exc:
        _run_validate(builds, tmp_path / "report.md")
    assert exc.value.code == 1
    assert "grid" in capsys.readouterr().err


def test_validation_refuses_a_missing_network_family(ensembles, tmp_path, capsys):
    builds = ensembles(coastal={"network_families": ("tritonswmm",)})
    with pytest.raises(SystemExit) as exc:
        _run_validate(builds, tmp_path / "report.md")
    assert exc.value.code == 1
    assert "network family missing: swmm_only" in capsys.readouterr().err


def test_validation_refuses_a_differing_node_id(ensembles, tmp_path, capsys):
    builds = ensembles()
    config = builds["coastal"][1]
    _rewrite(
        config,
        lambda summaries: summaries.__setitem__(NODE_GROUP, summaries[NODE_GROUP].assign_coords(node_id=["M1", "M2"])),
    )
    with pytest.raises(SystemExit) as exc:
        _run_validate(builds, tmp_path / "report.md")
    assert exc.value.code == 1
    assert "node_id set differs" in capsys.readouterr().err


def test_validation_refuses_a_missing_required_statistic(ensembles, tmp_path, capsys):
    builds = ensembles()
    config = builds["coastal"][1]
    _rewrite(
        config,
        lambda summaries: summaries.__setitem__(NODE_GROUP, summaries[NODE_GROUP].drop_vars("hours_surcharged")),
    )
    with pytest.raises(SystemExit) as exc:
        _run_validate(builds, tmp_path / "report.md")
    assert exc.value.code == 1
    assert "required statistic missing: tritonswmm node/hours_surcharged" in capsys.readouterr().err


def test_validation_reports_an_absent_exchange_statistic_as_optional(ensembles, tmp_path):
    builds = ensembles()
    config = builds["coastal"][1]
    shape = (2, 2)
    _rewrite(
        config,
        lambda summaries: summaries.__setitem__(
            NODE_GROUP,
            summaries[NODE_GROUP].assign(coupling_exchange_volume_to_surface=(("event", "node"), np.full(shape, 7.0))),
        ),
    )
    report = tmp_path / "ensemble_validation.md"
    _run_validate(builds, report)
    text = report.read_text()
    assert (
        "statistic: coastal-only | tritonswmm | node/coupling_exchange_volume_to_surface | present | optional" in text
    )
    assert "statistic: coastal-only | tritonswmm | node/coupling_exchange_peak_to_surface | absent | optional" in text


def test_validation_refuses_a_missing_recorded_exchange_variable(ensembles, tmp_path, capsys):
    builds = ensembles(combined={"experiment": LOOSE})
    config = builds["combined"][1]
    _rewrite(
        config,
        lambda summaries: summaries.__setitem__(
            NODE_GROUP,
            summaries[NODE_GROUP].assign(coupling_exchange_peak_to_surface=(("event", "node"), np.full((2, 2), 1.0))),
        ),
    )
    with pytest.raises(SystemExit) as exc:
        _run_validate(builds, tmp_path / "report.md")
    assert exc.value.code == 1
    refused = capsys.readouterr().err
    assert "recorded exchange variable missing" in refused
    assert "coupling_exchange_volume_to_surface" in refused


def test_probe_accepts_a_matching_tree_and_refuses_a_wrong_one(project_factory, datatree_factory, tmp_path, capsys):
    config_path = project_factory(project="combined", experiment=COMBINED, network=True)
    good = datatree_factory(name="good", analysis_id=COMBINED, network=True)
    main(["--probe-source", str(config_path), str(good)])
    printed = capsys.readouterr().out
    assert "analysis_id: norfolk_observed_event_v0_3_0" in printed
    assert "hhemt_producing_sha: missing" in printed
    for name, options, message in (
        ("wrong", {"analysis_id": COASTAL}, "differs from expected_experiment"),
        ("absent", {"analysis_id": None}, "absent"),
        ("wider", {"analysis_id": COMBINED, "changes": {"extra_family": {}}}, "family set"),
    ):
        tree = datatree_factory(name=name, network=True, **options)
        with pytest.raises(SystemExit) as exc:
            main(["--probe-source", str(config_path), str(tree)])
        assert exc.value.code == 1
        assert message in capsys.readouterr().err


def test_witness_parsing_records_a_missing_producing_sha(ensembles, tmp_path):
    builds = ensembles()
    log = tmp_path / "reduce.log"
    log.write_text(
        "slurm noise\n"
        "Datatree root attributes: {'analysis_id': 'norfolk_observed_event_v0_3_0', "
        "'hhemt_producing_version': '1.2'}\n"
    )
    report = tmp_path / "ensemble_validation.md"
    _run_validate(builds, report, "--witness", f"combined={log}")
    line = next(item for item in report.read_text().splitlines() if item.startswith("role: combined"))
    assert "hhemt_producing_sha: missing" in line
    assert "hhemt_producing_version: 1.2" in line


def test_historical_compares_a_reversed_copy_with_zero_differences(ensembles, tmp_path):
    builds = ensembles()
    report = tmp_path / "ensemble_validation.md"
    _run_validate(builds, report)
    previous = _reverse_events(_copy_tree(builds["combined"][2], tmp_path / "previous"))
    main(["--historical", str(previous), "--combined", str(builds["combined"][0]), "--report", str(report)])
    lines = [item for item in report.read_text().splitlines() if item.startswith("historical:")]
    assert len(lines) == 2
    assert all("mean: 0 |" in item and "above 0.01 m: 0" in item for item in lines)


def test_historical_reports_unavailable_for_another_experiment(ensembles, tmp_path):
    builds = ensembles()
    report = tmp_path / "unavailable.md"
    other = _copy_tree(builds["combined"][2], tmp_path / "other")
    root = zarr.open_group(str(other), mode="a")
    root.attrs["analysis_id"] = LOOSE
    zarr.consolidate_metadata(str(other))
    main(["--historical", str(other), "--combined", str(builds["combined"][0]), "--report", str(report)])
    lines = report.read_text().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("historical: unavailable:")
    assert LOOSE in lines[0]


def test_historical_reports_unavailable_for_a_shifted_grid(ensembles, tmp_path):
    builds = ensembles()
    report = tmp_path / "unavailable.md"
    shifted = _copy_tree(builds["combined"][2], tmp_path / "shifted")
    root = zarr.open_group(str(shifted), mode="a")
    for family in FAMILIES:
        group = root[f"{family}/surface/summary"]
        group["x"][:] = np.array(group["x"][:]) + 3.5
    zarr.consolidate_metadata(str(shifted))
    main(["--historical", str(shifted), "--combined", str(builds["combined"][0]), "--report", str(report)])
    lines = report.read_text().splitlines()
    assert len(lines) == 1
    assert "coordinates differ" in lines[0]


def test_verify_report_accepts_the_compared_and_unavailable_forms(ensembles, tmp_path):
    builds, report = _compared_report(ensembles, tmp_path)
    main(_verify_args(builds, report))
    unavailable = tmp_path / "unavailable.md"
    _run_validate(builds, unavailable)
    with unavailable.open("a", encoding="utf-8") as stream:
        stream.write("historical: unavailable: previous tree absent\n")
    main(_verify_args(builds, unavailable))


def _mutate_role(text, transform):
    lines = text.splitlines()
    for position, line in enumerate(lines):
        if line.startswith("role: combined"):
            lines[position] = transform(line)
            break
    return "\n".join(lines) + "\n"


def _set_digest(line):
    fields = line.split(" | ")
    fields[1] = "manifest_sha256: " + "0" * 64
    return " | ".join(fields)


def _drop_witness(line):
    return " | ".join(line.split(" | ")[:-1])


def _only_family(family):
    def mutate(text):
        lines = [
            line for line in text.splitlines() if not line.startswith("historical:") or f"family: {family}" in line
        ]
        return "\n".join(lines) + "\n"

    return mutate


def _duplicate_family(family):
    def mutate(text):
        lines = text.splitlines()
        repeat = next(line for line in lines if line.startswith("historical:") and f"family: {family}" in line)
        return "\n".join([*lines, repeat]) + "\n"

    return mutate


def _mix_forms(text):
    lines = [line for line in text.splitlines() if not line.startswith("historical:") or "family: tritonswmm" in line]
    return "\n".join([*lines, "historical: unavailable: previous tree absent"]) + "\n"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda text: _mutate_role(text, _set_digest), "manifest_sha256 does not match the current bundle"),
        (lambda text: _mutate_role(text, _drop_witness), "malformed role line"),
        (
            lambda text: "\n".join(line for line in text.splitlines() if not line.startswith("historical:")) + "\n",
            "missing historical section",
        ),
        (_only_family("tritonswmm"), "do not name each of"),
        (_duplicate_family("tritonswmm"), "do not name each of"),
        (_mix_forms, "mixes an unavailable line"),
    ],
)
def test_verify_report_refuses_a_broken_report(ensembles, tmp_path, capsys, mutation, message):
    builds, report = _compared_report(ensembles, tmp_path)
    broken = tmp_path / "broken.md"
    broken.write_text(mutation(report.read_text()))
    with pytest.raises(SystemExit) as exc:
        main(_verify_args(builds, broken))
    assert exc.value.code == 1
    assert message in capsys.readouterr().err
