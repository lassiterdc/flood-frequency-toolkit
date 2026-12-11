import json
from dataclasses import replace

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda import bootstrap, network
from fast_track_eda.bootstrap import (
    EventRecord,
    VenueDecisionRequired,
    bootstrap_columns,
    draw_event_indices,
    run_hazard,
)
from fast_track_eda.bundle import (
    EVENTS_FILE,
    MANIFEST_FILE,
    NETWORK_FILE,
    file_digest,
    load_bundle,
    load_network,
)
from fast_track_eda.config import load_config
from fast_track_eda.network import (
    DEFAULT_PAIRED_COMPARISONS,
    DEFAULT_STATISTICS,
    DEFAULT_THRESHOLD_PAIRS,
    DEFAULT_THRESHOLDS,
    PairedComparison,
    Statistic,
    Threshold,
    network_ci_event_ids,
    network_xyear_event_ids,
    run_network,
    threshold_bounds,
)
from fast_track_eda.reduce import _write_network

TIGHT, LOOSE = "tritonswmm", "swmm_only"
MAX_FLOW = Statistic("link", "max_flow")
VOLUME = Statistic("node", "coupling_exchange_volume_to_surface")
PEAK = Statistic("node", "coupling_exchange_peak_to_surface")
PROXY, EXCHANGE = DEFAULT_THRESHOLDS[-2:]
EVENTS = ("seed-A", "seed-B", "seed-C", "seed-D")
SETTINGS = dict(targets=(1.25,), seed=17, n_samples=16, ci_alpha=0.1)


def run(config, **overrides):
    options = dict(prior=None, statistics=(), thresholds=(), contrasts=(), memory_budget_bytes=10_000_000) | SETTINGS
    return run_network([config], **(options | overrides))


def contrast(project):
    return ((project, TIGHT), (project, LOOSE))


def _write_fixture(config, families, remove):
    nodes = ["both", "proxy", "exchange", "neither", "off-coupling"]
    links = ["pipe", "pump"]
    geometry = xr.Dataset(coords={"node_id": ("node", nodes), "link_id": ("link", links)})
    summaries = {}
    for family in families:
        link = xr.Dataset(coords={"event_id": ("event", list(EVENTS)), "link_id": ("link", links)})
        link["max_flow"] = (("event", "link"), [[1.0, 2.0], [4.0, np.nan], [2.0, 3.0], [3.0, 4.0]])
        link["hours_full_both_ends"] = (("event", "link"), [[np.nan, 0.0], [4.0, 0.0], [np.nan, 0.0], [3.0, 0.0]])
        link["pump_energy"] = (("event", "link"), [[np.nan, 1.0], [np.nan, 4.0], [np.nan, 2.0], [np.nan, 3.0]])
        node = xr.Dataset(coords={"event_id": ("event", list(EVENTS)), "node_id": ("node", nodes)})

        def columns(*series):
            return ("event", "node"), np.asarray(series, dtype=float).T

        absent = [np.nan] * 4
        proxy = [-1.0, np.nan, np.nan, np.nan]
        node["smallest_depth_below_rim"] = columns(proxy, proxy, absent, absent, proxy)
        node["hours_surcharged"] = columns([np.nan, 2, 2, np.nan], *[absent] * 4)
        node["hours_flooded"] = columns([2, np.nan, 3, 1], *[absent] * 4)
        node["depth_max"] = columns([0.1, 0.3, 0.2, 0.7], *[absent] * 4)
        node["outfall_max_flow"] = columns(absent, *[[1, 4, 2, 3]] * 4)
        node["storage_max_fill"] = columns(absent, *[[1, 4, 2, 3]] * 4)
        node["tot_flooded_vol"] = columns([0.001, 0.005, np.nan, 0.002], *[[0.0] * 4] * 4)
        node["max_flood_rate"] = (("event", "node"), np.zeros((4, 5)))
        if family == TIGHT:
            peak_yes, peak_no = [1, 0, 0, 0], [0] * 4
            volumes = columns(*[[8, 1, 5, 3]] * 4, absent)
            peaks = columns(peak_yes, peak_no, peak_yes, peak_no, absent)
            node[VOLUME.variable] = volumes
            node[PEAK.variable] = peaks
            node["coupling_exchange_peak_to_network"] = peaks
            node["coupling_exchange_volume_to_network"] = volumes
        if family == LOOSE and remove:
            node = node.drop_vars(remove)
        summaries[f"/{family}/swmm_link"] = link
        summaries[f"/{family}/swmm_node"] = node
    if TIGHT in families:
        summaries[f"/{TIGHT}/swmm_node_coupling"] = xr.Dataset(
            {"coupling_node": ("node", np.array([1, 1, 1, 1, 0], dtype="int8"))}, coords={"node_id": ("node", nodes)}
        )
    path = config.bundle_dir
    path.mkdir(parents=True)
    _write_network(path / NETWORK_FILE, summaries, geometry)
    pd.DataFrame(
        dict(
            event=np.arange(4),
            event_id=EVENTS,
            year=[2001, 2003, 2003, 2003],
            event_type=["pluvial"] * 4,
            event_start=["2001-01-01", *["2003-01-01"] * 3],
        )
    ).to_csv(path / EVENTS_FILE, index=False)
    (path / MANIFEST_FILE).write_text(
        json.dumps(
            {
                "experiment": config.expected_experiment,
                "driver_role": config.expected_role,
                "event_ids": EVENTS,
                "sha256": {name: file_digest(path / name) for name in (NETWORK_FILE, EVENTS_FILE)},
                "network": {
                    "families": families,
                    "groups": {
                        name: list(group.variables)
                        for name, group in summaries.items()
                        if not name.endswith("swmm_node_coupling")
                    },
                    "node_count": len(nodes),
                    "link_count": len(links),
                },
            }
        )
    )
    return config


@pytest.fixture
def network_fixture(project_factory):
    def make(*, families=(TIGHT, LOOSE), remove=None):
        config = replace(
            load_config(project_factory(network=True)), network_families=families, coverage_years=(2001, 2003)
        )
        return _write_fixture(config, families, remove)

    return make


def test_measured_layout_and_default_items(bundle_factory):
    _, config = bundle_factory(network=True)
    result = run(
        config,
        statistics=DEFAULT_STATISTICS,
        thresholds=DEFAULT_THRESHOLDS,
        contrasts=(contrast(config.project),),
        paired_comparisons=DEFAULT_PAIRED_COMPARISONS,
        threshold_pairs=DEFAULT_THRESHOLD_PAIRS,
    )
    assert len(result.frequency) == 2 * (19 + 28) + 2 + 7
    assert len(result.contrasts) == 19 + 28
    assert len(result.thresholds) == 10
    assert len(result.threshold_contrasts) == 5
    assert not result.paired_comparisons and not result.threshold_pairs
    assert [(entry.project, entry.collection, entry.variable) for entry in result.absent] == [
        (config.project, "statistics", PEAK.variable),
        (config.project, "statistics", VOLUME.variable),
        (config.project, "thresholds", PEAK.variable),
        (config.project, "paired_comparisons", VOLUME.variable),
        (config.project, "paired_comparisons", PEAK.variable),
        (config.project, "threshold_pairs", PEAK.variable),
    ]

    path = config.bundle_dir / NETWORK_FILE
    with netCDF4.Dataset(path, "a") as file:
        group = file[f"/{TIGHT}/swmm_node"]
        group.createVariable("new_node_label", str, ("event", "node"))
    manifest_path = config.bundle_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"][NETWORK_FILE] = file_digest(path)
    manifest["network"]["groups"][f"/{TIGHT}/swmm_node"].append("new_node_label")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="new_node_label.*T8"):
        run(config)


def test_frequency_ranks_absent_row_rules_and_event_ids(network_fixture):
    config = network_fixture()
    project = config.project
    result = run(config, contrasts=(contrast(project),))

    def frequency(kind, variable):
        return result.frequency[project, LOOSE, Statistic(kind, variable)]

    np.testing.assert_allclose(frequency(*MAX_FLOW).point, [[3.0, np.nan]])
    assert frequency(*MAX_FLOW).event_index[0, 0] == 3  # Third rank, in the fourth event.
    assert network_xyear_event_ids(result, project, LOOSE, MAX_FLOW, 1.25).tolist() == ["seed-D", ""]
    assert network_ci_event_ids(result, project, LOOSE, MAX_FLOW, 1.25, "pipe") == list(EVENTS)
    assert network_ci_event_ids(result, project, LOOSE, MAX_FLOW, 1.25, "pump") == []
    np.testing.assert_allclose(frequency("link", "hours_full_both_ends").point, [[3.0, 0.0]])
    np.testing.assert_allclose(frequency("link", "pump_energy").point, [[np.nan, 3.0]])
    assert frequency("node", "hours_flooded").point[0, 0] == 2
    assert frequency("node", "hours_surcharged").point[0, 0] == 2
    assert np.isnan(frequency("node", "outfall_max_flow").point[0, 0])
    assert np.isnan(frequency("node", "storage_max_fill").point[0, 0])
    assert network_xyear_event_ids(result, project, LOOSE, ("node", "hours_surcharged"), 1.25).tolist() == [""] * 5
    difference = result.contrasts[contrast(project), MAX_FLOW]
    np.testing.assert_allclose(difference.point, [[0.0, np.nan]])
    np.testing.assert_allclose(difference.lower, difference.point)
    assert not difference.excludes_zero.any()


@pytest.mark.parametrize(("seed", "lower", "members"), [(0, 0.1, EVENTS), (2, 0.3, ("seed-B", "seed-D"))])
def test_ci_includes_events_at_rounded_float32_bounds(network_fixture, seed, lower, members):
    config = network_fixture()
    project = config.project
    statistic = Statistic("node", "depth_max")
    result = run(config, seed=seed)
    frequency = result.frequency[project, LOOSE, statistic]
    assert frequency.lower[0, 0] == np.float32(lower)
    assert frequency.upper[0, 0] == np.float32(0.7)
    assert network_xyear_event_ids(result, project, LOOSE, statistic, 1.25)[0] == "seed-B"
    assert network_ci_event_ids(result, project, LOOSE, statistic, 1.25, "both") == list(members)


def test_exchange_pairs_and_proxy_have_distinct_quantities_and_agreement(network_fixture):
    config = network_fixture()
    result = run(
        config,
        statistics=(VOLUME, PEAK),
        thresholds=(PROXY, EXCHANGE),
        paired_comparisons=DEFAULT_PAIRED_COMPARISONS,
        threshold_pairs=DEFAULT_THRESHOLD_PAIRS,
    )
    project = config.project
    volume = result.frequency[project, TIGHT, VOLUME]
    np.testing.assert_allclose(volume.point[0], [5.0] * 4 + [np.nan])
    np.testing.assert_allclose(volume.lower[0], [5.0] * 4 + [np.nan])
    np.testing.assert_allclose(volume.upper[0], [8.0] * 4 + [np.nan])
    paired = result.paired_comparisons[project, DEFAULT_PAIRED_COMPARISONS[0]]
    np.testing.assert_allclose(paired.point[0], [3.0, 5.0, 5.0, 5.0, np.nan])
    np.testing.assert_allclose(paired.lower[0], [0.0, 5.0, 5.0, 5.0, np.nan])
    np.testing.assert_allclose(paired.upper[0], [7.0, 8.0, 8.0, 8.0, np.nan])
    assert paired.excludes_zero[0].tolist() == [False, True, True, True, False]
    agreement = result.threshold_pairs[project, DEFAULT_THRESHOLD_PAIRS[0]]
    assert agreement.classes.tolist() == [3, 2, 1, 0, -1]
    assert agreement.counts == {"both": 1, "proxy only": 1, "exchange only": 1, "neither": 1}
    np.testing.assert_allclose(agreement.both_periods, [[2.5, 2.5]])
    proxy = result.thresholds[project, LOOSE, PROXY]
    np.testing.assert_allclose(proxy.point, [2.5, 2.5, np.inf, np.inf, np.nan])
    assert np.isposinf(proxy.upper[0])


def test_threshold_minimum_period_and_infinite_upper_bound(network_fixture):
    config = network_fixture()
    threshold = Threshold("link", "hours_full_both_ends", ">", 3, False)
    result = run(config, thresholds=(threshold,))
    value = result.thresholds[config.project, LOOSE, threshold]
    np.testing.assert_allclose(value.point, [2.5, np.inf])
    assert np.isfinite(value.lower[0]) and np.isposinf(value.upper).all()
    lower, upper = threshold_bounds(np.array([[2.5], [np.inf]]), 0.1)
    np.testing.assert_array_equal(lower, [2.5])
    np.testing.assert_array_equal(upper, [np.inf])


def test_bad_requested_items_and_cross_project_pairs_are_refused(network_fixture):
    config = network_fixture(remove="tot_flooded_vol")
    with pytest.raises(ValueError, match="tot_flooded_vol.*swmm_only"):
        run(config, paired_comparisons=DEFAULT_PAIRED_COMPARISONS)
    with pytest.raises(ValueError, match="non_T8.*T8"):
        run(config, statistics=(Statistic("node", "non_T8"),))
    with pytest.raises(ValueError, match="non_T8.*T8"):
        run(config, paired_comparisons=(PairedComparison(VOLUME.variable, "non_T8", 1000),))
    with pytest.raises(ValueError, match="Cross-project.*combined.*remote"):
        run(config, contrasts=(((config.project, TIGHT), ("remote", LOOSE)),))


def test_flagged_threshold_refuses_network_without_tight_family(network_fixture):
    config = network_fixture(families=(LOOSE,))
    with pytest.raises(ValueError, match="smallest_depth_below_rim.*tritonswmm"):
        run(config, thresholds=(PROXY,))


def test_draws_match_hazard_and_results_are_byte_identical(bundle_factory):
    _, config = bundle_factory(network=True)
    settings = SETTINGS | {"seed": 18}
    hazard = run_hazard([config], contrasts=(), tile_cells=2, memory_budget_bytes=10_000_000, **settings)
    depth_plan = bootstrap._plan_project(config, (), settings["targets"], settings["seed"], settings["n_samples"])
    events = pd.read_csv(config.bundle_dir / EVENTS_FILE)
    record = EventRecord(config.project, config.coverage_years, events)
    draws = draw_event_indices(record, settings["seed"], settings["n_samples"])
    assert any(not indices.size for indices in draws)
    for (depth_draw, _), network_draw in zip(depth_plan.samples, draws, strict=True):
        np.testing.assert_array_equal(depth_draw, network_draw)
    with load_bundle(config) as bundle:
        depth = {
            name: bundle.peak_depth.sel(family=name).to_numpy().reshape(len(events), -1)
            for name in config.expected_families
        }
    families, _ = bootstrap_columns(depth, record, contrasts=(), **settings)
    for family, columns in families.items():
        for field, value in vars(columns).items():
            assert value.tobytes() == vars(hazard.families[config.project, family])[field].tobytes()

    kwargs = (
        dict(
            prior=hazard,
            contrasts=(contrast(config.project),),
            statistics=DEFAULT_STATISTICS,
            thresholds=DEFAULT_THRESHOLDS,
            paired_comparisons=DEFAULT_PAIRED_COMPARISONS,
            threshold_pairs=DEFAULT_THRESHOLD_PAIRS,
        )
        | settings
    )
    first, second = run(config, **kwargs), run(config, **kwargs)
    for name in (
        "frequency",
        "contrasts",
        "thresholds",
        "threshold_contrasts",
        "paired_comparisons",
        "threshold_pairs",
    ):
        left, right = getattr(first, name), getattr(second, name)
        assert left.keys() == right.keys()
        for key in left:
            for field, value in vars(left[key]).items():
                other = vars(right[key])[field]
                if isinstance(value, np.ndarray):
                    assert value.tobytes() == other.tobytes()
                else:
                    assert value == other


def test_memory_envelope_accounts_for_prior_hazard_before_reading_network(bundle_factory, monkeypatch):
    _, config = bundle_factory(network=True)
    prior = run_hazard([config], contrasts=(), tile_cells=2, memory_budget_bytes=1_000_000, **SETTINGS)
    monkeypatch.setattr(network, "_scratch", lambda *args: 1000)  # Isolate the retained byte boundary.
    with monkeypatch.context() as patch:

        def fail(*args):
            pytest.fail("Attempted to read network payload before the budget decision")

        patch.setattr(network, "load_network", fail)
        with pytest.raises(VenueDecisionRequired) as without_prior:
            run(config, memory_budget_bytes=0)
        with pytest.raises(VenueDecisionRequired) as with_prior:
            run(config, prior=prior, memory_budget_bytes=0)
        previous = sum(
            array.nbytes
            for obj in (*prior.projects.values(), *prior.families.values())
            for array in vars(obj).values()
            if isinstance(array, np.ndarray)
        )
        assert with_prior.value.envelope.retained_outputs - without_prior.value.envelope.retained_outputs == previous
    budget = with_prior.value.envelope.total
    assert run(config, memory_budget_bytes=budget - previous).frequency
    with pytest.raises(VenueDecisionRequired, match="resident inputs.*retained outputs.*tile scratch"):
        run(config, prior=prior, memory_budget_bytes=budget - 1)
    assert run(config, prior=prior, memory_budget_bytes=budget).frequency


def test_exchange_duration_is_a_frequency_and_exchange_times_are_excluded(bundle_factory):
    _, config = bundle_factory(network=True)
    with load_network(config) as bundle:
        order = {family: position for position, family in enumerate(config.network_families)}
        groups = sorted(bundle.groups.items(), key=lambda item: order[item[0].split("/")[1]])
        summaries = {group: dataset.load() for group, dataset in groups}
        geometry = bundle.geometry.load()
    node = summaries[f"/{TIGHT}/swmm_node"]
    shape = (node.sizes["event"], node.sizes["node"])
    for name in (
        "coupling_exchange_duration_to_surface",
        "coupling_exchange_time_of_peak_to_surface",
        "coupling_exchange_time_of_peak_to_network",
    ):
        node[name] = (("event", "node"), np.ones(shape))
    node["is_coupling_node"] = (("event", "node"), np.ones(shape, dtype="i1"))
    _write_network(config.bundle_dir / NETWORK_FILE, summaries, geometry)
    manifest_path = config.bundle_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"][NETWORK_FILE] = file_digest(config.bundle_dir / NETWORK_FILE)
    manifest["network"]["groups"][f"/{TIGHT}/swmm_node"] = list(node.variables)
    manifest_path.write_text(json.dumps(manifest))

    duration = Statistic("node", "coupling_exchange_duration_to_surface")
    result = run(config, statistics=(duration,))
    np.testing.assert_allclose(result.frequency[config.project, TIGHT, duration].point, [[1.0, np.nan]])
    for variable in (
        "coupling_exchange_time_of_peak_to_surface",
        "coupling_exchange_time_of_peak_to_network",
        "is_coupling_node",
    ):
        assert network._RULES[Statistic("node", variable)].fate == "excluded"
    with pytest.raises(ValueError, match="coupling_exchange_time_of_peak_to_surface.*not a T8 frequency variable"):
        run(config, statistics=(Statistic("node", "coupling_exchange_time_of_peak_to_surface"),))


def test_exchange_volume_net_is_a_signed_tight_only_frequency(bundle_factory):
    _, config = bundle_factory(network=True)
    with load_network(config) as bundle:
        order = {family: position for position, family in enumerate(config.network_families)}
        groups = sorted(bundle.groups.items(), key=lambda item: order[item[0].split("/")[1]])
        summaries = {group: dataset.load() for group, dataset in groups}
        geometry = bundle.geometry.load()
    node = summaries[f"/{TIGHT}/swmm_node"]
    shape = (node.sizes["event"], node.sizes["node"])
    net = Statistic("node", "coupling_exchange_volume_net")
    node[net.variable] = (("event", "node"), np.full(shape, -2.0))
    _write_network(config.bundle_dir / NETWORK_FILE, summaries, geometry)
    manifest_path = config.bundle_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"][NETWORK_FILE] = file_digest(config.bundle_dir / NETWORK_FILE)
    manifest["network"]["groups"][f"/{TIGHT}/swmm_node"] = list(node.variables)
    manifest_path.write_text(json.dumps(manifest))

    rule = network._RULES[net]
    assert (rule.fate, rule.absent, rule.families) == ("frequency", "exchange", (TIGHT,))
    result = run(config, statistics=(net,))
    # The signed net keeps its sign, and only coupling nodes carry a value (the exchange absent-row rule).
    np.testing.assert_allclose(result.frequency[config.project, TIGHT, net].point, [[-2.0, np.nan]])
    assert (config.project, LOOSE, net) not in result.frequency
