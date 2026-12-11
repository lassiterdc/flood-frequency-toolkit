"""Domain-total exchange volumes and their return periods, worked by hand."""

import json
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda import exchange
from fast_track_eda.bootstrap import EventRecord, bootstrap_columns
from fast_track_eda.bundle import EVENTS_FILE, MANIFEST_FILE, NETWORK_FILE, file_digest
from fast_track_eda.config import load_config
from fast_track_eda.exchange import QUANTITIES, ExchangeTotals, domain_exchange_totals, exchange_return_periods
from fast_track_eda.reduce import _write_network

TIGHT, LOOSE = "tritonswmm", "swmm_only"
EVENTS = ("E0", "E1")
NAN = np.nan


def _node(family, nodes, values):
    """A swmm_node summary whose variables are (event, node) arrays given in the order of nodes."""
    dataset = xr.Dataset(coords={"event_id": ("event", list(EVENTS)), "node_id": ("node", list(nodes))})
    for name, array in values.items():
        dataset[name] = (("event", "node"), np.asarray(array, dtype=float))
    return dataset


def _subcatchments(runoff):
    """The coupled model's subcatchment group: total_runoff_volume as (event, subcatchment) in 10^6 L."""
    dataset = xr.Dataset(
        coords={"event_id": ("event", list(EVENTS)), "subcatchment_id": ("subcatchment", ["S1", "S2"])}
    )
    dataset["total_runoff_volume"] = (("event", "subcatchment"), np.asarray(runoff, dtype=float))
    return dataset


def _write_fixture(config, *, loose_nodes=("B", "C", "A"), tight_surface=None, runoff=None, lateral_gap=None):
    """Tight nodes A, B and C with C outside the coupling mask, and a reordered swmm_only axis.

    Tight volumes to the surface are 50 + 30 = 80 m3 for E0 and 10 + 20 = 30 m3 for E1 over A and B; the
    SWMM flooding is 0.04 + 0.06 = 0.1 million litres for E0 and an absent row for A plus 0.02 for E1.
    The water entering the pipes is 0.08 + 0.02 = 0.1 million litres of runoff from the two subcatchments
    for E0 and 0.05 + 0.01 for E1 (coupled), and the lateral inflow summed over all three nodes, C included,
    is 0.1 and 0.12 million litres (loose).
    """
    tight_nodes = ("A", "B", "C")
    surface = [[50, 30, 999], [10, 20, 999]] if tight_surface is None else tight_surface
    tight = _node(
        TIGHT,
        tight_nodes,
        {
            "coupling_exchange_volume_to_surface": surface,
            "coupling_exchange_volume_to_network": [[3, 1, 999], [2, 2, 999]],
            "coupling_exchange_volume_net": [[-5, 2, 999], [4, -9, 999]],
        },
    )
    by_node = {"A": [0.04, NAN], "B": [0.06, 0.02], "C": [7.0, 7.0]}
    lateral = {"A": [0.03, 0.01], "B": [0.04, 0.02], "C": [0.03, 0.09]}
    if lateral_gap:
        lateral[lateral_gap] = [NAN, NAN]
    loose = _node(
        LOOSE,
        loose_nodes,
        {
            "tot_flooded_vol": np.asarray([by_node[n] for n in loose_nodes]).T,
            "lateral_inflow_vol": np.asarray([lateral[n] for n in loose_nodes]).T,
        },
    )
    coupling = xr.Dataset(
        {"coupling_node": ("node", np.array([0, 1, 1], dtype="int8"))}, coords={"node_id": ("node", ["C", "A", "B"])}
    )
    summaries = {
        f"/{TIGHT}/swmm_node": tight,
        f"/{LOOSE}/swmm_node": loose,
        f"/{TIGHT}/swmm_node_coupling": coupling,
        f"/{TIGHT}/swmm_subcatchment_hydro": _subcatchments([[0.08, 0.02], [0.05, 0.01]] if runoff is None else runoff),
    }
    geometry = xr.Dataset(coords={"node_id": ("node", list(tight_nodes)), "link_id": ("link", ["L"])})
    path = config.bundle_dir
    path.mkdir(parents=True)
    _write_network(path / NETWORK_FILE, summaries, geometry)
    pd.DataFrame(
        dict(
            event=np.arange(2),
            event_id=EVENTS,
            year=[2001, 2003],
            event_type=["pluvial"] * 2,
            event_start=["2001-01-01", "2003-01-01"],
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
                    "families": [TIGHT, LOOSE],
                    "groups": {
                        name: list(group.variables) for name, group in summaries.items() if "coupling" not in name
                    },
                    "node_count": len(tight_nodes),
                    "link_count": 1,
                },
            }
        )
    )
    return config


@pytest.fixture
def exchange_config(project_factory):
    def make(**options):
        config = replace(
            load_config(project_factory(network=True)),
            network_families=(TIGHT, LOOSE),
            coverage_years=(2001, 2003),
        )
        return _write_fixture(config, **options)

    return make


def test_domain_totals_on_the_hand_worked_fixture(exchange_config, capsys):
    totals = domain_exchange_totals(exchange_config())
    assert totals.event_ids.tolist() == list(EVENTS)
    assert totals.cohort == ("A", "B")  # C is outside the coupling mask
    np.testing.assert_allclose(totals.tight_to_surface, [80, 30])
    np.testing.assert_allclose(totals.tight_to_network, [4, 4])
    np.testing.assert_allclose(totals.tight_net, [-3, -5])  # a signed net
    # 0.04 + 0.06 million litres and an absent row plus 0.02 million litres, as cubic metres.
    np.testing.assert_allclose(totals.swmm_overflow, [100, 20])
    np.testing.assert_allclose(totals.water_in_tight, [100, 60])
    np.testing.assert_allclose(totals.water_in_loose, [100, 120])  # all three nodes, the one outside the cohort too
    assert "cohort of 2 coupling nodes" in capsys.readouterr().out


def test_loose_overflow_joins_by_event_id_when_its_group_is_stored_in_another_event_order(exchange_config, monkeypatch):
    # The swmm_only group holds events (E1, E0): joined by position the overflow would read [20, 100].
    real = exchange.load_network

    @contextmanager
    def reordered(config):
        with real(config) as bundle:
            groups = dict(bundle.groups)
            loose = f"/{LOOSE}/swmm_node"
            groups[loose] = groups[loose].isel(event=[1, 0])
            yield replace(bundle, groups=groups)

    monkeypatch.setattr(exchange, "load_network", reordered)
    totals = domain_exchange_totals(exchange_config())
    assert totals.event_ids.tolist() == list(EVENTS)
    np.testing.assert_allclose(totals.swmm_overflow, [100, 20])
    np.testing.assert_allclose(totals.water_in_loose, [100, 120])
    np.testing.assert_allclose(totals.tight_to_surface, [80, 30])


def test_domain_totals_join_by_node_id_not_position(exchange_config):
    in_tight_order = domain_exchange_totals(exchange_config(loose_nodes=("A", "B", "C")))
    np.testing.assert_allclose(in_tight_order.swmm_overflow, [100, 20])


def test_a_cohort_value_missing_after_the_absent_row_rule_is_refused_naming_the_node(exchange_config):
    config = exchange_config(tight_surface=[[50, 30, 999], [10, NAN, 999]])
    with pytest.raises(ValueError, match="coupling_exchange_volume_to_surface.*element 'B'"):
        domain_exchange_totals(config)


def test_a_cohort_node_absent_from_the_loose_family_is_refused(exchange_config):
    config = exchange_config(loose_nodes=("A", "C"))
    with pytest.raises(ValueError, match="element id 'B' is absent"):
        domain_exchange_totals(config)


def _totals(**changes):
    values = {
        "event_ids": np.asarray(["E0", "E1", "E2", "E3"]),
        "cohort": ("A", "B"),
        "tight_to_surface": np.array([10.0, 10.0, 2.0, 2.0]),
        "tight_to_network": np.array([1.0, 2.0, 3.0, 4.0]),
        "tight_net": np.array([-10.0, -10.0, -2.0, -2.0]),
        "swmm_overflow": np.array([5.0, 6.0, 7.0, 8.0]),
        "water_in_tight": np.array([20.0, 20.0, 4.0, 4.0]),
        "water_in_loose": np.array([30.0, 31.0, 32.0, 33.0]),
    }
    return ExchangeTotals(**(values | changes))


def _record():
    events = pd.DataFrame({"event_id": ["E0", "E1", "E2", "E3"], "year": [2001, 2003, 2003, 2003]})
    return EventRecord("combined", (2001, 2003), events)


def test_return_periods_rank_the_domain_total_and_never_sum_node_quantiles():
    # Two nodes A = (9, 1, 1, 1) and B = (1, 9, 1, 1) peak in different events. At 1.25 years over 4 events in
    # 2 years the order statistic is the third smallest: 10 for the total (10, 10, 2, 2), 1 for each node.
    options = dict(targets=(1.25,), seed=17, n_samples=16, ci_alpha=0.1)
    result = exchange_return_periods(_totals(), _record(), **options)
    assert result["tight_to_surface"].point.tolist() == [10.0]
    nodes = {"A": np.array([9.0, 1.0, 1.0, 1.0]), "B": np.array([1.0, 9.0, 1.0, 1.0])}
    assert sum(node[np.argsort(node)[2]] for node in nodes.values()) == 2.0
    assert result["tight_net"].point.tolist() == [-2.0]
    assert set(result) == set(QUANTITIES)
    families, _ = bootstrap_columns(
        {"total": _totals().tight_to_surface.reshape(-1, 1)}, _record(), contrasts=(), **options
    )
    for bound in ("lower", "upper"):
        np.testing.assert_array_equal(
            getattr(result["tight_to_surface"], bound), getattr(families["total"], bound)[:, 0]
        )


def test_return_periods_share_the_year_draws_across_quantities():
    options = dict(targets=(1.25,), seed=3, n_samples=24, ci_alpha=0.2)
    doubled = _totals(tight_to_network=_totals().tight_to_surface * 2)
    result = exchange_return_periods(doubled, _record(), **options)
    np.testing.assert_allclose(result["tight_to_network"].lower, 2 * result["tight_to_surface"].lower)
    np.testing.assert_allclose(result["tight_to_network"].upper, 2 * result["tight_to_surface"].upper)


def test_return_periods_refuse_totals_in_another_event_order():
    with pytest.raises(ValueError, match="event order"):
        exchange_return_periods(
            _totals(event_ids=np.asarray(["E1", "E0", "E2", "E3"])),
            _record(),
            targets=(1.25,),
            seed=1,
            n_samples=4,
            ci_alpha=0.1,
        )


def test_t59_row_12_arm(exchange_config):
    # Two subcatchments of 0.08 and 0.02 x 10^6 L are 100 m3 an event; the loose side sums its nodes' lateral inflow.
    totals = domain_exchange_totals(exchange_config())
    np.testing.assert_allclose(totals.water_in_tight, [100, 60])
    np.testing.assert_allclose(totals.water_in_loose, [100, 120])
    assert {"water_in_tight", "water_in_loose"} <= set(QUANTITIES)
    # Both totals are ranked on the draws every other total shares: a 2 x total is a 2 x bound at every target.
    options = dict(targets=(1.25,), seed=5, n_samples=24, ci_alpha=0.2)
    base = _totals()
    result = exchange_return_periods(replace(base, water_in_loose=base.water_in_tight * 3), _record(), **options)
    assert result["water_in_tight"].point.tolist() == [20.0]
    for bound in ("lower", "upper"):
        np.testing.assert_allclose(
            getattr(result["water_in_loose"], bound), 3 * getattr(result["water_in_tight"], bound)
        )


def test_t59_row_12_negative_control(exchange_config):
    with pytest.raises(ValueError, match="total_runoff_volume.*element 'S2'"):
        domain_exchange_totals(exchange_config(runoff=[[0.08, NAN], [0.05, 0.01]]))


def test_a_loose_lateral_inflow_row_missing_stops_the_total_naming_the_node(exchange_config):
    with pytest.raises(ValueError, match="lateral_inflow_vol.*element 'C'"):
        domain_exchange_totals(exchange_config(lateral_gap="C"))
