"""Review of chunk 1f.2 (C37): node_volume_totals reads through network._read_variable (AC-C37-1)."""

import numpy as np
import pytest

from fast_track_eda.bundle import load_network
from fast_track_eda.loose_coupling import node_volume_totals
from fast_track_eda.network import Statistic

from . import test_exchange
from .test_exchange import EVENTS, LOOSE

exchange_config = test_exchange.exchange_config
GROUP = f"/{LOOSE}/swmm_node"
FLOODED = Statistic("node", "tot_flooded_vol")
LATERAL = Statistic("node", "lateral_inflow_vol")


def test_a_subset_of_events_is_totalled_in_the_order_asked(exchange_config):
    with load_network(exchange_config()) as bundle:
        assert node_volume_totals(bundle, GROUP, LATERAL, ("E1",)).tolist() == pytest.approx([120.0])
        assert node_volume_totals(bundle, GROUP, FLOODED, ("E1", "E0")).tolist() == pytest.approx([7020.0, 7100.0])


def test_the_stored_node_order_does_not_change_the_totals(exchange_config):
    with load_network(exchange_config(loose_nodes=("A", "B", "C"))) as bundle:
        assert node_volume_totals(bundle, GROUP, FLOODED, EVENTS).tolist() == pytest.approx([7100.0, 7020.0])
        assert node_volume_totals(bundle, GROUP, LATERAL, EVENTS).tolist() == pytest.approx([100.0, 120.0])


def test_the_absent_row_rule_does_not_change_the_bundle_for_the_next_reader(exchange_config):
    with load_network(exchange_config()) as bundle:
        first = node_volume_totals(bundle, GROUP, FLOODED, EVENTS)
        again = node_volume_totals(bundle, GROUP, FLOODED, EVENTS)
        assert first.tolist() == again.tolist() == pytest.approx([7100.0, 7020.0])


def test_a_gap_at_one_event_names_that_event(exchange_config):
    with load_network(exchange_config(lateral_gap="A")) as bundle:
        with pytest.raises(ValueError, match="no value for event 'E0', node 'A'"):
            node_volume_totals(bundle, GROUP, LATERAL, EVENTS)


def test_a_missing_variable_or_group_is_refused(exchange_config):
    with load_network(exchange_config()) as bundle:
        with pytest.raises(ValueError, match="lacks"):
            node_volume_totals(bundle, "/no_such/swmm_node", LATERAL, EVENTS)
        with pytest.raises(ValueError, match="lacks"):
            node_volume_totals(bundle, GROUP, Statistic("node", "max_depth"), EVENTS)
