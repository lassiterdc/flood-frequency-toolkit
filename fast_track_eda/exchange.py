"""Domain-total coupling exchange volumes and their return periods (DR-27)."""

from dataclasses import dataclass

import numpy as np

from .attribution import _element_positions, _event_positions, _Source
from .bootstrap import EventRecord, bootstrap_columns
from .bundle import load_network
from .config import ProjectConfig
from .hazard import Interval
from .network import Statistic, _read_variable

_TIGHT, _LOOSE = "tritonswmm", "swmm_only"
_COUPLING_GROUP = "/tritonswmm/swmm_node_coupling"
_NODE_GROUP = "/{}/swmm_node"
_MILLION_LITRES_TO_M3 = 1000.0

# The six per-event domain totals, in cubic metres, with the label each figure carries.
QUANTITIES = {
    "tight_to_surface": "TRITON-SWMM exchange volume to surface at coupling nodes",
    "tight_to_network": "TRITON-SWMM exchange volume to sewer at coupling nodes",
    "tight_net": "TRITON-SWMM net exchange volume at coupling nodes (positive toward sewer)",
    "swmm_overflow": "SWMM flooding at coupling nodes (actual routed volumes unavailable)",
    "water_in_tight": "TRITON-SWMM: producer-defined hydrology total (runoff from all subcatchments; proxy)",
    "water_in_loose": "SWMM: lateral inflow at all nodes",
}
_TIGHT_VARIABLES = {
    "tight_to_surface": "coupling_exchange_volume_to_surface",
    "tight_to_network": "coupling_exchange_volume_to_network",
    "tight_net": "coupling_exchange_volume_net",
}
_OVERFLOW = Statistic("node", "tot_flooded_vol")
_SUBCATCHMENT_GROUP = "/tritonswmm/swmm_subcatchment_hydro"
_RUNOFF = Statistic("subcatchment", "total_runoff_volume")
_LATERAL = Statistic("node", "lateral_inflow_vol")


@dataclass(frozen=True)
class ExchangeTotals:
    """Per-event totals in cubic metres over the coupling nodes of the combined bundle.

    Every array follows ``event_ids``, the bundle's event order. ``cohort`` lists the coupling node ids
    the totals sum over.
    """

    event_ids: np.ndarray
    cohort: tuple[str, ...]
    tight_to_surface: np.ndarray
    tight_to_network: np.ndarray
    tight_net: np.ndarray
    swmm_overflow: np.ndarray
    water_in_tight: np.ndarray
    water_in_loose: np.ndarray


def _cohort_sum(values: np.ndarray, positions: list[int], ids: np.ndarray, variable: str) -> np.ndarray:
    """Per-event sum over the cohort columns, refused naming the first element still missing."""
    columns = values[:, positions]
    missing = np.argwhere(np.isnan(columns))
    if missing.size:
        raise ValueError(f"{variable}: no value for element {str(ids[missing[0][1]])!r} after the absent-row rule")
    return columns.sum(axis=1, dtype=np.float64)


def _water_in(bundle, group: str, statistic: Statistic, event_ids: np.ndarray, project: str) -> np.ndarray:
    """Per-event sum of one variable over every element of a group, in cubic metres, joined by event id."""
    if group not in bundle.groups or statistic.variable not in bundle.groups[group]:
        raise ValueError(f"{project}: {group} lacks {statistic.variable}")
    dataset = bundle.groups[group]
    ids = dataset[f"{statistic.kind}_id"].to_numpy()
    events = _event_positions(dataset["event_id"].to_numpy(), event_ids, f"{project}: {group}")
    values = _read_variable(bundle, _Source(group), statistic, None)[events]
    return _cohort_sum(values, list(range(len(ids))), ids, statistic.variable) * _MILLION_LITRES_TO_M3


def domain_exchange_totals(combined: ProjectConfig) -> ExchangeTotals:
    """Per-event exchange volumes summed over the coupling nodes, beside the SWMM flooding.

    The cohort is the nodes the bundle's ``/tritonswmm/swmm_node_coupling`` flag marks, matched to the
    ``tritonswmm`` and ``swmm_only`` node axes by node id. Absent rows follow the landed rules: the
    exchange rule for the tight variables and the zero rule for ``tot_flooded_vol``, which converts from
    million litres to cubic metres. A tight value still missing in the cohort raises ValueError naming
    the node. The overflow group is joined to the tight group by event id, whatever its stored event order.

    ``water_in_tight`` and ``water_in_loose`` (DR-27, choice 42 A) are different whole-network quantities,
    not the coupling-node cohort: the producer-defined hydrology total summed over all subcatchments of
    ``total_runoff_volume`` of ``/tritonswmm/swmm_subcatchment_hydro`` (a proxy) and the lateral inflow over
    all nodes of ``/swmm_only/swmm_node``, each converted from million litres to cubic metres and joined by
    event id. Actual routed volumes in the plain and loose frameworks are unavailable. A missing row stops
    the total, naming the element.
    """
    with load_network(combined) as bundle:
        if not {_TIGHT, _LOOSE} <= set(bundle.families):
            raise ValueError(f"{combined.project}: domain exchange totals need the {_TIGHT} and {_LOOSE} families")
        tight_group = _NODE_GROUP.format(_TIGHT)
        tight = bundle.groups[tight_group]
        tight_ids = tight["node_id"].to_numpy()
        coupling = bundle.groups[_COUPLING_GROUP]
        flags = np.asarray(coupling["coupling_node"].to_numpy(), dtype=bool)
        mask = flags[
            _element_positions(coupling["node_id"].to_numpy(), tight_ids, f"{combined.project}: coupling flags")
        ]
        cohort = tight_ids[mask]
        cohort_positions = np.flatnonzero(mask).tolist()
        totals = {}
        for name, variable in _TIGHT_VARIABLES.items():
            if variable not in tight:
                raise ValueError(f"{combined.project}: {tight_group} lacks {variable}")
            statistic = Statistic("node", variable)
            values = _read_variable(bundle, _Source(tight_group), statistic, mask)
            totals[name] = _cohort_sum(values, cohort_positions, tight_ids, variable)
        loose_group = _NODE_GROUP.format(_LOOSE)
        loose = bundle.groups[loose_group]
        loose_positions = _element_positions(loose["node_id"].to_numpy(), cohort, f"{combined.project}: {loose_group}")
        event_ids = tight["event_id"].to_numpy().astype(str)
        loose_events = _event_positions(loose["event_id"].to_numpy(), event_ids, f"{combined.project}: {loose_group}")
        flooding = _read_variable(bundle, _Source(loose_group), _OVERFLOW, None)[loose_events][:, loose_positions]
        totals["swmm_overflow"] = flooding.sum(axis=1, dtype=np.float64) * _MILLION_LITRES_TO_M3
        totals["water_in_tight"] = _water_in(bundle, _SUBCATCHMENT_GROUP, _RUNOFF, event_ids, combined.project)
        totals["water_in_loose"] = _water_in(bundle, loose_group, _LATERAL, event_ids, combined.project)
    print(f"{combined.project}: domain exchange totals over a cohort of {len(cohort)} coupling nodes")
    return ExchangeTotals(event_ids, tuple(cohort.tolist()), **totals)


def exchange_return_periods(
    totals: ExchangeTotals,
    record: EventRecord,
    seed: int,
    n_samples: int,
    ci_alpha: float,
    targets,
) -> dict[str, Interval]:
    """Point and bootstrap bounds of each per-event total at every target, one value per target.

    Each total is ranked and resampled as one column by ``bootstrap.bootstrap_columns``, all four on the
    same year draws, so a return period is that of the domain total and never a sum of node quantiles.
    """
    if record.events["event_id"].tolist() != totals.event_ids.tolist():
        raise ValueError(f"{record.label}: the record's events differ from the totals' event order")
    values = {name: getattr(totals, name).reshape(-1, 1) for name in QUANTITIES}
    families, _ = bootstrap_columns(
        values, record, contrasts=(), targets=targets, seed=seed, n_samples=n_samples, ci_alpha=ci_alpha
    )
    return {
        name: Interval(result.point[:, 0], result.lower[:, 0], result.upper[:, 0]) for name, result in families.items()
    }
