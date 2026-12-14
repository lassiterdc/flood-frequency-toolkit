from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
import zarr
from hhemt import comparison
from hhemt.exceptions import ProcessingError

from fast_track_eda import reduce
from fast_track_eda.config import analysis_role, load_config
from fast_track_eda.reduce import reduce_datatree


def surface_analysis(datatree):
    """The attributes the stand-in surface reader reads of an analysis: the datatree it reads from."""
    return SimpleNamespace(analysis_paths=SimpleNamespace(analysis_datatree_zarr=datatree))


def install_surface_reader(patch):
    """Stand in for hhemt's surface reader, which needs a prepared system: return each key's stored group as written.

    The CLI builds its analysis from a system config; the stand-in builds it from the datatree alone. ``patch`` is a
    ``pytest.MonkeyPatch``: a module-scoped fixture installs it through ``pytest.MonkeyPatch.context()``.
    """

    def read(analysis, key, **kwargs):
        group = comparison._group_of(key).lstrip("/")
        with xr.open_zarr(
            analysis.analysis_paths.analysis_datatree_zarr, group=group, chunks=None, consolidated=False
        ) as dataset:
            if "max_flood_depth" not in dataset:
                raise ProcessingError("read the surface fields of an adapter", group, "holds no max_flood_depth")
            return dataset[["max_flood_depth"]].load()

    patch.setattr(comparison, "surface_fields", read)
    patch.setattr(reduce, "_surface_analysis", lambda datatree, system_config: surface_analysis(datatree))


@pytest.fixture(autouse=True)
def surface_reader(monkeypatch):
    install_surface_reader(monkeypatch)


COMBINED = "norfolk_observed_event_v0_3_0"
COASTAL = "norfolk_observed_event_coastal_only_v0_3_0"
FAMILIES = ("tritonswmm", "triton_only")
NETWORK_FAMILIES = ("tritonswmm", "swmm_only")
EVENT_IDS = ("year.2_event_type.compound_event_id.5", "year.0_event_type.pluvial_event_id.3")
EVENT_STARTS = ("2005-10-05 08:00:00", "2001-02-03 04:05:06")
X = (100.0, 103.5, 107.0)
Y = (207.0, 203.5)
CRS = "EPSG:26918"
LINKS = ("L1", "L2")
NODES = ("N1", "N2")
_PROVENANCE = "hhemt_producing_sha hhemt_producing_version variable_set_across_members"
_LINK_STATS = """
    conduit_lengthening_ratio flow_class_downstream_critical flow_class_downstream_dry flow_class_dry
    flow_class_subcritical flow_class_supercritical flow_class_upstream_critical flow_class_upstream_dry
    flow_last flow_max hours_above_full_normal_flow hours_capacity_limited hours_full_both_ends
    hours_full_downstream hours_full_upstream inlet_control_fraction link_depth_last link_depth_max
    link_volume_last link_volume_max max_flow max_over_full_depth max_over_full_flow max_velocity
    normal_flow_limited_fraction pump_average_flow pump_energy pump_off_curve_high pump_off_curve_low
    pump_startups pump_total_volume pump_utilization time_of_max_flow velocity_last velocity_max
"""
_NODE_STATS = """
    average_depth depth_last depth_max flooding_last flooding_max flow_balance_error flow_balance_error_volume
    head_last head_max hours_flooded hours_surcharged inflow_flow_last inflow_flow_max lateral_inflow_last
    lateral_inflow_max lateral_inflow_vol max_depth max_flood_rate max_height_above_crown max_hgl max_lateral_inflow
    max_ponded_depth max_total_inflow outfall_average_flow outfall_flow_frequency outfall_max_flow outfall_total_vol
    smallest_depth_below_rim storage_average_fill storage_average_volume storage_evaporation_loss
    storage_exfiltration_loss storage_max_fill storage_max_outflow storage_max_volume time_of_max_depth
    time_of_max_flood time_of_max_total_inflow time_of_storage_max_volume tot_flooded_vol total_inflow_vol
    volume_last volume_max
"""
_NODE_EVENT_STATS = """
    flow_continuity_error outfall_system_max_flow routing_continuity_dry_weather_inflow
    routing_continuity_evaporation_loss routing_continuity_exfiltration_loss routing_continuity_external_inflow
    routing_continuity_external_outflow routing_continuity_final_stored_volume routing_continuity_groundwater_inflow
    routing_continuity_initial_stored_volume routing_continuity_rdii_inflow routing_continuity_wet_weather_inflow
    routing_iterations_mean routing_nonconverging_steps routing_steady_state_time routing_step_largest
    routing_step_mean routing_step_smallest runoff_continuity_error system_flooding
"""
_NODE_SWMM_ONLY = """
    runoff_continuity_evaporation_loss runoff_continuity_final_storage runoff_continuity_infiltration_loss
    runoff_continuity_surface_runoff runoff_continuity_total_precipitation
"""
_SUBCATCHMENT_STATS = """
    imperv_runoff peak_runoff perv_runoff runoff_coeff total_evap total_infil total_precip
    total_runoff_depth total_runoff_volume total_runon
"""


def _network_summary(family, group, ids, options):
    events = options.get("event_ids", ids)
    count = len(events)
    dataset = xr.Dataset(
        {"event_iloc": ("event_id", np.arange(count, dtype=np.int64))},
        coords={"event_id": np.asarray(events, dtype="U255")},
    )

    def add(names, dim=None, *, dtype="f8"):
        dims = ("event_id", dim) if dim else ("event_id",)
        shape = (count, dataset.sizes[dim]) if dim else (count,)
        for offset, name in enumerate(names.split()):
            values = (np.arange(np.prod(shape)).reshape(shape) + offset).astype(dtype)
            dataset[name] = (dims, values, {"long_name": f"Synthetic {name}"})

    def element(name, values):
        dataset.coords[name] = np.asarray(options.get(name, values))

    if group in {"swmm_link", "swmm_node", "system"}:
        add(_PROVENANCE, dtype="U64")
    if group == "swmm_link":
        element("link_id", LINKS)
        capacity = "capacity" if family == "swmm_only" else "capacity_setting"
        add(f"{capacity}_last {capacity}_max {_LINK_STATS}", "link_id")
        dataset["type"] = (("event_id", "link_id"), np.full((count, len(LINKS)), "CONDUIT", dtype="U64"))
        dataset.coords["swmm_stat_rank"] = np.arange(2, dtype=np.int64)
        add("flow_instability_index", "swmm_stat_rank")
        add("flow_instability_link_id", "swmm_stat_rank", dtype="U4")
    if group == "swmm_node":
        element("node_id", NODES)
        add(_NODE_STATS, "node_id")
        dataset["type"] = (("event_id", "node_id"), np.full((count, len(NODES)), "JUNCTION", dtype="U64"))
        add(_NODE_EVENT_STATS + (_NODE_SWMM_ONLY if family == "swmm_only" else ""))
        if family == "tritonswmm":
            add("is_open_water_outfall", "node_id", dtype="i1")
        dataset.coords["swmm_stat_rank"] = np.arange(2, dtype=np.int64)
        dataset.coords["routing_step_bin"] = np.arange(2, dtype=np.int64)
        add("continuity_error_node_relative courant_critical_frequency nonconverging_node_frequency", "swmm_stat_rank")
        add(
            "continuity_error_node_id courant_critical_element_id courant_critical_element_kind nonconverging_node_id",
            "swmm_stat_rank",
            dtype="U10",
        )
        add("routing_step_frequency", "routing_step_bin")
        dataset["routing_step_bin_lower"] = ("routing_step_bin", [0.0, 0.5])
        dataset["routing_step_bin_upper"] = ("routing_step_bin", [0.5, 1.0])
    if group == "system":
        kinds = ("flooding_rate", "lateral_inflow", "outfall_flow", "rainfall", "runoff", "stored_volume")
        add(" ".join(f"system_{kind}_{when}" for kind in kinds for when in ("last", "max")))
    if group == "swmm_node_hydro":
        element("node_id", NODES[:1])
        dataset["dem_x_coord"] = ("node_id", [options.get("dem_x", 100.0)])
        dataset["dem_y_coord"] = ("node_id", [207.0])
        add("inflow_max", "node_id", dtype="f4")
        add("time_of_inflow_max total_inflow_volume", "node_id")
        add("system_total_inflow_volume")
        add("event_start_datetime", dtype="i8")
    if group == "swmm_subcatchment_hydro":
        element("subcatchment_id", ("S1",))
        add(_SUBCATCHMENT_STATS, "subcatchment_id", dtype="f4")
        add("flow_continuity_error runoff_continuity_error system_flooding")
    return dataset


@pytest.fixture
def swmm_model(tmp_path):
    path = tmp_path / "model.inp"
    path.write_text(
        "[COORDINATES]\nN1 100 207\nN2 103.5 203.5\n"
        "[CONDUITS]\nL1 N1 N2 10\n[PUMPS]\nL2 N2 N1 P1\n"
        "[VERTICES]\nL1 102 206\n[POLYGONS]\nS1 100 207\nS1 103 207\nS1 103 203\n"
    )
    return path


@pytest.fixture
def event_index(tmp_path):
    path = tmp_path / "obs_event_summaries.csv"
    pd.DataFrame(
        [(0, "pluvial", 3, EVENT_STARTS[1]), (2, "compound", 5, EVENT_STARTS[0])],
        columns=["year", "event_type", "event_id", "event_start"],
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def datatree_factory(tmp_path):
    def make(
        *, name="source", analysis_id=COMBINED, event_ids=EVENT_IDS, changes=None, network=False, network_changes=None
    ):
        path = tmp_path / name / "analysis_datatree.zarr"
        root = zarr.open_group(str(path), mode="w", zarr_format=2)
        if analysis_id is not None:
            root.attrs["analysis_id"] = analysis_id
        changes = changes or {}
        for i, family in enumerate(dict.fromkeys((*FAMILIES, *changes))):
            options = changes.get(family, {})
            if options.get("missing_group"):
                root.require_group(family)
                continue
            ids = options.get("event_ids", event_ids)
            values = np.arange(len(ids) * len(Y) * len(X), dtype=np.float64).reshape(len(ids), len(Y), len(X)) + i * 20
            values[0, 0, 0] = np.nan
            if i:
                values[0, 0, 1] = np.inf
            dataset = xr.Dataset(
                {"max_flood_depth": (("event_id", "y", "x"), values)},
                coords={"event_id": list(ids), "x": list(options.get("x", X)), "y": list(Y)},
            )
            if (crs := options.get("crs", CRS)) is not None:
                attrs = {"spatial_ref": crs} if isinstance(crs, str) else crs
                dataset["spatial_ref"] = xr.DataArray(0, attrs=attrs)
                dataset["max_flood_depth"].attrs["grid_mapping"] = "spatial_ref"
            encoding = {"max_flood_depth": {"chunks": (1, 1, 2)}}
            if options.get("missing_variable"):
                dataset = dataset.drop_vars("max_flood_depth")
                encoding = {}
            dataset.to_zarr(
                path, group=f"{family}/surface/summary", mode="a", zarr_format=2, consolidated=False, encoding=encoding
            )
        if network:
            network_changes = network_changes or {}
            for family, groups in {
                "swmm_only": ("swmm_link", "swmm_node", "system"),
                "tritonswmm": ("swmm_link", "swmm_node", "swmm_node_hydro", "swmm_subcatchment_hydro"),
            }.items():
                for group in groups:
                    options = network_changes.get((family, group), {})
                    if not options.get("missing_group"):
                        _network_summary(family, group, event_ids, options).to_zarr(
                            path, group=f"{family}/{group}/summary", mode="a", zarr_format=2, consolidated=False
                        )
            flag = np.tile(np.array([1, 0], dtype="i1"), (len(event_ids), 1))
            if network_changes.get("vary_flag"):
                flag[-1, 0] = 0
            xr.Dataset(
                {"is_coupling_node": (("event_id", "node_id"), flag)},
                coords={"event_id": list(event_ids), "node_id": list(NODES)},
            ).to_zarr(path, group="tritonswmm/swmm_node/timeseries", mode="a", zarr_format=2, consolidated=False)
        zarr.consolidate_metadata(path)
        return path

    return make


@pytest.fixture
def project_factory(tmp_path, event_index, swmm_model):
    def make(*, project="combined", experiment=COMBINED, network=False, changes=None):
        path = tmp_path / "projects" / f"{project}.yaml"
        path.parent.mkdir(exist_ok=True)
        data = {
            "project": project,
            "datatree": str(tmp_path / project / "analysis_datatree.zarr"),
            "event_index": str(event_index),
            "expected_experiment": experiment,
            "expected_role": analysis_role(experiment),
            "expected_families": list(FAMILIES),
            "network_families": list(NETWORK_FAMILIES) if network else [],
            "crs": CRS,
            "swmm_model": str(swmm_model),
            "coverage_years": [2001, 2003, 2005],
            "bundle_dir": f"experiments/fast_track_eda/bundles/{project}",
        }
        for field, value in (changes or {}).items():
            if value is None:
                del data[field]
            else:
                data[field] = value
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    return make


@pytest.fixture
def bundle_factory(project_factory, datatree_factory):
    def make(*, project="combined", experiment=COMBINED, network=False, crs=CRS, **source_changes):
        config_path = project_factory(project=project, experiment=experiment, network=network, changes={"crs": crs})
        config = load_config(config_path)
        source = datatree_factory(name=project, analysis_id=experiment, network=network, **source_changes)
        reduce_datatree(
            source,
            config.event_index,
            config.bundle_dir,
            config.expected_families,
            crs=config.crs,
            analysis=surface_analysis(source),
            network_families=config.network_families,
            swmm_model=config.swmm_model,
        )
        return config_path, config

    return make
