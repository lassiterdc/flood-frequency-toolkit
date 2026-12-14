"""Hand-worked attribution tests for fractions, tiles, preflights and point joins."""

import hashlib
import itertools
import json
import re
import tracemalloc

import netCDF4
import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr
import yaml

from fast_track_eda import attribution
from fast_track_eda.attribution import (
    attribution_envelope,
    event_fractions,
    fractions,
    network_fractions,
    required_network_keys,
    run_attribution,
)
from fast_track_eda.bootstrap import VenueDecisionRequired
from fast_track_eda.bundle import load_bundle
from fast_track_eda.config import EXPERIMENT_ROLES, load_config
from fast_track_eda.hazard import FamilyHazard, HazardResult, ProjectGrid, depth_visible
from fast_track_eda.network import NetworkProject, NetworkResult, Statistic
from fast_track_eda.products import ClassificationParameters, SensitivitySet, variant_arrays

COMBINED = "norfolk_observed_event_v0_3_0"
COASTAL = "norfolk_observed_event_coastal_only_v0_3_0"
PLUVIAL = "norfolk_observed_event_pluvial_only_v0_3_0"
EXPERIMENTS = {"combined": COMBINED, "coastal": COASTAL, "pluvial": PLUVIAL}
EVENT_IDS = ("E0", "E1", "E2")
EVENT_YEARS = (2001, 2003, 2005)
Y = (207.0, 203.5)
X = (100.0, 103.5, 107.0)
CRS = "EPSG:26918"
TARGET = 10.0
THRESHOLD = 0.1
CLASSIFICATION = ClassificationParameters(0.3, 0.5, 0.7, 1.0)
SENSITIVITY = SensitivitySet(
    CLASSIFICATION,
    THRESHOLD,
    0.5,
    (0.2, 0.3, 0.4),
    (0.25, 0.5, 0.75),
    (0.5, 0.7, 0.9),
    (0.5, 0.75, 1.0),
    (0.1, 0.2, 0.5),
    (0.1, 0.5, 0.9),
)
T21 = SensitivitySet.t21()


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _witness(event_id):
    """A year, event start pair derived from the id, so a permuted bundle keeps its witnesses."""
    number = int(event_id[1:])
    return 2001 + number % 3, f"2001-01-{1 + number % 27:02d} {number % 24:02d}:00:00"


def _planes(cells, n_events=3, ny=2, nx=3, dtype=np.float32):
    data = np.full((n_events, ny, nx), np.nan, dtype=dtype)
    for (y, x), column in cells.items():
        data[:, y, x] = column
    return data


def _write_network(path, spec, event_ids):
    families = ("tritonswmm", "swmm_only")
    groups = {}
    with netCDF4.Dataset(path, "w") as target:
        for family in families:
            for kind in ("link", "node"):
                group = target.createGroup(f"{family}/swmm_{kind}")
                group.createDimension("event", len(event_ids))
                group.createDimension(kind, len(spec[f"{kind}s"]))
                ids = group.createVariable(f"{kind}_id", str, (kind,))
                ids[:] = np.asarray(spec[f"{kind}s"], dtype=object)
                events = group.createVariable("event_id", str, ("event",))
                events[:] = np.asarray(event_ids, dtype=object)
                names = [f"{kind}_id", "event_id"]
                for name, values in spec["values"].get((family, f"swmm_{kind}"), {}).items():
                    variable = group.createVariable(name, "f8", ("event", kind), zlib=True)
                    variable[:] = np.asarray(values, dtype=np.float64)
                    names.append(name)
                groups[f"/{family}/swmm_{kind}"] = names
        coupling = target.createGroup("tritonswmm/swmm_node_coupling")
        coupling.createDimension("node", len(spec["coupling"]["node_ids"]))
        node_ids = coupling.createVariable("node_id", str, ("node",))
        node_ids[:] = np.asarray(spec["coupling"]["node_ids"], dtype=object)
        flags = coupling.createVariable("coupling_node", "i1", ("node",))
        flags[:] = np.asarray(spec["coupling"]["flags"], dtype=np.int8)
        geometry = target.createGroup("geometry")
        geometry.createDimension("link", len(spec["links"]))
        geometry.createDimension("node", len(spec["nodes"]))
        geometry.createVariable("link_id", str, ("link",))[:] = np.asarray(spec["links"], dtype=object)
        geometry.createVariable("node_id", str, ("node",))[:] = np.asarray(spec["nodes"], dtype=object)
    return {
        "families": list(families),
        "groups": groups,
        "link_count": len(spec["links"]),
        "node_count": len(spec["nodes"]),
        "subcatchment_count": 0,
        "swmm_model": "/model.inp",
        "swmm_model_sha256": "0" * 64,
    }


def _write_bundle(
    tmp_path,
    project,
    depths,
    *,
    event_ids=EVENT_IDS,
    chunks=(1, 1, 2, 3),
    y=Y,
    x=X,
    crs=CRS,
    network=None,
    event_types=None,
):
    directory = tmp_path / "experiments" / "fast_track_eda" / "bundles" / project
    directory.mkdir(parents=True, exist_ok=True)
    families = tuple(depths)
    with netCDF4.Dataset(directory / "peak_depth.nc", "w") as target:
        target.crs = crs
        target.createDimension("family", len(families))
        target.createDimension("event", len(event_ids))
        target.createDimension("y", len(y))
        target.createDimension("x", len(x))
        target.createVariable("family", str, ("family",))[:] = np.asarray(families, dtype=object)
        target.createVariable("event", "i8", ("event",))[:] = np.arange(len(event_ids))
        target.createVariable("y", "f8", ("y",))[:] = np.asarray(y)
        target.createVariable("x", "f8", ("x",))[:] = np.asarray(x)
        variable = target.createVariable(
            "peak_depth", "f4", ("family", "event", "y", "x"), zlib=True, chunksizes=chunks
        )
        for index, family in enumerate(families):
            values = np.asarray(depths[family], dtype=np.float32)
            assert values.shape == (len(event_ids), len(y), len(x))
            variable[index] = values
    witnesses = [_witness(event_id) for event_id in event_ids]
    events = pd.DataFrame(
        {
            "event": np.arange(len(event_ids)),
            "event_id": list(event_ids),
            "year": [year for year, _ in witnesses],
            "event_type": "pluvial" if event_types is None else list(event_types),
            "event_start": [start for _, start in witnesses],
        }
    )
    events.to_csv(directory / "events.csv", index=False)
    manifest = {
        "datatree": str(tmp_path / project / "analysis_datatree.zarr"),
        "experiment": EXPERIMENTS[project],
        "driver_role": EXPERIMENT_ROLES[EXPERIMENTS[project]],
        "groups": {f"{family}/surface/summary": ["max_flood_depth"] for family in families},
        "grid": {"y": list(y), "x": list(x), "crs": crs},
        "event_ids": list(event_ids),
        "script_commit": "0" * 40,
        "nonfinite_counts": {family: 0 for family in families},
        "sha256": {},
    }
    manifest["sha256"]["peak_depth.nc"] = _digest(directory / "peak_depth.nc")
    manifest["sha256"]["events.csv"] = _digest(directory / "events.csv")
    if network is not None:
        manifest["network"] = _write_network(directory / "network.nc", network, event_ids)
        manifest["sha256"]["network.nc"] = _digest(directory / "network.nc")
    (directory / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    config_path = tmp_path / "projects" / f"{project}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "project": project,
                "datatree": str(tmp_path / project / "analysis_datatree.zarr"),
                "event_index": str(tmp_path / "obs_event_summaries.csv"),
                "expected_experiment": EXPERIMENTS[project],
                "expected_role": EXPERIMENT_ROLES[EXPERIMENTS[project]],
                "expected_families": list(families),
                "network_families": ["tritonswmm", "swmm_only"] if network is not None else [],
                "crs": crs,
                "swmm_model": str(tmp_path / "model.inp"),
                "coverage_years": list(EVENT_YEARS),
                "bundle_dir": f"experiments/fast_track_eda/bundles/{project}",
            }
        ),
        encoding="utf-8",
    )
    return load_config(config_path)


def _three(
    tmp_path,
    combined,
    coastal,
    pluvial,
    *,
    event_ids=EVENT_IDS,
    chunks=(1, 1, 2, 3),
    y=Y,
    x=X,
    networks=None,
    event_types=None,
):
    networks = networks or {}
    return (
        _write_bundle(
            tmp_path,
            "combined",
            combined,
            event_ids=event_ids,
            chunks=chunks,
            y=y,
            x=x,
            network=networks.get("combined"),
            event_types=event_types,
        ),
        _write_bundle(
            tmp_path,
            "coastal",
            coastal,
            event_ids=event_ids,
            chunks=chunks,
            y=y,
            x=x,
            network=networks.get("coastal"),
            event_types=event_types,
        ),
        _write_bundle(
            tmp_path,
            "pluvial",
            pluvial,
            event_ids=event_ids,
            chunks=chunks,
            y=y,
            x=x,
            network=networks.get("pluvial"),
            event_types=event_types,
        ),
    )


def _hazard(family, index, members, *, targets=(TARGET,), y=Y, x=X, event_ids=EVENT_IDS):
    shape = (len(targets), len(y), len(x))
    point = np.zeros(shape, dtype=np.float32)
    packed = np.packbits(np.asarray(members, dtype=bool), axis=-1)
    hazards = {
        ("combined", family): FamilyHazard(point, point.copy(), point.copy(), np.asarray(index, dtype=np.int64), packed)
    }
    grid = ProjectGrid(np.asarray(event_ids), EVENT_YEARS, np.asarray(x), np.asarray(y), CRS, "0" * 64)
    return HazardResult(tuple(targets), 0, 1, 0.9, {"combined": grid}, hazards, {})


def _all_members(n_events=3, y=Y, x=X):
    return np.ones((1, len(y), len(x), n_events), dtype=bool)


def _xyear(positions, y=Y, x=X):
    data = np.full((1, len(y), len(x)), -1, dtype=np.int64)
    for (row, column), position in positions.items():
        data[0, row, column] = position
    return data


def _whole_grid(hazard):
    """The study area of every landed expected value: every cell of the combined grid."""
    grid = hazard.projects["combined"]
    return np.ones((grid.y.size, grid.x.size), dtype=bool)


def _envelope(
    configs,
    hazard,
    network=None,
    statistics=(),
    *,
    sensitivity=SENSITIVITY,
    ci_targets=(TARGET,),
    study_area=None,
    **bands,
):
    combined, coastal, pluvial = configs
    return attribution_envelope(
        combined,
        coastal,
        pluvial,
        hazard,
        network,
        sensitivity=sensitivity,
        ci_targets=ci_targets,
        study_area=_whole_grid(hazard) if study_area is None else study_area,
        network_statistics=statistics,
        **bands,
    )


def _run(
    configs,
    hazard,
    *,
    sensitivity=SENSITIVITY,
    ci_targets=(TARGET,),
    network=None,
    statistics=(),
    budget=None,
    spread="iqr",
    study_area=None,
    **bands,
):
    combined, coastal, pluvial = configs
    study_area = _whole_grid(hazard) if study_area is None else study_area
    envelope = _envelope(
        configs,
        hazard,
        network,
        statistics,
        sensitivity=sensitivity,
        ci_targets=ci_targets,
        study_area=study_area,
        **bands,
    )
    return run_attribution(
        combined,
        coastal,
        pluvial,
        hazard,
        network,
        sensitivity=sensitivity,
        ci_targets=ci_targets,
        study_area=study_area,
        spread_statistic=spread,
        network_statistics=statistics,
        memory_budget_bytes=envelope.total if budget is None else budget,
        **bands,
    )


def _value(result, family, target=TARGET):
    return result.families[family, target]


def test_fractions_are_hand_workable():
    c = np.array([2.0, 4.0, 0.5], dtype=np.float32)
    p = np.array([1.0, 0.0, 2.0], dtype=np.float32)
    k = np.array([1.0, 4.0, 0.5], dtype=np.float32)
    pluvial, coastal, compound = fractions(c, p, k, threshold=THRESHOLD)
    np.testing.assert_allclose(pluvial, [0.5, 0.0, 4.0])
    np.testing.assert_allclose(coastal, [0.5, 1.0, 1.0])
    np.testing.assert_allclose(compound, [0.5, 0.0, -3.0])
    np.testing.assert_allclose(pluvial + coastal + compound, 1 + np.minimum(p, k) / c)


@pytest.mark.parametrize("threshold", [0, -1, np.nan])
def test_threshold_refused_naming_threshold(threshold):
    uniform = np.ones(2, dtype=np.float32)
    with pytest.raises(ValueError, match="threshold"):
        fractions(uniform, uniform, uniform, threshold=threshold)


def test_no_fraction_below_threshold_or_at_zero():
    c = np.array([0.05, 0, np.nan], dtype=np.float32)
    p = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    k = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    for plane in fractions(c, p, k, threshold=THRESHOLD):
        assert np.isnan(plane).all()
    for plane in network_fractions(c, p, k):
        assert np.isnan(plane[1])
    pluvial = network_fractions(np.array([0.05], np.float32), np.array([1.0], np.float32), np.array([1.0], np.float32))[
        0
    ]
    np.testing.assert_allclose(pluvial, [20.0])


def test_event_pairing_refused(tmp_path):
    uniform = {"triton_only": _planes({(0, 0): [2.0, 2.0, 2.0]})}
    hazard = _hazard("triton_only", _xyear({}), _all_members())
    configs = _three(tmp_path / "ids", uniform, uniform, uniform)
    _write_bundle(tmp_path / "ids", "coastal", uniform, event_ids=("E0", "E1", "E9"))
    configs = (configs[0], load_config(tmp_path / "ids" / "projects" / "coastal.yaml"), configs[2])
    with pytest.raises(ValueError, match="event_id sets differ"):
        _run(configs, hazard)
    configs = (
        _write_bundle(tmp_path / "grid", "combined", uniform),
        _write_bundle(tmp_path / "grid", "coastal", uniform, y=(207.0, 205.0)),
        _write_bundle(tmp_path / "grid", "pluvial", uniform),
    )
    with pytest.raises(ValueError, match="grid or CRS differs"):
        _run(configs, hazard)
    configs = _three(tmp_path / "crs", uniform, uniform, uniform)
    _write_bundle(tmp_path / "crs", "pluvial", uniform, crs="EPSG:3857")
    configs = (configs[0], configs[1], load_config(tmp_path / "crs" / "projects" / "pluvial.yaml"))
    with pytest.raises(ValueError, match="grid or CRS differs"):
        _run(configs, hazard)


def test_events_join_by_id_not_position(tmp_path):
    combined = {"triton_only": _planes({(0, 0): [4.0, 2.0]}, n_events=2)}
    coastal = {"triton_only": _planes({(0, 0): [1.0, 2.0]}, n_events=2)}
    pluvial = {"triton_only": _planes({(0, 0): [1.0, 1.0]}, n_events=2)}
    configs = (
        _write_bundle(tmp_path, "combined", combined, event_ids=("E0", "E1")),
        _write_bundle(tmp_path, "coastal", coastal, event_ids=("E1", "E0")),
        _write_bundle(tmp_path, "pluvial", pluvial, event_ids=("E0", "E1")),
    )
    hazard = _hazard("triton_only", _xyear({(0, 0): 0}), _all_members(n_events=2), event_ids=("E0", "E1"))
    family = _value(_run(configs, hazard), "triton_only")
    np.testing.assert_allclose(family.point[:, 0, 0], [0.25, 0.5, 0.5], atol=1e-6)


def test_point_differs_from_ci_distribution(tmp_path):
    combined = {"triton_only": _planes({(0, 0): [2.0, 4.0, 8.0]})}
    coastal = {"triton_only": _planes({(0, 0): [1.0, 1.0, 6.0]})}
    pluvial = {"triton_only": _planes({(0, 0): [1.0, 3.0, 2.0]})}
    configs = _three(tmp_path, combined, coastal, pluvial)
    members = np.zeros((1, 2, 3, 3), dtype=bool)
    members[0, 0, 0, 0:2] = True
    hazard = _hazard("triton_only", _xyear({(0, 0): 2}), members)
    family = _value(_run(configs, hazard), "triton_only")
    np.testing.assert_allclose(family.median[:, 0, 0], [0.625, 0.375, 0.375], atol=1e-6)
    np.testing.assert_allclose(family.point[:, 0, 0], [0.25, 0.75, 0.25], atol=1e-6)
    assert family.eligible[0, 0] == 2


def test_single_driver_nonfinite_excludes_cell_only(tmp_path):
    combined = {"triton_only": _planes({(0, 0): [2.0, 2.0, 2.0], (0, 1): [2.0, 2.0, 2.0]})}
    coastal = {"triton_only": _planes({(0, 0): [1.0, 1.0, 1.0], (0, 1): [np.nan, np.nan, np.nan]})}
    pluvial = {"triton_only": _planes({(0, 0): [1.0, 1.0, 1.0], (0, 1): [1.0, 1.0, 1.0]})}
    configs = _three(tmp_path, combined, coastal, pluvial)
    hazard = _hazard("triton_only", _xyear({(0, 0): 0}), _all_members())
    result = _run(configs, hazard)
    family = _value(result, "triton_only")
    assert not result.domains["triton_only"][0, 1]
    assert np.isnan(family.median[:, 0, 1]).all()
    assert family.any_map[0, 1] == attribution._OUTSIDE_DOMAIN
    assert family.driver_map[0, 1] == attribution._DRIVER_OUTSIDE_DOMAIN
    assert family.eligible[0, 1] == 0
    assert np.isfinite(family.median[:, 0, 0]).all()
    assert hazard.families["combined", "triton_only"].event_index[0].shape == (2, 3)


def test_denominator_and_unclassified_cell(tmp_path):
    combined = {"triton_only": _planes({(0, 0): [1.0, 1.0, 1.0], (0, 1): [1.0, 1.0, 1.0], (1, 1): [0.05, 0.05, 0.05]})}
    coastal = {"triton_only": _planes({(0, 0): [0.1, 0.1, 0.1], (0, 1): [0.1, 1.0, 1.0], (1, 1): [0.0, 0.0, 0.0]})}
    pluvial = {"triton_only": _planes({(0, 0): [0.6, 0.5, 0.5], (0, 1): [0.6, 1.0, 1.0], (1, 1): [0.0, 0.0, 0.0]})}
    configs = _three(tmp_path, combined, coastal, pluvial)
    members = np.zeros((1, 2, 3, 3), dtype=bool)
    members[0, 0, 0, 0] = True
    members[0, 0, 1, :] = True
    hazard = _hazard("triton_only", _xyear({(0, 0): 0, (0, 1): 0, (1, 1): 0}), members)
    family = _value(_run(configs, hazard), "triton_only")
    assert family.eligible[0, 0] == 1
    assert family.eligible[0, 1] == 3
    assert family.any_map[0, 0] == attribution._MARKED
    assert family.share_map[0, 0] == attribution._MARKED
    assert family.any_map[0, 1] == attribution._MARKED
    assert family.share_map[0, 1] == attribution._NOT_MARKED
    assert family.eligible[1, 1] == 0
    assert family.any_map[1, 1] == attribution._UNCLASSIFIED
    assert family.driver_map[1, 1] == attribution._DRIVER_UNCLASSIFIED
    assert np.isnan(family.median[:, 1, 1]).all()


def test_driver_classes_at_seven_tenths(tmp_path):
    combined = {"triton_only": _planes({})}
    pluvial = {"triton_only": _planes({})}
    coastal = {"triton_only": _planes({})}
    pairs = {(0, 0): (0.9, 0.1), (0, 1): (0.1, 0.9), (0, 2): (0.8, 0.8), (1, 0): (0.6, 0.6)}
    for (y, x), (p, k) in pairs.items():
        combined["triton_only"][:, y, x] = 1.0
        pluvial["triton_only"][:, y, x] = p
        coastal["triton_only"][:, y, x] = k
    configs = _three(tmp_path, combined, coastal, pluvial)
    hazard = _hazard("triton_only", _xyear(dict.fromkeys(pairs, 0)), _all_members())
    family = _value(_run(configs, hazard), "triton_only")
    assert family.driver_map[0, 0] == attribution._PLUVIAL_ONLY
    assert family.driver_map[0, 1] == attribution._COASTAL_ONLY
    assert family.driver_map[0, 2] == attribution._BOTH
    assert family.driver_map[1, 0] == attribution._NEITHER


def _one_cell(tmp_path, events, *, ids=None, event_types=None):
    """Three bundles holding one flooded cell whose events are (combined, pluvial, coastal) depths."""
    ids = ids or tuple(f"E{index}" for index in range(len(events)))
    columns = [list(column) for column in zip(*events, strict=True)]
    combined, pluvial, coastal = ({"triton_only": _planes({(0, 0): column}, n_events=len(ids))} for column in columns)
    return _three(tmp_path, combined, coastal, pluvial, event_ids=ids, event_types=event_types), ids


def test_negative_compound_counts_exact_and_cutoff(tmp_path):
    combined = {"triton_only": _planes({(0, 0): [2.0, 1.0], (0, 1): [1.0, 1.0]}, n_events=2)}
    coastal = {"triton_only": _planes({(0, 0): [2.0, 1.0], (0, 1): [1.0, 1.0]}, n_events=2)}
    pluvial = {"triton_only": _planes({(0, 0): [3.0, 1.0], (0, 1): [1.5, 1.0]}, n_events=2)}
    configs = _three(tmp_path, combined, coastal, pluvial, event_ids=("E0", "E1"))
    members = np.ones((1, 2, 3, 2), dtype=bool)
    hazard = _hazard("triton_only", _xyear({(0, 0): 1}), members, event_ids=("E0", "E1"))
    result = _run(configs, hazard)
    table = result.negative_compound
    assert table["group"].tolist() == ["all"]
    row = table.iloc[0]
    assert (row["cells"], row["cell_events"], row["distinct_events"]) == (2, 2, 1)
    assert (row["cells_cutoff"], row["cell_events_cutoff"], row["distinct_events_cutoff"]) == (1, 1, 1)
    negative = result.negative["triton_only"]
    assert negative.cutoffs == (0.0, 0.1, 0.5, 0.9)
    assert negative.counts[:, 0, 0].tolist() == [1, 1, 1, 1]
    assert negative.counts[:, 0, 1].tolist() == [1, 1, 0, 0]
    assert negative.distinct_events.tolist() == [1, 1, 1, 1]


def test_negative_compound_deficit_counts_at_each_cutoff_and_fills_the_histograms(tmp_path):
    configs, ids = _one_cell(tmp_path, [(1.0, 1.015, 0.5), (1.0, 0.92, 0.5)])
    hazard = _hazard("triton_only", _xyear({}), _all_members(n_events=2), event_ids=ids)
    result = _run(configs, hazard, sensitivity=T21)
    negative = result.negative["triton_only"]
    assert negative.cutoffs == (0.0, 0.001, 0.01, 0.03)
    assert negative.counts[:, 0, 0].tolist() == [1, 1, 1, 0]  # the deficit 0.015 m passes 0.01 and not 0.03
    row = result.negative_compound.iloc[0]
    assert (row["cells"], row["cells_cutoff"], row["distinct_events"], row["distinct_events_cutoff"]) == (1, 1, 1, 1)
    assert negative.deficit_histogram.sum() == 1
    assert np.flatnonzero(negative.deficit_histogram)[0] >= 190
    assert negative.joint_histogram.sum() == 2
    assert negative.joint_histogram[40, 40] == 1  # C = 1.0 against max(P, K) = 1.015 on 200 bins over 0 to 5 m
    assert negative.joint_histogram[40, 36] == 1  # C = 1.0 against max(P, K) = 0.92
    assert negative.deficit_histogram.dtype == np.int64


def test_negative_compound_histograms_put_out_of_range_values_in_the_end_bins(tmp_path):
    configs, ids = _one_cell(tmp_path, [(0.5, 2.0, 0.1), (9.0, 1.0, 0.1)])
    hazard = _hazard("triton_only", _xyear({}), _all_members(n_events=2), event_ids=ids)
    negative = _run(configs, hazard, sensitivity=T21).negative["triton_only"]
    assert negative.deficit_histogram[0] == 1  # C - max(P, K) = -1.5 m is below -1 m
    assert negative.joint_histogram[20, 80] == 1  # C = 0.5 m and max(P, K) = 2 m on bins of 0.025 m
    assert negative.joint_histogram[199, 40] == 1  # C = 9 m is above 5 m


def test_every_t_scenario_recomputes_eligibility(tmp_path):
    configs, ids = _one_cell(tmp_path, [(0.02, 0.016, 0.01), (0.08, 0.08, 0.01)])
    hazard = _hazard("triton_only", _xyear({(0, 0): 0}), _all_members(n_events=2), event_ids=ids)
    family = _value(_run(configs, hazard, sensitivity=T21), "triton_only")
    variants = family.variants
    assert family.eligible[0, 0] == 2
    assert family.any_map[0, 0] == attribution._MARKED  # compound fractions (0.2, 0): one hit
    assert family.share_map[0, 0] == attribution._MARKED  # 1 of 2 at the base share 0.25
    assert variants["share_map|compound_share=0.5"][0, 0] == attribution._MARKED
    assert variants["eligible|flooding_threshold_m=0.03"][0, 0] == 1
    assert variants["any_map|flooding_threshold_m=0.03"][0, 0] == attribution._NOT_MARKED
    assert variants["share_map|flooding_threshold_m=0.03"][0, 0] == attribution._NOT_MARKED  # 0 of 1
    assert variants["eligible|flooding_threshold_m=0.1"][0, 0] == 0
    assert variants["any_map|flooding_threshold_m=0.1"][0, 0] == attribution._UNCLASSIFIED
    assert variants["driver_map|flooding_threshold_m=0.1"][0, 0] == attribution._DRIVER_UNCLASSIFIED
    np.testing.assert_array_equal(variants["share_map"], family.share_map)


def test_a_cell_below_the_threshold_at_the_x_year_depth_has_no_value_in_every_return_period_product(tmp_path):
    # Both cells hold the same three events, all CI members and eligible at the flooding thresholds below 2.0 m;
    # cell (0, 0) has the 0.005 m event E0 as its X-year event (below the 0.01 m base), cell (0, 1) the 2.0 m E1.
    events = {(0, 0): [0.005, 2.0, 1.0], (0, 1): [0.005, 2.0, 1.0]}
    combined = {"triton_only": _planes(events)}
    pluvial = {"triton_only": _planes({cell: [0.003, 1.5, 0.5] for cell in events})}
    coastal = {"triton_only": _planes({cell: [0.002, 0.1, 0.5] for cell in events})}
    configs = _three(tmp_path, combined, coastal, pluvial)
    hazard = _hazard("triton_only", _xyear({(0, 0): 0, (0, 1): 1}), _all_members())
    family = _value(_run(configs, hazard, sensitivity=T21), "triton_only")
    below, shown = (0, 0), (0, 1)
    assert np.isnan(family.median[(slice(None), *below)]).all() and np.isnan(family.spread[(slice(None), *below)]).all()
    assert np.isfinite(family.median[(slice(None), *shown)]).all()
    assert family.eligible[below] == 0 and family.eligible[shown] == 2
    for name, array in family.variants.items():
        kind = name.split("|")[0]
        if kind.startswith(("eligible", "exceedance")):
            assert array[below] == 0, name
        elif kind == "driver_map":
            assert array[below] == attribution._DRIVER_UNCLASSIFIED, name
        else:
            assert array[below] == attribution._UNCLASSIFIED, name
    assert family.variants["eligible|flooding_threshold_m=0.03"][shown] == 2
    assert family.exceedance[below] == attribution._BELOW_THRESHOLD
    assert family.dominance[below] == attribution._BELOW_THRESHOLD
    assert np.isnan(family.point[(slice(None), *below)]).all()
    for name, product in family.populations.items():
        assert product.count[below] == 0, name
        assert np.isnan(product.fractions[(slice(None), *below)]).all(), name
        assert (product.classes[(slice(None), *below)] == attribution._POPULATION_NO_FLOOD).all(), name
        assert product.dominance_share[below] == attribution._CLASS_NO_FLOOD, name
        assert product.count[shown] > 0 and np.isfinite(product.fractions[(slice(None), *shown)]).all(), name


def test_exceedance_classes_are_exclusive_and_the_point_map_uses_the_same_codes(tmp_path):
    # (C, P, K) at t = 0.01: both below, neither below, coastal only below, pluvial only below.
    cells = {
        (0, 0): (0.04, 0.005, 0.005),
        (0, 1): (0.04, 0.03, 0.03),
        (0, 2): (0.04, 0.03, 0.005),
        (1, 0): (0.04, 0.005, 0.03),
    }
    combined = {"triton_only": _planes({cell: [c] for cell, (c, _, _) in cells.items()}, n_events=1)}
    pluvial = {"triton_only": _planes({cell: [p] for cell, (_, p, _) in cells.items()}, n_events=1)}
    coastal = {"triton_only": _planes({cell: [k] for cell, (_, _, k) in cells.items()}, n_events=1)}
    configs = _three(tmp_path, combined, coastal, pluvial, event_ids=("E0",))
    hazard = _hazard("triton_only", _xyear(dict.fromkeys(cells, 0)), _all_members(n_events=1), event_ids=("E0",))
    family = _value(_run(configs, hazard, sensitivity=T21), "triton_only")
    expected = {(0, 0): "both", (0, 1): "neither", (0, 2): "coastal_only", (1, 0): "pluvial_only"}
    for (y, x), winner in expected.items():
        for name in attribution.EXCEEDANCE_CLASSES:
            count = family.variants[f"exceedance_{name}|flooding_threshold_m=0.01"][y, x]
            assert count == (name == winner), (y, x, name)
        assert family.exceedance[y, x] == attribution.EXCEEDANCE_CLASSES.index(winner)
    assert family.exceedance[1, 1] == attribution._BELOW_THRESHOLD
    # At t = 0.1 the combined depth 0.04 m is below t, so no class counts.
    for name in attribution.EXCEEDANCE_CLASSES:
        assert not family.variants[f"exceedance_{name}|flooding_threshold_m=0.1"].any()


def test_dominance_classes_ties_and_a_negative_compound_never_win(tmp_path):
    cells = {
        (0, 0): (1.0, 0.5, 0.5),  # all three fractions 0.5: a tie
        (0, 1): (1.0, 2.0, 1.0),  # P/C = 2, K/C = 1, compound -1: pluvial, never compound
        (0, 2): (1.0, 0.3, 0.4),  # compound 0.6 wins
        (1, 0): (1.0, 1.5, 1.5),  # P/C = K/C = 1.5 beside compound -0.5: tie
        (1, 1): (1.0, 0.2, 0.9),  # K/C = 0.9 wins
        (1, 2): (0.005, 0.001, 0.001),  # combined depth below t
    }
    combined = {"triton_only": _planes({cell: [c] for cell, (c, _, _) in cells.items()}, n_events=1)}
    pluvial = {"triton_only": _planes({cell: [p] for cell, (_, p, _) in cells.items()}, n_events=1)}
    coastal = {"triton_only": _planes({cell: [k] for cell, (_, _, k) in cells.items()}, n_events=1)}
    configs = _three(tmp_path, combined, coastal, pluvial, event_ids=("E0",))
    hazard = _hazard("triton_only", _xyear(dict.fromkeys(cells, 0)), _all_members(n_events=1), event_ids=("E0",))
    dominance = _value(_run(configs, hazard, sensitivity=T21), "triton_only").dominance
    assert dominance.tolist() == [
        [attribution._TIE, attribution._PLUVIAL_DOMINANT, attribution._COMPOUND_DOMINANT],
        [attribution._TIE, attribution._COASTAL_DOMINANT, attribution._BELOW_THRESHOLD],
    ]


def test_ci_products_exist_only_at_ci_targets(tmp_path):
    configs, ids = _one_cell(tmp_path, [(2.0, 1.0, 1.0)])
    targets = (1.0, 10.0)
    index = np.zeros((2, 2, 3), dtype=np.int64)
    hazard = _hazard("triton_only", index, np.ones((2, 2, 3, 1), dtype=bool), targets=targets, event_ids=ids)
    result = _run(configs, hazard, ci_targets=(10.0,))
    short, long = result.families["triton_only", 1.0], result.families["triton_only", 10.0]
    assert short.median is None and short.eligible is None and short.variants == {}
    assert short.point.shape == (3, 2, 3)
    assert np.isfinite(short.point[:, 0, 0]).all()
    assert long.median.shape == (3, 2, 3)
    assert long.eligible[0, 0] == 1
    assert set(long.variants) == {array.name for array in variant_arrays(SENSITIVITY, 1)}
    assert result.ci_targets == (10.0,)
    with pytest.raises(ValueError, match="ci_targets.*not hazard targets"):
        _run(configs, hazard, ci_targets=(5.0,))


def test_variant_arrays_follow_table_t27():
    def split(n_events):
        arrays = variant_arrays(T21, n_events)
        maps = [array for array in arrays if array.kind.endswith("_map")]
        counts = [array for array in arrays if array.kind in ("eligible", "exceedance")]
        return arrays, maps, counts

    arrays, maps, counts = split(71)
    per_map = {kind: sum(array.kind == kind for array in maps) for kind in ("any_map", "share_map", "driver_map")}
    assert per_map == {"any_map": 5, "share_map": 7, "driver_map": 7}
    assert (len(maps), len(counts)) == (19, 3 + 4 * 3)
    assert {array.dtype for array in maps} == {np.dtype(np.uint8)}
    assert {array.dtype for array in counts} == {np.dtype(np.uint8)}
    assert {array.dtype for array in split(256)[2]} == {np.dtype(np.uint16)}
    assert len({array.name for array in arrays}) == len(arrays) == len(maps) + len(counts)


@pytest.mark.parametrize(("n_events", "dtype"), [(71, np.uint8), (256, np.uint16)])
def test_eligible_count_dtype(tmp_path, n_events, dtype):
    ids = tuple(f"E{index}" for index in range(n_events))
    planes = _planes({(0, 0): [2.0] * n_events}, n_events=n_events)
    resolved = {"triton_only": planes}
    configs = _three(tmp_path, resolved, resolved, resolved, event_ids=ids)
    hazard = _hazard("triton_only", _xyear({}), _all_members(n_events=n_events), event_ids=ids)
    result = _run(configs, hazard)
    assert _value(result, "triton_only").eligible.dtype == dtype


def test_preflight_refuses_before_any_read(tmp_path, monkeypatch):
    uniform = {"triton_only": _planes({(0, 0): [2.0, 2.0, 2.0]})}
    configs = _three(tmp_path, uniform, uniform, uniform)
    hazard = _hazard("triton_only", _xyear({}), _all_members())
    envelope = _envelope(configs, hazard)
    reads = []
    original = netCDF4.Variable.__getitem__

    def record(self, key):
        reads.append(key)
        return original(self, key)

    monkeypatch.setattr(netCDF4.Variable, "__getitem__", record)
    with pytest.raises(VenueDecisionRequired) as raised:
        _run(configs, hazard, budget=envelope.total - 1)
    assert raised.value.envelope.total == envelope.total
    assert reads == []
    _run(configs, hazard, budget=envelope.total)
    assert reads


def _hand_envelope(configs, hazard, *, cells, n_events, window, ci=1, cutoffs=4, event_types=1):
    """The T8 terms of a one-family, one-target run counted from its dimensions."""
    count_bytes = np.min_scalar_type(n_events).itemsize
    variants = 19 + 15 * count_bytes
    caches = 0
    for config in configs:
        with netCDF4.Dataset(config.bundle_dir / "peak_depth.nc") as source:
            caches += int(source["peak_depth"].get_var_chunk_cache()[0])
    grid, family = hazard.projects["combined"], hazard.families["combined", "triton_only"]
    resident = sum(
        array.nbytes
        for array in (
            grid.event_ids,
            grid.x,
            grid.y,
            family.point,
            family.lower,
            family.upper,
            family.event_index,
            family.ci_mask,
        )
    )
    reader = caches + 3 * (window * 4) + window * 4
    retained = (
        cells * (1 * 12 + ci * 24)  # point fractions and the CI median and spread
        + cells  # domain mask
        + variants * ci * cells  # sensitivity CI maps
        + 2 * 1 * cells  # point exceedance and dominance classes
        + cutoffs * cells * count_bytes  # negative-compound count maps
        + 2 * cells * count_bytes  # negative-compound deeper-run count maps (DR-57)
        + 200 * 8
        + 200 * 200 * 8  # negative-compound histograms
        + 1 * event_types * 4 * 8  # event-type counts (DR-57)
        + (12 + 3 + 1 + count_bytes) * 3 * ci * cells  # multi-event population products (DR-55)
    )
    scratch = (
        window * n_events * (12 + 12 + 4 + 1 + ci)
        + cutoffs * n_events
        + variants * ci * window
        + (12 + 3 + 1 + count_bytes) * 3 * ci * window  # multi-event tile scratch (DR-55)
        + 2 * window * n_events
        + 3 * window * 8
    )
    return resident + reader, retained, scratch


def test_t8_price_matches_independent_formula(tmp_path):
    uniform = {"triton_only": _planes({(0, 0): [2.0, 2.0, 2.0]})}
    configs = _three(tmp_path, uniform, uniform, uniform)
    hazard = _hazard("triton_only", _xyear({}), _all_members())
    envelope = _envelope(configs, hazard)
    resident, retained, scratch = _hand_envelope(configs, hazard, cells=6, n_events=3, window=6)
    assert envelope.resident_inputs == resident
    assert envelope.retained_outputs == retained
    assert envelope.tile_scratch == scratch
    assert envelope.total == resident + retained + scratch
    with pytest.raises(VenueDecisionRequired):
        _run(configs, hazard, budget=envelope.total - 1)
    _run(configs, hazard, budget=envelope.total)


def test_price_counts_the_fifteen_count_maps_at_their_own_itemsize(tmp_path):
    ids = tuple(f"E{index}" for index in range(256))
    uniform = {"triton_only": _planes({(0, 0): [2.0] * 256}, n_events=256)}
    configs = _three(tmp_path, uniform, uniform, uniform, event_ids=ids)
    hazard = _hazard("triton_only", _xyear({}), _all_members(n_events=256), event_ids=ids)
    resident, retained, scratch = _hand_envelope(configs, hazard, cells=6, n_events=256, window=6)
    price = resident + retained + scratch
    assert _envelope(configs, hazard).total == price
    # Counting the 15 count maps at one byte, as iteration 31 did, drops 15 bytes per cell from the retained
    # maps and again from the tile scratch.
    undercount = price - 15 * 6 - 15 * 6
    with pytest.raises(VenueDecisionRequired):
        _run(configs, hazard, budget=undercount)
    assert _value(_run(configs, hazard, budget=price), "triton_only").eligible.dtype == np.uint16


def test_allocated_arrays_equal_the_priced_terms(tmp_path):
    uniform = {"triton_only": _planes({(0, 0): [2.0, 2.0, 2.0]})}
    configs = _three(tmp_path, uniform, uniform, uniform)
    hazard = _hazard("triton_only", _xyear({}), _all_members())
    layout = attribution._layout(
        *configs,
        hazard,
        None,
        sensitivity=SENSITIVITY,
        ci_targets=(TARGET,),
        study_area=_whole_grid(hazard),
        network_statistics=(),
    )
    terms = attribution._terms(layout)
    with attribution._attribute(layout, configs, hazard, spread_statistic="iqr") as run:
        state = run.states["triton_only"]
        buffers = run.buffers
        assert terms["retained reductions"] == state.point.nbytes + state.median.nbytes + state.spread.nbytes
        assert terms["domain masks"] == state.domain.nbytes
        assert terms["sensitivity CI maps"] == sum(array.nbytes for array in state.variants.values())
        assert terms["point exceedance and dominance classes"] == state.exceedance.nbytes + state.dominance.nbytes
        assert terms["negative-compound count maps"] == state.negative_counts.nbytes
        assert terms["negative-compound histograms"] == state.deficit_histogram.nbytes + state.joint_histogram.nbytes
        assert terms["negative-compound deeper-run count maps"] == state.deeper_counts.nbytes
        assert terms["event-type counts"] == state.event_type_counts.nbytes
        assert terms["multi-event population products"] == sum(array.nbytes for array in state.populations.values())
        tile = (
            buffers.combined.nbytes
            + buffers.pluvial.nbytes
            + buffers.coastal.nbytes
            + sum(plane.nbytes for plane in buffers.fractions)
            + buffers.work.nbytes
            + buffers.eligible.nbytes
            + buffers.members.nbytes
            + state.negative_events.nbytes
        )
        assert terms["tile working set"] == tile
        assert terms["variant tile scratch"] == sum(array.nbytes for array in run.scratch["triton_only"].values())
        assert terms["multi-event tile scratch"] == (
            sum(array.nbytes for array in run.population_scratch["triton_only"].values())
            + buffers.alternatives.nbytes
            + buffers.sums.nbytes
        )


def test_tiles_follow_chunk_windows(tmp_path):
    assert attribution._tiles(3, 5, (2, 2)) == (
        (0, 0, 2, 2),
        (0, 2, 2, 2),
        (0, 4, 2, 1),
        (2, 0, 1, 2),
        (2, 2, 1, 2),
        (2, 4, 1, 1),
    )
    grid_y = (207.0, 206.0, 205.0)
    grid_x = (100.0, 101.0, 102.0, 103.0, 104.0)
    planes = np.full((3, 3, 5), 2.0, dtype=np.float32)
    depths = {"triton_only": planes}
    configs = _three(tmp_path, depths, depths, depths, chunks=(1, 1, 2, 2), y=grid_y, x=grid_x)
    hazard = _hazard(
        "triton_only",
        _xyear(dict.fromkeys(itertools.product(range(3), range(5)), 0), y=grid_y, x=grid_x),
        _all_members(y=grid_y, x=grid_x),
    )
    result = _run(configs, hazard)
    assert np.isfinite(_value(result, "triton_only").median).all()
    other = (
        _write_bundle(tmp_path / "second", "combined", depths, chunks=(1, 1, 2, 2), y=grid_y, x=grid_x),
        _write_bundle(tmp_path / "second", "coastal", depths, chunks=(1, 1, 1, 5), y=grid_y, x=grid_x),
        _write_bundle(tmp_path / "second", "pluvial", depths, chunks=(1, 1, 2, 2), y=grid_y, x=grid_x),
    )
    with pytest.raises(ValueError, match="chunk window"):
        _run(other, hazard)


def test_read_path_planes_and_counts(tmp_path, monkeypatch):
    grid_y = (207.0, 206.0, 205.0)
    grid_x = (100.0, 101.0, 102.0, 103.0, 104.0)
    planes = np.full((2, 3, 5), 2.0, dtype=np.float32)
    planes[0, 0, 0] = np.nan
    depths = {"triton_only": planes}
    configs = _three(tmp_path, depths, depths, depths, event_ids=("E0", "E1"), chunks=(1, 1, 2, 2), y=grid_y, x=grid_x)
    hazard = _hazard(
        "triton_only",
        _xyear({}, y=grid_y, x=grid_x),
        np.ones((1, 3, 5, 2), dtype=bool),
        event_ids=("E0", "E1"),
        y=grid_y,
        x=grid_x,
    )
    recorded = []
    original = netCDF4.Variable.__getitem__

    def record(self, key):
        value = original(self, key)
        if getattr(self, "name", "") == "peak_depth" and isinstance(key, tuple) and len(key) == 4:
            recorded.append(np.array(value, copy=True))
        return value

    monkeypatch.setattr(netCDF4.Variable, "__getitem__", record)
    _run(configs, hazard)
    windows = {(2, 2), (2, 1), (1, 2), (1, 1)}
    assert all(plane.shape in windows for plane in recorded)
    assert len(recorded) == 6 * 3 * 2
    with load_bundle(configs[0]) as bundle:
        expected = np.asarray(bundle.peak_depth[0, 0, 0:2, 0:2].values)
    np.testing.assert_array_equal(recorded[0], expected)
    assert np.isnan(recorded[0]).any()


def test_tile_peak_within_working_set(tmp_path):
    ny = nx = 36
    n_events = 12
    ids = tuple(f"E{index}" for index in range(n_events))
    grid_y = tuple(207.0 - index for index in range(ny))
    grid_x = tuple(100.0 + index for index in range(nx))
    planes = np.full((n_events, ny, nx), 2.0, dtype=np.float32)
    depths = {"triton_only": planes}
    configs = _three(tmp_path, depths, depths, depths, event_ids=ids, chunks=(1, 1, 32, 32), y=grid_y, x=grid_x)
    hazard = _hazard(
        "triton_only",
        _xyear({}, y=grid_y, x=grid_x),
        np.ones((1, ny, nx, n_events), dtype=bool),
        event_ids=ids,
        y=grid_y,
        x=grid_x,
    )
    layout = attribution._layout(
        *configs,
        hazard,
        None,
        sensitivity=SENSITIVITY,
        ci_targets=(TARGET,),
        study_area=_whole_grid(hazard),
        network_statistics=(),
    )
    working = attribution._price(layout).tile_scratch
    with attribution._attribute(layout, configs, hazard, spread_statistic="iqr") as run:

        def peak_of(tile):
            tracemalloc.start()
            try:
                before, _ = tracemalloc.get_traced_memory()
                run.fill_tile("triton_only", *tile)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            return peak - before

        assert peak_of((0, 0, 32, 32)) <= working
        assert peak_of((32, 32, 4, 4)) <= working


def _network_spec(nodes=("A", "B"), links=("L1", "L2"), values=None, coupling=None, event_ids=("E0", "E1")):
    if values is None:
        values = {("tritonswmm", "swmm_node"): {"max_depth": np.ones((len(event_ids), len(nodes)))}}
    if coupling is None:
        coupling = {"node_ids": list(nodes), "flags": np.ones(len(nodes), dtype=np.int8)}
    return {"nodes": nodes, "links": links, "values": values, "coupling": coupling}


def test_required_network_keys_follow_the_manifests(tmp_path):
    depth = {"triton_only": _planes({})}
    both = {
        ("tritonswmm", "swmm_link"): {"max_flow": np.ones((3, 2)), "max_velocity": np.ones((3, 2))},
        ("tritonswmm", "swmm_node"): {"max_depth": np.ones((3, 2))},
        ("swmm_only", "swmm_link"): {"max_flow": np.ones((3, 2)), "max_velocity": np.ones((3, 2))},
        ("swmm_only", "swmm_node"): {"max_depth": np.ones((3, 2))},
    }
    short = {
        ("tritonswmm", "swmm_link"): {"max_flow": np.ones((3, 2))},
        ("tritonswmm", "swmm_node"): {"max_depth": np.ones((3, 2))},
        ("swmm_only", "swmm_link"): {"max_flow": np.ones((3, 2))},
        ("swmm_only", "swmm_node"): {"max_depth": np.ones((3, 2))},
    }
    configs = _three(
        tmp_path,
        depth,
        depth,
        depth,
        networks={
            "combined": _network_spec(values=both),
            "coastal": _network_spec(values=both),
            "pluvial": _network_spec(values=short),
        },
    )
    manifests = [json.loads((config.bundle_dir / "MANIFEST.json").read_text()) for config in configs]
    keys = required_network_keys(
        manifests,
        (("link", "max_flow"), ("link", "max_velocity"), ("link", "flow_last")),
        (TARGET,),
    )
    assert keys == (
        ("tritonswmm", Statistic("link", "max_flow"), TARGET),
        ("swmm_only", Statistic("link", "max_flow"), TARGET),
    )


def _network_result(entries, project="combined", event_ids=EVENT_IDS):
    result = NetworkResult((TARGET,))
    result.projects[project] = NetworkProject(
        np.asarray(event_ids), EVENT_YEARS, ("tritonswmm", "swmm_only"), xr.Dataset(), None
    )
    for (family, statistic), index in entries.items():
        index = np.asarray(index)
        zeros = np.zeros((1, index.size), dtype=np.float32)
        result.frequency[project, family, statistic] = FamilyHazard(
            zeros,
            zeros.copy(),
            zeros.copy(),
            index.reshape(1, -1),
            np.zeros((1, index.size, 0), np.uint8),
        )
    return result


def test_network_joins_permuted_events_and_elements(tmp_path):
    depth = {"triton_only": _planes({}, n_events=2)}
    combined_values = {("tritonswmm", "swmm_node"): {"max_depth": np.array([[4.0, 9.0], [9.0, 2.0]])}}
    coastal_values = {("tritonswmm", "swmm_node"): {"max_depth": np.array([[1.0, 9.0], [9.0, 2.0]])}}
    pluvial_values = {("tritonswmm", "swmm_node"): {"max_depth": np.array([[1.0, 9.0], [9.0, 1.0]])}}
    configs = (
        _write_bundle(
            tmp_path,
            "combined",
            depth,
            event_ids=("E0", "E1"),
            network=_network_spec(nodes=("A", "B"), values=combined_values),
        ),
        _write_bundle(
            tmp_path,
            "coastal",
            depth,
            event_ids=("E1", "E0"),
            network=_network_spec(
                nodes=("B", "A"),
                values=coastal_values,
                coupling={"node_ids": ["A", "B"], "flags": np.zeros(2, np.int8)},
            ),
        ),
        _write_bundle(
            tmp_path,
            "pluvial",
            depth,
            event_ids=("E0", "E1"),
            network=_network_spec(nodes=("A", "B"), values=pluvial_values),
        ),
    )
    statistic = Statistic("node", "max_depth")
    network = _network_result({("tritonswmm", statistic): [0, 1]})
    hazard = _hazard("triton_only", _xyear({}), np.ones((1, 2, 3, 2), dtype=bool), event_ids=("E0", "E1"))
    result = _run(configs, hazard, network=network, statistics=(("node", "max_depth"),))
    joined = result.network["tritonswmm", statistic, TARGET]
    np.testing.assert_allclose(joined.fractions[:, 0], [0.25, 0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(joined.fractions[:, 1], [0.5, 0.5, 0.5], atol=1e-6)
    assert joined.reasons.tolist() == [0, 0]


def test_exchange_key_aligns_each_bundles_own_coupling(tmp_path):
    depth = {"triton_only": _planes({}, n_events=2)}
    exchange = "coupling_exchange_peak_to_surface"
    combined_values = {("tritonswmm", "swmm_node"): {exchange: np.full((2, 2), 2.0)}}
    coastal_values = {("tritonswmm", "swmm_node"): {exchange: np.full((2, 2), 0.5)}}
    pluvial_values = {("tritonswmm", "swmm_node"): {exchange: np.ones((2, 2))}}
    configs = (
        _write_bundle(
            tmp_path,
            "combined",
            depth,
            event_ids=("E0", "E1"),
            network=_network_spec(
                nodes=("A", "B"),
                values=combined_values,
                coupling={"node_ids": ["A", "B"], "flags": np.array([0, 1], np.int8)},
            ),
        ),
        _write_bundle(
            tmp_path,
            "coastal",
            depth,
            event_ids=("E0", "E1"),
            network=_network_spec(
                nodes=("B", "A"),
                values=coastal_values,
                coupling={"node_ids": ["B", "A"], "flags": np.array([1, 0], np.int8)},
            ),
        ),
        _write_bundle(
            tmp_path,
            "pluvial",
            depth,
            event_ids=("E0", "E1"),
            network=_network_spec(
                nodes=("A", "B"),
                values=pluvial_values,
                coupling={"node_ids": ["A", "B"], "flags": np.array([0, 1], np.int8)},
            ),
        ),
    )
    statistic = Statistic("node", exchange)
    network = _network_result({("tritonswmm", statistic): [0, 1]})
    hazard = _hazard("triton_only", _xyear({}), np.ones((1, 2, 3, 2), dtype=bool), event_ids=("E0", "E1"))
    result = _run(
        configs,
        hazard,
        network=network,
        statistics=((statistic.kind, statistic.variable),),
    )
    joined = result.network["tritonswmm", statistic, TARGET]
    assert np.isnan(joined.fractions[:, 0]).all()
    assert joined.reasons.tolist() == [attribution._NONFINITE, 0]
    np.testing.assert_allclose(joined.fractions[:, 1], [0.5, 0.25, 0.5], atol=1e-6)


def test_missing_coupling_node_refused(tmp_path):
    depth = {"triton_only": _planes({}, n_events=2)}
    exchange = "coupling_exchange_peak_to_surface"
    values = {("tritonswmm", "swmm_node"): {exchange: np.ones((2, 2))}}
    configs = _three(
        tmp_path,
        depth,
        depth,
        depth,
        event_ids=("E0", "E1"),
        networks={
            "combined": _network_spec(values=values),
            "coastal": _network_spec(values=values, coupling={"node_ids": ["B"], "flags": np.array([1], np.int8)}),
            "pluvial": _network_spec(values=values),
        },
    )
    statistic = Statistic("node", exchange)
    network = _network_result({("tritonswmm", statistic): [0, 1]})
    hazard = _hazard("triton_only", _xyear({}), np.ones((1, 2, 3, 2), dtype=bool), event_ids=("E0", "E1"))
    with pytest.raises(ValueError, match="element id 'A' is absent"):
        _run(
            configs,
            hazard,
            network=network,
            statistics=((statistic.kind, statistic.variable),),
        )


def test_missing_required_key_refused(tmp_path):
    depth = {"triton_only": _planes({})}
    values = {("tritonswmm", "swmm_node"): {"max_depth": np.ones((3, 2))}}
    configs = _three(
        tmp_path,
        depth,
        depth,
        depth,
        networks={
            "combined": _network_spec(values=values),
            "coastal": _network_spec(values=values),
            "pluvial": _network_spec(values=values),
        },
    )
    network = _network_result({})
    hazard = _hazard("triton_only", _xyear({}), _all_members())
    with pytest.raises(ValueError, match="missing from network.frequency"):
        _run(configs, hazard, network=network, statistics=(("node", "max_depth"),))


def test_network_reason_codes(tmp_path):
    depth = {"triton_only": _planes({}, n_events=2)}
    nodes = ("A", "B", "C")
    combined_values = {("tritonswmm", "swmm_node"): {"max_depth": np.array([[1.0, 1.0, 1.0], [1.0, np.nan, 0.0]])}}
    simple = {("tritonswmm", "swmm_node"): {"max_depth": np.ones((2, 3))}}
    configs = (
        _write_bundle(
            tmp_path,
            "combined",
            depth,
            event_ids=("E0", "E1"),
            network=_network_spec(nodes=nodes, values=combined_values),
        ),
        _write_bundle(
            tmp_path, "coastal", depth, event_ids=("E0", "E1"), network=_network_spec(nodes=nodes, values=simple)
        ),
        _write_bundle(
            tmp_path, "pluvial", depth, event_ids=("E0", "E1"), network=_network_spec(nodes=nodes, values=simple)
        ),
    )
    statistic = Statistic("node", "max_depth")
    network = _network_result({("tritonswmm", statistic): [-1, 1, 1]}, event_ids=("E0", "E1"))
    hazard = _hazard("triton_only", _xyear({}), np.ones((1, 2, 3, 2), dtype=bool), event_ids=("E0", "E1"))
    result = _run(
        configs,
        hazard,
        network=network,
        statistics=((statistic.kind, statistic.variable),),
    )
    joined = result.network["tritonswmm", statistic, TARGET]
    assert joined.reasons.tolist() == [attribution._EMPTY_ID, attribution._NONFINITE, attribution._ZERO_COMBINED]
    assert np.isnan(joined.fractions).all()


def test_network_term_sums_each_keys_elements(tmp_path):
    depth = {"triton_only": _planes({})}
    values = {
        ("tritonswmm", "swmm_node"): {"max_depth": np.ones((3, 3))},
        ("tritonswmm", "swmm_link"): {"max_flow": np.ones((3, 2))},
    }
    networks = {
        "combined": _network_spec(nodes=("A", "B", "C"), values=values),
        "coastal": _network_spec(nodes=("A", "B", "C"), values=values),
        "pluvial": _network_spec(nodes=("A", "B", "C"), values=values),
    }
    configs = _three(tmp_path, depth, depth, depth, networks=networks)
    entry = {
        ("tritonswmm", Statistic("node", "max_depth")): [0, 0, 0],
        ("tritonswmm", Statistic("link", "max_flow")): [0, 0],
    }
    network = _network_result(entry)
    hazard = _hazard("triton_only", _xyear({}), _all_members())
    node_only = _envelope(configs, hazard, network, (("node", "max_depth"),))
    both = _envelope(configs, hazard, network, (("node", "max_depth"), ("link", "max_flow")))
    assert both.retained_outputs - node_only.retained_outputs == 2 * 13


def test_event_fractions_equal_the_point(tmp_path):
    combined = {"triton_only": _planes({(0, 0): [2.0, 4.0, 8.0]})}
    coastal = {"triton_only": _planes({(0, 0): [1.0, 1.0, 6.0]})}
    pluvial = {"triton_only": _planes({(0, 0): [1.0, 3.0, 2.0]})}
    configs = _three(tmp_path, combined, coastal, pluvial)
    hazard = _hazard("triton_only", _xyear({(0, 0): 2}), _all_members())
    family = _value(_run(configs, hazard), "triton_only")
    sampled = event_fractions(*configs, "triton_only", [(0, 0)], ["E2"], threshold=THRESHOLD)
    for slot, plane in enumerate(sampled[0, 0]):
        assert plane[0] == pytest.approx(family.point[slot, 0, 0], abs=1e-6)


def test_a_ci_product_outside_ci_targets_is_refused_by_name_and_four_targets_allocate_the_priced_rows(tmp_path):
    configs, ids = _one_cell(tmp_path, [(2.0, 1.0, 1.0)])
    targets = (1.0, 2.0, 5.0, 10.0)
    index = np.zeros((4, 2, 3), dtype=np.int64)
    hazard = _hazard("triton_only", index, np.ones((4, 2, 3, 1), dtype=bool), targets=targets, event_ids=ids)
    result = _run(configs, hazard, ci_targets=(1.0, 2.0))
    np.testing.assert_array_equal(
        result.ci_product("triton_only", 2.0, "median"), result.families["triton_only", 2.0].median
    )
    for name in (
        "median",
        "spread",
        "eligible",
        "any_map",
        "share_map",
        "driver_map",
        "any_map|flooding_threshold_m=0.2",
    ):
        with pytest.raises(ValueError, match=re.escape(name) + ".*target 5.*outside ci_targets"):
            result.ci_product("triton_only", 5.0, name)
    with pytest.raises(ValueError, match="Unknown CI product"):
        result.ci_product("triton_only", 1.0, "mean")
    # The base maps and the eligible count are the T27 base variants, allocated once.
    family = result.families["triton_only", 1.0]
    for name, base in (("any_map", family.any_map), ("share_map", family.share_map), ("driver_map", family.driver_map)):
        assert np.shares_memory(base, family.variants[name])
    assert np.shares_memory(family.eligible, family.variants[f"eligible|flooding_threshold_m={THRESHOLD:g}"])
    # Four hazard targets, two CI targets: the allocation equals the two priced rows of the retained reductions.
    layout = attribution._layout(
        *configs,
        hazard,
        None,
        sensitivity=SENSITIVITY,
        ci_targets=(1.0, 2.0),
        study_area=_whole_grid(hazard),
        network_statistics=(),
    )
    terms = attribution._terms(layout)
    cells = 6
    assert terms["retained reductions"] == cells * (4 * 3 * 4 + 2 * 2 * 3 * 4)
    with attribution._attribute(layout, configs, hazard, spread_statistic="iqr") as run:
        state = run.states["triton_only"]
        assert state.point.nbytes == cells * 4 * 3 * 4
        assert state.median.nbytes + state.spread.nbytes == cells * 2 * 2 * 3 * 4
        assert terms["retained reductions"] == state.point.nbytes + state.median.nbytes + state.spread.nbytes
        assert terms["sensitivity CI maps"] == sum(array.nbytes for array in state.variants.values())
        assert terms["point exceedance and dominance classes"] == state.exceedance.nbytes + state.dominance.nbytes


def _negative_fixture(tmp_path):
    """Two flooded cells: (0, 0) has deficits (1, 0) m over two events and (0, 1) has (0.5, 0) m."""
    combined = {"triton_only": _planes({(0, 0): [2.0, 1.0], (0, 1): [1.0, 1.0]}, n_events=2)}
    coastal = {"triton_only": _planes({(0, 0): [2.0, 1.0], (0, 1): [1.0, 1.0]}, n_events=2)}
    pluvial = {"triton_only": _planes({(0, 0): [3.0, 1.0], (0, 1): [1.5, 1.0]}, n_events=2)}
    configs = _three(tmp_path, combined, coastal, pluvial, event_ids=("E0", "E1"))
    hazard = _hazard("triton_only", _xyear({(0, 0): 1}), np.ones((1, 2, 3, 2), dtype=bool), event_ids=("E0", "E1"))
    return configs, hazard


def _all_but(cell):
    mask = np.ones((len(Y), len(X)), dtype=bool)
    mask[cell] = False
    return mask


def test_t59_row_10_arm(tmp_path):
    configs, hazard = _negative_fixture(tmp_path)
    whole = _run(configs, hazard, study_area=np.ones((2, 3), dtype=bool))
    assert whole.domains["triton_only"][0, :2].tolist() == [True, True]
    row = whole.negative_compound.iloc[0]
    assert (row["cells"], row["cell_events"], row["distinct_events"]) == (2, 2, 1)  # every landed value
    masked = _run(configs, hazard, study_area=_all_but((0, 0)))
    family, negative = masked.families["triton_only", TARGET], masked.negative["triton_only"]
    # The excluded cell leaves the domain, the counts and the histograms; the other cell is unchanged.
    assert not masked.domains["triton_only"][0, 0]
    assert family.any_map[0, 0] == attribution._OUTSIDE_DOMAIN
    assert family.driver_map[0, 0] == attribution._DRIVER_OUTSIDE_DOMAIN
    assert family.eligible[0, 0] == 0 and np.isnan(family.median[:, 0, 0]).all()
    assert np.isnan(family.point[:, 0, 0]).all()
    assert negative.counts[:, 0, 0].tolist() == [0, 0, 0, 0]
    assert negative.counts[:, 0, 1].tolist() == [1, 1, 0, 0]
    row = masked.negative_compound.iloc[0]
    assert (row["cells"], row["cell_events"], row["distinct_events"]) == (1, 1, 1)
    assert negative.deficit_histogram.sum() == 1  # the 1 m deficit of the excluded cell is gone
    assert negative.joint_histogram.sum() == 2  # two flooded cell-events, not four
    for name in ("median", "spread", "point"):
        np.testing.assert_array_equal(
            getattr(masked.families["triton_only", TARGET], name)[:, 0, 1],
            getattr(whole.families["triton_only", TARGET], name)[:, 0, 1],
        )


def test_t59_row_10_negative_control(tmp_path):
    configs, hazard = _negative_fixture(tmp_path)
    for wrong in (np.ones((3, 2), dtype=bool), np.ones((2, 3), dtype=int), np.ones(6, dtype=bool)):
        with pytest.raises(ValueError, match="study_area must be a boolean array of the grid's shape"):
            _run(configs, hazard, study_area=wrong)
        with pytest.raises(ValueError, match="study_area must be a boolean array of the grid's shape"):
            _envelope(configs, hazard, study_area=wrong)
    # The keyword is required: omitting it is a call error, not a default.
    combined, coastal, pluvial = configs
    for function in (attribution_envelope, run_attribution):
        with pytest.raises(TypeError, match="study_area"):
            function(
                combined,
                coastal,
                pluvial,
                hazard,
                None,
                sensitivity=SENSITIVITY,
                ci_targets=(TARGET,),
                network_statistics=(),
                **({"spread_statistic": "iqr", "memory_budget_bytes": 10**9} if function is run_attribution else {}),
            )


def _centres_inside(polygon):
    """The study area a watershed polygon gives: true where a cell centre lies inside it (DR-49)."""
    x, y = np.meshgrid(np.asarray(X), np.asarray(Y))
    return shapely.contains_xy(polygon, x, y)


def test_t59_row_11_arm(tmp_path):
    configs, hazard = _negative_fixture(tmp_path)
    polygon = shapely.box(99.0, 206.0, 101.0, 208.0)  # holds the centre of cell (0, 0) alone
    mask = _centres_inside(polygon)
    assert mask.tolist() == [[True, False, False], [False, False, False]]
    result = _run(configs, hazard, study_area=mask)
    assert result.domains["triton_only"].tolist() == mask.tolist()
    row = result.negative_compound.iloc[0]
    assert (row["cells"], row["cell_events"]) == (1, 1)  # the inside cell only; (0, 1) is outside
    assert result.negative["triton_only"].counts[:, 0, 1].tolist() == [0, 0, 0, 0]


def test_t59_row_11_negative_control(tmp_path):
    configs, hazard = _negative_fixture(tmp_path)
    mask = _centres_inside(shapely.box(99.0, 206.0, 101.0, 208.0))
    masked = _run(configs, hazard, study_area=mask).negative_compound.iloc[0]
    counted = _run(configs, hazard, study_area=np.ones((2, 3), dtype=bool)).negative_compound.iloc[0]
    # A run that counts the outside cell differs, so the counts above can only hold when it is left out.
    assert counted["cells"] == masked["cells"] + 1
    assert counted["cell_events"] == masked["cell_events"] + 1


# --- C29 (DR-53 to DR-57): event classes, multi-event populations, ci_targets (1, 2, 5), deeper-run counts ---------


def test_c29_event_classes_threshold_classes_collapse_and_dominance():
    # (combined, pluvial-only, coastal-only) of nine cells at threshold 0.5, hand-worked in the comments.
    cells = [
        (2.0, 1.5, 0.2),  # only the pluvial run reaches 0.5; fractions .75, .10, .25
        (2.0, 0.2, 1.5),  # only the coastal run reaches it
        (2.0, 0.3, 0.4),  # neither reaches it: compound; fractions .15, .20, .80
        (2.0, 1.2, 0.8),  # both reach it, the pluvial run deeper; fractions .6, .4, .4
        (2.0, 0.8, 1.2),  # both reach it, the coastal run deeper
        (2.0, 1.0, 1.0),  # both reach it at the same depth: each alone, and an exact tie in the dominance array
        (1.0, 1.2, 0.6),  # negative compound (-0.2): the compound fraction never wins
        (0.3, 1.0, 1.0),  # combined below the threshold: light grey
    ]
    c, p, k = (np.array(column, dtype=np.float32) for column in zip(*cells, strict=True))
    four, three, dominance = attribution.event_classes(c, p, k, 0.5)
    assert four.dtype == three.dtype == dominance.dtype == np.uint8
    # The layout chunk 1b.3 draws: pluvial 0, coastal 1, compound 2; each alone 3 in the four-class array and an exact
    # tie 3 in the dominance array; the three-class array holds only 0, 1, 2; below the threshold 4, 3 and 4.
    assert four.tolist() == [0, 1, 2, 3, 3, 3, 3, 4]
    assert three.tolist() == [0, 1, 2, 0, 1, 0, 0, 3]  # each alone takes the deeper run, pluvial at equal depth
    assert dominance.tolist() == [0, 1, 2, 0, 1, 3, 0, 4]
    assert set(three[:7].tolist()) <= {0, 1, 2}
    with pytest.raises(ValueError, match="threshold"):
        attribution.event_classes(c, p, k, 0)


def _population_fixture(tmp_path):
    """Three flooded cells over six events, X-year event E0, and three cells outside the domain (all NaN)."""
    ids = tuple(f"E{index}" for index in range(6))
    # (combined, pluvial-only, coastal-only) per event.
    mixed = [
        (2.0, 1.5, 0.05),  # E0: pluvial (the coastal run stays below 0.1 m), the X-year event, depth 2.0
        (2.0, 0.05, 1.5),  # E1: coastal
        (2.05, 0.05, 0.08),  # E2: compound (neither run reaches 0.1 m), 0.05 m above the X-year depth
        (2.15, 1.0, 1.9),  # E3: each alone, coastal dominated, 0.15 m above
        (3.0, 1.0, 1.0),  # E4: far above
        (0.05, 0.05, 0.05),  # E5: below the 0.1 m threshold
    ]
    pluvial_only = [(2.0, 1.5, 0.05)] * 6
    dry = [(0.05, 0.05, 0.05)] * 6
    columns = {}
    for cell, events in (((0, 0), mixed), ((0, 1), pluvial_only), ((0, 2), dry)):
        columns[cell] = events
    depths = []
    for slot in range(3):
        depths.append(
            {
                "triton_only": _planes(
                    {cell: [event[slot] for event in events] for cell, events in columns.items()}, n_events=6
                )
            }
        )
    combined, pluvial, coastal = depths
    configs = _three(tmp_path, combined, coastal, pluvial, event_ids=ids)
    members = np.zeros((1, 2, 3, 6), dtype=bool)
    members[0, 0, 0, [0, 1, 5]] = True
    members[0, 0, 1, [0, 1, 2]] = True
    members[0, 0, 2, [0, 1, 2]] = True
    hazard = _hazard("triton_only", _xyear({(0, 0): 0, (0, 1): 0, (0, 2): 0}), members, event_ids=ids)
    return configs, hazard, members


def test_c29_multi_event_population_class_and_summed_fractions(tmp_path):
    configs, hazard, _ = _population_fixture(tmp_path)
    result = _run(configs, hazard)
    populations = _value(result, "triton_only").populations
    assert tuple(populations) == ("ci", "abs-band", "rel-band")
    ci, band, relative = (populations[name] for name in ("ci", "abs-band", "rel-band"))
    # Cell (0, 0), CI population {E0, E1, E5}: E5 is a member below the threshold. The summed depths are C = 4,
    # P = 1.55, K = 1.55 over the flooded E0 and E1, so the fractions are .3875, .3875 and (4 - 3) / 4 = .25.
    np.testing.assert_allclose(ci.fractions[:, 0, 0], [0.3875, 0.3875, 0.25], rtol=1e-6)
    # E0 takes pluvial and E1 coastal under every rule: the population is combined (2); dominance 0 and 1 tie (3).
    assert ci.classes[:, 0, 0].tolist() == [2, 2, 2]
    assert ci.dominance_share[0, 0] == 3
    # Absolute band {E0, E1, E2}: C = 6.05, P = 1.6, K = 1.63 and compound (6.05 - (1.5 + 1.5 + 0.08)) / 6.05.
    np.testing.assert_allclose(band.fractions[:, 0, 0], [1.6 / 6.05, 1.63 / 6.05, 2.97 / 6.05], rtol=1e-5)
    assert band.classes[:, 0, 0].tolist() == [2, 2, 2]
    assert band.dominance_share[0, 0] == 3  # pluvial, coastal and compound one event each
    # Relative band {E0, E1, E2, E3}: E3 is dominated by the coastal run, so coastal holds two of four events.
    assert relative.classes[:, 0, 0].tolist() == [2, 2, 2]
    assert relative.dominance_share[0, 0] == 1
    # Cell (0, 1): every event of every population is pluvial, so every rule gives pluvial (0).
    for population in (ci, band, relative):
        assert population.classes[:, 0, 1].tolist() == [0, 0, 0]
        assert population.dominance_share[0, 1] == 0
        np.testing.assert_allclose(population.fractions[:, 0, 1], [0.75, 0.025, 0.25], rtol=1e-6)
    # Cell (0, 2): no flooded event in any population: light grey and no fraction.
    for population in (ci, band, relative):
        assert population.classes[:, 0, 2].tolist() == [3, 3, 3]  # the code just above the three classes
        assert population.dominance_share[0, 2] == 4  # above the four classes of the share array
        assert np.isnan(population.fractions[:, 0, 2]).all()
    # Cells outside the domain are the dark grey in every product.
    for population in (ci, band, relative):
        assert (population.classes[:, 1, :] == 5).all() and (population.dominance_share[1, :] == 5).all()
        assert np.isnan(population.fractions[:, 1, :]).all() and (population.count[1, :] == 0).all()


def test_c29_population_bands_select_hand_picked_events(tmp_path):
    # Binary-exact depths, so the inclusive bounds are exact: reference 2.0, absolute 0.25, relative 0.125 (0.25 m).
    combined = np.array([[2.0], [2.25], [2.5], [1.75], [1.5]], dtype=np.float32)
    masks = attribution.population_band_masks(combined, np.array([2.0]), abs_band_m=0.25, rel_band=0.125)
    assert masks.shape == (2, 5, 1)
    assert masks[0, :, 0].tolist() == [True, True, False, True, False]
    assert masks[1, :, 0].tolist() == [True, True, False, True, False]
    wider = attribution.population_band_masks(combined, np.array([2.0]), abs_band_m=0.25, rel_band=0.25)
    assert wider[1, :, 0].tolist() == [True, True, True, True, True]
    unknown = attribution.population_band_masks(combined, np.array([np.nan]), abs_band_m=0.25, rel_band=0.25)
    assert not unknown.any()
    # In the stream the two bands and the CI population select different events of one cell.
    configs, hazard, members = _population_fixture(tmp_path)
    populations = _value(_run(configs, hazard), "triton_only").populations
    assert [populations[name].count[0, 0] for name in ("ci", "abs-band", "rel-band")] == [3, 3, 4]
    narrow = _value(_run(configs, hazard, population_abs_band_m=0.2, population_rel_band=0.15), "triton_only")
    assert [narrow.populations[name].count[0, 0] for name in ("ci", "abs-band", "rel-band")] == [3, 4, 4]
    with pytest.raises(ValueError, match="population_rel_band"):
        _run(configs, hazard, population_rel_band=0)


def test_c29_unique_event_count_equals_population_size(tmp_path):
    configs, hazard, members = _population_fixture(tmp_path)
    populations = _value(_run(configs, hazard), "triton_only").populations
    assert populations["ci"].count.dtype == np.min_scalar_type(6)
    with load_bundle(configs[0]) as bundle:
        depth = bundle.peak_depth.sel(family="triton_only").values.reshape(6, -1)
    reference = np.array([depth[0, cell] for cell in range(6)])
    expected = attribution.population_band_masks(depth, reference, abs_band_m=0.05, rel_band=0.10)
    inside = np.isfinite(depth).all(axis=0)
    # A cell whose X-year depth is below the flooding threshold has no population (cell (0, 2) is dry).
    shown = depth_visible(np.where(inside, reference, np.nan), THRESHOLD)
    assert shown.tolist() == [True, True, False, False, False, False]
    np.testing.assert_array_equal(populations["ci"].count[0, :3], members[0, 0, :].sum(axis=-1) * shown[:3])
    for row, name in enumerate(("abs-band", "rel-band")):
        np.testing.assert_array_equal(
            populations[name].count.reshape(-1), ((expected[row] & inside & shown).sum(axis=0)).astype(np.uint8)
        )
    # A population count above 255 needs two bytes (N = 256).
    ids = tuple(f"E{index}" for index in range(256))
    wide = {"triton_only": _planes({(0, 0): [2.0] * 256}, n_events=256)}
    wide_configs = _three(tmp_path / "wide", wide, wide, wide, event_ids=ids)
    wide_hazard = _hazard("triton_only", _xyear({(0, 0): 0}), _all_members(n_events=256), event_ids=ids)
    count = _value(_run(wide_configs, wide_hazard), "triton_only").populations["ci"].count
    assert count.dtype == np.uint16 and count[0, 0] == 256


def test_c29_ci_targets_1_2_5_accepted_and_10_refused(tmp_path):
    configs, ids = _one_cell(tmp_path, [(2.0, 1.5, 0.2), (2.0, 0.2, 1.5)])
    targets = (1.0, 2.0, 5.0, 10.0)
    hazard = _hazard(
        "triton_only",
        np.zeros((4, 2, 3), dtype=np.int64),
        np.ones((4, 2, 3, 2), dtype=bool),
        targets=targets,
        event_ids=ids,
    )
    result = _run(configs, hazard, ci_targets=(1.0, 2.0, 5.0))
    assert result.ci_targets == (1.0, 2.0, 5.0)
    for target in (1.0, 2.0, 5.0):
        assert tuple(result.families["triton_only", target].populations) == ("ci", "abs-band", "rel-band")
        assert result.ci_product("triton_only", target, "median").shape == (3, 2, 3)
    assert result.families["triton_only", 10.0].populations == {}
    with pytest.raises(ValueError, match="median.*target 10.*outside ci_targets"):
        result.ci_product("triton_only", 10.0, "median")
    with pytest.raises(ValueError, match="ci_targets"):
        _run(configs, hazard, ci_targets=(1.0, 3.0))


def test_c29_preflight_equals_descriptor_nbytes_and_refuses_one_byte_below(tmp_path):
    from fast_track_eda.products import population_arrays, population_bytes_per_cell

    # T8's bound: 12 + 3 + 1 + itemsize per cell for each of three populations, two families, three CI targets.
    assert population_bytes_per_cell(population_arrays(71)) * 2 * 3 * 295_887 == 90_541_422
    assert population_bytes_per_cell(population_arrays(256)) * 2 * 3 * 295_887 == 95_867_388
    configs, ids = _one_cell(tmp_path, [(2.0, 1.5, 0.2), (2.0, 0.2, 1.5)], event_types=("a", "b"))
    targets = (1.0, 2.0, 5.0)
    hazard = _hazard(
        "triton_only",
        np.zeros((3, 2, 3), dtype=np.int64),
        np.ones((3, 2, 3, 2), dtype=bool),
        targets=targets,
        event_ids=ids,
    )
    layout = attribution._layout(
        *configs,
        hazard,
        None,
        sensitivity=SENSITIVITY,
        ci_targets=targets,
        study_area=_whole_grid(hazard),
        network_statistics=(),
    )
    terms = attribution._terms(layout)
    cells, window = 6, 6
    arrays = population_arrays(2)
    assert terms["multi-event population products"] == sum(a.dtype.itemsize * a.planes for a in arrays) * 3 * cells
    assert terms["event-type counts"] == 2 * 4 * 8 and layout.event_types == ("a", "b")
    with attribution._attribute(layout, configs, hazard, spread_statistic="iqr") as run:
        state = run.states["triton_only"]
        assert terms["multi-event population products"] == sum(array.nbytes for array in state.populations.values())
        assert terms["negative-compound deeper-run count maps"] == state.deeper_counts.nbytes
        assert terms["event-type counts"] == state.event_type_counts.nbytes
        assert terms["multi-event tile scratch"] == (
            sum(array.nbytes for array in run.population_scratch["triton_only"].values())
            + run.buffers.alternatives.nbytes
            + run.buffers.sums.nbytes
        )
        assert run.buffers.alternatives.nbytes == 2 * window * 2 and run.buffers.sums.nbytes == 3 * window * 8
    envelope = _envelope(configs, hazard, ci_targets=targets)
    assert envelope.total == attribution._price(layout).total
    with pytest.raises(VenueDecisionRequired) as raised:
        _run(configs, hazard, ci_targets=targets, budget=envelope.total - 1)
    assert raised.value.envelope.total == envelope.total
    _run(configs, hazard, ci_targets=targets, budget=envelope.total)


def test_c29_deeper_run_and_event_type_counts(tmp_path):
    events = [
        (2.0, 3.0, 1.0),  # E0 (a): only the pluvial-only run is deeper
        (2.0, 1.0, 3.0),  # E1 (b): only the coastal-only run is deeper
        (2.0, 3.0, 3.0),  # E2 (a): both are deeper
        (2.0, 1.0, 1.0),  # E3 (b): the combined run is deepest
        (0.05, 1.0, 1.0),  # E4 (b): below the threshold, so no negative cell-event
        (2.0, 3.0, 1.0),  # E5 (a): only the pluvial-only run is deeper
    ]
    configs, ids = _one_cell(tmp_path, events, event_types=("a", "b", "a", "b", "b", "a"))
    hazard = _hazard("triton_only", _xyear({}), _all_members(n_events=6), event_ids=ids)
    result = _run(configs, hazard)
    negative = result.negative["triton_only"]
    assert negative.deeper_pluvial.dtype == negative.deeper_coastal.dtype == np.min_scalar_type(6)
    assert negative.deeper_pluvial[0, 0] == 3 and negative.deeper_coastal[0, 0] == 2
    assert negative.deeper_pluvial.sum() == 3 and negative.deeper_coastal.sum() == 2
    assert negative.event_types == ("a", "b")
    # Columns pluvial only, coastal only, both, flooded.
    assert negative.event_type_counts.tolist() == [[2, 0, 1, 3], [0, 1, 0, 2]]
    assert negative.event_type_counts.dtype == np.int64
    # The per-cutoff counts of DR-30 stay as they were: four negative cell-events, each a deficit of 1 m.
    assert negative.counts[:, 0, 0].tolist() == [4, 4, 4, 4]
    assert result.negative_compound.iloc[0]["cell_events"] == 4
    c, p, k = (np.array(column, dtype=np.float32) for column in zip(*events, strict=True))
    # Pluvial-only deeper 0, coastal-only deeper 1, both 2, not negative 3 (below the threshold and non-finite too).
    assert attribution.deeper_run_classes(c, p, k, THRESHOLD).tolist() == [0, 1, 2, 3, 3, 0]
    nan = np.array([np.nan])
    assert attribution.deeper_run_classes(np.array([1.0]), np.array([1.0]), nan, THRESHOLD).tolist() == [3]
