"""Independent review of chunk 2b.1 (attribution core), worked by hand from DR-6 to DR-11 and table T8.

Every expected number below is derived on paper in the comment above its test, not read back from the
module. Tests that need the streamed evaluation run through the ``unpackbits_out`` fixture so that one
defect (``np.unpackbits`` has no ``out`` argument) does not mask the others;
``test_stream_runs_on_the_installed_numpy`` runs without it and is the one that names that defect.
"""

import dataclasses
import hashlib
import inspect
import json
import re
import tracemalloc
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest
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
from fast_track_eda.hazard import FamilyHazard, HazardResult, ProjectGrid
from fast_track_eda.network import NetworkProject, NetworkResult, Statistic
from fast_track_eda.products import ClassificationParameters, SensitivitySet

COMBINED = "norfolk_observed_event_v0_3_0"
COASTAL = "norfolk_observed_event_coastal_only_v0_3_0"
PLUVIAL = "norfolk_observed_event_pluvial_only_v0_3_0"
EXPERIMENTS = {"combined": COMBINED, "coastal": COASTAL, "pluvial": PLUVIAL}
Y = (207.0, 203.5)
X = (100.0, 103.5, 107.0)
CRS = "EPSG:26918"
THRESHOLD = 0.1
FAMILY = "triton_only"
CLASSIFICATION = ClassificationParameters(
    compound_threshold=0.3, compound_share=0.5, driver_threshold=0.7, driver_share=1.0
)


@pytest.fixture
def unpackbits_out(monkeypatch):
    """Give np.unpackbits the out argument the module passes, to isolate the other defects."""
    original = np.unpackbits

    def unpack(array, axis=None, count=None, bitorder="big", out=None):
        result = original(array, axis=axis, count=count, bitorder=bitorder)
        if out is None:
            return result
        out[:] = result
        return out

    monkeypatch.setattr(np, "unpackbits", unpack)


# ---------------------------------------------------------------- bundle and hazard builders


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _witness(event_id):
    number = int(event_id[1:])
    return 2001 + number % 3, f"2001-01-{1 + number % 27:02d} {number % 24:02d}:00:00"


def _cube(n_events, cells, *, ny=None, nx=None):
    """A (event, y, x) depth cube, NaN outside the listed cells; cells map (y, x) to a per-event list."""
    ny, nx = ny or len(Y), nx or len(X)
    data = np.full((n_events, ny, nx), np.nan, dtype=np.float32)
    for (y, x), column in cells.items():
        data[:, y, x] = column
    return data


def _write_network(path, net, event_ids):
    """net: links, nodes (this bundle's own element order), values {(family, kind): {name: (E, n)}}, coupling."""
    families = ("tritonswmm", "swmm_only")
    groups = {}
    with netCDF4.Dataset(path, "w") as target:
        for family in families:
            for kind in ("link", "node"):
                elements = net[f"{kind}s"]
                group = target.createGroup(f"{family}/swmm_{kind}")
                group.createDimension("event", len(event_ids))
                group.createDimension(kind, len(elements))
                group.createVariable(f"{kind}_id", str, (kind,))[:] = np.asarray(elements, dtype=object)
                group.createVariable("event_id", str, ("event",))[:] = np.asarray(event_ids, dtype=object)
                names = [f"{kind}_id", "event_id"]
                for name, values in net["values"].get((family, kind), {}).items():
                    variable = group.createVariable(name, "f8", ("event", kind))
                    variable[:] = np.asarray(values, dtype=np.float64)
                    names.append(name)
                groups[f"/{family}/swmm_{kind}"] = names
        coupling = target.createGroup("tritonswmm/swmm_node_coupling")
        node_ids, flags = net["coupling"]
        coupling.createDimension("node", len(node_ids))
        coupling.createVariable("node_id", str, ("node",))[:] = np.asarray(node_ids, dtype=object)
        coupling.createVariable("coupling_node", "i1", ("node",))[:] = np.asarray(flags, dtype=np.int8)
        geometry = target.createGroup("geometry")
        geometry.createDimension("link", len(net["links"]))
        geometry.createDimension("node", len(net["nodes"]))
        geometry.createVariable("link_id", str, ("link",))[:] = np.asarray(net["links"], dtype=object)
        geometry.createVariable("node_id", str, ("node",))[:] = np.asarray(net["nodes"], dtype=object)
    return {
        "families": list(families),
        "groups": groups,
        "link_count": len(net["links"]),
        "node_count": len(net["nodes"]),
        "subcatchment_count": 0,
        "swmm_model": "/model.inp",
        "swmm_model_sha256": "0" * 64,
    }


def _bundle(tmp_path, project, depths, *, event_ids, chunks=(1, 1, 2, 3), y=Y, x=X, crs=CRS, net=None):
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
            variable[index] = np.asarray(depths[family], dtype=np.float32)
    witnesses = [_witness(event_id) for event_id in event_ids]
    pd.DataFrame(
        {
            "event": np.arange(len(event_ids)),
            "event_id": list(event_ids),
            "year": [year for year, _ in witnesses],
            "event_type": "pluvial",
            "event_start": [start for _, start in witnesses],
        }
    ).to_csv(directory / "events.csv", index=False)
    manifest = {
        "datatree": str(tmp_path / project / "analysis_datatree.zarr"),
        "experiment": EXPERIMENTS[project],
        "driver_role": EXPERIMENT_ROLES[EXPERIMENTS[project]],
        "groups": {f"{family}/surface/summary": ["max_flood_depth"] for family in families},
        "grid": {"y": list(y), "x": list(x), "crs": crs},
        "event_ids": list(event_ids),
        "script_commit": "0" * 40,
        "nonfinite_counts": {family: 0 for family in families},
        "sha256": {
            "peak_depth.nc": _digest(directory / "peak_depth.nc"),
            "events.csv": _digest(directory / "events.csv"),
        },
    }
    if net is not None:
        manifest["network"] = _write_network(directory / "network.nc", net, event_ids)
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
                "network_families": ["tritonswmm", "swmm_only"] if net is not None else [],
                "crs": crs,
                "swmm_model": str(tmp_path / "model.inp"),
                "coverage_years": [2001, 2003, 2005],
                "bundle_dir": f"experiments/fast_track_eda/bundles/{project}",
            }
        ),
        encoding="utf-8",
    )
    return load_config(config_path)


def _three(tmp_path, combined, coastal, pluvial, *, events=None, chunks=(1, 1, 2, 3), y=Y, x=X, nets=None):
    """Three bundles; events and nets map a project to its own event order and network spec."""
    events = events or {}
    nets = nets or {}
    first = next(iter(combined.values()))
    default = tuple(f"E{index}" for index in range(first.shape[0]))
    return tuple(
        _bundle(
            tmp_path,
            project,
            depths,
            event_ids=events.get(project, default),
            chunks=chunks,
            y=y,
            x=x,
            net=nets.get(project),
        )
        for project, depths in (("combined", combined), ("coastal", coastal), ("pluvial", pluvial))
    )


def _hazard(index, members, *, n_events, targets=(10.0,), y=Y, x=X):
    """A hazard of the combined project: index (T, y, x) X-year event positions, members (T, y, x, N) bool."""
    shape = (len(targets), len(y), len(x))
    zeros = np.zeros(shape, dtype=np.float32)
    packed = np.packbits(np.asarray(members, dtype=bool), axis=-1)
    family = FamilyHazard(zeros, zeros.copy(), zeros.copy(), np.asarray(index, dtype=np.int64), packed)
    grid = ProjectGrid(
        np.asarray([f"E{i}" for i in range(n_events)]),
        (2001, 2003, 2005),
        np.asarray(x),
        np.asarray(y),
        CRS,
        "0" * 64,
    )
    return HazardResult(tuple(targets), 0, 1, 0.9, {"combined": grid}, {("combined", FAMILY): family}, {})


def _everywhere(value, *, targets=1, y=Y, x=X):
    return np.full((targets, len(y), len(x)), value, dtype=np.int64)


def _full(n_events, *, targets=1, y=Y, x=X):
    return np.ones((targets, len(y), len(x), n_events), dtype=bool)


def _network_result(entries, event_ids, targets=(10.0,)):
    result = NetworkResult(tuple(targets))
    result.projects["combined"] = NetworkProject(
        np.asarray(event_ids), (2001, 2003, 2005), ("tritonswmm", "swmm_only"), xr.Dataset(), None
    )
    for (family, statistic), index in entries.items():
        index = np.asarray(index, dtype=np.int64).reshape(len(targets), -1)
        zeros = np.zeros(index.shape, dtype=np.float32)
        result.frequency["combined", family, statistic] = FamilyHazard(
            zeros, zeros.copy(), zeros.copy(), index, np.zeros((*index.shape, 1), dtype=np.uint8)
        )
    return result


def _sensitivity(threshold=THRESHOLD):
    """The sensitivity set whose base values are this file's classification, threshold 0.1 and cutoff 0.5."""
    return SensitivitySet(
        CLASSIFICATION,
        threshold,
        0.5,
        (0.2, 0.3, 0.4),
        (0.25, 0.5, 0.75),
        (0.5, 0.7, 0.9),
        (0.5, 0.75, 1.0),
        (threshold, 0.2, 0.5),
        (0.1, 0.5, 0.9),
    )


SENSITIVITY = _sensitivity()


def _study_area(hazard):
    """The whole grid: study_area all true reproduces every value this file worked by hand (DR-49)."""
    grid = hazard.projects["combined"]
    return np.ones((grid.y.size, grid.x.size), dtype=bool)


def _envelope(configs, hazard, network=None, statistics=(), *, sensitivity=SENSITIVITY, ci_targets=None):
    combined, coastal, pluvial = configs
    return attribution_envelope(
        combined,
        coastal,
        pluvial,
        hazard,
        network,
        sensitivity=sensitivity,
        ci_targets=hazard.targets if ci_targets is None else ci_targets,
        study_area=_study_area(hazard),
        network_statistics=statistics,
    )


def _call(configs, hazard, **overrides):
    combined, coastal, pluvial = configs
    arguments = {
        "sensitivity": SENSITIVITY,
        "ci_targets": hazard.targets,
        "study_area": _study_area(hazard),
        "spread_statistic": "iqr",
        "network_statistics": (),
        "memory_budget_bytes": None,
    }
    network = overrides.pop("network", None)
    arguments.update(overrides)
    if arguments["memory_budget_bytes"] is None:
        arguments["memory_budget_bytes"] = _envelope(
            configs,
            hazard,
            network,
            arguments["network_statistics"],
            sensitivity=arguments["sensitivity"],
            ci_targets=arguments["ci_targets"],
        ).total
    return run_attribution(combined, coastal, pluvial, hazard, network, **arguments)


def _simple(tmp_path, *, n_events=3):
    """One flooded cell with equal depths in the three bundles, for tests of refusals."""
    uniform = {FAMILY: _cube(n_events, {(0, 0): [2.0] * n_events})}
    configs = _three(tmp_path, uniform, uniform, uniform)
    return configs, _hazard(_everywhere(0), _full(n_events), n_events=n_events)


# ---------------------------------------------------------------- DR-6 fractions and the contract


def test_fractions_of_one_event_and_their_sum():
    # C=2, P=1, K=1: P/C = .5, K/C = .5, (C - max)/C = .5.  C=4, P=3, K=1: .75, .25, .25.
    # C=0.5, P=2, K=0.5: a negative compound fraction (0.5-2)/0.5 = -3 is kept, not clipped.
    c = np.array([2.0, 4.0, 0.5], dtype=np.float32)
    p = np.array([1.0, 3.0, 2.0], dtype=np.float32)
    k = np.array([1.0, 1.0, 0.5], dtype=np.float32)
    pluvial, coastal, compound = fractions(c, p, k, threshold=THRESHOLD)
    np.testing.assert_allclose(pluvial, [0.5, 0.75, 4.0])
    np.testing.assert_allclose(coastal, [0.5, 0.25, 1.0])
    np.testing.assert_allclose(compound, [0.5, 0.25, -3.0])
    np.testing.assert_allclose(pluvial + coastal + compound, 1 + np.minimum(p, k) / c)
    assert pluvial.dtype == coastal.dtype == compound.dtype == np.float32


def test_fractions_are_undefined_below_threshold_at_zero_and_for_nan():
    c = np.array([0.05, 0.0, np.nan, 0.1], dtype=np.float32)
    ones = np.ones(4, dtype=np.float32)
    for plane in fractions(c, ones, ones, threshold=THRESHOLD):
        np.testing.assert_array_equal(np.isnan(plane), [True, True, True, False])
    # A network element has no threshold: only C = 0 and non-finite inputs are undefined, a small C is kept.
    c = np.array([0.05, 0.0, np.nan, -2.0], dtype=np.float32)
    pluvial, _, compound = network_fractions(c, ones, ones)
    np.testing.assert_array_equal(np.isnan(pluvial), [False, True, True, False])
    np.testing.assert_allclose(pluvial[[0, 3]], [20.0, -0.5])
    # C=-2, P=K=1: (-2 - 1)/-2 = 1.5.
    np.testing.assert_allclose(compound[3], 1.5)


@pytest.mark.parametrize("threshold", [0, -0.5, np.nan, np.inf])
def test_threshold_refused_at_every_entry_point_naming_threshold(tmp_path, threshold):
    ones = np.ones(2, dtype=np.float32)
    with pytest.raises(ValueError, match="threshold"):
        fractions(ones, ones, ones, threshold=threshold)
    configs, hazard = _simple(tmp_path)
    with pytest.raises(ValueError, match="threshold"):
        _sensitivity(threshold)
    with pytest.raises(ValueError, match="threshold"):
        event_fractions(*configs, FAMILY, [(0, 0)], ["E0"], threshold=threshold)


def test_no_public_parameter_has_a_default_value():
    public = (
        fractions,
        network_fractions,
        required_network_keys,
        run_attribution,
        attribution_envelope,
        event_fractions,
    )
    # G57 Q1 (DR-55): the two band half widths of the alternative populations carry the developer's values as their
    # only defaults; the notebook parameters pass them explicitly.
    bands = {
        "population_abs_band_m": attribution.POPULATION_ABS_BAND_M,
        "population_rel_band": attribution.POPULATION_REL_BAND,
    }
    assert bands == {"population_abs_band_m": 0.05, "population_rel_band": 0.10}
    for function in public:
        defaults = {
            name: p.default for name, p in inspect.signature(function).parameters.items() if p.default is not p.empty
        }
        banded = {name: default for name, default in defaults.items() if name in bands}
        assert banded == (
            {} if function in (fractions, network_fractions, required_network_keys, event_fractions) else bands
        )
        assert not (defaults.keys() - bands.keys()), f"{function.__name__} gives defaults to {defaults}"
    for field in dataclasses.fields(ClassificationParameters):
        assert field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING


def test_package_does_not_import_the_refactored_toolkit_or_legacy_modules():
    root = Path(attribution.__file__).parent
    pattern = re.compile(r"^\s*(import|from)\s+(flood_frequency_toolkit|_old_code_to_refactor)", re.MULTILINE)
    offenders = [path.name for path in root.glob("*.py") if pattern.search(path.read_text(encoding="utf-8"))]
    assert offenders == []


# ---------------------------------------------------------------- the stream on the installed numpy


def test_stream_runs_on_the_installed_numpy(tmp_path):
    # No shim: the streamed evaluation must run with the numpy this environment installs.
    configs, hazard = _simple(tmp_path)
    result = _call(configs, hazard)
    assert result.families[FAMILY, 10.0].eligible[0, 0] == 3


# ---------------------------------------------------------------- DR-7 the id join


def test_all_three_bundles_join_by_event_id_in_any_order(unpackbits_out, tmp_path):
    # Logical depths at cell (0,0): C = E0 4, E1 2, E2 8; K = E0 2, E1 1, E2 6; P = E0 1, E1 1, E2 2.
    # Per event (pluvial, coastal, compound): E0 (.25, .5, .5); E1 (.5, .5, .5); E2 (.25, .75, .25).
    # The X-year event is E1, so the point is (.5, .5, .5); the medians over E0..E2 are (.25, .5, .5).
    # A positional join of the permuted single-driver bundles would give different numbers.
    combined = {FAMILY: _cube(3, {(0, 0): [4.0, 2.0, 8.0]})}
    coastal_order, pluvial_order = ("E2", "E0", "E1"), ("E1", "E2", "E0")
    coastal = {FAMILY: _cube(3, {(0, 0): [6.0, 2.0, 1.0]})}
    pluvial = {FAMILY: _cube(3, {(0, 0): [1.0, 2.0, 1.0]})}
    configs = _three(tmp_path, combined, coastal, pluvial, events={"coastal": coastal_order, "pluvial": pluvial_order})
    hazard = _hazard(_everywhere(1), _full(3), n_events=3)
    family = _call(configs, hazard).families[FAMILY, 10.0]
    np.testing.assert_allclose(family.point[:, 0, 0], [0.5, 0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(family.median[:, 0, 0], [0.25, 0.5, 0.5], atol=1e-6)


def test_event_fractions_are_ordered_pluvial_coastal_compound_and_match_the_point(unpackbits_out, tmp_path):
    # Event E2 of cell (0,0): C=8, P=2, K=6 -> pluvial .25, coastal .75, compound .25.
    combined = {FAMILY: _cube(3, {(0, 0): [2.0, 4.0, 8.0]})}
    coastal = {FAMILY: _cube(3, {(0, 0): [1.0, 1.0, 6.0]})}
    pluvial = {FAMILY: _cube(3, {(0, 0): [1.0, 3.0, 2.0]})}
    configs = _three(tmp_path, combined, coastal, pluvial)
    hazard = _hazard(_everywhere(2), _full(3), n_events=3)
    point = _call(configs, hazard).families[FAMILY, 10.0].point[:, 0, 0]
    np.testing.assert_allclose(point, [0.25, 0.75, 0.25], atol=1e-6)
    sampled = event_fractions(*configs, FAMILY, [(0, 0)], ["E2", "E0"], threshold=THRESHOLD)[0, 0]
    np.testing.assert_allclose([plane[0] for plane in sampled], point, atol=1e-6)
    # E0: C=2, P=1, K=1 -> (.5, .5, .5).
    np.testing.assert_allclose([plane[1] for plane in sampled], [0.5, 0.5, 0.5], atol=1e-6)


# ---------------------------------------------------------------- DR-11 distributions and classes


def test_spread_statistics_by_hand(unpackbits_out, tmp_path):
    # Four events with C=1, K=.1 and P = .2, .4, .6, .8: pluvial fractions .2 .4 .6 .8, coastal .1 throughout,
    # compound 1 - P = .8 .6 .4 .2.  Median of the pluvial fractions .5.
    # iqr (linear quantiles): q25 = .35, q75 = .65 -> .3.  mad: deviations .3 .1 .1 .3 -> .2.
    # std (population): sqrt((.09 + .01 + .01 + .09)/4) = sqrt(.05).
    combined = {FAMILY: _cube(4, {(0, 0): [1.0] * 4})}
    coastal = {FAMILY: _cube(4, {(0, 0): [0.1] * 4})}
    pluvial = {FAMILY: _cube(4, {(0, 0): [0.2, 0.4, 0.6, 0.8]})}
    configs = _three(tmp_path, combined, coastal, pluvial)
    hazard = _hazard(_everywhere(0), _full(4), n_events=4)
    expected = {"iqr": [0.3, 0.0, 0.3], "mad": [0.2, 0.0, 0.2], "std": [np.sqrt(0.05), 0.0, np.sqrt(0.05)]}
    for statistic, spread in expected.items():
        family = _call(configs, hazard, spread_statistic=statistic).families[FAMILY, 10.0]
        np.testing.assert_allclose(family.median[:, 0, 0], [0.5, 0.1, 0.5], atol=1e-6)
        np.testing.assert_allclose(family.spread[:, 0, 0], spread, atol=1e-6)
    with pytest.raises(ValueError, match="spread_statistic"):
        _call(configs, hazard, spread_statistic="range")


def test_any_map_share_map_denominator_and_unclassified_and_domain(unpackbits_out, tmp_path):
    # (0,0) one member, compound .9 >= .3: any marked, share 1 of 1 marked.
    # (0,1) three members, compound .9 .1 .1: any marked, share 1 of 3 < .5 not marked.
    # (0,2) members all three, but event 1 has C=.05 < threshold, so two eligible: compound .9 and .1,
    #       any marked, share 1 of 2 = .5 >= .5 marked (a denominator of 3 would leave it unmarked).
    # (1,0) no member: unclassified.  (1,1) non-finite in one single-driver bundle, (1,2) nowhere: outside.
    members = np.zeros((1, 2, 3, 3), dtype=bool)
    members[0, 0, 0, 0] = True
    members[0, 0, 1:, :] = True
    combined = {
        FAMILY: _cube(
            3,
            {(0, 0): [1, 1, 1], (0, 1): [1, 1, 1], (0, 2): [1, 0.05, 1], (1, 0): [1, 1, 1], (1, 1): [1, 1, 1]},
        )
    }
    low, high = 0.1, 0.9
    pluvial = {
        FAMILY: _cube(
            3,
            {
                (0, 0): [low] * 3,
                (0, 1): [low, high, high],
                (0, 2): [low, 0.01, high],
                (1, 0): [low] * 3,
                (1, 1): [low] * 3,
            },
        )
    }
    coastal = {
        FAMILY: _cube(
            3,
            {
                (0, 0): [low] * 3,
                (0, 1): [low, high, high],
                (0, 2): [low, 0.01, high],
                (1, 0): [low] * 3,
                (1, 1): [np.nan] * 3,
            },
        )
    }
    configs = _three(tmp_path, combined, coastal, pluvial)
    result = _call(configs, _hazard(_everywhere(0), members, n_events=3))  # E0 is every cell's X-year event
    family = result.families[FAMILY, 10.0]
    assert family.eligible.tolist() == [[1, 3, 2], [0, 0, 0]]
    marked, unmarked, unclassified, outside = 1, 0, 2, 3
    assert family.any_map.tolist() == [[marked, marked, marked], [unclassified, outside, outside]]
    assert family.share_map.tolist() == [[marked, unmarked, marked], [unclassified, outside, outside]]
    assert result.domains[FAMILY].tolist() == [[True, True, True], [True, False, False]]
    assert np.isnan(family.median[:, 1, :]).all()


def test_driver_classes_at_seven_tenths(unpackbits_out, tmp_path):
    # ADR-7: (pluvial, coastal) fractions (.9, .1) pluvial only, (.1, .9) coastal only, (.8, .8) both,
    # (.6, .6) neither, at driver_threshold .7 and driver_share 1; a cell with no member is unclassified.
    pairs = {(0, 0): (0.9, 0.1), (0, 1): (0.1, 0.9), (0, 2): (0.8, 0.8), (1, 0): (0.6, 0.6), (1, 1): (0.6, 0.6)}
    combined = {FAMILY: _cube(3, {cell: [1.0] * 3 for cell in pairs})}
    pluvial = {FAMILY: _cube(3, {cell: [p] * 3 for cell, (p, _) in pairs.items()})}
    coastal = {FAMILY: _cube(3, {cell: [k] * 3 for cell, (_, k) in pairs.items()})}
    members = _full(3)
    members[0, 1, 1, :] = False
    configs = _three(tmp_path, combined, coastal, pluvial)
    family = _call(configs, _hazard(_everywhere(0), members, n_events=3)).families[FAMILY, 10.0]
    assert family.driver_map[0].tolist() == [attribution._PLUVIAL_ONLY, attribution._COASTAL_ONLY, attribution._BOTH]
    assert family.driver_map[1, 0] == attribution._NEITHER
    assert family.driver_map[1, 1] == attribution._DRIVER_UNCLASSIFIED
    assert family.driver_map[1, 2] == attribution._DRIVER_OUTSIDE_DOMAIN


def test_two_targets_keep_their_own_point_members_and_counts(unpackbits_out, tmp_path):
    # Events (C, P, K) -> (pluvial, coastal, compound): E0 (2,1,1) (.5,.5,.5); E1 (4,3,1) (.75,.25,.25);
    # E2 (8,2,6) (.25,.75,.25); E3 (10,2,2) (.2,.2,.8).
    # Target 10: members E0 E1, X-year E2: medians (.625, .375, .375), point (.25, .75, .25), eligible 2.
    # Target 50: members E2 E3, X-year E0: medians (.225, .475, .525), point (.5, .5, .5), eligible 2.
    combined = {FAMILY: _cube(4, {(0, 0): [2.0, 4.0, 8.0, 10.0]})}
    coastal = {FAMILY: _cube(4, {(0, 0): [1.0, 1.0, 6.0, 2.0]})}
    pluvial = {FAMILY: _cube(4, {(0, 0): [1.0, 3.0, 2.0, 2.0]})}
    members = np.zeros((2, 2, 3, 4), dtype=bool)
    members[0, 0, 0, [0, 1]] = True
    members[1, 0, 0, [2, 3]] = True
    index = _everywhere(-1, targets=2)
    index[:, 0, 0] = [2, 0]
    hazard = _hazard(index, members, n_events=4, targets=(10.0, 50.0))
    configs = _three(tmp_path, combined, coastal, pluvial)
    result = _call(configs, hazard)
    ten, fifty = result.families[FAMILY, 10.0], result.families[FAMILY, 50.0]
    np.testing.assert_allclose(ten.median[:, 0, 0], [0.625, 0.375, 0.375], atol=1e-6)
    np.testing.assert_allclose(ten.point[:, 0, 0], [0.25, 0.75, 0.25], atol=1e-6)
    np.testing.assert_allclose(fifty.median[:, 0, 0], [0.225, 0.475, 0.525], atol=1e-6)
    np.testing.assert_allclose(fifty.point[:, 0, 0], [0.5, 0.5, 0.5], atol=1e-6)
    assert (ten.eligible[0, 0], fifty.eligible[0, 0]) == (2, 2)
    # With one CI target the other target keeps its point members and has no CI product at all.
    only_ten = _call(configs, hazard, ci_targets=(10.0,))
    ten, fifty = only_ten.families[FAMILY, 10.0], only_ten.families[FAMILY, 50.0]
    np.testing.assert_allclose(ten.median[:, 0, 0], [0.625, 0.375, 0.375], atol=1e-6)
    assert ten.eligible[0, 0] == 2
    np.testing.assert_allclose(fifty.point[:, 0, 0], [0.5, 0.5, 0.5], atol=1e-6)
    assert fifty.median is None and fifty.spread is None and fifty.eligible is None
    assert fifty.any_map is None and fifty.share_map is None and fifty.driver_map is None
    assert fifty.variants == {}


@pytest.mark.parametrize(("n_events", "dtype"), [(71, np.uint8), (256, np.uint16)])
def test_eligible_count_dtype_follows_the_event_count(unpackbits_out, tmp_path, n_events, dtype):
    configs, hazard = _simple(tmp_path, n_events=n_events)
    result = _call(configs, hazard)
    eligible = result.families[FAMILY, 10.0].eligible
    assert eligible.dtype == dtype
    assert eligible[0, 0] == n_events


# ---------------------------------------------------------------- DR-9 the negative-compound table


def test_negative_compound_counts_exact_and_at_the_cutoff(unpackbits_out, tmp_path):
    # Cell (0,0): C = 2 1, K = 2 1, P = 3 1 -> C - max(P,K) = -1, 0.  Cell (0,1): C = 1 1, K = 1 1, P = 1.5 1 ->
    # -.5, 0.  Both cells are flooded and members are all events.
    # Exact count map (cutoff 0): 1 and 1.  At the base cutoff .5 (strictly below -.5): 1 and 0.
    # Family table: 2 cells, 2 cell-events, 1 distinct event exactly; 1, 1, 1 at the cutoff.
    combined = {FAMILY: _cube(2, {(0, 0): [2.0, 1.0], (0, 1): [1.0, 1.0]})}
    coastal = {FAMILY: _cube(2, {(0, 0): [2.0, 1.0], (0, 1): [1.0, 1.0]})}
    pluvial = {FAMILY: _cube(2, {(0, 0): [3.0, 1.0], (0, 1): [1.5, 1.0]})}
    configs = _three(tmp_path, combined, coastal, pluvial)
    index = _everywhere(-1)
    index[0, 0, :2] = 0
    hazard = _hazard(index, _full(2), n_events=2)
    result = _call(configs, hazard)
    counts = result.negative[FAMILY]
    assert counts.cutoffs == (0.0, 0.1, 0.5, 0.9)
    assert counts.counts[0, 0, :2].tolist() == [1, 1]
    assert counts.counts[2, 0, :2].tolist() == [1, 0]
    table = result.negative_compound
    cutoff_columns = [name for name in table.columns if "cutoff" in name]
    exact_columns = ["cells", "distinct_events", "cell_events"]
    assert len(cutoff_columns) == 3
    assert set(table["group"]) == {"all"}
    row = table.iloc[0]
    assert [int(row[name]) for name in exact_columns] == [2, 1, 2]
    assert [int(row[name]) for name in cutoff_columns] == [1, 1, 1]


# ---------------------------------------------------------------- DR-8 preflight, tiles, read path


def _independent_price(configs, hazard, network, keys, *, n_events, cells, chunk):
    """Table T8 worked from the dimensions, the files and the result objects, not from the module.

    One family, every hazard target a CI target; the retained reductions are priced as the point row (three
    float32 planes per target) and the CI row (median and spread, six float32 planes per CI target).
    """
    targets = len(hazard.targets)
    ci = targets
    cutoffs = len(SENSITIVITY.cutoffs)
    grid = hazard.projects["combined"]
    family = hazard.families["combined", FAMILY]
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
    outputs = 0
    if network is not None:
        resident += network.projects["combined"].event_ids.nbytes
        for entry in network.frequency.values():
            resident += sum(a.nbytes for a in (entry.point, entry.lower, entry.upper, entry.event_index, entry.ci_mask))
        outputs = sum(
            network.frequency["combined", fam, stat].event_index.shape[1] * (3 * 4 + 1) for fam, stat, _ in keys
        )
    caches = 0
    for config in configs:
        with netCDF4.Dataset(config.bundle_dir / "peak_depth.nc") as source:
            caches += int(source["peak_depth"].get_var_chunk_cache()[0])
    largest, largest_elements = 0, 0
    for config in configs:
        if not keys:
            break
        with netCDF4.Dataset(config.bundle_dir / "network.nc") as source:
            for fam, stat, _ in keys:
                variable = source[f"{fam}/swmm_{stat.kind}"][stat.variable]
                size = int(np.prod(variable.shape)) * variable.dtype.itemsize
                if size > largest:
                    largest = size
                    largest_elements = network.frequency["combined", fam, stat].event_index.shape[1]
    h, w = chunk
    count_bytes = np.min_scalar_type(n_events).itemsize
    variant_bytes = 19 + 15 * count_bytes  # T27: 19 uint8 maps and 15 count maps
    retained = (
        cells * (targets * 3 * 4 + ci * 2 * 3 * 4)  # point fractions, then CI median and spread
        + cells  # domain mask
        + variant_bytes * ci * cells
        + 2 * targets * cells  # point exceedance and dominance classes
        + cutoffs * cells * count_bytes
        + 2 * cells * count_bytes  # the two deeper-run count maps (DR-57)
        + (200 + 200 * 200) * 8
        + 1 * 4 * 8  # the counts of the one event type of the fixtures (DR-57)
        + (12 + 3 + 1 + count_bytes) * 3 * ci * cells  # the three populations' products (DR-55)
        + outputs
    )
    tile = (
        h * w * n_events * (12 + 12 + 4 + 1 + ci)
        + cutoffs * n_events
        + variant_bytes * ci * h * w
        + (12 + 3 + 1 + count_bytes) * 3 * ci * h * w  # the populations' tile scratch (DR-55)
        + 2 * h * w * n_events  # the two alternative population masks
        + 3 * h * w * 8  # the three float64 sums
    )
    gather = 3 * 2 * largest + 3 * largest_elements
    reader = caches + 3 * h * w * 4 + h * w * 4
    return resident + gather + reader, retained, tile


def test_preflight_prices_table_t8_before_any_depth_read(unpackbits_out, tmp_path, monkeypatch):
    configs, hazard = _simple(tmp_path)
    resident, retained, tile = _independent_price(
        configs, hazard, None, (), n_events=3, cells=len(Y) * len(X), chunk=(2, 3)
    )
    envelope = _envelope(configs, hazard)
    assert (envelope.resident_inputs, envelope.retained_outputs, envelope.tile_scratch) == (resident, retained, tile)
    reads = []
    original = netCDF4.Variable.__getitem__

    def record(self, key):
        if self.name == "peak_depth":
            reads.append(key)
        return original(self, key)

    monkeypatch.setattr(netCDF4.Variable, "__getitem__", record)
    total = resident + retained + tile
    with pytest.raises(VenueDecisionRequired) as raised:
        _call(configs, hazard, memory_budget_bytes=total - 1)
    assert raised.value.envelope.total == total
    assert reads == []
    _call(configs, hazard, memory_budget_bytes=total)
    assert reads


def test_closed_forms_of_earlier_iterations_do_not_admit_a_run(tmp_path):
    configs, hazard = _simple(tmp_path)
    envelope = _envelope(configs, hazard)
    cells, n_events, h, w = len(Y) * len(X), 3, 2, 3
    # Iteration 11: retained reductions, domain masks and the closed-form tile set only.
    iteration_11 = cells * (36 + 3 + 1) + cells + h * w * n_events * 30 + 1 * 3 * n_events
    assert iteration_11 < envelope.total
    with pytest.raises(VenueDecisionRequired):
        _call(configs, hazard, memory_budget_bytes=iteration_11)
    # Iteration 14: the T8 price without the one returned plane of h x w x 4 bytes.
    with pytest.raises(VenueDecisionRequired):
        _call(configs, hazard, memory_budget_bytes=envelope.total - h * w * 4)


def test_tiles_are_the_chunk_windows_and_differing_chunk_shapes_are_refused(unpackbits_out, tmp_path):
    ny, nx = 3, 5
    y, x = tuple(207.0 - i for i in range(ny)), tuple(100.0 + i for i in range(nx))
    cube = np.full((2, ny, nx), 2.0, dtype=np.float32)
    depths = {FAMILY: cube}
    configs = _three(tmp_path / "a", depths, depths, depths, chunks=(1, 1, 2, 2), y=y, x=x)
    hazard = _hazard(_everywhere(0, y=y, x=x), _full(2, y=y, x=x), n_events=2, y=y, x=x)
    assert np.isfinite(_call(configs, hazard).families[FAMILY, 10.0].median).all()
    ids = ("E0", "E1")
    mixed = (
        _bundle(tmp_path / "b", "combined", depths, event_ids=ids, chunks=(1, 1, 2, 2), y=y, x=x),
        _bundle(tmp_path / "b", "coastal", depths, event_ids=ids, chunks=(1, 1, 1, 5), y=y, x=x),
        _bundle(tmp_path / "b", "pluvial", depths, event_ids=ids, chunks=(1, 1, 2, 2), y=y, x=x),
    )
    with pytest.raises(ValueError, match="coastal"):
        _call(mixed, hazard, memory_budget_bytes=10**12)


def test_read_path_reads_one_window_plane_at_a_time_with_the_loaded_values(unpackbits_out, tmp_path, monkeypatch):
    ny, nx, n_events = 3, 5, 2
    y, x = tuple(207.0 - i for i in range(ny)), tuple(100.0 + i for i in range(nx))
    cube = (np.arange(n_events * ny * nx, dtype=np.float32).reshape(n_events, ny, nx) + 1) / 7
    cube[0, 0, 0] = np.nan
    depths = {FAMILY: cube}
    configs = _three(tmp_path, depths, depths, depths, chunks=(1, 1, 2, 2), y=y, x=x)
    hazard = _hazard(_everywhere(0, y=y, x=x), _full(n_events, y=y, x=x), n_events=n_events, y=y, x=x)
    recorded = []
    original = netCDF4.Variable.__getitem__

    def record(self, key):
        value = original(self, key)
        if self.name == "peak_depth" and isinstance(key, tuple) and len(key) == 4:
            recorded.append((key, np.array(value, copy=True)))
        return value

    monkeypatch.setattr(netCDF4.Variable, "__getitem__", record)
    _call(configs, hazard)
    monkeypatch.setattr(netCDF4.Variable, "__getitem__", original)
    recorded = list(recorded)
    rows, columns = [(0, 2), (2, 3)], [(0, 2), (2, 4), (4, 5)]
    windows = [(r, c) for r in rows for c in columns]
    assert len(recorded) == len(windows) * 3 * n_events
    with load_bundle(configs[0]) as bundle:
        for key, plane in recorded:
            _, event, rs, cs = key
            assert ((rs.start, rs.stop), (cs.start, cs.stop)) in windows
            assert plane.shape == (rs.stop - rs.start, cs.stop - cs.start)
            expected = bundle.peak_depth[0, event, rs.start : rs.stop, cs.start : cs.stop].values
            np.testing.assert_array_equal(plane, expected)
    assert any(np.isnan(plane).any() for _, plane in recorded)


def test_tile_python_heap_peak_stays_within_the_working_set_term(unpackbits_out, tmp_path):
    # An observation, not a price: with a 32 x 32 window and 12 events the tile working set is large against
    # interpreter overhead, so a tile that allocated a second h x w x N array would exceed it.
    ny = nx = 36
    n_events = 12
    y, x = tuple(1000.0 - i for i in range(ny)), tuple(100.0 + i for i in range(nx))
    rng = np.random.default_rng(7)
    combined = rng.uniform(1.0, 2.0, size=(n_events, ny, nx)).astype(np.float32)
    depths = {FAMILY: combined}
    configs = _three(tmp_path, depths, depths, depths, chunks=(1, 1, 32, 32), y=y, x=x)
    hazard = _hazard(_everywhere(0, y=y, x=x), _full(n_events, y=y, x=x), n_events=n_events, y=y, x=x)
    layout = attribution._layout(
        *configs,
        hazard,
        None,
        sensitivity=SENSITIVITY,
        ci_targets=hazard.targets,
        study_area=_study_area(hazard),
        network_statistics=(),
    )
    working = attribution._price(layout).tile_scratch
    # The 32 x 32 window of 12 events at 30 bytes per cell-event, the four negative-compound event flags, the
    # 34 bytes per cell of the variant scratch, 17 bytes per cell of the three populations' products (one CI target),
    # the two alternative population masks and the three float64 sums (DR-55).
    assert working == (
        32 * 32 * n_events * 30
        + 4 * n_events
        + 34 * 32 * 32
        + 17 * 3 * 32 * 32
        + 2 * 32 * 32 * n_events
        + 3 * 32 * 32 * 8
    )
    with attribution._attribute(layout, configs, hazard, spread_statistic="iqr") as run:
        for window in ((0, 0, 32, 32), (32, 32, 4, 4)):
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                before, _ = tracemalloc.get_traced_memory()
                run.fill_tile(FAMILY, *window)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert peak - before <= working, window


# ---------------------------------------------------------------- DR-10 the network


NODE_DEPTH = Statistic("node", "max_depth")
LINK_FLOW = Statistic("link", "max_flow")
EXCHANGE = Statistic("node", "coupling_exchange_peak_to_surface")


def _values(logical, events, elements):
    """Arrange {(event, element): value} into one bundle's own (event, element) order."""
    return np.array([[logical[event, element] for element in elements] for event in events], dtype=float)


def _spec(nodes, links, values, coupling):
    return {"nodes": list(nodes), "links": list(links), "values": values, "coupling": coupling}


def _flat_depth(n_events):
    return {FAMILY: _cube(n_events, {})}


def _manifests(configs):
    return [json.loads((config.bundle_dir / "MANIFEST.json").read_text()) for config in configs]


def test_node_key_joins_events_and_elements_by_id_with_each_bundle_permuted(unpackbits_out, tmp_path):
    # Logical (event, node) values.  C: E0 A 4, E0 B 9, E1 A 9, E1 B 2.  K: 1, 2, 3, 1.  P: 2, 3, 1, 1.
    # The combined X-year ids are A -> E0 and B -> E1.
    # A: C=4, P=2, K=1 -> (.5, .25, .5).  B: C=2, P=1, K=1 -> (.5, .5, .5).
    # The coastal bundle holds events (E1, E0) and nodes (B, A); the pluvial bundle holds events (E1, E0).
    ids = ("E0", "E1")
    c = {("E0", "A"): 4, ("E0", "B"): 9, ("E1", "A"): 9, ("E1", "B"): 2}
    k = {("E0", "A"): 1, ("E0", "B"): 2, ("E1", "A"): 3, ("E1", "B"): 1}
    p = {("E0", "A"): 2, ("E0", "B"): 3, ("E1", "A"): 1, ("E1", "B"): 1}

    def spec(logical, events, nodes):
        values = {("tritonswmm", "node"): {"max_depth": _values(logical, events, nodes)}}
        return _spec(nodes, ("L1",), values, (list(nodes), [1] * len(nodes)))

    configs = _three(
        tmp_path,
        _flat_depth(2),
        _flat_depth(2),
        _flat_depth(2),
        events={"coastal": ("E1", "E0"), "pluvial": ("E1", "E0")},
        nets={
            "combined": spec(c, ids, ("A", "B")),
            "coastal": spec(k, ("E1", "E0"), ("B", "A")),
            "pluvial": spec(p, ("E1", "E0"), ("A", "B")),
        },
    )
    network = _network_result({("tritonswmm", NODE_DEPTH): [0, 1]}, ids)
    hazard = _hazard(_everywhere(0), _full(2), n_events=2)
    result = _call(configs, hazard, network=network, network_statistics=(("node", "max_depth"),))
    joined = result.network["tritonswmm", NODE_DEPTH, 10.0]
    np.testing.assert_allclose(joined.fractions[:, 0], [0.5, 0.25, 0.5], atol=1e-6)
    np.testing.assert_allclose(joined.fractions[:, 1], [0.5, 0.5, 0.5], atol=1e-6)
    assert joined.reasons.tolist() == [0, 0]
    assert set(result.network) == {("tritonswmm", NODE_DEPTH, 10.0)}


def _exchange_spec(nodes, coupling, value):
    values = {("tritonswmm", "node"): {EXCHANGE.variable: np.full((2, len(nodes)), float(value))}}
    return _spec(nodes, ("L1",), values, coupling)


def _exchange_configs(tmp_path, coastal_coupling=None):
    # Every node appears in all three bundles; flags are stored as int8 0 and 1 as the reducer writes them.
    # combined: node ids A, B; coupling group lists (B, A) with flags (1, 1) -> both retained.
    # coastal: nodes (B, A); coupling group lists (A, B) with flags (1, 1).
    # pluvial: nodes (A, B); coupling flags A 0, B 1 -> A is masked in the pluvial bundle only.
    return _three(
        tmp_path,
        _flat_depth(2),
        _flat_depth(2),
        _flat_depth(2),
        nets={
            "combined": _exchange_spec(("A", "B"), (["B", "A"], [1, 1]), 2.0),
            "coastal": _exchange_spec(("B", "A"), coastal_coupling or (["A", "B"], [1, 1]), 0.5),
            "pluvial": _exchange_spec(("A", "B"), (["A", "B"], [0, 1]), 1.0),
        },
    )


def test_exchange_key_uses_each_bundles_own_coupling_by_node_id(unpackbits_out, tmp_path):
    # Element A is masked by the pluvial bundle's own coupling flag, so P is NaN and A is not eligible
    # (reason 2).  Reusing the combined mask for the pluvial bundle, or applying a mask by position, would
    # leave A eligible.  Element B is retained in all three: C=2, P=1, K=.5 -> (.5, .25, .5).
    configs = _exchange_configs(tmp_path)
    network = _network_result({("tritonswmm", EXCHANGE): [0, 0]}, ("E0", "E1"))
    hazard = _hazard(_everywhere(0), _full(2), n_events=2)
    result = _call(configs, hazard, network=network, network_statistics=((EXCHANGE.kind, EXCHANGE.variable),))
    joined = result.network["tritonswmm", EXCHANGE, 10.0]
    assert joined.reasons.tolist() == [attribution._NONFINITE, 0]
    assert np.isnan(joined.fractions[:, 0]).all()
    np.testing.assert_allclose(joined.fractions[:, 1], [0.5, 0.25, 0.5], atol=1e-6)


def test_a_variable_node_missing_from_a_coupling_group_is_refused_naming_it(unpackbits_out, tmp_path):
    configs = _exchange_configs(tmp_path, coastal_coupling=(["B"], [1]))
    network = _network_result({("tritonswmm", EXCHANGE): [0, 0]}, ("E0", "E1"))
    hazard = _hazard(_everywhere(0), _full(2), n_events=2)
    with pytest.raises(ValueError, match="'A'"):
        _call(configs, hazard, network=network, network_statistics=((EXCHANGE.kind, EXCHANGE.variable),))


def test_reason_codes_for_an_empty_id_a_nan_input_and_a_zero_combined(unpackbits_out, tmp_path):
    # Elements A..D, X-year ids (empty, E1, E1, E0).  E1 values of the combined bundle: B NaN, C 0.
    # D at E0: C=4, P=2, K=1 -> eligible (.5, .25, .5).  Codes: A 1, B 2, C 3, D 0.
    ids = ("E0", "E1")
    nodes = ("A", "B", "C", "D")
    combined = np.array([[1.0, 1.0, 1.0, 4.0], [1.0, np.nan, 0.0, 1.0]])
    coastal = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    pluvial = np.array([[1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0]])
    nets = {
        project: _spec(nodes, ("L1",), {("tritonswmm", "node"): {"max_depth": values}}, (list(nodes), [1] * 4))
        for project, values in (("combined", combined), ("coastal", coastal), ("pluvial", pluvial))
    }
    configs = _three(tmp_path, _flat_depth(2), _flat_depth(2), _flat_depth(2), nets=nets)
    network = _network_result({("tritonswmm", NODE_DEPTH): [-1, 1, 1, 0]}, ids)
    hazard = _hazard(_everywhere(0), _full(2), n_events=2)
    result = _call(configs, hazard, network=network, network_statistics=(("node", "max_depth"),))
    joined = result.network["tritonswmm", NODE_DEPTH, 10.0]
    assert joined.reasons.tolist() == [1, 2, 3, 0]
    assert np.isnan(joined.fractions[:, :3]).all()
    np.testing.assert_allclose(joined.fractions[:, 3], [0.5, 0.25, 0.5], atol=1e-6)


def _two_key_configs(tmp_path, pluvial_has_flow=True):
    nodes, links, ids = ("A", "B", "C"), ("L1", "L2"), ("E0", "E1")
    node_values = np.ones((2, 3))
    flow = np.ones((2, 2))
    values = {("tritonswmm", "node"): {"max_depth": node_values}, ("tritonswmm", "link"): {"max_flow": flow}}
    without = {("tritonswmm", "node"): {"max_depth": node_values}}

    def spec(table):
        return _spec(nodes, links, table, (list(nodes), [1] * 3))

    configs = _three(
        tmp_path,
        _flat_depth(2),
        _flat_depth(2),
        _flat_depth(2),
        nets={
            "combined": spec(values),
            "coastal": spec(values),
            "pluvial": spec(values if pluvial_has_flow else without),
        },
    )
    return configs, ids


def test_required_keys_follow_the_manifests_and_the_requested_statistics(tmp_path):
    configs, _ = _two_key_configs(tmp_path)
    manifests = _manifests(configs)
    requested = (("node", "max_depth"), ("link", "max_flow"), ("link", "flow_last"))
    keys = required_network_keys(manifests, requested, (10.0, 50.0))
    # The available unrequested statistic is never required; the excluded one (flow_last) is not either.
    assert keys == tuple(("tritonswmm", stat, target) for stat in (NODE_DEPTH, LINK_FLOW) for target in (10.0, 50.0))
    assert required_network_keys(manifests, (("node", "max_depth"),), (10.0,)) == (("tritonswmm", NODE_DEPTH, 10.0),)
    assert required_network_keys(manifests, (), (10.0,)) == ()
    short = _manifests(_two_key_configs(tmp_path / "short", pluvial_has_flow=False)[0])
    assert required_network_keys(short, requested, (10.0,)) == (("tritonswmm", NODE_DEPTH, 10.0),)


def test_a_statistic_absent_from_one_single_driver_manifest_is_listed_and_not_required(unpackbits_out, tmp_path):
    configs, ids = _two_key_configs(tmp_path, pluvial_has_flow=False)
    network = _network_result({("tritonswmm", NODE_DEPTH): [0, 0, 0]}, ids)
    hazard = _hazard(_everywhere(0), _full(2), n_events=2)
    statistics = (("node", "max_depth"), ("link", "max_flow"))
    result = _call(configs, hazard, network=network, network_statistics=statistics)
    assert set(result.network) == {("tritonswmm", NODE_DEPTH, 10.0)}
    listed = [entry for entry in result.absent if entry[1:] == ("tritonswmm", LINK_FLOW)]
    assert [entry[0] for entry in listed] == ["pluvial"]


def test_a_required_key_missing_from_network_frequency_is_refused_naming_it(tmp_path):
    configs, ids = _two_key_configs(tmp_path)
    network = _network_result({("tritonswmm", NODE_DEPTH): [0, 0, 0]}, ids)
    hazard = _hazard(_everywhere(0), _full(2), n_events=2)
    with pytest.raises(ValueError, match="max_flow"):
        _call(configs, hazard, network=network, network_statistics=(("node", "max_depth"), ("link", "max_flow")))


def test_network_term_of_the_price_sums_each_keys_own_element_count(tmp_path):
    # Three nodes and two links: 3 x 13 bytes for the node key, 2 x 13 for the link key, in the retained outputs;
    # every term is worked independently of the module.
    configs, ids = _two_key_configs(tmp_path)
    network = _network_result({("tritonswmm", NODE_DEPTH): [0, 0, 0], ("tritonswmm", LINK_FLOW): [0, 0]}, ids)
    hazard = _hazard(_everywhere(0), _full(2), n_events=2)
    node_key, link_key = ("tritonswmm", NODE_DEPTH, 10.0), ("tritonswmm", LINK_FLOW, 10.0)
    envelopes = []
    for selected, requested in (
        ((node_key,), (("node", "max_depth"),)),
        ((node_key, link_key), (("node", "max_depth"), ("link", "max_flow"))),
    ):
        envelope = _envelope(configs, hazard, network, requested)
        independent = _independent_price(
            configs, hazard, network, selected, n_events=2, cells=len(Y) * len(X), chunk=(2, 3)
        )
        assert (envelope.resident_inputs, envelope.retained_outputs, envelope.tile_scratch) == independent
        envelopes.append(envelope)
    assert envelopes[1].retained_outputs - envelopes[0].retained_outputs == 2 * 13
