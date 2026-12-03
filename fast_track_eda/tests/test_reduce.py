import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda.bundle import load_network
from fast_track_eda.config import load_config
from fast_track_eda.config import main as check_configs
from fast_track_eda.reduce import main, reduce_datatree

from .conftest import COASTAL, COMBINED, CRS, EVENT_IDS, EVENT_STARTS, FAMILIES, NETWORK_FAMILIES, X, Y


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({FAMILIES[1]: {"missing_group": True}}, "missing group triton_only/triton/summary"),
        ({FAMILIES[1]: {"missing_variable": True}}, "triton_only/triton/summary: missing variable max_flood_depth"),
        ({FAMILIES[1]: {"event_ids": EVENT_IDS[::-1]}}, "triton_only/triton/summary: event_id order differs"),
        ({FAMILIES[1]: {"x": tuple(x + 3.5 for x in X)}}, "triton_only/triton/summary: grid x differs"),
        ({"extra_family": {}}, "family set ['extra_family', 'triton_only', 'tritonswmm'] differs"),
    ],
)
def test_refuses_incompatible_groups(datatree_factory, event_index, tmp_path, changes, message):
    path = datatree_factory(changes=changes)
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match=re.escape(message)):
        reduce_datatree(path, event_index, output, FAMILIES, crs=CRS)
    assert not output.exists()


@pytest.mark.parametrize(
    ("event_id", "message"),
    [("not-an-event", "does not match"), ("year.2_event_type.compound_event_id.6", "does not join")],
)
def test_refuses_event_without_a_valid_index_key(datatree_factory, event_index, tmp_path, event_id, message):
    path = datatree_factory(event_ids=(event_id, EVENT_IDS[1]))
    with pytest.raises(ValueError, match=rf"{re.escape(event_id)}.*{message}"):
        reduce_datatree(path, event_index, tmp_path / "bundle", FAMILIES, crs=CRS)


def test_footprint_stop_precedes_index_and_writes(datatree_factory, tmp_path, capsys):
    path = datatree_factory()
    output = tmp_path / "bundle"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--datatree",
                str(path),
                "--event-index",
                str(tmp_path / "absent.csv"),
                "--output-dir",
                str(output),
                "--expected-families",
                *FAMILIES,
                "--crs",
                CRS,
                "--max-footprint-gb",
                "0",
            ]
        )
    assert exc.value.code != 0
    captured = capsys.readouterr()
    assert "Estimated footprint:" in captured.out
    assert "exceeds --max-footprint-gb" in captured.err
    assert not output.exists()


@pytest.mark.parametrize(
    "recorded_crs",
    [None, "EPSG:26917", 'PROJCRS["NAD83 / Virginia South"]', {"grid_mapping_name": "lambert_conformal_conic"}],
)
def test_cli_crs_falls_back_only_when_unrecorded(datatree_factory, event_index, tmp_path, capsys, recorded_crs):
    path = datatree_factory(changes={FAMILIES[0]: {"crs": None}, FAMILIES[1]: {"crs": recorded_crs}})
    output = tmp_path / "bundle"
    configured_crs = "EPSG:32147"
    args = [
        "--datatree",
        str(path),
        "--event-index",
        str(event_index),
        "--output-dir",
        str(output),
        "--expected-families",
        *FAMILIES,
        "--crs",
        configured_crs,
    ]
    if recorded_crs is not None:
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 1
        assert f"recorded CRS {str(recorded_crs)!r} differs from --crs {configured_crs!r}" in capsys.readouterr().err
        assert not output.exists()
        return

    main(args)
    manifest = json.loads((output / "MANIFEST.json").read_text())
    assert manifest["grid"]["crs"] == configured_crs
    with xr.open_dataset(output / "peak_depth.nc") as dataset:
        assert dataset.attrs["crs"] == configured_crs


def test_bundle_records_values_join_digests_and_nonfinite_counts(bundle_factory):
    _, config = bundle_factory(network=True)
    output = config.bundle_dir
    manifest = json.loads((output / "MANIFEST.json").read_text())
    assert manifest["experiment"] == COMBINED
    assert manifest["driver_role"] == "combined"
    assert manifest["event_ids"] == list(EVENT_IDS)
    assert manifest["grid"] == {"x": list(X), "y": list(Y), "crs": CRS}
    assert manifest["groups"] == {f"{family}/triton/summary": ["max_flood_depth"] for family in FAMILIES}
    assert manifest["nonfinite_counts"] == {FAMILIES[0]: 1, FAMILIES[1]: 2}
    assert manifest["sha256"] == {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in ("peak_depth.nc", "events.csv", "network.nc")
    }
    events = pd.read_csv(output / "events.csv")
    assert events.to_records(index=False).tolist() == [
        (0, EVENT_IDS[0], 2005, "compound", EVENT_STARTS[0]),
        (1, EVENT_IDS[1], 2001, "pluvial", EVENT_STARTS[1]),
    ]
    with xr.open_dataset(output / "peak_depth.nc") as dataset:
        depth = dataset["peak_depth"]
        assert depth.dims == ("family", "event", "y", "x")
        assert depth.dtype == np.float32
        np.testing.assert_array_equal(depth.sel(family=FAMILIES[0], event=1).values, [[6, 7, 8], [9, 10, 11]])
        np.testing.assert_array_equal(
            depth.sel(family=FAMILIES[1], event=0).values, [[np.nan, np.inf, 22], [23, 24, 25]]
        )


def test_source_identity_fallback_and_root_precedence(datatree_factory, event_index, tmp_path):
    config = tmp_path / "analysis.yaml"
    config.write_text(f"analysis_id: {COASTAL}\n")
    for name, root_id, expected, role in (
        ("fallback", None, COASTAL, "coastal-only"),
        ("root", COMBINED, COMBINED, "combined"),
    ):
        source = datatree_factory(name=name, analysis_id=root_id)
        bundle = reduce_datatree(
            source, event_index, tmp_path / f"bundle-{name}", FAMILIES, crs=CRS, analysis_config=config
        )
        manifest = json.loads((bundle / "MANIFEST.json").read_text())
        assert (manifest["experiment"], manifest["driver_role"]) == (expected, role)


@pytest.mark.parametrize(
    ("analysis_id", "message"), [(None, "missing.*analysis_id"), ("unknown", "unknown analysis_id")]
)
def test_refuses_unknown_or_missing_source_identity(datatree_factory, event_index, tmp_path, analysis_id, message):
    source = datatree_factory(analysis_id=analysis_id)
    with pytest.raises(ValueError, match=message):
        reduce_datatree(source, event_index, tmp_path / "bundle", FAMILIES, crs=CRS)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"event_index": None}, "event_index: missing"),
        ({"record_length": 42}, "record_length: unexpected"),
        ({"coverage_years": [True]}, "coverage_years: expected"),
        ({"crs": None}, "crs: missing"),
        ({"crs": 32147}, "crs: expected str"),
        ({"crs": "EPSG:32147x"}, "crs: expected EPSG:digits"),
        ({"network_families": ["swmm_only", 4]}, "network_families: expected"),
        ({"swmm_model": "model.inp"}, "swmm_model: expected an absolute"),
        ({"datatree": "relative.zarr"}, "datatree: expected an absolute"),
        ({"project": "another_name"}, "project: must match"),
        ({"bundle_dir": "/bundle"}, "bundle_dir: expected a path within"),
    ],
)
def test_config_refuses_invalid_fields(project_factory, changes, message):
    path = project_factory(changes=changes)
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_config_check_accepts_multiple_projects(project_factory, capsys):
    combined = project_factory()
    coastal = project_factory(project="coastal", experiment=COASTAL)
    check_configs(["--check", str(combined), str(coastal)])
    report = capsys.readouterr().out
    assert f"{combined}: combined OK" in report
    assert f"{coastal}: coastal OK" in report


def test_config_accepts_empty_network_families(project_factory):
    assert load_config(project_factory(network=True, changes={"network_families": []})).network_families == ()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({("swmm_only", "swmm_link"): {"missing_group": True}}, r"missing group swmm_only/swmm_link/summary"),
        ({("swmm_only", "system"): {"event_ids": EVENT_IDS[::-1]}}, r"swmm_only/system/summary: event_id order"),
        ({("swmm_only", "swmm_link"): {"link_id": ["L2", "L1"]}}, r"swmm_only/swmm_link/summary: link_id differs"),
        ({("swmm_only", "swmm_node"): {"node_id": ["N2", "N1"]}}, r"swmm_only/swmm_node/summary: node_id differs"),
        ({"vary_flag": True}, r"is_coupling_node varies for node .*N1.*between events.*compound.*pluvial"),
        ({("tritonswmm", "swmm_node_hydro"): {"dem_x": 104.0}}, r"node .*N1.*more than one grid cell"),
    ],
)
def test_refuses_incompatible_network(datatree_factory, event_index, swmm_model, tmp_path, changes, message):
    source = datatree_factory(network=True, network_changes=changes)
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match=message):
        reduce_datatree(
            source, event_index, output, FAMILIES, crs=CRS, network_families=NETWORK_FAMILIES, swmm_model=swmm_model
        )
    assert not output.exists()


def test_refuses_node_without_coordinates(datatree_factory, event_index, swmm_model, tmp_path):
    source = datatree_factory(network=True)
    swmm_model.write_text(swmm_model.read_text().replace("N2 103.5 203.5\n", ""))
    with pytest.raises(ValueError, match=r"missing node geometry for .*N2"):
        reduce_datatree(
            source,
            event_index,
            tmp_path / "bundle",
            FAMILIES,
            crs=CRS,
            network_families=NETWORK_FAMILIES,
            swmm_model=swmm_model,
        )


def test_network_footprint_alone_stops_reduction(datatree_factory, event_index, swmm_model, tmp_path, capsys):
    source = datatree_factory(network=True)
    output = tmp_path / "bundle"
    depth_only_limit = len(FAMILIES) * len(EVENT_IDS) * len(Y) * len(X) * np.dtype("float32").itemsize / 1e9
    with pytest.raises(ValueError, match="exceeds --max-footprint-gb"):
        reduce_datatree(
            source,
            event_index,
            output,
            FAMILIES,
            crs=CRS,
            network_families=NETWORK_FAMILIES,
            swmm_model=swmm_model,
            max_footprint_gb=depth_only_limit,
        )
    report = capsys.readouterr().out
    assert int(re.search(r"(\d+) network bytes", report)[1]) > depth_only_limit * 1e9
    assert not output.exists()


def test_network_preserves_measured_group_payloads(bundle_factory):
    _, config = bundle_factory(network=True)
    with load_network(config) as bundle:
        groups = {
            "/swmm_only/swmm_link",
            "/swmm_only/swmm_node",
            "/swmm_only/system",
            "/tritonswmm/swmm_link",
            "/tritonswmm/swmm_node",
            "/tritonswmm/swmm_node_hydro",
            "/tritonswmm/swmm_subcatchment_hydro",
        }
        assert set(bundle.groups) == groups | {"/tritonswmm/swmm_node_coupling"}
        dimensions = {"event_id": "event", "link_id": "link", "node_id": "node", "subcatchment_id": "subcatchment"}
        for name in groups:
            actual = bundle.groups[name]
            with xr.open_zarr(config.datatree, group=f"{name[1:]}/summary", decode_cf=False) as source:
                assert set(actual.variables) == set(source.variables)
                for key, variable in source.variables.items():
                    copied = actual.variables[key]
                    assert copied.dims == tuple(dimensions.get(dim, dim) for dim in variable.dims)
                    assert copied.dtype == variable.dtype
                    np.testing.assert_array_equal(copied.values, variable.values)
                    assert set(copied.attrs) == set(variable.attrs)
                    for attr, value in variable.attrs.items():
                        np.testing.assert_equal(copied.attrs[attr], value)
        flags = bundle.groups["/tritonswmm/swmm_node_coupling"]["coupling_node"]
        assert flags.dims == ("node",)
        assert flags.dtype == np.int8
        np.testing.assert_array_equal(flags, [1, 0])
        np.testing.assert_array_equal(bundle.geometry["link_kind"], ["conduit", "pump"])
        np.testing.assert_array_equal(bundle.geometry["link_from"], ["N1", "N2"])
        np.testing.assert_array_equal(bundle.geometry["vertex_x"], [102.0])
        np.testing.assert_array_equal(bundle.geometry["polygon_subcatchment"], ["S1", "S1", "S1"])
        np.testing.assert_array_equal(bundle.geometry["polygon_x"], [100.0, 103.0, 103.0])
