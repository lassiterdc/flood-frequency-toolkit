import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda.bundle import load_bundle, load_network
from fast_track_eda.config import load_config
from fast_track_eda.config import main as check_configs
from fast_track_eda.reduce import main, reduce_datatree

from .conftest import (
    COASTAL,
    COMBINED,
    CRS,
    EVENT_IDS,
    EVENT_STARTS,
    FAMILIES,
    NETWORK_FAMILIES,
    X,
    Y,
    surface_analysis,
)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({FAMILIES[1]: {"missing_group": True}}, "missing group triton_only/surface/summary"),
        (
            {FAMILIES[1]: {"missing_variable": True}},
            "triton_only/surface/summary: the surface reader refused adapter 'triton'",
        ),
        ({FAMILIES[1]: {"event_ids": EVENT_IDS[::-1]}}, "triton_only/surface/summary: event_id order differs"),
        ({FAMILIES[1]: {"x": tuple(x + 3.5 for x in X)}}, "triton_only/surface/summary: grid x differs"),
        ({"extra_family": {}}, "family set ['extra_family', 'triton_only', 'tritonswmm'] differs"),
    ],
)
def test_refuses_incompatible_groups(datatree_factory, event_index, tmp_path, changes, message):
    path = datatree_factory(changes=changes)
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match=re.escape(message)):
        reduce_datatree(path, event_index, output, FAMILIES, analysis=surface_analysis(path), crs=CRS)
    assert not output.exists()


@pytest.mark.parametrize(
    ("event_id", "message"),
    [("not-an-event", "does not match"), ("year.2_event_type.compound_event_id.6", "does not join")],
)
def test_refuses_event_without_a_valid_index_key(datatree_factory, event_index, tmp_path, event_id, message):
    path = datatree_factory(event_ids=(event_id, EVENT_IDS[1]))
    with pytest.raises(ValueError, match=rf"{re.escape(event_id)}.*{message}"):
        reduce_datatree(path, event_index, tmp_path / "bundle", FAMILIES, analysis=surface_analysis(path), crs=CRS)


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
                "--system-config",
                "system.yaml",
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
        "--system-config",
        "system.yaml",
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
    assert manifest["groups"] == {f"{family}/surface/summary": ["max_flood_depth"] for family in FAMILIES}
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
            source,
            event_index,
            tmp_path / f"bundle-{name}",
            FAMILIES,
            analysis=surface_analysis(source),
            crs=CRS,
            analysis_config=config,
        )
        manifest = json.loads((bundle / "MANIFEST.json").read_text())
        assert (manifest["experiment"], manifest["driver_role"]) == (expected, role)


def test_loose_experiment_reduces_as_the_combined_role(datatree_factory, event_index, tmp_path):
    experiment = "norfolk_observed_event_loose_v0_3_0"
    families = (*FAMILIES, "triton_loose")
    source = datatree_factory(name="loose", analysis_id=experiment, changes={"triton_loose": {}})
    bundle = reduce_datatree(
        source, event_index, tmp_path / "bundle", families, analysis=surface_analysis(source), crs=CRS
    )
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    assert (manifest["experiment"], manifest["driver_role"]) == (experiment, "combined")


@pytest.mark.parametrize(
    ("analysis_id", "message"), [(None, "missing.*analysis_id"), ("unknown", "unknown analysis_id")]
)
def test_refuses_unknown_or_missing_source_identity(datatree_factory, event_index, tmp_path, analysis_id, message):
    source = datatree_factory(analysis_id=analysis_id)
    with pytest.raises(ValueError, match=message):
        reduce_datatree(source, event_index, tmp_path / "bundle", FAMILIES, analysis=surface_analysis(source), crs=CRS)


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
            source,
            event_index,
            output,
            FAMILIES,
            analysis=surface_analysis(source),
            crs=CRS,
            network_families=NETWORK_FAMILIES,
            swmm_model=swmm_model,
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
            analysis=surface_analysis(source),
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
            analysis=surface_analysis(source),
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


# --- DR-41: the resolution member's variant row joins the reducer ---------------------------------

MEMBER = "t0p1"
RESOLUTION = f"member_{MEMBER}"  # a real member root: analysis_id member_{id}, no member_id (DR-52)
MEMBER_KEYS = ("member", "threshold_m2", "conduits", "output_sha256", "input_sha256")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def member_inputs(datatree_factory, swmm_model, tmp_path):
    """A resolution datatree, the pruned .inp, the unpruned baseline .inp and the campaign's variant table."""
    baseline = tmp_path / "baseline.inp"
    baseline.write_text(swmm_model.read_text() + "[OPTIONS]\nFLOW_UNITS CMS\n")

    def make(*, rows=None):
        table = tmp_path / "variant_table.csv"
        rows = rows or [
            ("full", 0, 1144, _digest(baseline), _digest(baseline)),
            (MEMBER, 0.1, 848, _digest(swmm_model), _digest(baseline)),
        ]
        pd.DataFrame(rows, columns=["member_id", "threshold_m2", "conduits", "output_sha256", "input_sha256"]).to_csv(
            table, index=False
        )
        return table

    return datatree_factory(analysis_id=RESOLUTION, network=True), make, baseline


def _member_args(source, event_index, output, model, table, *extra):
    """The argument list the estate launcher builds from a member config (DR-41, SE56)."""
    return [
        "--datatree",
        str(source),
        "--event-index",
        str(event_index),
        "--output-dir",
        str(output),
        "--expected-families",
        *FAMILIES,
        "--crs",
        CRS,
        "--system-config",
        "system.yaml",
        "--network-families",
        *NETWORK_FAMILIES,
        "--swmm-model",
        str(model),
        *extra,
        "--member",
        MEMBER,
        "--variant-table",
        str(table),
    ]


def test_member_pruned_inp_passes_and_records_member_keys(member_inputs, event_index, swmm_model, tmp_path):
    source, make_table, baseline = member_inputs
    output = tmp_path / "bundle"
    main(_member_args(source, event_index, output, swmm_model, make_table()))
    manifest = json.loads((output / "MANIFEST.json").read_text())
    assert {key: manifest[key] for key in MEMBER_KEYS} == {
        "member": MEMBER,
        "threshold_m2": 0.1,
        "conduits": 848,
        "output_sha256": _digest(swmm_model),
        "input_sha256": _digest(baseline),
    }
    assert manifest["driver_role"] == "resolution"
    assert manifest["network"]["swmm_model_sha256"] == manifest["output_sha256"]


def test_member_baseline_inp_refused_naming_output_sha256(member_inputs, event_index, tmp_path, capsys):
    source, make_table, baseline = member_inputs
    output = tmp_path / "bundle"
    with pytest.raises(SystemExit) as exc:
        main(_member_args(source, event_index, output, baseline, make_table()))
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert "output_sha256" in error
    assert MEMBER in error
    assert not output.exists()


def test_member_row_missing_refused(member_inputs, event_index, swmm_model, tmp_path, capsys):
    source, make_table, baseline = member_inputs
    table = make_table(rows=[("full", 0, 1144, _digest(baseline), _digest(baseline))])
    with pytest.raises(SystemExit) as exc:
        main(_member_args(source, event_index, tmp_path / "bundle", swmm_model, table))
    assert exc.value.code == 1
    assert f"no row for member {MEMBER!r}" in capsys.readouterr().err
    assert not (tmp_path / "bundle").exists()


def test_member_row_duplicated_refused(member_inputs, event_index, swmm_model, tmp_path, capsys):
    source, make_table, baseline = member_inputs
    row = (MEMBER, 0.1, 848, _digest(swmm_model), _digest(baseline))
    with pytest.raises(SystemExit) as exc:
        main(_member_args(source, event_index, tmp_path / "bundle", swmm_model, make_table(rows=[row, row])))
    assert exc.value.code == 1
    assert f"2 rows for member {MEMBER!r}" in capsys.readouterr().err
    assert not (tmp_path / "bundle").exists()


def test_main_without_member_unchanged(datatree_factory, event_index, swmm_model, tmp_path):
    source = datatree_factory(network=True)
    output = tmp_path / "bundle"
    main(
        [
            "--datatree",
            str(source),
            "--event-index",
            str(event_index),
            "--output-dir",
            str(output),
            "--expected-families",
            *FAMILIES,
            "--crs",
            CRS,
            "--system-config",
            "system.yaml",
            "--network-families",
            *NETWORK_FAMILIES,
            "--swmm-model",
            str(swmm_model),
        ]
    )
    manifest = json.loads((output / "MANIFEST.json").read_text())
    assert manifest.keys().isdisjoint(MEMBER_KEYS)
    assert manifest["driver_role"] == "combined"


def test_member_needs_a_variant_table_and_a_resolution_datatree(
    member_inputs, datatree_factory, event_index, swmm_model, tmp_path, capsys
):
    source, make_table, _ = member_inputs
    table = make_table()
    args = _member_args(source, event_index, tmp_path / "bundle", swmm_model, table)
    for dropped, message in (("--variant-table", "given together"), ("--member", "given together")):
        position = args.index(dropped)
        with pytest.raises(SystemExit) as exc:
            main([*args[:position], *args[position + 2 :]])
        assert exc.value.code == 1
        assert message in capsys.readouterr().err
    combined = datatree_factory(name="combined", network=True)
    with pytest.raises(SystemExit) as exc:
        main(_member_args(combined, event_index, tmp_path / "other", swmm_model, table))
    assert exc.value.code == 1
    assert "only the resolution role carries members" in capsys.readouterr().err
    assert not (tmp_path / "bundle").exists()
    assert not (tmp_path / "other").exists()


# --- C28 (DR-52, G48): a real member root names itself member_{id} ----------------------------------------------


def _c28_args(source, event_index, output, model, table, member):
    """The launcher's argument list for a depth-and-network member tree, as the DR-41 tests above pass it."""
    return [
        "--datatree",
        str(source),
        "--event-index",
        str(event_index),
        "--output-dir",
        str(output),
        "--expected-families",
        *FAMILIES,
        "--crs",
        CRS,
        "--system-config",
        "system.yaml",
        "--network-families",
        *NETWORK_FAMILIES,
        "--swmm-model",
        str(model),
        "--member",
        member,
        "--variant-table",
        str(table),
    ]


@pytest.fixture
def t1p0_inputs(datatree_factory, swmm_model, tmp_path):
    """A tree whose root analysis_id is member_t1p0, its model and a variant table holding two members."""
    baseline = tmp_path / "baseline.inp"
    baseline.write_text(swmm_model.read_text() + "[OPTIONS]\nFLOW_UNITS CMS\n")
    rows = [
        ("t1p0", 1.0, 175, _digest(swmm_model), _digest(baseline)),
        ("t0p05", 0.05, 1090, "f" * 64, _digest(baseline)),
    ]
    table = tmp_path / "variant_table.csv"
    columns = ["member_id", "threshold_m2", "conduits", "output_sha256", "input_sha256"]
    pd.DataFrame(rows, columns=columns).to_csv(table, index=False)
    return datatree_factory(analysis_id="member_t1p0", network=True), table


def test_c28_reducer_member_tree_writes_experiment_load_bundle_accepts(
    t1p0_inputs, project_factory, event_index, swmm_model
):
    source, table = t1p0_inputs
    changes = {"member": "t1p0", "variant_table": str(table)}
    path = project_factory(project="norfolk_resolution_t1p0", experiment="member_t1p0", network=True, changes=changes)
    config = load_config(path)
    main(_c28_args(source, event_index, config.bundle_dir, swmm_model, table, "t1p0"))
    manifest = json.loads((config.bundle_dir / "MANIFEST.json").read_text())
    assert (manifest["experiment"], manifest["driver_role"], manifest["member"]) == (
        "member_t1p0",
        "resolution",
        "t1p0",
    )
    with load_bundle(config) as bundle:
        assert bundle.peak_depth.sizes["event"] == len(EVENT_IDS)


def test_c28_reducer_wrong_member_refused(t1p0_inputs, event_index, swmm_model, tmp_path, capsys):
    source, table = t1p0_inputs
    output = tmp_path / "bundle"
    with pytest.raises(SystemExit) as exc:
        main(_c28_args(source, event_index, output, swmm_model, table, "t0p05"))
    assert exc.value.code == 1
    assert "the tree's analysis_id is 'member_t1p0', not member_t0p05" in capsys.readouterr().err
    assert not output.exists()
