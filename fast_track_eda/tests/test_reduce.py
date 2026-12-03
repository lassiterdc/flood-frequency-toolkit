import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda.config import load_config
from fast_track_eda.config import main as check_configs
from fast_track_eda.reduce import main, reduce_datatree

from .conftest import COASTAL, COMBINED, CRS, EVENT_IDS, EVENT_STARTS, FAMILIES, X, Y


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({FAMILIES[1]: {"missing_group": True}}, "missing group triton_only/triton/summary"),
        ({FAMILIES[1]: {"missing_variable": True}}, "triton_only/triton/summary: missing variable max_flood_depth"),
        ({FAMILIES[1]: {"event_ids": EVENT_IDS[::-1]}}, "triton_only/triton/summary: event_id order differs"),
        ({FAMILIES[1]: {"x": tuple(x + 3.5 for x in X)}}, "triton_only/triton/summary: grid x differs"),
        ({FAMILIES[1]: {"crs": "EPSG:26917"}}, "triton_only/triton/summary: grid CRS differs"),
        ({"extra_family": {}}, "family set ['extra_family', 'triton_only', 'tritonswmm'] differs"),
    ],
)
def test_refuses_incompatible_groups(datatree_factory, event_index, tmp_path, changes, message):
    path = datatree_factory(changes=changes)
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match=re.escape(message)):
        reduce_datatree(path, event_index, output, FAMILIES)
    assert not output.exists()


@pytest.mark.parametrize(
    ("event_id", "message"),
    [("not-an-event", "does not match"), ("year.2_event_type.compound_event_id.6", "does not join")],
)
def test_refuses_event_without_a_valid_index_key(datatree_factory, event_index, tmp_path, event_id, message):
    path = datatree_factory(event_ids=(event_id, EVENT_IDS[1]))
    with pytest.raises(ValueError, match=rf"{re.escape(event_id)}.*{message}"):
        reduce_datatree(path, event_index, tmp_path / "bundle", FAMILIES)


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
                "--max-footprint-gb",
                "0",
            ]
        )
    assert exc.value.code != 0
    captured = capsys.readouterr()
    assert "Estimated footprint:" in captured.out
    assert "exceeds --max-footprint-gb" in captured.err
    assert not output.exists()


def test_bundle_records_values_join_digests_and_nonfinite_counts(bundle_factory):
    _, config = bundle_factory()
    output = config.bundle_dir
    manifest = json.loads((output / "MANIFEST.json").read_text())
    assert manifest["experiment"] == COMBINED
    assert manifest["driver_role"] == "combined"
    assert manifest["event_ids"] == list(EVENT_IDS)
    assert manifest["grid"] == {"x": list(X), "y": list(Y), "crs": CRS}
    assert manifest["groups"] == {f"{family}/triton/summary": ["max_flood_depth"] for family in FAMILIES}
    assert manifest["nonfinite_counts"] == {FAMILIES[0]: 1, FAMILIES[1]: 2}
    assert manifest["sha256"] == {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in ("peak_depth.nc", "events.csv")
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
        bundle = reduce_datatree(source, event_index, tmp_path / f"bundle-{name}", FAMILIES, analysis_config=config)
        manifest = json.loads((bundle / "MANIFEST.json").read_text())
        assert (manifest["experiment"], manifest["driver_role"]) == (expected, role)


@pytest.mark.parametrize(
    ("analysis_id", "message"), [(None, "missing.*analysis_id"), ("unknown", "unknown analysis_id")]
)
def test_refuses_unknown_or_missing_source_identity(datatree_factory, event_index, tmp_path, analysis_id, message):
    source = datatree_factory(analysis_id=analysis_id)
    with pytest.raises(ValueError, match=message):
        reduce_datatree(source, event_index, tmp_path / "bundle", FAMILIES)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"event_index": None}, "event_index: missing"),
        ({"record_length": 42}, "record_length: unexpected"),
        ({"coverage_years": [True]}, "coverage_years: expected"),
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
