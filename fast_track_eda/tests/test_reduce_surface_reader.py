"""AC-F1-1: the reducer reads peak depth through ``hhemt.comparison.surface_fields``, bound by derived labels."""

import dataclasses
import json
import re
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr
import zarr
from hhemt import comparison
from hhemt.exceptions import ProcessingError

from fast_track_eda.bundle import DEPTH_FILE, MANIFEST_FILE, NETWORK_FILE, load_bundle
from fast_track_eda.config import analysis_role, load_config
from fast_track_eda.reduce import _surface_bindings, reduce_datatree

from .conftest import COMBINED, CRS, EVENT_IDS, NETWORK_FAMILIES, X, Y

LABELS = ("tritonswmm", "triton_only", "triton_loose")
KEYS = {"tritonswmm": "tritonswmm", "triton_only": "triton", "triton_loose": "tritonloose"}
READER_OFFSET = 1000.0
_ANALYSIS = object()


def _stored(index):
    values = np.arange(len(EVENT_IDS) * len(Y) * len(X), dtype=np.float64).reshape(len(EVENT_IDS), len(Y), len(X))
    values = values + 20 * index
    values[0, 0, 0] = np.nan
    return values


@pytest.fixture
def surface_tree(datatree_factory):
    """A datatree whose depth sits in each label's surface group, as the analysis consolidation writes it."""

    def make(*, labels=LABELS, network=False, crs=None):
        path = datatree_factory(network=network)
        for index, label in enumerate(labels):
            group = comparison._group_of(KEYS[label]).lstrip("/")
            dataset = xr.Dataset(
                {"max_flood_depth": (("event_id", "y", "x"), _stored(index))},
                coords={"event_id": list(EVENT_IDS), "x": list(X), "y": list(Y)},
            )
            dataset["spatial_ref"] = xr.DataArray(0, attrs={"spatial_ref": (crs or {}).get(label, CRS)})
            dataset["max_flood_depth"].attrs["grid_mapping"] = "spatial_ref"
            dataset.to_zarr(path, group=group, mode="w", zarr_format=2, consolidated=False)
        zarr.consolidate_metadata(path)
        return path

    return make


@pytest.fixture
def reader(monkeypatch):
    """Replace the surface reader with one that returns each group's depth shifted by READER_OFFSET.

    The shift makes a value that did not come through the reader distinguishable from one that did.
    """
    calls = []
    behaviour = {"fail": set(), "shift_x": set()}
    tree = []

    def fake(analysis, key, **kwargs):
        assert analysis is _ANALYSIS
        calls.append(key)
        if key in behaviour["fail"]:
            raise ProcessingError("read the surface fields of an adapter", None, f"refused {key}")
        group = comparison._group_of(key).lstrip("/")
        dataset = xr.open_zarr(Path(tree[0]), group=group, chunks=None).load()
        dataset = dataset.sortby("y", ascending=False).sortby("x")
        depth = dataset["max_flood_depth"] + READER_OFFSET
        if key in behaviour["shift_x"]:
            depth = depth.assign_coords(x=depth["x"] + 3.5)
        return xr.Dataset({"max_flood_depth": depth, "max_water_surface_elevation": depth + 1.0})

    monkeypatch.setattr(comparison, "surface_fields", fake)
    fake.calls, fake.behaviour, fake.tree = calls, behaviour, tree
    return fake


def _reduce(tree, event_index, output, reader, labels=LABELS, **kwargs):
    reader.tree[:] = [tree]
    return reduce_datatree(tree, event_index, output, labels, crs=CRS, analysis=_ANALYSIS, **kwargs)


def test_peak_depth_comes_through_the_surface_reader_under_the_declared_labels(
    surface_tree, event_index, tmp_path, reader
):
    output = _reduce(surface_tree(), event_index, tmp_path / "bundle", reader)

    assert sorted(reader.calls) == sorted(KEYS.values())
    with xr.open_dataset(output / DEPTH_FILE) as dataset:
        assert dataset["family"].values.tolist() == list(LABELS)
        for index, label in enumerate(LABELS):
            expected = (_stored(index) + READER_OFFSET).astype("float32")
            np.testing.assert_array_equal(dataset["peak_depth"].sel(family=label).values, expected)
    manifest = json.loads((output / MANIFEST_FILE).read_text())
    assert manifest["family_bindings"] == KEYS
    assert manifest["nonfinite_counts"] == dict.fromkeys(LABELS, 1)
    assert manifest["groups"] == {
        comparison._group_of(KEYS[label]).lstrip("/"): ["max_flood_depth"] for label in LABELS
    }


def test_binding_labels_are_derived_from_each_adapters_surface_group():
    bindings = _surface_bindings()

    assert {label: key for label, (key, _) in bindings.items()}.items() >= KEYS.items()
    for label, (key, group) in bindings.items():
        assert group == comparison._group_of(key).lstrip("/")
        assert group.split("/", 1)[0] == label
    assert "swmm_only" not in bindings
    assert "swmm" not in {key for key, _ in bindings.values()}


def test_standalone_swmm_family_is_refused_by_name_and_stays_on_the_network_path(
    surface_tree, event_index, swmm_model, tmp_path, reader
):
    tree = surface_tree(network=True)
    output = tmp_path / "refused"
    with pytest.raises(ValueError, match=r"label 'swmm_only' matches no surface family"):
        _reduce(tree, event_index, output, reader, ("tritonswmm", "swmm_only"))
    assert not output.exists()

    bundle = _reduce(
        tree,
        event_index,
        tmp_path / "bundle",
        reader,
        LABELS,
        network_families=NETWORK_FAMILIES,
        swmm_model=swmm_model,
    )
    with xr.open_dataset(bundle / DEPTH_FILE) as dataset:
        assert "swmm_only" not in dataset["family"].values.tolist()
    manifest = json.loads((bundle / MANIFEST_FILE).read_text())
    assert manifest["network"]["families"] == list(NETWORK_FAMILIES)
    assert not any({"surface", "mesh", "triton"} & set(group.split("/")) for group in manifest["network"]["groups"])
    with netCDF4.Dataset(bundle / NETWORK_FILE) as network:
        assert set(network.groups) - {"geometry"} == set(NETWORK_FAMILIES)


@pytest.mark.parametrize("failing", ["tritonswmm", "triton"])
def test_failed_surface_read_stops_the_reduction_with_no_bundle(surface_tree, event_index, tmp_path, reader, failing):
    reader.behaviour["fail"].add(failing)
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match=rf"(?s)surface reader refused adapter '{failing}': .*refused {failing}"):
        _reduce(surface_tree(), event_index, output, reader)
    assert not output.exists() or not any(output.iterdir())


def test_reader_grid_that_differs_between_families_is_refused(surface_tree, event_index, tmp_path, reader):
    reader.behaviour["shift_x"].add("tritonloose")
    with pytest.raises(ValueError, match=re.escape("triton_loose/surface/summary: grid x differs")):
        _reduce(surface_tree(), event_index, tmp_path / "bundle", reader)


def test_recorded_crs_of_a_surface_group_must_match(surface_tree, event_index, tmp_path, reader):
    tree = surface_tree(crs={"triton_only": "EPSG:32147"})
    with pytest.raises(ValueError, match=r"triton_only/surface/summary: recorded CRS 'EPSG:32147' differs"):
        _reduce(tree, event_index, tmp_path / "bundle", reader)


def _bundle_config(project_factory, bundle):
    config = load_config(project_factory(changes={"expected_families": list(LABELS)}))
    return dataclasses.replace(config, bundle_dir=bundle)


def test_loader_checks_family_bindings_and_accepts_a_bundle_without_them(
    surface_tree, event_index, tmp_path, reader, project_factory
):
    bundle = _reduce(surface_tree(), event_index, tmp_path / "bundle", reader)
    config = _bundle_config(project_factory, bundle)
    with load_bundle(config) as loaded:
        assert loaded.peak_depth.coords["family"].values.tolist() == list(LABELS)

    manifest_path = bundle / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest["family_bindings"] = {"tritonswmm": "tritonswmm", "triton": "triton"}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="family_bindings .* do not name the families"):
        with load_bundle(config):
            pass

    del manifest["family_bindings"]
    manifest_path.write_text(json.dumps(manifest))
    with load_bundle(config) as loaded:
        assert loaded.peak_depth.coords["family"].values.tolist() == list(LABELS)


def test_hecras_observed_event_analysis_resolves_to_the_combined_role():
    assert analysis_role("norfolk_observed_event_hecras_v0_3_0") == analysis_role(COMBINED)
