import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
import zarr

from fast_track_eda.config import EXPERIMENT_ROLES, load_config
from fast_track_eda.reduce import reduce_datatree

COMBINED = "norfolk_observed_event_v0_3_0"
COASTAL = "norfolk_observed_event_coastal_only_v0_3_0"
FAMILIES = ("tritonswmm", "triton_only")
EVENT_IDS = ("year.2_event_type.compound_event_id.5", "year.0_event_type.pluvial_event_id.3")
EVENT_STARTS = ("2005-10-05 08:00:00", "2001-02-03 04:05:06")
X = (100.0, 103.5, 107.0)
Y = (207.0, 203.5)
CRS = "EPSG:26918"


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
    def make(*, name="source", analysis_id=COMBINED, event_ids=EVENT_IDS, changes=None):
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
                {
                    "max_flood_depth": (("event_id", "y", "x"), values),
                    "spatial_ref": xr.DataArray(0, attrs={"spatial_ref": options.get("crs", CRS)}),
                },
                coords={"event_id": list(ids), "x": list(options.get("x", X)), "y": list(Y)},
            )
            dataset["max_flood_depth"].attrs["grid_mapping"] = "spatial_ref"
            encoding = {"max_flood_depth": {"chunks": (1, 1, 2)}}
            if options.get("missing_variable"):
                dataset = dataset.drop_vars("max_flood_depth")
                encoding = {}
            dataset.to_zarr(
                path, group=f"{family}/triton/summary", mode="a", zarr_format=2, consolidated=False, encoding=encoding
            )
        zarr.consolidate_metadata(path)
        return path

    return make


@pytest.fixture
def project_factory(tmp_path, event_index):
    def make(*, project="combined", experiment=COMBINED, changes=None):
        path = tmp_path / "projects" / f"{project}.yaml"
        path.parent.mkdir(exist_ok=True)
        data = {
            "project": project,
            "datatree": str(tmp_path / project / "analysis_datatree.zarr"),
            "event_index": str(event_index),
            "expected_experiment": experiment,
            "expected_role": EXPERIMENT_ROLES[experiment],
            "expected_families": list(FAMILIES),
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
    def make(*, project="combined", experiment=COMBINED, **source_changes):
        config_path = project_factory(project=project, experiment=experiment)
        config = load_config(config_path)
        source = datatree_factory(name=project, analysis_id=experiment, **source_changes)
        reduce_datatree(source, config.event_index, config.bundle_dir, config.expected_families)
        return config_path, config

    return make
