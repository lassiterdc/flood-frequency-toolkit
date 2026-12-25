"""Behaviour that must survive the removal of the weather-event statistics code."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import flood_frequency_toolkit
from flood_frequency_toolkit.config import load_config_from_dict

_PACKAGE_PARENT = Path(flood_frequency_toolkit.__file__).parents[1]

_MASK_SCRIPT = """
import numpy as np
import xarray as xr
from shapely.geometry import box

from flood_frequency_toolkit.io.gis_io import create_mask_from_polygon

coords = {"x": [50.0, 150.0, 250.0], "y": [250.0, 150.0, 50.0]}
ds = xr.Dataset({"depth": (("y", "x"), np.zeros((3, 3)))}, coords=coords)
mask = create_mask_from_polygon(box(0.0, 0.0, 100.0, 300.0), ds, 32147)
assert int(mask.sum()) == 3, int(mask.sum())
"""


def _primary_config(tmp_path: Path) -> dict:
    return {
        "fha_approach": "ssfha",
        "fha_id": "primary",
        "project_name": "p",
        "is_comparative_analysis": False,
        "output_dir": str(tmp_path),
        "n_years_synthesized": 10,
        "return_periods": [1, 2],
        "alpha": 0.0,
        "beta": 0.0,
        "toggle_uncertainty": False,
        "toggle_mcds": False,
        "toggle_ppcct": False,
        "toggle_flood_risk": False,
        "toggle_design_comparison": False,
        "weather_event_indices": ["event_type", "year", "event_id"],
        "study_area_id": "a",
        "crs_epsg": 32147,
        "triton_outputs": {"combined": str(tmp_path / "combined.zarr")},
        "event_data": {"sim_event_summaries": str(tmp_path / "summaries.csv")},
        "execution": {"mode": "local_concurrent"},
    }


def test_primary_analysis_config_loads(tmp_path):
    cfg = load_config_from_dict(_primary_config(tmp_path))
    assert cfg.is_comparative_analysis is False


def test_polygon_mask_works_in_a_fresh_interpreter():
    """Masking must not depend on some earlier import having registered ``.rio``."""
    env = {**os.environ, "PYTHONPATH": str(_PACKAGE_PARENT)}
    result = subprocess.run(
        [sys.executable, "-c", _MASK_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
