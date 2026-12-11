import json

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda.bootstrap import EventRecord, VenueDecisionRequired, run_hazard, shared_year_draws
from fast_track_eda.bundle import DEPTH_DIMS, DEPTH_FILE, EVENT_COLUMNS, EVENTS_FILE, MANIFEST_FILE, file_digest
from fast_track_eda.config import ProjectConfig
from fast_track_eda.hazard import (
    calculate_positions,
    calculate_return_period,
    ci_event_ids,
    depth_visible,
    per_event_return_periods,
    select_xyear,
    xyear_event_ids,
)

COMBINED = "combined"
SWMM, TRITON = "tritonswmm", "triton_only"
PAIR = ((COMBINED, SWMM), (COMBINED, TRITON))


@pytest.fixture
def project(tmp_path):
    def make(name, depths, years, *, roster=None, families=(SWMM, TRITON)):
        folder = tmp_path / name
        folder.mkdir()
        _, n_events, ny, nx = depths.shape
        event_ids = [f"storm-{n_events - event:02d}" for event in range(n_events)]
        x, y = np.arange(nx), np.arange(ny)
        pd.DataFrame(
            {
                "event": range(n_events),
                "event_id": event_ids,
                "year": years,
                "event_type": "compound",
                "event_start": "2000-01-01",
            },
            columns=EVENT_COLUMNS,
        ).to_csv(folder / EVENTS_FILE, index=False)
        xr.Dataset(
            {"peak_depth": (DEPTH_DIMS, np.asarray(depths, dtype=np.float32))},
            coords={"family": list(families), "event": np.arange(n_events), "y": y, "x": x},
            attrs={"crs": "EPSG:26918"},
        ).to_netcdf(folder / DEPTH_FILE, engine="netcdf4")
        experiment = "norfolk_observed_event_v0_3_0"
        manifest = {
            "experiment": experiment,
            "driver_role": "combined",
            "event_ids": event_ids,
            "grid": {"x": x.tolist(), "y": y.tolist(), "crs": "EPSG:26918"},
            "sha256": {filename: file_digest(folder / filename) for filename in (DEPTH_FILE, EVENTS_FILE)},
        }
        (folder / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf8")
        return ProjectConfig(
            name,
            folder / "unused.zarr",
            folder / "unused.csv",
            experiment,
            "combined",
            families,
            tuple(roster or sorted(set(years))),
            folder,
            crs="EPSG:26918",
        )

    return make


def run(projects, **overrides):
    settings = dict(
        contrasts=(),
        targets=(1, 2, 5, 10),
        seed=10,
        n_samples=9,
        ci_alpha=0.1,
        tile_cells=5,
        memory_budget_bytes=1_000_000_000,
    )
    settings.update(overrides)
    return run_hazard(projects, **settings)


def test_empirical_positions_and_return_periods():
    depths = np.array([[3, 1, 2], [2, 3, 1]])
    np.testing.assert_array_equal(calculate_positions(depths[0]), [0.75, 0.25, 0.5])
    periods = per_event_return_periods(depths, n_years=2)
    np.testing.assert_allclose(periods, [[8 / 3, 8 / 9, 4 / 3], [4 / 3, 8 / 3, 8 / 9]])
    values, positions = select_xyear(depths, periods, 1)
    np.testing.assert_array_equal(values, [1, 1])
    np.testing.assert_array_equal(positions, [1, 2])


@pytest.mark.parametrize(("target", "rank", "divisor"), [(5, 68, 4), (10, 70, 2)])
def test_exact_targets_select_unquantized_weibull_rank(target, rank, divisor):
    depths = np.arange(71, 0, -1)
    periods = per_event_return_periods(depths, n_years=18)
    point, index = select_xyear(depths, periods, target)
    assert point == rank
    assert index == 71 - rank
    assert periods[index] == pytest.approx((18 * 72 / 71) / divisor)


def test_fixed_exposure_and_all_empty_draw_in_quantile(project):
    depths = np.array([[[[0.1, np.nan]], [[0.3, np.nan]]]])
    config = project(COMBINED, depths, (2000, 2000), roster=(2001, 2000), families=(SWMM,))
    record = EventRecord(COMBINED, config.coverage_years, pd.read_csv(config.bundle_dir / EVENTS_FILE))
    np.testing.assert_array_equal(shared_year_draws(4, 2, record), [[2001, 2001], [2000, 2001]])
    assert calculate_return_period(np.array([0.5]), n_years=2, n_events=1).item() == 4
    # With both years as exposure, the nonempty draw selects the lower depth
    # at two years; counting only its nonempty year would select the upper depth.
    result = run([config], seed=4, n_samples=2, targets=(2,))
    hazard = result.families[COMBINED, SWMM]
    # Both the dry draw and the 0.005 m lower bound survive the 0.01 m display threshold.
    np.testing.assert_allclose(hazard.lower, [[[0.005, np.nan]]])
    np.testing.assert_allclose(hazard.upper, [[[0.095, np.nan]]])
    np.testing.assert_allclose(hazard.point, [[[0.1, np.nan]]])
    assert result.projects[COMBINED].coverage_years == (2000, 2001)
    np.testing.assert_array_equal(xyear_event_ids(result, COMBINED, SWMM, 2), [["storm-02", ""]])
    assert ci_event_ids(result, COMBINED, SWMM, 2, 0, 0) == []


def test_shared_draws_respect_roster_and_event_identity(project):
    values = np.ones((2, 2, 1, 1))
    configs = (
        project("a", values, (2000, 2001), roster=(2000, 2001, 2002)),
        project("b", values, (2001, 2000), roster=(2001, 2002, 2000)),
        project("c", values, (2000, 2001), roster=(2002, 2001, 2000)),
    )
    first, swapped, reordered = (
        EventRecord(config.project, config.coverage_years, pd.read_csv(config.bundle_dir / EVENTS_FILE))
        for config in configs
    )
    with pytest.raises(ValueError, match="a and b: event storm-02 has different years"):
        shared_year_draws(3, 8, first, swapped)
    np.testing.assert_array_equal(shared_year_draws(3, 8, first, reordered), shared_year_draws(3, 8, reordered))


def test_paired_contrast_reproduces_and_is_independent_of_other_projects(project):
    event_depths = np.arange(36, dtype=np.float32).reshape(6, 2, 3)
    combined = project(COMBINED, np.stack((event_depths - 2, event_depths)), tuple(range(2000, 2006)))
    extra = np.stack((event_depths, event_depths))
    extra[0, 0, 0, 0] = np.nan
    loose = project("loose", extra, tuple(range(2010, 2016)))
    base = run([combined], contrasts=(PAIR,))
    repeat = run([combined], contrasts=(PAIR,), tile_cells=2)
    extended = run([combined, loose], contrasts=(PAIR,))
    for interval in (base.contrasts[PAIR], repeat.contrasts[PAIR], extended.contrasts[PAIR]):
        for field in ("point", "lower", "upper"):
            np.testing.assert_array_equal(getattr(interval, field), -2)
    for key, expected in base.families.items():
        for result in (repeat, extended):
            for field in ("point", "lower", "upper", "event_index", "ci_mask"):
                assert getattr(result.families[key], field).tobytes() == getattr(expected, field).tobytes()
    assert np.isnan(extended.families["loose", SWMM].point[:, 0, 0]).all()
    assert np.isfinite(extended.families["loose", TRITON].point[:, 0, 0]).all()


def test_ci_ids_are_inclusive_and_follow_bundle_event_order(project):
    # The sole year always contains both tied maxima, across the packed-byte boundary.
    values = np.array([1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.2, 0.8, 1.0], dtype=np.float32)
    config = project(COMBINED, values[None, :, None, None], (2000,) * 10, families=(SWMM,))
    result = run([config], targets=(1.1,))
    assert xyear_event_ids(result, COMBINED, SWMM, 1.1).item() in ("storm-10", "storm-01")
    assert ci_event_ids(result, COMBINED, SWMM, 1.1, 0, 0) == ["storm-10", "storm-01"]


def test_cross_project_contrast_names_both_inputs(project):
    data = np.ones((2, 1, 1, 1), dtype=np.float32)
    combined = project(COMBINED, data, (2000,))
    loose = project("loose", data, (2000,))
    with pytest.raises(ValueError, match=r"Cross-project contrast refused: .*combined.*tritonswmm.*loose.*triton_only"):
        run([combined, loose], contrasts=(((COMBINED, SWMM), ("loose", TRITON)),))


def test_changed_depth_bytes_are_refused_even_with_unchanged_manifest(project):
    config = project(COMBINED, np.ones((2, 1, 1, 1)), (2000,))
    good = run([config])
    assert good.projects[COMBINED].manifest_sha256 == file_digest(config.bundle_dir / MANIFEST_FILE)
    with netCDF4.Dataset(config.bundle_dir / DEPTH_FILE, "r+") as dataset:
        dataset["peak_depth"][0, 0, 0, 0] = 2
    with pytest.raises(ValueError, match=r"peak_depth.nc sha256 does not match MANIFEST.json"):
        run([config])


def test_envelope_refuses_when_tile_fits_but_retained_results_do_not(project):
    data = np.ones((2, 71, 8, 30), dtype=np.float32)
    config = project(COMBINED, data, (2000,) * 71)
    with pytest.raises(VenueDecisionRequired) as preliminary:
        run([config], contrasts=(PAIR,), memory_budget_bytes=0)
    envelope = preliminary.value.envelope
    assert envelope.resident_inputs == data.nbytes
    assert envelope.retained_outputs == 4 * 8 * 30 * (2 * (3 * 4 + 4 + 9) + 3 * 4)
    budget = envelope.resident_inputs + envelope.tile_scratch + envelope.retained_outputs // 2
    with pytest.raises(
        VenueDecisionRequired, match=r"resident inputs=.*retained outputs=.*tile scratch=.*budget="
    ) as exc:
        run([config], contrasts=(PAIR,), memory_budget_bytes=budget)
    assert exc.value.envelope.resident_inputs + exc.value.envelope.tile_scratch < budget < exc.value.envelope.total


def test_envelope_passes_when_inputs_tile_and_outputs_fit(project):
    config = project(COMBINED, np.ones((2, 3, 2, 3)), (2000, 2000, 2001))
    result = run([config], contrasts=(PAIR,), memory_budget_bytes=150_000)
    retained = sum(
        sum(value.nbytes for value in vars(interval).values())
        for interval in [*result.families.values(), *result.contrasts.values()]
    )
    assert retained == 4 * 6 * (2 * (3 * 4 + 4 + 1) + 3 * 4)
    np.testing.assert_array_equal(result.families[COMBINED, SWMM].lower, 1)
    np.testing.assert_array_equal(result.contrasts[PAIR].upper, 0)


def test_combined_input_bytes_alone_refuse_before_peak_depth_is_read(project, monkeypatch):
    config = project(COMBINED, np.ones((2, 71, 1, 1)), (2000,) * 71)
    with netCDF4.Dataset(config.bundle_dir / DEPTH_FILE, "w") as dataset:
        for name, size in zip(DEPTH_DIMS, (2, 71, 537, 551), strict=True):
            dataset.createDimension(name, size)
        dataset.createVariable("peak_depth", "f4", DEPTH_DIMS, chunksizes=(1, 1, 256, 256))
    reads = []
    original = xr.DataArray.to_numpy

    def track_depth(array):
        if array.name == "peak_depth":
            reads.append(array.shape)
        return original(array)

    monkeypatch.setattr(xr.DataArray, "to_numpy", track_depth)
    with pytest.raises(VenueDecisionRequired) as exc:
        run([config], memory_budget_bytes=150_000_000)
    assert exc.value.envelope.resident_inputs == 168_063_816
    assert reads == []
    fitting = project("fitting", np.ones((2, 71, 1, 1)), (2000,) * 71)
    run([fitting], memory_budget_bytes=150_000_000)
    assert reads == [(2, 71, 1, 1)]


def test_depth_visible_is_the_closed_threshold_on_finite_depths_and_refuses_a_bad_threshold():
    depth = np.array([0.0, 0.0999, 0.1, 5.0, np.nan, np.inf, -0.2])
    assert depth_visible(depth, 0.1).tolist() == [False, False, True, True, False, False, False]
    for bad in (0.0, -0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="positive and finite"):
            depth_visible(depth, bad)
