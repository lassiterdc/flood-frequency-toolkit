---
type: workflow
title: Weather-event statistics and multivariate return periods
description: Weather time-series reduction, authoritative event identity joins, empirical AND/OR probabilities, and grouped event-comparison output.
tags: [weather, event-statistics, return-periods, multivariate]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-20T05:48:48.861Z
sources:
  - id: openwiki-source-035d820212f544551b5fa9c4
    resource: repo://src/flood_frequency_toolkit/analysis/event_comparison.py
  - id: openwiki-source-c509e9fc7eb7ef0229bd04d0
    resource: repo://src/flood_frequency_toolkit/core/event_statistics.py
  - id: openwiki-source-3a8a78b5d2bcf982015f4feb
    resource: repo://src/flood_frequency_toolkit/runners/event_stats_runner.py
generated: { by: "omp", at: "2026-12-20T05:48:48.861Z" }
---

# Weather-event statistics and multivariate return periods

## Scope and entrypoint

This workflow estimates weather-event return periods from configured precipitation and optional boundary-stage time series. It does not use flood depths or compute the return period of a spatial flood map. The analysis layer combines pure event-statistics functions with input checks, identity mapping and DataTree persistence.

```bash
python -m flood_frequency_toolkit.runners.event_stats_runner \
  --config cases/norfolk/analysis_ssfha_combined.yaml \
  --system-config cases/norfolk/system.yaml \
  --output-format zarr
```

The runner requires both config files, validates the system configuration but does not use its returned model in the computation, and loads the analysis configuration separately. It rejects non-SSFHA approaches. `run_event_comparison` additionally rejects comparative analyses, missing simulation time-series or mapping paths, and formats other than `zarr` or `netcdf`. `--overwrite` permits output replacement; without it an existing output fails.

Logs go to stdout; successful execution emits `COMPLETE: event_stats` and returns 0. Argument/path failures return 2; caught execution errors log a traceback and return 1. The command is directly runnable; its Snakemake-compatible interface does not establish automatic scheduling.

## Inputs and univariate statistics

The analysis opens `event_data.sim_event_timeseries` with the shared NetCDF reader and verifies the configured precipitation and optional stage variable exist. Rain windows come from `event_statistic_variables.precip_intensity.max_intensity_windows_min`; the core uses `weather_event_indices` to organize event rows.

Implementation details matter when preparing data:

1. Rain events are retained when precipitation is non-NaN at **timestep zero**, not when any later timestep happens to be valid.
2. Timestep duration is inferred from the modal coordinate difference and converted to hours. Precipitation is multiplied by that duration, so inputs must represent intensity compatible with the assumed hourly-to-depth conversion; no unit conversion is performed here.
3. Each window length becomes `int(window_hours / timestep_hours)` samples. Missing precipitation is filled with zero, rolling sums allow partial windows (`min_periods=1`), and the maximum rolling depth becomes the event statistic.
4. Optional stage statistics are maxima over `timestep`, with missing maxima dropped. Rain-only analyses return no stage table.
5. Univariate CDFs and return periods use the configured `alpha`, `beta`, and full `n_years_synthesized`, with the package duplicate-value policy passed explicitly.

Choose windows compatible with the timestep resolution. Sub-timestep windows can yield a zero-sized rolling window; non-integral ratios are truncated, not interpolated. Labels for durations of at least an hour use integer-hour names in this implementation, so fractional-hour choices can collide or misdescribe duration. The workflow does not validate or repair every such time-series assumption.

## AND/OR joint return periods

The combination builder extracts raw statistic columns and computes every pair and triple of rainfall-window and optional stage statistics. No rule requires stage to participate. It rejects NaNs in the supplied rainfall or stage result tables. At least two distinguishable statistics are needed to produce a combination; an empty combination set reaches `pd.concat` without a dedicated fallback.

For target event `i`, the vectorized core compares each event `j` componentwise using `value[j] <= value[i]`:

- **AND exceedance:** count non-exceedances where **any** component of `j` is at most `i`; this complements all components being strictly greater.
- **OR exceedance:** count non-exceedances where **all** components of `j` are at most `i`; this complements at least one component being strictly greater.

Each count becomes `(count - alpha) / (n_events + 1 - alpha - beta)`, then the shared return-period helper applies the event rate using the full synthesized year count. These are empirical compound-event definitions, not products of independent marginal probabilities or a fitted copula. Pairwise broadcasting creates an `n_events × n_events × n_variables` Boolean intermediate; runtime and memory scale quadratically in event count, and combination count also grows with configured statistics.

## Authoritative identity and output schema

`event_iloc` is obtained from the mapping CSV, never assigned by row position. The loader accepts legacy `event_number` only when `event_iloc` is absent and requires `event_iloc`, `event_type`, `year`, and `event_id`. Both output builders join on the full `(event_type, year, event_id)` tuple with many-to-one validation; unmatched events raise `DataError`. Despite configurable core index names, this analysis join has a fixed identity-column contract.

The result is `output_dir/fha_id/event_statistics/event_comparison.zarr` or `.nc`, an xarray DataTree:

| Node | Layout and contents |
|---|---|
| Root | Analysis ID, weather index names and description attributes |
| `univariate` | Statistic values, CDFs and return periods along sorted integer `event_iloc`; weather identities as coordinates |
| `multivariate` | AND/OR CDF and return-period variables along `event_iloc × event_stats`; `event_stats_vars` maps combination labels to component slots |

Combination labels abbreviate rainfall durations and stage (`w`); string coordinates receive variable-length string encoding. Zarr writes use consolidated metadata and `w-` unless overwrite is requested; NetCDF writes use `h5netcdf`. These tree writes bypass the shared compressed-Dataset writers. Read the tree/groups rather than expecting all statistics at the root. Mapping merge errors and final backend write failures can escape as library exceptions, though the runner catches them.

## Core-only weather bootstrap helpers

`core/event_statistics.py` also implements univariate and multivariate weather bootstrap helpers, CSV summary aggregation, and confidence-interval event selection. The event-comparison analysis does **not** call those helpers and the event runner does not expose their orchestration.

These helpers differ from the flood-depth bootstrap workflow: they use global `np.random.choice`, not `default_rng(base_seed + sample_id)`; `bs_id` labels output rather than seeding an independent generator. They select events nearest requested return periods, and CSV aggregation computes linear quantiles of original event return periods. Do not transfer the flood-bootstrap reproducibility or Zarr-combination contract to this core-only surface.

## Related pages and verification boundary

- [Configuration and validation](../concepts/configuration-and-validation.md)
- [Empirical frequency analysis](../concepts/empirical-frequency-analysis.md)
- [Data storage](../operations/data-storage.md)
- [Norfolk case study](../integrations/norfolk-case-study.md)

`tests/test_event_stats_workflow.py` is tracked at `HEAD` but absent from this working tree. Its synthetic weather fixture exercises both Zarr and NetCDF writes and reopens the outputs as DataTrees. The Zarr cases check rejection with overwrite disabled and replacement with overwrite enabled. Other cases check rejection of a comparative configuration or missing weather time series, and invoke the runner in a subprocess to check exit status 0 and the `COMPLETE: event_stats` marker.

The test coverage described here is based on source inspection. No tests were executed and no external weather dataset was opened for this update.
