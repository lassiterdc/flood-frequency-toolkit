---
type: workflow
title: Bootstrap flood-hazard uncertainty
description: Year-block resampling, reproducible sample execution, return-period depth reconstruction, and confidence-interval combination with strict failure checks.
tags: [bootstrap, uncertainty, flood-hazard, reproducibility]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-20T05:48:48.861Z
sources:
  - id: openwiki-source-e0d4b6f216358cdef005953f
    resource: repo://src/flood_frequency_toolkit/analysis/flood_hazard.py
  - id: openwiki-source-e92ab889032e7188896638c2
    resource: repo://src/flood_frequency_toolkit/analysis/uncertainty.py
  - id: openwiki-source-e3cc5e7e92be73a5fda21e3d
    resource: repo://src/flood_frequency_toolkit/core/bootstrapping.py
  - id: openwiki-source-85baef392e33c7dcfc8cab00
    resource: repo://src/flood_frequency_toolkit/runners/bootstrap_combine_runner.py
  - id: openwiki-source-348691f4f8cb4cd16688c35c
    resource: repo://src/flood_frequency_toolkit/runners/bootstrap_runner.py
generated: { by: "omp", at: "2026-12-20T05:48:48.861Z" }
---

# Bootstrap flood-hazard uncertainty

## Prerequisites and ownership

The analysis layer in `analysis/uncertainty.py` owns paths, reads, writes and combination; `core/bootstrapping.py` owns resampling and depth reconstruction. Inputs are Workflow 1 flood probability stores, not raw weather time series. Each sample uses the stored `max_wlevel_m` and an event mapping CSV containing `year` and `event_iloc`.

`prepare_bootstrap_run(config, paths)` validates `toggle_uncertainty`, the uncertainty section, the mapping path, and the existence of **combined** flood probabilities, then creates output directories. It is a separate preflight API: the sample runner does not invoke it. A sample invocation checks its requested simulation store and required uncertainty/mapping settings itself; the preparation helper's combined-only check is not a general per-simulation completeness check.

## Reproducible year-block sampling

For sample `i`, `draw_bootstrap_years` uses `np.random.default_rng(bootstrap_base_seed + i)` and draws exactly `n_years_synthesized` integers with replacement from `[0, n_years_synthesized)`. This pool includes event-free years, rather than only years appearing in the CSV. Mapping year identifiers must therefore correspond to that zero-based synthetic-year pool.

Assembly iterates draws in order. For every drawn year represented in the mapping, it selects all associated flood-depth labels with `.sel(event_iloc=...)`. Repeated years repeat the entire year's events, preserving within-year blocks. Event-free years add no events. The concatenated sample receives fresh sequential `event_iloc` labels so repeated original events do not retain duplicate identities.

The seed makes a sample independently reproducible given the same configuration, mapping and flood data; it does not make results invariant to changed inputs. The runners accept an integer sample ID without checking that it lies in the configured ensemble range. Launch exactly the IDs intended for combination, `0` through `n_bootstrap_samples - 1`.

## Depth reconstruction and data invariants

Assembly rejects **any** NaN in the stacked depths with `SSFHAError`. Dry cells must already use `0.0`; the function does not replace NaNs. If all sampled years have no events, assembly returns an empty event dimension and the analysis raises a contextual `DataError` before depth reconstruction.

This is an important upstream boundary: flood hazard masks cells outside the watershed to NaN, while bootstrap rejects all assembled NaNs. A Workflow 1 output can therefore exist and still be unusable for bootstrap. Investigate domain/mask and dry-cell semantics rather than treating that failure as permission to indiscriminately replace missing data.

The sample analysis explicitly computes the assembled array before sorting. Assembly's own `.values` NaN check can already trigger evaluation, so the path is not entirely lazy even before that call. Memory scales with selected events and the spatial grid.

`compute_return_period_indexed_depths` rejects an empty sample, sorts depths ascending independently at each grid cell, and replaces `event_iloc` with `return_pd_yrs`. It constructs a shared rank-derived return-period axis using a spatial-maximum representative series, plotting-position `alpha` and `beta`, the sample event count, and the original `n_years_synthesized` denominator. It does not interpolate onto a fixed list of design return periods.

## Execute samples, then combine

After flood hazard outputs and configuration are ready, run a sample explicitly:

```bash
python -m flood_frequency_toolkit.runners.bootstrap_runner \
  --config cases/norfolk/analysis_ssfha_combined.yaml \
  --sample-id 0 --sim-type combined
```

Repeat for the complete configured ID range using an external launcher; the runner interface supports fan-out, but does not itself schedule it. Allowed simulation types are `combined`, `surge_only`, `rain_only`, and `triton_only_combined`. Add `--overwrite` only when replacing existing products is intended.

Samples write `output_dir/fha_id/bootstrap/samples/{sim_type}_{sample_id:04d}.zarr`, containing `max_wlevel_m` indexed by return period and spatial dimensions. Once all samples succeed:

```bash
python -m flood_frequency_toolkit.runners.bootstrap_combine_runner \
  --config cases/norfolk/analysis_ssfha_combined.yaml --sim-type combined
```

Both runners load the configuration, reject non-SSFHA approaches, log to stdout, and catch runtime exceptions with tracebacks. Success returns 0 and logs `COMPLETE: bootstrap_sample ...` or `COMPLETE: bootstrap_combine ...`; invalid arguments or a missing config file return 2, other execution failures return 1. A sample completion log is not evidence that the ensemble is complete.

## Combination and failure semantics

The combiner constructs every expected zero-padded sample path and reports missing stores before opening anything. Extra sample IDs do not join the ensemble. It opens expected stores with `xr.open_mfdataset`, nested concatenation along `sample_id`, `join="outer"`, and automatic chunks. Different samples may have different return-period coordinates; the outer join preserves their union rather than interpolating curves.

It computes **configured** `bootstrap_quantiles` with `method="closest_observation"` across `sample_id`; runner docstrings mentioning 0.05/0.50/0.95 do not hard-code those values. The computed quantile result is materialized, checked for any NaN, and only then written as `bootstrap/{sim_type}_ci.zarr`. Outer alignment can introduce gaps before reduction; validation concerns the resulting quantiles, not every intermediate aligned value. Missing stores, empty samples and NaN results are distinct failures.

Existing output handling delegates to the shared Zarr writer: overwrite false rejects a destination, while overwrite true deletes it before writing. CSV reads and multi-store opens are direct library calls and may raise non-package exceptions; the command runners still catch them and fail. See [storage operations](../operations/data-storage.md) for replacement and I/O details.

## Related pages and verification boundary

- [Flood hazard](flood-hazard.md)
- [Empirical frequency analysis](../concepts/empirical-frequency-analysis.md)
- [Norfolk case study](../integrations/norfolk-case-study.md)

`tests/test_workflow2_uncertainty.py` is tracked at `HEAD` but absent from this working tree. Its synthetic cases check that a sample Zarr contains `max_wlevel_m` on the return-period and spatial axes, and that sample IDs 0 and 1 produce different depth arrays for the fixture. The combination tests check that the output contains the configured quantile coordinates and no NaN depths. Negative cases cover a missing upstream flood-probability store, a missing sample at combination, and an existing sample or combined store with overwrite disabled.

These are assertions in the tracked test source, not results from this update. No tests, bootstrap ensemble, or external case-study run was executed.
