---
type: concept
title: Empirical frequency and return-period semantics
description: Shared plotting-position and event-rate formulas, rank and NaN behavior, and differences between spatial flood and weather-event consumers.
tags: [statistics, empirical-frequency, return-periods]
verified:
  - by: openwiki/0.9.0
    at: 2026-11-20T05:16:26.868Z
sources:
  - id: openwiki-source-677f8eabf8e2c84b80f65d7b
    resource: repo://src/flood_frequency_toolkit/constants.py
  - id: openwiki-source-e3cc5e7e92be73a5fda21e3d
    resource: repo://src/flood_frequency_toolkit/core/bootstrapping.py
  - id: openwiki-source-ed86249c0775dfde6e42ea39
    resource: repo://src/flood_frequency_toolkit/core/empirical_frequency_analysis.py
  - id: openwiki-source-c509e9fc7eb7ef0229bd04d0
    resource: repo://src/flood_frequency_toolkit/core/event_statistics.py
  - id: openwiki-source-8221d48197932108b4b7bd69
    resource: repo://src/flood_frequency_toolkit/core/flood_probability.py
generated: { by: "omp", at: "2026-11-20T05:16:26.868Z" }
---

# Empirical frequency and return-period semantics

## Shared mathematical contract

`core.empirical_frequency_analysis` supplies the common primitives used by flood probabilities, weather-event statistics, and bootstrap flood-depth curves. `calculate_positions` delegates ranking to SciPy's `mstats.plotting_positions`:

$$F_i = \frac{i-\alpha}{n+1-\alpha-\beta}.$$

`calculate_return_period` clips positions into `[1e-10, 1 - 1e-10]` and converts the non-exceedance probability using the event rate:

$$\lambda = \frac{n_\mathrm{events}}{n_\mathrm{years}},\qquad T = \frac{1}{(1-F)\lambda}.$$

Thus a rank is not itself an annual probability. Exposure years and event count both matter. The converter does not validate positive exposure or nonzero event count; callers must supply meaningful values. Weibull positions use `alpha=beta=0`; the analysis passes configured parameters rather than inferring them from data.

## Exposure years include event-free years

Flood computation accepts `n_years` explicitly and uses the length of `event_iloc` for `n_events`. It does not infer exposure from a `year` coordinate or remove events per gridcell. Bootstrap resampling draws `n_years_synthesized` times with replacement from the complete integer year pool, including years absent from the event mapping. Those years contribute no events but remain part of the exposure. Inferring exposure from event-bearing years changes the event-rate denominator. [Sources: `core/flood_probability.py`, `core/bootstrapping.py`]

## NaNs and ties: implementation, not shorthand

`calculate_positions` copies the input, records original NaN locations, replaces them with a numeric `fillna_val`, and computes positions for the resulting full vector. It then assigns every originally missing location the maximum position **among those missing locations**. It does not assign the maximum position of the whole vector. With `fillna_val=np.nan`, missing values instead raise `SSFHAError`.

Flood and univariate-series consumers use zero as the fill value. This affects ranking, but does not replace the original depth or statistic values in their returned outputs. A missing value is not generally excluded from the sample count.

`compute_return_periods_for_series` sorts statistic values for calculation, restores the original event index, and returns a frame sorted by index. Its optional duplicate policy gives equal statistic values the group's maximum return period. Weather-statistics callers pass `ASSIGN_DUP_VALS_MAX_RETURN`, currently `False`, so duplicate values retain separate ranks. The low-level rank primitive does not itself consolidate arbitrary equal values.

## Spatial versus event statistics

`compute_emp_cdf_and_return_pds` requires an existing `event_iloc` dimension. Two vectorized `xr.apply_ufunc` calls calculate positions and return periods independently at each gridcell, with Dask parallelization enabled. The returned Dataset merges original depth values with `empirical_cdf` and `return_pd_yrs`; it preserves event identity rather than sorting depths into a shared curve.

Bootstrap's `compute_return_period_indexed_depths` has a different output contract: it rejects zero events, derives a common rank-based return-period axis from spatial-maximum depths, sorts depths independently along each gridcell's event axis, and replaces `event_iloc` with `return_pd_yrs`. These are order-statistic curves, not event-aligned outputs or interpolation onto the configured target return periods.

Weather univariate computation obtains rainfall-window maxima and optional peak stage, then uses the shared series converter. Multivariate computation instead broadcasts pairwise comparisons across events and variables:

- AND exceedance uses the complement count where **any** comparator variable is less than or equal to the target.
- OR exceedance uses the complement count where **all** comparator variables are less than or equal to the target.

The same plotting-position denominator and annual event-rate converter are then applied. Pairwise comparison storage scales quadratically with event count; vectorization is not a bounded-memory algorithm. [Source: `src/flood_frequency_toolkit/core/event_statistics.py:273-316`]

## Related workflows and verification boundary

- [Flood hazard](../workflows/flood-hazard.md): event-aligned gridcell probability output.
- [Bootstrap uncertainty](../workflows/bootstrap-uncertainty.md): resampled depth curves and quantile combination.
- [Event return periods](../workflows/event-return-periods.md): rainfall/stage event statistics and AND/OR combinations.
- [Spatial masking and feature impacts](spatial-masking-and-feature-impacts.md): spatial consumers and missing-cell behavior.

These semantics were checked against source. No external-data computation or regression suite was run for this documentation.
