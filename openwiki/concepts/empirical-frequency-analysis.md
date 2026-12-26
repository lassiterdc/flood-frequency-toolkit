---
type: concept
title: Empirical frequency and return-period semantics
description: Shared plotting-position and event-rate formulas, rank and NaN behavior, and the distinct outputs of flood probability, bootstrap depth curves, and a generic univariate helper.
tags: [statistics, empirical-frequency, return-periods]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-26T06:20:52.348Z
sources:
  - id: openwiki-source-e3cc5e7e92be73a5fda21e3d
    resource: repo://src/flood_frequency_toolkit/core/bootstrapping.py
  - id: openwiki-source-ed86249c0775dfde6e42ea39
    resource: repo://src/flood_frequency_toolkit/core/empirical_frequency_analysis.py
  - id: openwiki-source-8221d48197932108b4b7bd69
    resource: repo://src/flood_frequency_toolkit/core/flood_probability.py
generated: { by: "omp", at: "2026-12-26T06:20:52.348Z" }
---

# Empirical frequency and return-period semantics

## Shared mathematical contract

`core.empirical_frequency_analysis` supplies common primitives for spatial flood probabilities and bootstrap flood-depth curves, plus a generic univariate Series helper. `calculate_positions` delegates ranking to SciPy's `mstats.plotting_positions`:

$$F_i = \frac{i-\alpha}{n+1-\alpha-\beta}.$$

`calculate_return_period` clips positions into `[1e-10, 1 - 1e-10]` and converts the non-exceedance probability using the event rate:

$$\lambda = \frac{n_\mathrm{events}}{n_\mathrm{years}},\qquad T = \frac{1}{(1-F)\lambda}.$$

Thus a rank is not itself an annual probability. Exposure years and event count both matter. The converter does not validate positive exposure or nonzero event count; callers must supply meaningful values. Weibull positions use `alpha=beta=0`; the analysis passes configured parameters rather than inferring them from data.

## Exposure years include event-free years

Flood computation accepts `n_years` explicitly and uses the length of `event_iloc` for `n_events`. It does not infer exposure from a `year` coordinate or remove events per gridcell. Bootstrap resampling draws `n_years_synthesized` times with replacement from the complete integer year pool, including years absent from the event mapping. Those years contribute no events but remain part of the exposure. Inferring exposure from event-bearing years changes the event-rate denominator. [Sources: `core/flood_probability.py`, `core/bootstrapping.py`]

## NaNs and ties: implementation, not shorthand

`calculate_positions` copies the input, records original NaN locations, replaces them with a numeric `fillna_val`, and computes positions for the resulting full vector. It then assigns every originally missing location the maximum position **among those missing locations**. It does not assign the maximum position of the whole vector. With `fillna_val=np.nan`, missing values instead raise `SSFHAError`.

The spatial flood calculation, bootstrap's representative depth ranking, and the univariate Series helper use zero as the ranking fill value. This does not replace original flood depths or Series values in the event-aligned outputs. A missing value is not generally excluded from the sample count.

`compute_return_periods_for_series` sorts values for calculation, restores the original index, and returns a frame sorted by index. Set `assign_dup_vals_max_return=True` to give equal values the group's maximum return period; otherwise they retain separate ranks. The low-level rank primitive does not itself consolidate arbitrary equal values.

## Spatial outputs: event-aligned values versus rank curves

`compute_emp_cdf_and_return_pds` requires an existing `event_iloc` dimension. Two vectorized `xr.apply_ufunc` calls calculate positions and return periods independently at each gridcell, with Dask parallelization enabled. The returned Dataset merges original depth values with `empirical_cdf` and `return_pd_yrs`; it preserves event identity rather than sorting depths into a shared curve.

Bootstrap's `compute_return_period_indexed_depths` has a different output contract: it rejects zero events, derives a common rank-based return-period axis from spatial-maximum depths, sorts depths independently along each gridcell's event axis, and replaces `event_iloc` with `return_pd_yrs`. These are order-statistic curves, not event-aligned outputs or interpolation onto the configured target return periods.

## Related workflows and verification boundary

- [Flood hazard](../workflows/flood-hazard.md): event-aligned gridcell probability output.
- [Bootstrap uncertainty](../workflows/bootstrap-uncertainty.md): resampled depth curves and quantile combination.
- [Spatial masking and feature impacts](spatial-masking-and-feature-impacts.md): spatial consumers and missing-cell behavior.

These semantics were checked against source. No external-data computation or regression suite was run for this documentation.
