---
type: workflow
title: Fast-track SWMM network hazard and notebook verification
description: Analyze reduced SWMM network summaries, interpret paired framework differences and threshold agreement, and verify the structure of an executed infrastructure notebook.
tags: [fast-track, swmm, network-hazard, bootstrap, notebooks]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T05:00:33.359Z
sources:
  - id: openwiki-source-3fe873d531cd50213511dacc
    resource: repo://fast_track_eda/bootstrap.py
  - id: openwiki-source-a2cfa66176b445db01690391
    resource: repo://fast_track_eda/network_figures.py
  - id: openwiki-source-a1f5a8f5594e37f957ca0520
    resource: repo://fast_track_eda/network.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
generated: { by: "omp", at: "2026-12-05T05:00:33.359Z" }
---

# Fast-track SWMM network hazard and notebook verification

`fast_track_eda.network.run_network` consumes the [reduced network bundle](fast-track-bundle-preparation.md) and its shared event table. Within a project the ordered event and element axes make framework comparisons positional. The runner uses the same whole-year resampling and target ranks as [depth hazard](fast-track-depth-hazard.md), but works on event-by-element summaries instead of spatial depth cells.

## Eligibility and missing data

The T8 rule table classifies each `(element kind, variable)` by eligible families, frequency/threshold/excluded use, and missing-value semantics. Unknown two-dimensional event-by-element statistics or eligible statistics in the wrong family fail metadata planning. The analysis computes all available frequency statistics; `statistics` selects which of them to display, not which to compute. Thresholds are explicitly requested.

Missing values are not interchangeable. The rules zero-fill NaNs for selected duration and overflow summaries, such as `hours_full_both_ends` and `hours_flooded`. Ordinary frequency series with nonfinite values are out of domain. Exchange is tight-only and masked outside coupling nodes. If a project has no exchange fields at all, applicable missing exchange requests can be recorded as absences; a partially present exchange set does not silently excuse a missing requested variable. Frequency attribution withholds an event ID when multiple events have the selected raw value, even when a point estimate exists. CI membership remains available in event-table order.

## Threshold periods and agreement

A threshold specifies the comparison operator and value, and can limit results to coupling nodes. The exceedance count picks the shortest empirical return period among qualifying ranks. No exceedance gives `+∞` for a valid element, including in bootstrap draws with no events. Out-of-domain elements give `NaN`; for `smallest_depth_below_rim`, NaN event values count as no exceedance rather than invalidating an otherwise eligible record. Threshold bounds use lower and higher order-statistic quantiles so infinite draws are not interpolated away.

Agreement classifies joint-domain elements as neither, only one, or both exceeding. It reports class counts and paired periods for the both class; elements with NaN in either result are outside the joint domain. The within-tight comparison of the rim-depth proxy (`<= 0`) and exchange to the surface (`> 0`) describes coincidence in this record, not calibration of the proxy.

## What paired differences mean

- **Same quantity:** Only `tritonswmm` minus `swmm_only` within one project is accepted. The two families use the same draws and bounds come from replicate differences. Tight versus loose bundles coupling and engine differences; it does not isolate coupling.
- **Cross quantity:** The supported comparisons subtract SWMM-booked flooded volume or peak flood rate from the corresponding coupled exchange-to-surface statistic at coupling nodes only. For volume the loose value is scaled by 1000 before subtraction; for rate the scale is 1. Both contrasts include quantity-definition differences as well as coupling and engine differences. Stock SWMM can book overflow away from coupling nodes, so these comparisons are not network-wide overflow balances.

## Budget and spatial presentation

Before loading the verified network arrays, the preflight uses NetCDF metadata and event schedules to price inputs, retained geometry/IDs and frequency, contrast, threshold and agreement outputs. It adds the NumPy arrays in the supplied prior depth `HazardResult` (or zero for `prior=None`), schedules, and maximum estimated scratch across projects. The scratch estimate scales a traced fixture of up to 64 columns to the widest statistic; this is a byte estimate, not a process memory ceiling. An over-budget plan raises `VenueDecisionRequired`. The prior depth result is charged for memory, not used as a network computation input.

Pass `hazard_result.projects` to `network_figures` for map extent and CRS. The saved model geometry supplies node points, link polylines through endpoint and intermediate vertices, and subcatchment polygons, matched by element ID. Signed maps mark paired CIs excluding zero. Threshold maps distinguish valid non-exceedance in grey from elements outside the domain, and bounds maps mark an infinite upper bound separately. Agreement maps depict the four joint-domain classes.

## Accept the saved notebook, not the science

Emit one JSON `notebook_inventory(hazard_result, network_result)` witness after analysis and display each figure under the stable cell ID produced by the figure builders. Run `python -m fast_track_eda.notebook_check PATH` on the executed artifact. The checker requires the opening one-off/not-prior-art disclaimer, execution markers with no saved errors, and exactly the expected image cells and record-length captions derived from the inventory. For network output it checks the 1-, 2-, 5- and 10-year target set, consistency with the hazard project coverage lengths, network-family references and the consistency of recorded exchange absences. This checks saved notebook structure against the embedded witness; it does not execute the notebook, reopen the bundles, check the content of plotted pixels, or certify the estimates.

## Related pages

- [Fast-track bundle preparation](fast-track-bundle-preparation.md)
- [Fast-track depth hazard](fast-track-depth-hazard.md)
- [Development and verification](../operations/development-and-verification.md)
