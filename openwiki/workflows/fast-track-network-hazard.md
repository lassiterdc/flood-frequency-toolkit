---
type: workflow
title: Fast-track SWMM network hazard and comparisons
description: Analyze reduced SWMM summaries, interpret paired framework and cross-quantity differences, and distinguish threshold agreement from measures of exchange and inundation.
tags: [fast-track, swmm, network-hazard, bootstrap, notebooks]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T06:04:52.266Z
sources:
  - id: openwiki-source-3fe873d531cd50213511dacc
    resource: repo://fast_track_eda/bootstrap.py
  - id: openwiki-source-89266bfcd2550593103af64f
    resource: repo://fast_track_eda/exchange.py
  - id: openwiki-source-478c7ae4ace72403f213f204
    resource: repo://fast_track_eda/loose_coupling.py
  - id: openwiki-source-a2cfa66176b445db01690391
    resource: repo://fast_track_eda/network_figures.py
  - id: openwiki-source-a1f5a8f5594e37f957ca0520
    resource: repo://fast_track_eda/network.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
generated: { by: "omp", at: "2026-12-12T06:04:52.266Z" }
---

# Fast-track SWMM network hazard and comparisons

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

Do not equate SWMM-booked overflow with water on the surface. `domain_exchange_totals` sums exchange and SWMM overflow on the flagged coupling-node cohort, whereas the loose-coupling `node_volume_totals` diagnostic sums the requested node group, joining by event ID and treating absent flooding as zero but absent lateral inflow as missing. In-domain X-year surface volume is a different calculation: sum the X-year depth grid times cell area within the study mask. [Raw-tree diagnostics](fast-track-event-dynamics.md) cover peak and final volumes of individual events.

## Budget and spatial presentation

Before loading the verified network arrays, the preflight uses NetCDF metadata and event schedules to price inputs, retained geometry/IDs and frequency, contrast, threshold and agreement outputs. It adds the NumPy arrays in the supplied prior depth `HazardResult` (or zero for `prior=None`), schedules, and maximum estimated scratch across projects. The scratch estimate scales a traced fixture of up to 64 columns to the widest statistic; this is a byte estimate, not a process memory ceiling. An over-budget plan raises `VenueDecisionRequired`. The prior depth result is charged for memory, not used as a network computation input.

Pass `hazard_result.projects` to `network_figures` for the map grid. The saved geometry supplies node points, link polylines through endpoint and intermediate vertices, and subcatchment polygons, matched by element ID. Signed difference maps are plain, without significance markers. Threshold maps show valid non-exceedance in grey and leave out-of-domain elements undrawn; bounds maps show the lower bound and mark an infinite upper bound separately. Agreement maps depict the four joint-domain classes.

## Accept the saved notebook, not the science

The inventory-based infrastructure checker matches saved execution markers, disclaimer, images and required captions to one embedded hazard inventory. It checks network targets (1, 2, 5 and 10 years), coverage lengths, family references and declared exchange absences; it does not execute the notebook or verify the scientific results. Use [notebook acceptance](../operations/fast-track-notebook-acceptance.md) to choose the checker for the particular artifact.

## Related pages

- [Fast-track bundle preparation](fast-track-bundle-preparation.md)
- [Fast-track depth hazard](fast-track-depth-hazard.md)
- [Development and verification](../operations/development-and-verification.md)
