---
type: workflow
title: Fast-track peak-depth hazard and uncertainty
description: Compute empirical return-period depths, paired year-bootstrap intervals, and event attribution from reduced fast-track bundles; distinguish compute budgets from notebook display choices.
tags: [fast-track, flood-hazard, bootstrap, event-attribution, memory]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T06:04:52.266Z
sources:
  - id: openwiki-source-a43fa26ba46203ebe5a2356c
    resource: repo://fast_track_eda/attribution.py
  - id: openwiki-source-3fe873d531cd50213511dacc
    resource: repo://fast_track_eda/bootstrap.py
  - id: openwiki-source-f614f234ca7cfe1b02431e41
    resource: repo://fast_track_eda/figures.py
  - id: openwiki-source-6056ed5b12f59da0db75ed0a
    resource: repo://fast_track_eda/hazard.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-c10ed23849e2f2046f607d7d
    resource: repo://fast_track_eda/README.md
generated: { by: "omp", at: "2026-12-12T06:04:52.266Z" }
---

# Fast-track peak-depth hazard and uncertainty

Use `fast_track_eda.bootstrap.run_hazard` with the [prepared project bundles](fast-track-bundle-preparation.md), a target sequence, seed, sample count, `ci_alpha`, tile width, byte budget, and any signed family contrasts. This is a checkout-local exploration API, not the installed toolkit's flood-hazard or bootstrap uncertainty runner. Each project contributes its own verified `peak_depth(family, event, y, x)`, ordered events, grid and coverage-year roster; results are conditional on that roster.

## Point estimates and event witnesses

At each cell the implementation ranks the full finite event series using Weibull plotting positions. With plotting position $p$, event count $N$, and coverage length $Y$, the period in years is $1/((1-p)(N/Y))$. The point estimate takes the event whose unrounded period is nearest the requested target; it does not interpolate or extrapolate a tail. Tied depths still receive distinct ranks. A cell with any nonfinite event depth is outside the analysis domain: its point and bounds are NaN and its selected event index is `-1`. Finite zeros are not masked by a display threshold.

Each family retains target-ordered point, lower and upper grids, selected event indices and a bit-packed mask over original event positions. Membership means the original event depth falls inclusively between the stored bounds; it does not mean that event was drawn in a bootstrap replicate. `xyear_event_ids` maps one target grid back to IDs (empty string outside the domain), and `ci_event_ids` lists the member IDs for a positional cell in bundle CSV order. Project metadata carries the grid, CRS, coverage roster, event IDs and manifest digest.

## Resample exposure, not individual events

For each sample, a deterministic RNG keyed by `(seed, sample)` draws the length of the sorted coverage roster with replacement. Drawing a year contributes all its event positions, repeats them when drawn again, and contributes none for a zero-event year. The denominator remains the roster length while the event count used for return-period ranks varies by replicate. An entirely event-free draw contributes zero depth.

Within a project all families use the same event schedule. Bounds are the linear sample quantiles at `ci_alpha/2` and `1-ci_alpha/2`. For a contrast, specify `((project, left), (project, right))`: the point is left minus right and the interval comes from left-minus-right differences within each replicate, not subtraction of marginal bounds. Cross-project contrasts are rejected. Contrast outputs retain point and bounds but not separate event attribution.

## Budget before loading full depths

Planning reads depth shapes and CSV event metadata to construct the draw schedules. The preflight prices resident depth arrays for **all** projects and all retained outputs, including family attribution. It adds the stored schedules and the largest estimated tile scratch across projects; scratch is measured with `tracemalloc` on a synthetic fixture of up to 64 cells per project and scaled to the requested width. An over-budget estimate raises `VenueDecisionRequired` before full depth verification and materialization.

On acceptance, `load_bundle` verifies each bundle and the runner materializes all projects' depth arrays before computing tiles. A smaller `tile_cells` reduces tile scratch, not the resident arrays, retained result grids, or draw schedules. The preflight is an estimate, not a measured process RSS ceiling or the reducer's on-disk footprint limit.

## Notebook output is a separate layer

The bootstrap takes no flooding threshold. Binned and continuous maps hide point depths below the chosen threshold; CI-width maps show finite widths where the point depth meets it. Contrast maps show the signed point difference where it is finite and either family reaches the threshold, without significance markers. The paired bounds remain available in the result.

Flooded-area bars count only finite point depths inside the study area on a projected grid. They report square kilometers in three disjoint bins: from the flooding threshold to below 0.1 m, from 0.1 m to below 0.3 m, and at least 0.3 m. The 10-year record-length caveat belongs in notebook section headings, not in the figure image.

The [attribution workflow](fast-track-attribution.md) uses the flooding threshold as a product mask, not just a rendering choice. For example, a cell whose combined X-year depth falls below the base threshold has no CI event population, even if the hazard result retained interval members there.

## Related pages

- [Empirical frequency analysis](../concepts/empirical-frequency-analysis.md)
- [Toolkit bootstrap uncertainty](bootstrap-uncertainty.md)
- [Fast-track bundle preparation](fast-track-bundle-preparation.md)
- [Fast-track network hazard](fast-track-network-hazard.md)
- [Fast-track notebook acceptance](../operations/fast-track-notebook-acceptance.md)
- [Development and verification](../operations/development-and-verification.md)
