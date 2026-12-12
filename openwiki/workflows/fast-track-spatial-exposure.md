---
type: workflow
title: Fast-track spatial differences and feature exposure
description: Compare pruned and full SWMM resolution members by reference depth and distance to removed links, then estimate exposure on clipped features using pinned layer and grid denominators.
tags: [fast-track, resolution, spatial-analysis, exposure, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T06:04:52.266Z
sources:
  - id: openwiki-source-fc0bb3a268e478de3b138435
    resource: repo://fast_track_eda/exposure_layers.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-4397ade5870c1d80088e2788
    resource: repo://fast_track_eda/products.py
  - id: openwiki-source-b955c800f5e33c24942ed3bc
    resource: repo://fast_track_eda/spatial_eda.py
generated: { by: "omp", at: "2026-12-12T06:04:52.266Z" }
---

# Fast-track spatial differences and feature exposure

Notebook 06 asks two distinct questions of the [resolution cohort](fast-track-resolution.md): **where does a pruned member's modeled depth differ from the full member's**, and **which parts of the staged feature stock overlap modeled flooding**? The first operates on study grid cells; the second operates on clipped features and uses area or length. Neither estimates damage or risk. A member-minus-full result describes model fidelity, not a change in real-world consequences.

## Stratify the member-minus-full depth difference

`spatial_eda.removed_links` takes the links in the full geometry that are absent from the member; duplicate IDs or member-only links are errors. `removed_link_distance` measures from study-cell centers to the nearest removed-link polyline in projected coordinates. Outside cells have no distance, and an empty removed-link set is refused rather than assigned a zero distance.

`binned_difference` uses the full member's point depth class and the distance band as fixed strata. Within each target, only study cells with finite point depths on both sides are valid. Unknown reference depth gets a separate class; an invalid study cell contributes to `n_invalid`, not to a dry class or zero difference. Rows retain valid and invalid counts, mean and median differences, materially shallower/deeper shares and false-wet/false-dry transitions relative to full. Pool shares by summing numerators and denominators. The class-confusion table counts only study cells with known classes on both sides.

The paired year bootstrap recomputes materially shallower/deeper shares at the CI targets using the same draw on both members. The strata and valid denominators remain fixed from the point analysis, so these intervals do not quantify classification uncertainty. Non-CI targets have point summaries only.

## Stage features and pin the denominators

`load_layer` verifies the staged file hash and stored CRS. It records any applied reprojection separately from reference pipelines reconstructed from service metadata. Clip features to the pinned watershed, retain positive area or length, and keep both original and clipped measures. For reporting by unit, split features at unit boundaries; pieces keep the original feature's full measure so equivalent counts remain fractional. Shared boundaries and overlaps go to the first intersecting unit in input order, and unassigned measure is recorded separately.

`build_incidence` builds a sparse many-to-many table of feature/cell intersection weights, not a raster of feature IDs. Polygon weights are square meters; line weights are meters, with a half-open boundary rule to avoid double counting. The weights must sum to each feature's clipped measure within tolerance. The incidence pin combines the source hash, clipped content and exact grid digest. Exposure requires the matching grid and the TRITON-SWMM depth family. A clipped feature can cover cells whose centers lie outside the watershed; those weights are included in feature exposure even though the cell-based comparison uses a study-center mask.

## Separate exposure status, measure and frequency

- **Any-cell status:** count a feature as exposed if any finite depth on an eligible covered cell reaches the threshold. A cover rule selects all touched cells, a minimum covered fraction, or center-in-feature for polygons only. If eligible cells exist but none has finite depth, the feature is unknown, not dry.
- **Weighted measure:** sum the exact intersection area or length on finite cells reaching the threshold, independently of the any-cell cover rule. Report valid and missing measure separately. Unit shares are ratios of summed measures over total clipped measure, not averages of feature percentages. The any-cell share credits the whole clipped measure of each exposed feature; the weighted share credits only qualifying intersections.
- **Event frequency:** reuse the incidence for each member and require stacks in the same event-ID order as `full`. Event totals can be subtracted at the same event, group, threshold and cover. Frequency estimates rank each member's event totals separately; their member-minus-full intervals use paired whole-year bootstrap draws, not frequency analysis of the pre-subtracted event series. The notebook uses 1-, 2-, 5- and 10-year point targets with CI only at 1 and 2 years.

## Accept the saved aggregate products

Notebook 06 requires full readiness and the ordered cohort with `full` as reference, plus the eight declared exposure layers. The [acceptance checker](../operations/fast-track-notebook-acceptance.md) derives the required inventory from small input records, verifies the member manifest and event pins, common grid and CRS, and watershed hash. The staged layer hashes and incidence pins come from the exposure manifest; acceptance does not reopen the staged geometries or rerun the depth analysis. It compares one saved provenance witness with those input records and hashes of the exact HTML tables, and rejects uncontracted rich output rather than publishing feature data.

For the installed toolkit's masking and feature-impact workflow, see [spatial masking and feature impacts](../concepts/spatial-masking-and-feature-impacts.md).
