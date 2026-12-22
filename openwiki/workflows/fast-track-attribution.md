---
type: workflow
title: Fast-track compound-flood attribution
description: Pair combined, coastal-only, and pluvial-only experiments and interpret event, return-period point, population, and network attribution products.
tags: [fast-track, attribution, compound-flood, counterfactuals]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-22T06:06:43.047Z
sources:
  - id: openwiki-source-eedca398bb194794794197dc
    resource: repo://fast_track_eda/attribution_exposure.py
  - id: openwiki-source-a43fa26ba46203ebe5a2356c
    resource: repo://fast_track_eda/attribution.py
  - id: openwiki-source-eda1950bd3b04f9acabd6e7c
    resource: repo://fast_track_eda/bundle.py
  - id: openwiki-source-937fa3f1277ce9e10bb889f6
    resource: repo://fast_track_eda/config.py
  - id: openwiki-source-7e95a37750d37a1d81b73bdc
    resource: repo://fast_track_eda/ensemble_check.py
  - id: openwiki-source-fc0bb3a268e478de3b138435
    resource: repo://fast_track_eda/exposure_layers.py
  - id: openwiki-source-a70ce840aa0ad70ac7f106af
    resource: repo://fast_track_eda/figures_attribution_exposure.py
  - id: openwiki-source-5b6ea90365ebeb9e49ff6ba4
    resource: repo://fast_track_eda/figures_attribution.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-4397ade5870c1d80088e2788
    resource: repo://fast_track_eda/products.py
  - id: openwiki-source-bd40dc2f04bbbdc81d23713b
    resource: repo://fast_track_eda/reduce.py
generated: { by: "omp", at: "2026-12-22T06:06:43.047Z" }
---

# Fast-track compound-flood attribution

## Verify the three roles before comparing cells

Use the combined, coastal-only, and pluvial-only project configs and their verified bundles. `ensemble_check --probe-source CONFIG TREE` checks the source tree's experiment identity and family set. `ensemble_check --validate` opens the three depth and network bundles, checks event pairing and network element sets, and checks required statistics, including exchange fields required by the combined experiment's identity. The report records role digests and sources. Ordered grid coordinates and CRS must agree; `pair_events` matches IDs and `event_start` and returns the comparison bundle's positions in combined order. `event_start` is shared external index evidence, not an independent witness from each simulation store.

`analysis_role` classifies the standard HEC-RAS experiment (`norfolk_observed_event_hecras_v0_3_0`) and the land-cover HEC-RAS experiment (`norfolk_observed_event_hecras_landcover_v0_3_0`) as `combined`. They are separate experiment IDs, not interchangeable sources. The source probe requires the exact configured `analysis_id` and the union of the configured depth and network families. Both bundle loaders check the manifest's experiment and driver role against the config. The extra recorded exchange fields are required for `norfolk_observed_event_loose_v0_3_0` by experiment ID, not for every combined run.

`--verify-report` checks role coverage, current manifest digests, recorded source paths, and the shape of the historical section; it does not rerun either comparison. The separate `--historical` mode opens the previous `norfolk_observed_event_v0_3_0` tree's `tritonswmm` and `triton_only` `surface/summary` groups directly, rather than using the hhemt adapter reader used for new bundle reduction. It checks ordered grid coordinates and CRS, aligns by event ID, and summarizes finite current-minus-previous depths or appends an unavailable reason. A valid report is not a check of attribution values.

## Read matched events and return-period points differently

For a matched event, let `C`, `P`, and `K` be the combined, pluvial-only, and coastal-only depths at one cell. The three signed fractions are `P/C`, `K/C`, and `(C − max(P, K))/C`. They are not clipped or normalized to sum to one. A finite positive flooding threshold screens combined depth; nonfinite or below-threshold inputs produce undefined fractions. In the tiled attribution run the common domain for each family is the study-area mask intersected with cells finite in all three runs for every paired event.

The threshold view asks which single-driver run reaches the flooding threshold. The four-class variant distinguishes both single drivers reaching it; the three-class variant resolves that case to the deeper driver, pluvial on an exact depth tie. The dominance view instead compares the fractions, preserves exact ties, and never lets a negative compound fraction win. A negative compound value means at least one counterfactual is deeper than the combined run; the workflow counts these cases and records which driver or drivers were deeper rather than clipping the residual away.

- **Matched-event views:** One event identity is fixed across the map. `event_fractions` can recover fractions for selected cells and event IDs in request order. The six-event overview has one `2x6` figure per driver, with six event columns. The same combined peak-depth row is repeated in all three figures, above the selected driver's fraction row. The six depth panels in each figure share a scale based on the pooled 99th percentile of flooded cells. Exactly zero fractions are shown in gray with a “0% attribution” swatch; this is a display rule, not a change to the computed fractions.
- **Single-event hazard points:** For each target, use the combined hazard result's stored event index at that cell, and sample all three paired runs at that event. Neighboring cells can select different events. Missing or below-threshold points are masked; this is not a comparison of three independently selected return-period maps.
- **Network points:** Use the combined network statistic's X-year event ID for each element and align the other bundles by element and event IDs. Eligibility requires finite values and a nonzero combined value, not the depth threshold; reason codes distinguish missing event IDs, nonfinite values, and zero combined values.

## Interpret populations and preflight memory

At each configured CI target the tiled pass evaluates three per-cell event populations: membership in the combined bootstrap depth interval, an inclusive absolute band around the X-year combined depth (default ±0.05 m), and an inclusive relative band (default ±10%). A below-threshold X-year reference has no population. Membership counts and flooded-event summaries are distinct; aggregate fractions are ratios of sums, not averages of the individual fractions. CI products also report medians, spread, and sensitivity to flooding thresholds and attribution rules. Below-threshold reference cells stay hidden even in flooding-threshold sensitivity variants. Notebook 02's product contract limits multi-event targets to 1, 2, and 5 years; it still requires per-cell point products at every requested hazard target.

`attribution_envelope` prices resident inputs, retained products, and tile scratch from the layout and reader policy. `run_attribution` raises `VenueDecisionRequired` before streaming result arrays when the estimate exceeds the supplied budget. The estimate includes population and sensitivity products as well as input and network costs; the bundle file sizes are not a substitute. The notebook's output contract is checked separately against the three manifests and parsed parameters.

## Turn one X-year fraction map into driver-resolved exposure

Take `FamilyAttribution.point` for one target, in pluvial, coastal, compound order, and pair it with the feature incidence on the same grid. The helpers gather the fractions at the cells touched by the layer and require all three values to be finite. Below-threshold fractions are already undefined in the input; there is no second depth threshold in the exposure calculation.

- **Census-block area shares (`unit_driver_shares`):** For polygon incidence, clip negative fractions to zero. Discard cells with no positive sum and normalize each remaining cell's fractions by that sum before distributing its intersection area. Divide the driver areas by the block's exposed area. A block with no exposed area has zero exposed area and undefined shares. The unit maps show the three shares on one 0–1 scale, with undefined units in gray.
- **Road or building dominance (`feature_dominant_driver`):** Keep the signed fractions and average each driver over the feature's finite cells, weighted by the intersecting length or area. Classify the largest mean; an exact tie for largest has its own class, and a negative compound mean cannot win. Features with zero exposed measure are `NOT_EXPOSED` and contribute nothing to class totals. The feature map fades those features behind the classified ones; the totals figure plots exposed length or area by class and layer.

These helpers consume attribution results; they are not a substitute for the notebook 02 product contract. See [spatial exposure](fast-track-spatial-exposure.md) for the incidence workflow.

## Related pages

- [Fast-track bundle preparation](fast-track-bundle-preparation.md)
- [Fast-track depth hazard](fast-track-depth-hazard.md)
- [Fast-track network hazard](fast-track-network-hazard.md)
- [Fast-track event dynamics](fast-track-event-dynamics.md)
- [Saved notebook acceptance](../operations/fast-track-notebook-acceptance.md)
- [Fast-track figure rendering and panel geometry](../operations/fast-track-figure-rendering.md)
