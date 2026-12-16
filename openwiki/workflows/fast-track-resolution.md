---
type: workflow
title: Fast-track resolution cohort and model-fidelity comparisons
description: Follow variant-table member identity through readiness, reduced bundles, paired depth maps and network comparisons on retained topology.
tags: [fast-track, resolution, swmm, readiness, bootstrap]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T06:08:56.118Z
sources:
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-4397ade5870c1d80088e2788
    resource: repo://fast_track_eda/products.py
  - id: openwiki-source-bd40dc2f04bbbdc81d23713b
    resource: repo://fast_track_eda/reduce.py
  - id: openwiki-source-6a55cf970eb6a07b45aa74fd
    resource: repo://fast_track_eda/resolution_store.py
  - id: openwiki-source-214d977ef912a4a800c877b4
    resource: repo://fast_track_eda/resolution.py
generated: { by: "omp", at: "2026-12-16T06:08:56.118Z" }
---

# Fast-track resolution cohort and model-fidelity comparisons

## Establish the cohort and distinguish its evidence

`resolution_store` takes the cohort from `in_sweep=true` rows of `variant_table.csv`, in table order, not from whichever trees have arrived. Trees live at `members/member_{id}/analysis_datatree.zarr`; the folder and root `analysis_id` must both read `member_{id}`. Duplicate identities or mismatches are errors. A declared member without a tree is missing; an undeclared tree is listed separately, not added to the cohort.

At [reduction](fast-track-bundle-preparation.md), pass `--member` and `--variant-table` with the member `.inp`; the reducer checks that model against the identified row's `output_sha256`. `input_sha256` records the baseline model's lineage, not a second check on the member. The bundle manifest carries the member ID, pruning threshold, conduit count and both model digests. Its own digest identifies the manifest, not the model file. The readiness record pins the variant table and events CSV hashes and records the supplied campaign commit; it does not prove those files came from that commit.

## Decide readiness before accepting delivery

| Row | Member check | Gates full delivery? |
| --- | --- | --- |
| R-a | TRITON-SWMM depth, event IDs, common grid, producer witnesses and the model digest when a model is supplied | Yes |
| R-b | TRITON-SWMM network summaries, T8 statistic rules and element/event axes | Yes |
| R-c | Hydraulic head layout, separately for each family | No; selects the head metric |
| R-d | TRITON-SWMM exchange summaries and coupling mask | Yes |
| R-e | SWMM-only network summaries and matching event and element axes | Yes |

R-a inspects `tritonswmm/surface/summary` directly in each member tree, not through the hhemt adapter reader used during reduction. It checks the float depth array's layout without reading depth values, matches its unique event IDs to the events CSV as a set, and compares ordered `y` and `x` values and the recorded CRS across members. R-b and R-e use that member's depth event order for network checks. Network summary discovery excludes `triton`, `performance`, `surface`, and `mesh` groups.

`python -m fast_track_eda.resolution_store --readiness STORE` writes a record; an interim record lists missing members, families or failed gating rows and exits with status 2. A passing R-c family records digests for the head inputs it consumes. `--verify-record RECORD` is stronger: it rechecks those digests, requires both committed and fresh readiness to be full, compares the input pins and member outcomes, checks that the tracked and installed manifests match the record and variant row, and opens both bundle loaders to verify payloads. See [raw-tree diagnostics](fast-track-event-dynamics.md) for how a later head read binds the readiness record to the member tree.

Notebook 03's product inventory comes from the readiness rows, member manifests and declared parameters, not from the figures the notebook happened to save. The [notebook checker](../operations/fast-track-notebook-acceptance.md) accepts interim output for inspection only when its first Markdown cell declares interim status and lists every missing key. It returns `False` for interim; this is not full delivery or a replacement for `--verify-record`.

## Compare the member against the reference

**Depth.** `compare_depth` aligns the member's event IDs to the reference, requires identical grid and CRS and a shared coverage-year roster, and uses one year-draw plan for both bundles. The signed result is member minus reference at every point target, with intervals from paired replicate differences at the selected CI targets. It prices memory before opening the verified depth bundles and reads whole-row tiles rather than retaining both source depth cubes.

**Network.** `compare_network` joins the two X-year statistic results on element IDs in reference order. An element absent from the member is *removed*, not zero; a retained element without a valid result on either side is *not compared*. A member-only ID is refused. Exchange comparability additionally requires the node to be in both members' own coupling masks. Spearman rank agreement uses the finite matched elements that were compared; fewer than three or a constant vector yields an unavailable result, not a low correlation. Treat it as a screening statistic, not a mitigation ranking.

**Head or proxy.** A single member can show head for a family that passes R-c. A reference/member difference uses head only when both sides have it for that family, otherwise the duration proxy on both. The computation refuses head-minus-proxy and requires matching panels and units. A same-member TRITON-SWMM versus SWMM statistic is a separate [framework comparison](fast-track-network-hazard.md), not a pruning effect.

**Cross-experiment depth.** R-f is a notebook check, not a readiness row. The two experiments must share grid, CRS, event IDs and coverage roster. `cross_experiment_difference` returns other minus reference as a point difference only, with no interval. A failed match leaves a required unavailable product cell rather than dropping the comparison from the inventory. A successful match permits the arithmetic, not attribution of the difference to infrastructure.

## Related pages

- [Fast-track runtime cost](../operations/fast-track-runtime-cost.md)
- [Fast-track spatial exposure](fast-track-spatial-exposure.md)
