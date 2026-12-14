---
type: workflow
title: Fast-track raw-tree diagnostics and event time-lapse
description: Verify copied simulation trees, distinguish hydraulic-head and volume diagnostics, and turn aligned event histories into players or static volume figures.
tags: [fast-track, raw-tree, hydraulic-head, flood-volume, time-lapse, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:42:14.012Z
sources:
  - id: openwiki-source-97ed54940a91e6866d36363c
    resource: repo://fast_track_eda/bottleneck.py
  - id: openwiki-source-89266bfcd2550593103af64f
    resource: repo://fast_track_eda/exchange.py
  - id: openwiki-source-5b6ea90365ebeb9e49ff6ba4
    resource: repo://fast_track_eda/figures_attribution.py
  - id: openwiki-source-d0759736224a231faa4f1b8a
    resource: repo://fast_track_eda/figures_event_summary.py
  - id: openwiki-source-478c7ae4ace72403f213f204
    resource: repo://fast_track_eda/loose_coupling.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-5d007d8129cf05985e709818
    resource: repo://fast_track_eda/raw_tree.py
  - id: openwiki-source-6a55cf970eb6a07b45aa74fd
    resource: repo://fast_track_eda/resolution_store.py
  - id: openwiki-source-07e3cb901ace26e0381efcf2
    resource: repo://fast_track_eda/timelapse.py
generated: { by: "omp", at: "2026-12-14T05:42:14.012Z" }
---

# Fast-track raw-tree diagnostics and event time-lapse

The [prepared bundles](fast-track-bundle-preparation.md) supply event metadata, geometry and summary products. Diagnostics that need the evolution within an event read the copied Zarr result trees instead. Do not treat a saved summary, a transfer receipt, and proof of which arrays a diagnostic consumed as interchangeable.

## Bind the tree before reading it

`raw_tree.write_receipt` compares the bundle manifest digest and tree root identity to the validation line for the role, and requires empty output from the checksum dry-run. The receipt starts with no array digests. `check_receipt` always checks root identity; callers can also check against the validation line and, separately, request verification of recorded digests. An array digest hashes sorted relative file paths, sizes and bytes under that array directory, including metadata and chunks; it is not a digest of the entire tree.

Head availability is a separate decision. `bottleneck.check_heads` uses the combined project's receipt-bound bundle for event order and link-end node IDs, then records `available` or `unavailable: <reason>` and clears any prior digests. After an available decision, record the head arrays' digests for both families: `head`, `node_id`, `event_id`, `elapsed_s`, plus `event_iloc` where the shared-axis layout uses it. The head reader rechecks these digests before computing. Surface-volume and time-lapse readers can check tree identity without requiring an available head metric; they return their own consumed-array evidence instead.

Resolution members do not use the role receipt for head. `resolution_store.member_head_difference` requires a cohort member, a passing family R-c result, matching member identity and matching head digests in the readiness record, then calls the same head computation. See [resolution member analysis](fast-track-resolution.md).

## Read head and volume as different quantities

- **Head difference:** for each event and link, take the largest signed upstream-minus-downstream node head over valid paired samples. The per-event time layout uses finite elapsed times; the shared-axis layout uses the leading run of steps finite at every node. Padding does not participate, and no valid paired step yields NaN. The reader checks its memory budget and processes head one event plane at a time.
- **Surface flood volume:** `read_surface_volumes` streams the depth planes in time chunks and integrates depth over cell area per step. It joins the series and summary to the requested event order, checks the last valid integrated volume against `final_surface_flood_volume` within a relative tolerance, and reports the peak, its step and elapsed time, and the final summary value. `read_sewer_outfall` instead reads sewer summary arrays: node-summed outfall and routing-continuity terms, converted from million litres to cubic metres.
- **Coupling exchange:** `domain_exchange_totals` uses the reduced network bundle, matching coupling nodes by node ID and overflow by event ID. Its whole-network runoff proxy and lateral-inflow totals are not the coupling-node cohort sums and do not represent measured routed volumes for the plain and loose frameworks.

## Build an event player or stream the histories

`timelapse.read_event_series` finds the named event separately in each family's time series and summary. It streams each family's depth by time chunk, limits the player to the overlap of the families' valid ranges and, when supplied, the forcing-window end, and keeps regularly spaced frames plus the final step and each family's peak-volume step. Its summary peak-depth plane is a separate product from the instantaneous depth at a peak-volume frame. `read_boundary_series` selects the event's prescribed rainfall and sea level, requiring the 120 s forcing axis and finite values through the named window, with none after it.

`AttributionReader` compares the combined, pluvial and coastal role trees for TRITON-SWMM, not different model families from one tree. It checks the receipt and bundle manifest for each role, matches axes and chunk layout, and records array digests once per reader. For an event it requires matching stored chunk inventories and the same contiguous valid steps across roles; the player window must match the prescribed forcing window. It streams depth and driver fractions for the four-map player, which opens at the combined peak-volume step. For volume histories alone, `read_volumes` retains no frames: the signed compound history integrates combined depth minus the larger single-driver depth on eligible cells in the attribution domain, keeping negative contributions.

Both player display helpers save HTML and a matching opening-frame PNG in one notebook output. The PNG is the static view for consumers that do not run the player; it is not a substitute for the time series or a return-period attribution map.

## Save a static event-volume summary

For each named event, pass the `VolumeSeries` from `AttributionReader.read_volumes` to `figures_event_summary.volume_panels` as a mapping in display order. `volume_timeseries_figure` plots the four histories in `2x3` or `3x2`, with hours since event start and volume in thousand cubic metres. The combined line shows the both-drivers simulation; the dashed yellow line with black casing shows the signed compound interaction, which can fall below zero.

Use `display_event_figure` for one saved PNG per product, not the HTML-plus-PNG player output. Check the saved notebook with `python -m fast_track_eda.notebook_check --event-summary NB --volume-layout 2x3` (request `3x2` as well only if it is present). The checker derives the requested figure IDs and checks the PNG's drawn labels, recorded volume grid and image shape. See [figure rendering and panel geometry](../operations/fast-track-figure-rendering.md) for metadata and panel-size rules.

## Related pages

- [Fast-track notebook acceptance](../operations/fast-track-notebook-acceptance.md)
- [Fast-track attribution](fast-track-attribution.md)
- [Fast-track network hazard](fast-track-network-hazard.md)
