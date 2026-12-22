---
type: workflow
title: Prepare and verify fast-track exploration bundles
description: Reduce hhemt results on Rivanna, transfer compact depth and SWMM artifacts into the private estate, and verify bundle or copied-tree identity before analysis.
tags: [fast-track, hhemt, zarr, netcdf, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-22T06:06:43.047Z
sources:
  - id: openwiki-source-eda1950bd3b04f9acabd6e7c
    resource: repo://fast_track_eda/bundle.py
  - id: openwiki-source-937fa3f1277ce9e10bb889f6
    resource: repo://fast_track_eda/config.py
  - id: openwiki-source-5d007d8129cf05985e709818
    resource: repo://fast_track_eda/raw_tree.py
  - id: openwiki-source-c10ed23849e2f2046f607d7d
    resource: repo://fast_track_eda/README.md
  - id: openwiki-source-bd40dc2f04bbbdc81d23713b
    resource: repo://fast_track_eda/reduce.py
  - id: openwiki-source-6a55cf970eb6a07b45aa74fd
    resource: repo://fast_track_eda/resolution_store.py
generated: { by: "omp", at: "2026-12-22T06:06:43.047Z" }
---

# Prepare and verify fast-track exploration bundles

`fast_track_eda` is a temporary exploration package, independent of the refactored toolkit workflows. Run its modules from the toolkit checkout or put the checkout root on `PYTHONPATH`. The private estate supplies project YAMLs and keeps executed notebooks and manifest copies; the toolkit checkout alone does not establish that those artifacts or their Rivanna sources are available.

## Validate the project and reduce on Rivanna

1. Run `python -m fast_track_eda.config --check /path/to/estate/projects/*.yaml`. The project name must match the YAML stem. The datatree, event index and SWMM model paths must be absolute; `bundle_dir` is relative to the estate root (the parent of `projects/`). The config checker validates the schema, not the existence of remote inputs. `coverage_years` is the full exposure roster and can contain years with no events.
2. Run `python -m fast_track_eda.reduce` with `--datatree`, `--event-index`, `--output-dir`, `--crs`, `--system-config` and `--expected-families`. Use the hhemt interpreter and the source analysis's hhemt system YAML. The reducer derives depth labels from the first path segment of each registered adapter's summary group and reads peak depth through `hhemt.comparison.surface_fields`. Standalone SWMM has no such group and is network-only. An unknown depth label, a missing source group, or a refused surface read stops reduction. Pass `--network-families` and an absolute `--swmm-model` path for network reduction. The reducer maps root `analysis_id` to a known driver role; `--analysis-config` supplies a fallback only if the root attribute is absent.
3. The tree's top-level family set must equal the union of the requested depth and network families. The summary groups supply the ordered `event_id` witness; the reader supplies depths on the `y`/`x` grid. The depth event dimension must match the witness in length, and all families must share exactly the same ordered event IDs and grid coordinates. For non-mesh groups, any recorded CRS must exactly match the supplied `EPSG:digits` value; this metadata check is skipped for mesh groups. Event keys join the event CSV by `(year, event_type, event_id)` to exactly one `event_start`; tree order is preserved and the output calendar year comes from that timestamp.
4. Network summaries require link and node groups for each selected network family. Their event coordinates must match the depth event order, and the shared element axes must agree across families. For `tritonswmm`, coupling flags must be invariant across events. Geometry comes from the SWMM input, with missing elements and link endpoints rejected; when coupled node hydrology is present, model coordinates must agree with its DEM coordinates within one grid cell per axis.

For a land-cover HEC-RAS source, `norfolk_observed_event_hecras_landcover_v0_3_0` is admitted as `combined`, but `MANIFEST.json` keeps that exact ID as `experiment` and records `combined` separately as `driver_role`. The standard HEC-RAS ID (`norfolk_observed_event_hecras_v0_3_0`) has the same role but is not an exact match. The reducer takes the ID from the root or, only when the attribute is absent, the source analysis YAML passed via `--analysis-config`. The local project YAML's `expected_experiment` and `expected_role` are used by the bundle loaders to check the manifest, not by the reducer to supply the source ID. Role admission does not waive the separate family-set check in step 3.

The reducer loads the first float32 family surface, then estimates the footprint from its byte size times the number of depth families plus the selected network array sizes from metadata. The default limit is 20 decimal GB; it is checked before network payload reads or bundle staging, not before the first depth read. The writer requests and writes depth one family at a time to chunked NetCDF, but the estimate is neither a peak-memory guarantee nor a bootstrap budget.

For a resolution member, the YAML must use role `resolution`, experiment `member_{member}`, a `member` key, and an absolute `variant_table` path. Non-resolution YAMLs cannot carry the two member fields. To write a member-bearing manifest, pass `--member` and `--variant-table` together with the absolute `--swmm-model` path. The reducer matches the member to the analysis ID and to exactly one variant row, then hashes the model against the row's `output_sha256`. It records the member, area threshold, conduit count and both model hashes; `input_sha256` is baseline lineage, not a digest checked against the supplied model.

## Transfer and verify

Transfer `peak_depth.nc`, `events.csv`, `MANIFEST.json`, and `network.nc` if produced into the configured `bundle_dir`. The reducer stages these files in a temporary directory and replaces data files before the manifest; publication is not one atomic directory swap. If a later surface read is refused, staging is discarded before any published file is replaced. The manifest records experiment and role, source groups, label-to-adapter `family_bindings`, grid and CRS, ordered IDs, reducer Git commit, depth nonfinite counts, and data-file SHA-256 digests. Network metadata adds group and element witnesses and the SWMM model path and digest.

Run `python -m fast_track_eda.bundle --check PROJECT.yaml`. The loaders compare the manifest identity to the project and check each file digest before opening analysis arrays. `load_bundle` checks the float32 `peak_depth(family, event, y, x)` layout, config families, CSV positions and manifest grid and CRS. `load_network` checks families, summary group inventories and event order, plus geometry node/link counts. Both return context managers; consume lazy arrays while the corresponding context is open. Each loader verifies its own result file and the shared event CSV. The CLI reports whether all event years are in the exposure roster; that report is not itself a rejection.

For depth, older manifests without `family_bindings` are accepted. When the field is non-null it must be a mapping whose keys match the stored depth families exactly; the loader does not re-resolve adapter keys.

For cellwise comparisons across bundles, `pair_events(reference, other)` requires equal ordered grid axes and CRS, the same event ID set, and exact `event_start` witnesses. It returns positions in `other` in reference order, so original event order need not be identical. A successful bundle check alone does not establish this cross-bundle alignment.

For resolution delivery, use the readiness record verification as well as the generic bundle check. It compares the tracked and placed manifests byte-for-byte, checks the recorded manifest digest, member and variant output digest, and then opens the bundle with the ordinary digest-checking loaders.

## Verify a copied results tree

Run `python -m fast_track_eda.bundle --check-tree PROJECT.yaml /path/to/analysis_datatree.zarr`. This separate check opens live Zarr metadata rather than the consolidated index. It matches the root family set and root `analysis_id` to the manifest and checks the ordered `event_id` arrays in the manifest-listed depth and network summary groups. A source reduced using the YAML identity fallback still needs a matching root attribute to pass this check. It does not compare result arrays, grid or CRS, coupling flags, or bundle file digests.

For consumers of raw time series, use `fast_track_eda.raw_tree` receipts as a separate check. An identity receipt binds the local tree's root identity fields to the ensemble validation role line and manifest digest, and requires an empty recorded checksum dry-run report from rsync. It starts without array digests. For the combined role, record the head-difference outcome first; if available, the digest check requires the head and coordinate array digests and recomputes them over stored files. If unavailable, the receipt must record a reason and the digest check requires no array digests. Neither the metadata-only bundle tree check nor the receipt's identity-only mode establishes array byte equality.

## Related pages

- [Data storage](../operations/data-storage.md)
- [Development and verification](../operations/development-and-verification.md)
- [Fast-track depth hazard](fast-track-depth-hazard.md)
- [Fast-track network hazard](fast-track-network-hazard.md)
- [Fast-track attribution](fast-track-attribution.md)
- [Fast-track event dynamics](fast-track-event-dynamics.md)
- [Fast-track resolution](fast-track-resolution.md)
