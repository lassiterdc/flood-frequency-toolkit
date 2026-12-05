---
type: workflow
title: Prepare and verify fast-track exploration bundles
description: Reduce hhemt results on Rivanna, transfer compact depth and SWMM artifacts into the private estate, and verify bundle or copied-tree identity before analysis.
tags: [fast-track, hhemt, zarr, netcdf, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T05:00:33.359Z
sources:
  - id: openwiki-source-eda1950bd3b04f9acabd6e7c
    resource: repo://fast_track_eda/bundle.py
  - id: openwiki-source-937fa3f1277ce9e10bb889f6
    resource: repo://fast_track_eda/config.py
  - id: openwiki-source-c10ed23849e2f2046f607d7d
    resource: repo://fast_track_eda/README.md
  - id: openwiki-source-bd40dc2f04bbbdc81d23713b
    resource: repo://fast_track_eda/reduce.py
generated: { by: "omp", at: "2026-12-05T05:00:33.359Z" }
---

# Prepare and verify fast-track exploration bundles

`fast_track_eda` is a temporary exploration package, independent of the refactored toolkit workflows. Run its modules from the toolkit checkout or put the checkout root on `PYTHONPATH`. The private estate supplies project YAMLs and keeps executed notebooks and manifest copies; the toolkit checkout alone does not establish that those artifacts or their Rivanna sources are available.

## Validate the project and reduce on Rivanna

1. Run `python -m fast_track_eda.config --check /path/to/estate/projects/*.yaml`. The project name must match the YAML stem. The datatree, event index and SWMM model paths must be absolute; `bundle_dir` is relative to the estate root (the parent of `projects/`). The config checker validates the schema, not the existence of remote inputs. `coverage_years` is the full exposure roster and can contain years with no events.
2. Run `python -m fast_track_eda.reduce` with `--datatree`, `--event-index`, `--output-dir`, `--crs`, and `--expected-families`. Pass `--network-families` and an absolute `--swmm-model` path for a network reduction. The reducer reads root `analysis_id` and maps it to a known driver role. Supply `--analysis-config` with the hhemt YAML only if that attribute is absent; it cannot override an existing invalid identity.
3. The tree's top-level family set must equal the union of the requested depth and network families. The depth summaries must agree exactly on ordered event IDs and `x`/`y` coordinates. Any recorded CRS must exactly match the supplied `EPSG:digits` value; the reducer does not normalize equivalent CRS spellings. Event keys join the event CSV by `(year, event_type, event_id)` to exactly one `event_start`; the position in the tree is preserved and the output calendar year comes from that timestamp.
4. Network summaries require link and node groups for each selected network family. Their event coordinates must match the depth event order, and the shared element axes must agree across families. For `tritonswmm`, coupling flags must be invariant across events. Geometry comes from the SWMM input, with missing elements and link endpoints rejected; when coupled node hydrology is present, model coordinates must agree with its DEM coordinates within one grid cell per axis.

The reducer estimates the footprint before reading result values: float32 depth size plus the selected network array sizes, with a default limit of 20 decimal GB. This is neither the compressed output size nor a RAM budget for bootstrap analysis. Depth writes read source chunks rather than the entire depth cube.

## Transfer and verify

Transfer `peak_depth.nc`, `events.csv`, `MANIFEST.json`, and `network.nc` if produced into the configured `bundle_dir`. The reducer stages these files in a temporary directory and replaces data files before the manifest; publication is not one atomic directory swap. The manifest records experiment and role, source groups, grid and CRS, ordered IDs, reducer Git commit, depth nonfinite counts, and data-file SHA-256 digests. Network metadata adds group and element witnesses and the SWMM model path and digest.

Run `python -m fast_track_eda.bundle --check PROJECT.yaml`. The loaders compare the manifest identity to the project and check each file digest before opening analysis arrays. `load_bundle` checks the float32 `peak_depth(family, event, y, x)` layout, config families, CSV positions and manifest grid and CRS. `load_network` checks families, summary group inventories and event order, plus geometry node/link counts. Both return context managers; consume lazy arrays while the corresponding context is open. Each loader verifies its own result file and the shared event CSV. The CLI reports whether all event years are in the exposure roster; that report is not itself a rejection.

For cellwise comparisons across bundles, `pair_events(reference, other)` requires equal ordered grid axes and CRS, the same event ID set, and exact `event_start` witnesses. It returns positions in `other` in reference order, so original event order need not be identical. A successful bundle check alone does not establish this cross-bundle alignment.

## Verify a copied results tree

Run `python -m fast_track_eda.bundle --check-tree PROJECT.yaml /path/to/analysis_datatree.zarr`. This separate check opens live Zarr metadata rather than the consolidated index. It matches the root family set and root `analysis_id` to the manifest and checks the ordered `event_id` arrays in the manifest-listed depth and network summary groups. A source reduced using the YAML identity fallback still needs a matching root attribute to pass this check. It does not compare result arrays, grid or CRS, coupling flags, or bundle file digests.

## Related pages

- [Data storage](../operations/data-storage.md)
- [Development and verification](../operations/development-and-verification.md)
- [Fast-track depth hazard](fast-track-depth-hazard.md)
- [Fast-track network hazard](fast-track-network-hazard.md)
