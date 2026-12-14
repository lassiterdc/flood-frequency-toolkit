# Fast-track flood-hazard exploration

This temporary package is independent of the flood-frequency-toolkit refactor. Its layout is a one-off for the exploration, not prior art for the refactored workflow. Delete the package when the full refactored pipeline is complete. The estate retains the executed notebooks and manifest copies as the record, not a promise that the exploration can still be rerun.

Run from the toolkit checkout or add its root to `PYTHONPATH`. Validate the project files before submitting a Rivanna job:

```sh
python -m fast_track_eda.config --check /path/to/fft_projects/projects/*.yaml
```

Reduce one project's datatree and event index on Rivanna. Pass the project config's required `crs` (for example, `EPSG:32147`) as `--crs`. If the tree records a CRS, it must exactly match `--crs` in `EPSG:digits` form; other representations such as WKT are refused. The bundle manifest records the CRS. Pass `--expected-families` for flood depth (each label is a datatree group name whose peak depth is read through `hhemt.comparison.surface_fields`, so the reducer runs under the hhemt interpreter and takes `--system-config`, the source analysis's hhemt system YAML; the label-to-adapter binding is derived from the adapter registry and recorded in `MANIFEST.json` as `family_bindings`, and a label that matches no surface family stops the reduction), `--network-families` for SWMM summaries, and `--swmm-model` for the absolute path to the model `.inp` used for network geometry. A project with no network families can omit the last two arguments. If the datatree root has no `analysis_id`, also pass `--analysis-config` with the source experiment's hhemt analysis YAML (requires PyYAML).

```sh
python -m fast_track_eda.reduce --datatree /scratch/path/analysis_datatree.zarr \
  --event-index /scratch/path/obs_event_summaries.csv \
  --crs EPSG:32147 \
  --system-config /scratch/path/system.yaml \
  --expected-families tritonswmm triton_only \
  --network-families tritonswmm swmm_only \
  --swmm-model /scratch/path/hague_model.inp --output-dir /scratch/path/bundle
```

Reduction prints the depth and network footprint estimates before reading array values and stops above 20 GB by default (`--max-footprint-gb`). The estimate is not a memory check for downstream bootstrapping. Transfer `peak_depth.nc`, `events.csv`, `MANIFEST.json`, and `network.nc` (if produced) into the project's configured `bundle_dir`, then verify the bundle locally:

```sh
python -m fast_track_eda.bundle --check /path/to/fft_projects/projects/norfolk_observed_combined.yaml
```

`load_bundle(config)` opens verified depths lazily and is a context manager. Before comparing two bundles cell by cell, use `pair_events(reference, other)` to check the grids and event witnesses and get positions in `other` ordered like the reference. Use the config's `coverage_years` for exposure, including years with no events.

`load_network(config)` opens the verified SWMM summaries and model geometry as a context manager. Its `groups` mapping uses paths such as `/swmm_only/swmm_link`, and `geometry` holds the model coordinates and connectivity. Network and depth groups share the positions in `events.csv`.

After copying a full results tree locally, check that it matches its bundle's manifest:

```sh
python -m fast_track_eda.bundle --check-tree /path/to/fft_projects/projects/norfolk_observed_combined.yaml \
  /path/to/copied/analysis_datatree.zarr
```

The check compares the family set, `analysis_id`, and ordered `event_id` coordinates. It reads no flood or SWMM result arrays.
