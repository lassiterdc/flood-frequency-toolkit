# Fast-track flood-hazard exploration

This temporary package is independent of the flood-frequency-toolkit refactor. Its layout is a one-off for the exploration, not prior art for the refactored workflow. Delete the package when the full refactored pipeline is complete. The estate retains the executed notebooks and manifest copies as the record, not a promise that the exploration can still be rerun.

Run from the toolkit checkout or add its root to `PYTHONPATH`. Validate the project files before submitting a Rivanna job:

```sh
python -m fast_track_eda.config --check /path/to/fft_projects/projects/*.yaml
```

Reduce one project's datatree and event index on Rivanna. Pass the project's expected families and an output directory on scratch. If the datatree root has no `analysis_id`, also pass `--analysis-config` with the source experiment's hhemt analysis YAML (requires PyYAML).

```sh
python -m fast_track_eda.reduce --datatree /scratch/path/analysis_datatree.zarr \
  --event-index /scratch/path/obs_event_summaries.csv \
  --expected-families tritonswmm triton_only --output-dir /scratch/path/bundle
```

Reduction prints the estimated write footprint and stops above 20 GB by default. The estimate is not a memory check for downstream bootstrapping. After transferring `peak_depth.nc`, `events.csv`, and `MANIFEST.json` into the project's configured `bundle_dir`, verify the bundle locally:

```sh
python -m fast_track_eda.bundle --check /path/to/fft_projects/projects/norfolk_observed_combined.yaml
```

`load_bundle(config)` opens verified depths lazily and is a context manager. Before comparing two bundles cell by cell, use `pair_events(reference, other)` to check the grids and event witnesses and get positions in `other` ordered like the reference. Use the config's `coverage_years` for exposure, including years with no events.
