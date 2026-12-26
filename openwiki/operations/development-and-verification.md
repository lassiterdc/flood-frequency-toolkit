---
type: operations
title: Development environment and verification boundaries
description: Scientific environment setup, CI and local verification commands, and smoke-check inputs and outputs for the analysis workflows.
tags: [development, verification, dependencies, ci]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-26T06:20:52.348Z
sources:
  - id: openwiki-source-164e2da859b5277df81c7d94
    resource: repo://.github/workflows/ci.yml
  - id: openwiki-source-d558e38ccd1b08e055e4f3f5
    resource: repo://.github/workflows/docs.yml
  - id: openwiki-source-f317ee207e1653d2033c81a4
    resource: repo://CONTRIBUTING.md
  - id: openwiki-source-790678b0228405d401f13444
    resource: repo://environment.yaml
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-4397ade5870c1d80088e2788
    resource: repo://fast_track_eda/products.py
  - id: openwiki-source-c10ed23849e2f2046f607d7d
    resource: repo://fast_track_eda/README.md
  - id: openwiki-source-bd40dc2f04bbbdc81d23713b
    resource: repo://fast_track_eda/reduce.py
  - id: openwiki-source-c59fe4336a371ea1052a01dd
    resource: repo://justfile
  - id: openwiki-source-757f2a5291d89612677f740d
    resource: repo://mkdocs.yml
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-5f36bfdc66b513826f851327
    resource: repo://pyrightconfig.json
  - id: openwiki-source-e0d4b6f216358cdef005953f
    resource: repo://src/flood_frequency_toolkit/analysis/flood_hazard.py
  - id: openwiki-source-e92ab889032e7188896638c2
    resource: repo://src/flood_frequency_toolkit/analysis/uncertainty.py
  - id: openwiki-source-e3cc5e7e92be73a5fda21e3d
    resource: repo://src/flood_frequency_toolkit/core/bootstrapping.py
  - id: openwiki-source-8221d48197932108b4b7bd69
    resource: repo://src/flood_frequency_toolkit/core/flood_probability.py
  - id: openwiki-source-6330b8e02426f086ce60c851
    resource: repo://src/flood_frequency_toolkit/io/gis_io.py
generated: { by: "omp", at: "2026-12-26T06:20:52.348Z" }
---

# Development environment and verification boundaries

## Choose the scientific environment deliberately

`pyproject.toml` declares Python `>=3.11` but only `typer` and `rich` as runtime dependencies. Its development groups add Ruff, coverage, pytest, and pyright; these are not a complete scientific runtime.

`environment.yaml` defines the broader `fft` Conda environment, pins Python 3.11, and uses conda-forge and bioconda. It supplies Dask, Zarr, NetCDF backends, SciPy, Pydantic, YAML support, plotting and geospatial libraries, plus pip-installed HydroShare/SWMM and Snakemake plugins. Use that environment for analysis work rather than assuming the minimal package dependency list installs the analysis stack:

```bash
conda env create -f environment.yaml
conda activate fft
python -m pip install -e .
```

The manifest is an environment specification, not evidence that its solver succeeds on every machine or that external datasets are present. No environment creation or scientific computation was performed for this page.

The `pip` subsection of `environment.yaml` pins `pytest-admission==0.7.0` exactly. This is part of the `fft` Conda specification, not a dependency declared by the project's uv test group. The GitHub Actions test matrix runs pytest through uv; it does not create the Conda environment from `environment.yaml`.

## Python and checker mismatches

| Surface | Current declaration |
|---|---|
| Package metadata | Python `>=3.11` |
| Scientific Conda environment | Python 3.11 |
| Pyright analysis | Python 3.11, standard mode, `src` and `tests` |
| CI test matrix | Python 3.12, 3.13, 3.14 |
| Most local just recipes | Python 3.13 |

CI does not exercise 3.11 merely because the package accepts it. Conversely, the scientific environment's 3.11 pin does not establish scientific-library compatibility across the CI matrix.

Type checking has configuration drift: `pyproject.toml` installs pyright and `CONTRIBUTING.md` identifies pyright/Pylance as authoritative, but CI and `justfile` still invoke `ty`; the Conda environment also lists `ty`. A clean `uv run ty check .` must not be assumed to have its tool supplied by the current dependency groups. For the configured pyright surface use `uv run pyright`; this is guidance based on the manifest, not a reported successful run. Pyright suppresses index issues, unreachable-code reports, and unused-function reports, so a clean result would not assert those categories are checked.

## Commands and mutation boundaries

| Purpose | Command recorded in repository |
|---|---|
| CI formatting check | `uv run ruff format --check .` |
| CI lint | `uv run ruff check .` |
| CI type check | `uv run ty check .` (drift noted above) |
| CI tests | `uv run --python=<3.12,3.13,3.14> coverage run -m pytest` |
| Local focused test arguments | `just test <pytest arguments>` |
| Strict documentation build | `uv run --group docs mkdocs build --strict` |
| Documentation preview | `uv run --group docs mkdocs serve` |

`just qa` is not read-only: it formats code and applies Ruff fixes before type checking and running pytest. `just testall` and `just coverage` span 3.12–3.14; the latter combines parallel coverage data and generates text and HTML reports. Coverage configuration requests branch coverage and a 50% report threshold, not demonstrated coverage of analysis behavior.

The docs dependencies are a dependency **group**, not a `[project.optional-dependencies]` extra. The `pip install -e ".[docs]"` example in `CONTRIBUTING.md` therefore does not match current packaging; prefer the group-based command above for documentation tools. `just docs-serve` additionally attempts to kill listeners on port 8000 before launching the server; use the direct command when that side effect is unwanted.

## Test availability and workflow smoke checks

At the time of this update, `HEAD` tracked executable tests under `tests/`, but those files were absent from the working tree. The CI test job checks out the revision being tested before invoking pytest with coverage; local working-tree deletions do not describe that checkout. Neither the CI configuration nor this inspection establishes successful test collection or a green build.

The same distinction applies to `fast_track_eda/tests/`: the revision tracks pytest sources in both directories, but all tracked files under both were locally deleted in this checkout. To distinguish revision contents from worktree status without restoring files, compare `git ls-tree -r --name-only HEAD -- tests fast_track_eda/tests` with `git status --short -- tests fast_track_eda/tests`.

`tests/test_fft_admission_pin.py` is tracked at `HEAD` but absent from this working tree. The test parses `environment.yaml`, extracts pip requirements, and asserts that the only matching requirement is exactly `pytest-admission==0.7.0`. It checks the manifest text as parsed YAML, not environment resolution, plugin execution, or admission behavior in CI.

`tests/test_prc_review_6b.py` is also tracked at `HEAD` but absent locally. One regression loads a primary (non-comparative) SSFHA configuration from a dictionary without weather-event statistics settings and asserts that it remains non-comparative. The other starts a fresh Python interpreter, imports `create_mask_from_polygon` without importing `rioxarray` in the test script, and asserts that a polygon selects three cells of a synthetic 3 × 3 grid. The GIS module imports `rioxarray` itself to register the `.rio` accessor used for the raster transform. Neither regression was executed for this update.

Use small inputs, a scratch output directory, and an explicit overwrite choice. Reopen outputs and inspect variables, coordinates, and values rather than checking only that files exist:

- **Flood hazard:** Supply a small TRITON Zarr with `max_wlevel_m` on `event_iloc`, `x`, and `y`, plus a watershed polygon and the configured CRS. No event mapping is read at this boundary. Use a polygon with cells inside and outside it; inspect the masked depths, `empirical_cdf`, and `return_pd_yrs` in the flood probability Zarr.
- **Bootstrap uncertainty:** Start at the flood probability Zarr, not the raw TRITON input. Use finite `max_wlevel_m` depths (zero for dry cells) and a CSV whose `year` and `event_iloc` values link resampled years to depth slices. Inspect sample depths indexed by `return_pd_yrs`, then check the configured quantile coordinate and finite values in the combined Zarr. Do not assume a hazard fixture with masked-out NaNs passes bootstrap: sample assembly rejects NaNs.

These are proposed checks, not executed tests. A full case-study run also depends on configured external resources; YAML examples do not establish their availability.

## Verify the fast-track reducer in the hhemt environment

Run `python -m fast_track_eda.reduce` from the toolkit checkout (or with its root on `PYTHONPATH`) using the hhemt interpreter. Neither the toolkit's package dependencies nor its `fft` Conda manifest installs hhemt. Pass `--system-config` with the hhemt system YAML for the analysis that produced the source datatree. The surface reader also receives the datatree's parent as the analysis directory, where the terrain records live. A bundle copied for local verification is not a substitute for these source inputs.

`fast_track_eda/tests/test_reduce_surface_reader.py` is tracked at `HEAD` but absent in this working tree. In a checkout with the tests and hhemt available, use `python -m pytest fast_track_eda/tests/test_reduce_surface_reader.py` for focused checks of adapter-derived family names, failed reads, grid and CRS mismatches, and bundle binding validation. No tests were run for this update; local hhemt and source data availability were not established.

## Check an executed fast-track notebook

Run `python -m fast_track_eda.notebook_check PATH` from the toolkit checkout against an already executed `.ipynb`. The positional TO-4 checker reads the saved notebook JSON; it does not execute cells, regenerate figures, or validate the underlying hazard estimates. It requires an opening disclaimer, executed nonempty code cells without saved error outputs, and exactly one hazard inventory in a JSON output. It derives the expected figure IDs and record-length captions from that inventory, including network figures when network data are declared, and rejects missing or extra image cells.

Use a named product mode when the expected outputs must be established independently of the notebook's inventory. For example, `python -m fast_track_eda.notebook_check --hazard-products NB01 --combined C --estate E` derives the required product set from the combined bundle manifest, the notebook's parameters cell, the estate's combined identity receipt, and `OUTLINE.json`. Passing the positional check does not establish that the notebook passes this product check.

## Documentation deployment

MkDocs uses Material and mkdocstrings with Python source lookup under `src`, excludes `planning/` from the documentation tree, and routes Home, Installation, Usage and API pages. The documentation workflow builds strictly on manual dispatch or pushes to `main`, uploads `site`, then deploys through GitHub Pages with deployment-specific permissions. It is separate from the pull-request CI quality jobs; this OpenWiki page is not evidence that the MkDocs site built.

## Related pages

- [Analysis boundaries](../architecture/analysis-boundaries.md)
- [Norfolk case study](../integrations/norfolk-case-study.md)
- [Quickstart](../quickstart.md)
- [Flood hazard](../workflows/flood-hazard.md)
- [Bootstrap uncertainty](../workflows/bootstrap-uncertainty.md)
- [Fast-track bundle preparation](../workflows/fast-track-bundle-preparation.md)
- [Fast-track network hazard](../workflows/fast-track-network-hazard.md)
