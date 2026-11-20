---
type: operations
title: Development environment and verification boundaries
description: Scientific environment setup, declared and CI Python versions, actual quality commands, and limits of checked-in verification.
tags: [development, verification, dependencies, ci]
verified:
  - by: openwiki/0.9.0
    at: 2026-11-20T05:16:26.868Z
sources:
  - id: openwiki-source-164e2da859b5277df81c7d94
    resource: repo://.github/workflows/ci.yml
  - id: openwiki-source-d558e38ccd1b08e055e4f3f5
    resource: repo://.github/workflows/docs.yml
  - id: openwiki-source-f317ee207e1653d2033c81a4
    resource: repo://CONTRIBUTING.md
  - id: openwiki-source-790678b0228405d401f13444
    resource: repo://environment.yaml
  - id: openwiki-source-c59fe4336a371ea1052a01dd
    resource: repo://justfile
  - id: openwiki-source-757f2a5291d89612677f740d
    resource: repo://mkdocs.yml
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-5f36bfdc66b513826f851327
    resource: repo://pyrightconfig.json
generated: { by: "omp", at: "2026-11-20T05:16:26.868Z" }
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

## What is actually verified

The checked-in `tests` tree contains `fixtures` and `test_old_code_alignment` directories, but no executable test files were found during this inspection. CI's pytest and coverage steps describe intended automation, not existing regression coverage or a green build. Do not infer successful test collection from a declared pytest marker or coverage threshold.

For future verification, exercise the narrow analysis boundary with representative inputs before trusting a full case-study run: use a small depth grid with valid `event_iloc/x/y` dimensions, a consistent identity mapping CSV, and explicit output/overwrite choices. Then inspect actual variables, coordinates and artifacts rather than file existence alone. External case-study runs additionally need configured weather, flood, mapping and GIS resources; YAML examples do not prove those resources are available. These are recommended verification strategies, not tests executed here.

## Documentation deployment

MkDocs uses Material and mkdocstrings with Python source lookup under `src`, excludes `planning/` from the documentation tree, and routes Home, Installation, Usage and API pages. The documentation workflow builds strictly on manual dispatch or pushes to `main`, uploads `site`, then deploys through GitHub Pages with deployment-specific permissions. It is separate from the pull-request CI quality jobs; this OpenWiki page is not evidence that the MkDocs site built.

## Related pages

- [Analysis boundaries](../architecture/analysis-boundaries.md)
- [Norfolk case study](../integrations/norfolk-case-study.md)
- [Quickstart](../quickstart.md)
