# Changelog

All notable changes to `mlip2dft` are documented in this file.

## [0.3.0] - 2026-12-17

### Added
- **MACE backend with automatic CUDA/CPU selection:** Added `resolve_mace_device()` (`--model mace --device auto` selects CUDA when available and falls back cleanly to CPU) and `--mace-model` selector.
- **Optional DFT-D3 dispersion wrapper:** Added `--dispersion d3` (via `torch-dftd` + ASE `SumCalculator`) for dispersion-corrected screening against QE `vdw_corr: dft-d3`.
- **Automated Adsorption Energy ($E_{\text{ads}}$) references:** Added `--calc-e-ads` to `screen`, automatic `ref_host` and Gamma-only `ref_adsorbate` export in `export-dft`, and $E_{\text{ads}}$ MAE/RMSE parity reporting in `benchmark`.
- **Head-to-head model comparison (`mlip2dft compare`):** Added `compare.py` and CLI subcommand to generate side-by-side Markdown tables, JSON summaries, and 3-panel comparison plots across multiple MLIP benchmark runs.
- **Resumable screening (`--resume`) and SLURM HPC export (`--scheduler slurm`):** Added per-site checkpointing under `.checkpoints/` and SLURM job-array generation (`submit.slurm`).
- **Defective-surface `relax` benchmark generator:** Added `examples/prepare_hard_benchmark.py` to build an S-vacancy 2H-MoS2 (3x3) slab + QE `calculation: relax` + `dft-d3` template for $\text{H}_2\text{O}$ screening.
- **Linting in CI:** Added `ruff check` alongside `pytest -v` across Python 3.10–3.12.

## [0.2.1] - 2026-12-12

### Added & Fixed
- Enforced CUDA GPU validation for CHGNet and added `run_metadata.json` provenance recording.
- Excluded unconverged MLIP candidates from DFT export by default (`--include-unconverged` override).
- Distinguished single-point SCF (`RMSD = N/A (SCF)`) from ionic relaxation (`relax`) in `benchmark`, with `JOB DONE.` verification and Wigner-Seitz `find_mic` periodic RMSD.
- Added slab $+z$ orientation checks, local `.UPF` readability verification, and shell-safe `run_all.sh` generation.
- Replaced vanishing zero-height energy bars with paired marker-stem ranking plots and expanded offline tests to 57 passing cases.
- Added GitHub Actions CI, `CITATION.cff`, `THIRD_PARTY_NOTICES.md`, and transparent experimental development status disclosures.

## [0.2.0] - 2026-12-10

### Added
- Multi-orientation molecular adsorption sampling (`upright`, `flipped`, `tilted`, `flat`, `all`).
- Post-relaxation geometry sanity filter (`desorbed`, `clashed`, `dissociated`, `collapsed`).
- Supercell grid commensurability warning and Cu(111) + CO reference benchmark.
