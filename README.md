# mlip2dft

[![CI](https://github.com/rj-laverne/mlip2dft/actions/workflows/ci.yml/badge.svg)](https://github.com/rj-laverne/mlip2dft/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/Development_status-Experimental_%2F_Active_development-amber)
![License](https://img.shields.io/badge/License-MIT-blue)

**Development status:** Experimental / Active development (`v0.3.0`). `mlip2dft` is an evolving research-software workflow under active testing and benchmark expansion; it should not yet be treated as a fully validated or production-ready package.

A lightweight, reproducible, command-line workflow bridging foundation Machine Learning Interatomic Potentials (**CHGNet** on CUDA GPU, **MACE** on automatic CUDA/CPU, with optional **DFT-D3** dispersion) with automated **Quantum ESPRESSO** DFT validation, adsorption energy ($E_{\text{ads}}$) parity, and head-to-head model comparison.

> **Backends:** `chgnet` requires a CUDA GPU (`--device cuda`); `mace` selects CUDA automatically when available and falls back to CPU (`--device auto`); ASE `emt` is retained strictly for fast offline unit testing and CI without GPU hardware.

## Pipeline Overview

```text
Host Slab Structure (.cif / POSCAR, +z surface normal)
        |
        v
[1] mlip2dft screen      --> Slab +z check + fractional (u, v) grid + orientations
        |                    CHGNet (GPU) / MACE (auto GPU/CPU) + optional --dispersion d3
        |                    Optional --calc-e-ads reference states + --resume checkpoints
        |                    Post-relaxation sanity filter + periodic deduplication
        v
[2] mlip2dft export-dft  --> Top-N converged & physically valid hits -> QE pw.in decks
        |                    Optional ref_host & Gamma-only ref_adsorbate decks
        |                    Local UPF check + safe run_all.sh / SLURM submit.slurm
        v
[3] mlip2dft benchmark   --> QE JOB DONE verification, Delta-E & E_ads parity,
        |                    force parity, SCF vs. relax RMSD, 3-panel plot
        v
[4] mlip2dft compare     --> Side-by-side multi-MLIP comparison (e.g., CHGNet vs. MACE)
```

## Installation

```bash
pip install -e .                        # Core package (ASE, NumPy, PyYAML)
pip install -e ".[chgnet,plot]"         # CHGNet (CUDA GPU) + Matplotlib plotting
pip install -e ".[mace,d3,plot]"        # MACE (auto GPU/CPU) + DFT-D3 + plotting
pip install -e ".[plot,dev]"            # Offline test suite (pytest + ruff + Matplotlib)
```

## Quickstart

```bash
# 1. Screen candidate sites (with optional E_ads references, D3 dispersion, and resume)
mlip2dft screen \
  --structure examples/cu111_co/host_cu111.cif \
  --adsorbate CO \
  --model chgnet \
  --device cuda \
  --grid 4 \
  --orientations upright,flipped,tilted \
  --height 2.2 \
  --fmax 0.03 \
  --energy-tol 0.005 \
  --fix-host \
  --calc-e-ads \
  --resume \
  --output examples/cu111_co/screen_chgnet

# 2. Export top-N converged, physically valid unique sites (+ local or SLURM runner)
mlip2dft export-dft \
  --results examples/cu111_co/screen_chgnet \
  --engine qe \
  --top-n 5 \
  --config examples/cu111_co/qe_config.template.yaml \
  --scheduler local \
  --output examples/cu111_co/dft_qe

# 3. Run QE (locally or via sbatch submit.slurm), then benchmark against DFT
mlip2dft benchmark \
  --mlip-dir examples/cu111_co/screen_chgnet \
  --dft-dir examples/cu111_co/dft_qe \
  --output examples/cu111_co/benchmark

# 4. Compare multiple MLIP benchmark runs side by side
mlip2dft compare \
  --benchmarks CHGNet=path/to/bench_chgnet MACE=path/to/bench_mace \
  --output path/to/comparison
```

### Preparing a Lower-Symmetry Ionic-Relax Benchmark
To test ionic `relax` RMSD, $E_{\text{ads}}$, and dispersion on a lower-symmetry defective surface (S-vacancy 2H-MoS2 + $\text{H}_2\text{O}$):

```bash
python examples/prepare_hard_benchmark.py --output examples/mos2_sv_h2o
```

## Initial Reference Benchmarks (CHGNet on CUDA GPU vs. Quantum ESPRESSO 7.5)

The benchmarks below are **preliminary reference case studies** comparing CHGNet (v0.3.0 checkpoint on a local NVIDIA GTX 1660 Super GPU) against single-point Quantum ESPRESSO 7.5 SCF calculations on the exact CHGNet-relaxed geometries (`calculation = 'scf'`).

- **Scope of Reported Agreement:** The reported 100% rank-order agreement (3/3 on 2H-MoS2 + Li and 4/4 on Cu(111) + CO) applies **only to these specific benchmark structures and settings**; it does not establish general ranking accuracy across arbitrary surfaces, adsorbates, or coverage regimes.
- **SCF vs. Structural RMSD:** Because atomic positions are fixed in single-point SCF, structural RMSD is reported as `N/A (SCF)`, while relative energies ($\Delta E$) and DFT forces evaluate CHGNet's energy ordering and residual forces on the relaxed MLIP coordinates.
- **Timing:** Speedups reflect local single-workstation hardware (GPU vs. CPU `pw.x`) and are not general performance guarantees.

| System | DFT Setup (Single-Point SCF) | Unique Sites (Valid / Filtered) | Rank-Order Match (This Case) | Delta-E MAE (meV) | Force MAE / RMSE (eV/A) | Structural RMSD | Local Per-Site Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2H-MoS2 (3x3) + Li** | PAW-PBE (`45/360 Ry`, `2x2x1`) | 3 / 0 | 3/3 (100%) | **30.09** | **0.0523 / 0.0740** | `N/A (SCF)` | **519.5x** |
| **Cu(111) (3x3x3) + CO** | USPP-PBE (`40/280 Ry`, `2x2x1`) | 4 / 4 (`desorbed`) | 4/4 (100%) | **70.13** (*9.00* top-3) | **0.0607 / 0.1257** | `N/A (SCF)` | **196.2x** |

### 1. Monolayer 2H-MoS2 + Li (3 Unique Sites)
![MoS2 + Li Benchmark](examples/mos2_li/benchmark/benchmark_plot.png)

### 2. Cu(111) Slab + CO (4 Unique Valid Sites; Multi-Orientation + Sanity Guardrail)
Multi-orientation screening (`upright,flipped,tilted`, 48 candidates) resolved both near-degenerate 3-fold hollows (`site_022`, `site_045`, separated by `1.05 meV` in DFT), the 2-fold bridge (`site_042`), and the 1-fold atop (`site_003`) while automatically flagging and excluding all 4 desorbed O-down states (`min_ads_host_dist_a > 3.5 A`).

![Cu(111) + CO Benchmark](examples/cu111_co/benchmark/benchmark_plot.png)

## Running Offline Tests & Lint Checks

The automated unit and integration test suite runs offline without GPU hardware using ASE EMT and mocked Quantum ESPRESSO outputs:

```bash
ruff check src tests
pytest -v
```

## Domain of Applicability & Limitations

- **Development Maturity:** `mlip2dft` is under active experimental development (`v0.3.0`); interfaces, defaults, and benchmark coverage continue to expand.
- **Bulk Training Domain:** Foundation MLIPs such as CHGNet and MACE-MP are trained primarily on bulk inorganic crystal trajectories (MPTrj, VASP PBE/PBE+U). Surface coordination, adsorbate-induced reconstruction, charge transfer, and weak van der Waals dispersion can lie outside their training distribution; validate shortlisted candidates with converged DFT.
- **Small Reference Sample:** The two bundled examples (3 and 4 unique sites) verify workflow execution on those specific systems and are not a statistical guarantee of general adsorption accuracy across arbitrary chemistries.
- **SCF vs. Ionic Relaxation:** Single-point SCF benchmarks verify energy ordering and residual DFT forces on MLIP geometries without relaxing ionic coordinates (`RMSD = N/A (SCF)`). To measure geometric deviation, set `calculation: relax` in your Quantum ESPRESSO YAML configuration.
- **Slab Convention:** Surface site generation expects 3D slab cells with lattice vectors **a** and **b** in the *xy*-plane and **c** orthogonal along +*z*.

## Licensing & Attribution

- **License & Warranty:** Released under the [MIT License](LICENSE) on an "AS IS" basis without warranty of any kind.
- **Third-Party Compliance:** This repository does not bundle third-party binaries, model weights, or `.UPF` pseudopotentials. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream licenses, non-endorsement disclosures, and required scientific citations.
- **Citing:** Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff). When publishing results produced with `mlip2dft`, cite the underlying MLIP (CHGNet/MACE), ASE, Quantum ESPRESSO, and your pseudopotential library alongside this package.

## Cross-Model Single-Point Benchmark (v0.3.0)

Fixed-geometry single-point comparison on the existing plain-PBE Quantum ESPRESSO `pw.out` structures (`MoS2_Li` and `Cu111_CO`):

![Cross-Model Benchmark](docs/assets/cross_model_benchmark.png)

| System (QE: plain PBE, no D3) | Model | GS Match | $\Delta E$ MAE (meV) | Force MAE (eV/Å) | Force RMSE (eV/Å) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`MoS2_Li`** (3 sites) | **CHGNet (bare)** | **Yes** | **30.09** | 0.0523 | **0.0740** |
| **`MoS2_Li`** (3 sites) | MACE-MP-0 (bare) | No | 99.40 | **0.0473** | 0.0751 |
| **`MoS2_Li`** (3 sites) | MACE-MP-0 + D3(BJ)\* | No | 116.25 | 0.0477 | 0.0767 |
| **`Cu111_CO`** (4 sites) | **CHGNet (bare)** | **Yes** | 70.13 | **0.0607** | 0.1257 |
| **`Cu111_CO`** (4 sites) | MACE-MP-0 (bare) | No† | **35.97** | 0.0615 | 0.1136 |
| **`Cu111_CO`** (4 sites) | MACE-MP-0 + D3(BJ)\* | No† | 42.71 | **0.0607** | **0.1121** |

*\*Dispersion-mismatch ablation: D3(BJ) applied on the MLIP side against plain-PBE QE (no `vdw_corr`), illustrating why functional/dispersion parity matters.*  
*†`rank_01_site_022` and `rank_02_site_045` are degenerate to `1.0 meV` in QE (`0.0000` vs. `0.0010 eV`); MACE-MP-0 flips them by `17.4 meV`.*
