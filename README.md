# mlip2dft

[![CI](https://github.com/rj-laverne/mlip2dft/actions/workflows/ci.yml/badge.svg)](https://github.com/rj-laverne/mlip2dft/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/Development_status-Experimental_%2F_Active_development-amber)
![License](https://img.shields.io/badge/License-MIT-blue)

**Development status:** Experimental / Active development (`v0.2.1`). `mlip2dft` is an evolving research-software workflow under active testing and benchmark expansion; it should not yet be treated as a fully validated or production-ready package.

A lightweight, reproducible, command-line workflow for **CHGNet-assisted adsorption screening (CUDA GPU)**, automated **Quantum ESPRESSO** validation, and quantitative assessment of MLIP transferability.

> **Scope:** `mlip2dft` targets **CHGNet running on a CUDA GPU** paired with **Quantum ESPRESSO (`pw.x`)**. ASE's `EMT` calculator is retained strictly for fast offline unit testing and CI without GPU hardware.

## Pipeline Overview

```text
Host Slab Structure (.cif / POSCAR, +z surface normal)
        |
        v
[1] mlip2dft screen      --> Slab +z orientation check + fractional (u, v) grid
        |                    Multi-orientation molecular sampling + overlap guard
        |                    Supercell commensurability warning
        |                    CHGNet (CUDA GPU) BFGS relaxation + run_metadata.json
        |                    Post-relaxation sanity filter (desorption/clash/dissociation)
        |                    Periodic distance-fingerprint deduplication
        v
[2] mlip2dft export-dft  --> Top-N converged & physically valid unique hits -> QE pw.in
        |                    UPF mapping + local readability check + safe run_all.sh
        v
[3] mlip2dft benchmark   --> QE JOB DONE verification, Delta-E ranking, force parity
                             on MLIP geometries, SCF vs. relax RMSD handling,
                             hardware-local timing, Markdown report & 3-panel plot
```

## Installation

```bash
pip install -e .                   # Core package (ASE, NumPy, PyYAML)
pip install -e ".[chgnet,plot]"    # CHGNet (CUDA GPU) + Matplotlib plotting
pip install -e ".[plot,dev]"       # Offline test suite (pytest + Matplotlib)
```

## Quickstart

```bash
# 1. Screen candidate sites on a CUDA GPU with CHGNet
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
  --output examples/cu111_co/screen_chgnet

# 2. Export top-N converged, physically valid unique sites to Quantum ESPRESSO
mlip2dft export-dft \
  --results examples/cu111_co/screen_chgnet \
  --engine qe \
  --top-n 5 \
  --config examples/cu111_co/qe_config.template.yaml \
  --output examples/cu111_co/dft_qe

# 3. Run QE (locally or on HPC), then benchmark against CHGNet predictions
mlip2dft benchmark \
  --mlip-dir examples/cu111_co/screen_chgnet \
  --dft-dir examples/cu111_co/dft_qe \
  --output examples/cu111_co/benchmark
```

## Initial Reference Benchmarks (CHGNet on CUDA GPU vs. Quantum ESPRESSO 7.5)

The benchmarks below are **initial verification case studies** comparing CHGNet (v0.3.0 checkpoint on a local NVIDIA GTX 1660 Super GPU) against single-point Quantum ESPRESSO 7.5 SCF calculations on the exact CHGNet-relaxed geometries (`calculation = 'scf'`). Because atomic positions are fixed in single-point SCF, structural RMSD is reported as `N/A (SCF)`, while relative energies ($\Delta E$) and DFT forces directly evaluate CHGNet's ranking fidelity and proximity to the DFT minimum. Speedups reflect local single-workstation hardware (GPU vs. CPU `pw.x`) and are not general performance guarantees.


- **Scope of Reported Agreement:** The reported 100% rank-order agreement (3/3 on 2H-MoS2 + Li and 4/4 on Cu(111) + CO) applies **only to these specific benchmark structures and settings**; it does not establish general ranking accuracy across arbitrary surfaces, adsorbates, or coverage regimes.

| System | DFT Setup (Single-Point SCF) | Unique Sites (Valid / Filtered) | Rank-Order Match (This Case) | Delta-E MAE (meV) | Force MAE / RMSE (eV/A) | Structural RMSD | Local Per-Site Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2H-MoS2 (3x3) + Li** | PAW-PBE (`45/360 Ry`, `2x2x1`) | 3 / 0 | 3/3 (100%) | **30.09** | **0.0523 / 0.0740** | `N/A (SCF)` | **519.5x** |
| **Cu(111) (3x3x3) + CO** | USPP-PBE (`40/280 Ry`, `2x2x1`) | 4 / 4 (`desorbed`) | 4/4 (100%) | **70.13** (*9.00* top-3) | **0.0607 / 0.1257** | `N/A (SCF)` | **196.2x** |

### 1. Monolayer 2H-MoS2 + Li (3 Unique Sites)
![MoS2 + Li Benchmark](examples/mos2_li/benchmark/benchmark_plot.png)

### 2. Cu(111) Slab + CO (4 Unique Valid Sites; Multi-Orientation + Sanity Guardrail)
Multi-orientation screening (`upright,flipped,tilted`, 48 candidates) resolved both near-degenerate 3-fold hollows (`site_022`, `site_045`, separated by `1.05 meV` in DFT), the 2-fold bridge (`site_042`), and the 1-fold atop (`site_003`) while automatically flagging and excluding all 4 desorbed O-down states (`min_ads_host_dist_a > 3.5 A`).

![Cu(111) + CO Benchmark](examples/cu111_co/benchmark/benchmark_plot.png)

## Running Offline Tests

The automated unit and integration test suite runs offline without GPU hardware using ASE EMT and mocked Quantum ESPRESSO outputs:

```bash
pytest -v
```

## Domain of Applicability & Limitations

- **Bulk Training Domain:** CHGNet is trained primarily on bulk inorganic crystal trajectories (MPTrj, VASP PBE/PBE+U). Surface coordination, adsorbate-induced reconstruction, charge transfer, and weak van der Waals dispersion can lie outside its training distribution; always validate shortlisted candidates with converged DFT.
- **Sample Size:** The two bundled examples (3 and 4 unique sites) demonstrate end-to-end workflow verification and are not a statistical guarantee of general adsorption accuracy across arbitrary chemistries.
- **SCF vs. Ionic Relaxation:** Single-point SCF benchmarks verify energy ordering and residual DFT forces on CHGNet geometries without relaxing ionic coordinates (`RMSD = N/A (SCF)`). To measure geometric deviation, set `calculation: relax` in your Quantum ESPRESSO YAML configuration.
- **Slab Convention:** Surface site generation expects 3D slab cells with lattice vectors **a** and **b** in the *xy*-plane and **c** orthogonal along +*z*.

## Licensing & Attribution

- **License & Warranty:** Released under the [MIT License](LICENSE) on an "AS IS" basis without warranty of any kind.
- **Third-Party Compliance:** This repository does not bundle third-party binaries, model weights, or `.UPF` pseudopotentials. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream licenses, non-endorsement disclosures, and required scientific citations.
- **Citing:** Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff). When publishing results produced with `mlip2dft`, cite CHGNet, ASE, Quantum ESPRESSO, and your pseudopotential library alongside this package.
