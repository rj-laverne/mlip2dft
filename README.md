# mlip2dft

A lightweight, CLI-first Python workflow that bridges foundation Machine Learning Interatomic Potentials (**CHGNet**, **MACE**) with automated first-principles **Quantum ESPRESSO** DFT validation and quantitative benchmarking.

## Pipeline Overview

```text
Host Structure (.cif / POSCAR)
        |
        v
[1] mlip2dft screen      --> Fractional (u, v) grid + molecular orientations
        |                    Supercell commensurability check + overlap guard
        |                    MLIP BFGS relaxation (CHGNet / MACE / EMT)
        |                    Post-relaxation sanity filter (desorption/clash/dissociation)
        |                    Periodic distance-fingerprint deduplication
        v
[2] mlip2dft export-dft  --> Top-N valid unique hits -> Quantum ESPRESSO pw.in decks
        |                    Fail-fast UPF checks + self-cleaning run_all.sh
        v
[3] mlip2dft benchmark   --> Delta-E ranking, force MAE/RMSE, periodic RMSD,
                             wall-clock speedup, Markdown report & 3-panel plot
```

## Installation

```bash
pip install -e .                 # Core package (ASE, NumPy, PyYAML)
pip install -e ".[chgnet]"       # With CHGNet backend
pip install -e ".[dev]"          # With pytest for offline test suite
```

## Quickstart

```bash
# 1. Screen candidate sites (with multi-orientation sampling for molecules)
mlip2dft screen \
  --structure examples/cu111_co/host_cu111.cif \
  --adsorbate CO \
  --model chgnet \
  --grid 4 \
  --orientations upright,flipped,tilted \
  --height 2.2 \
  --fmax 0.03 \
  --energy-tol 0.005 \
  --fix-host \
  --output examples/cu111_co/screen_chgnet

# 2. Export top-N physically valid unique sites to Quantum ESPRESSO
mlip2dft export-dft \
  --results examples/cu111_co/screen_chgnet \
  --engine qe \
  --top-n 5 \
  --config examples/cu111_co/qe_config.template.yaml \
  --output examples/cu111_co/dft_qe

# 3. Run QE (locally or on HPC), then benchmark against MLIP predictions
mlip2dft benchmark \
  --mlip-dir examples/cu111_co/screen_chgnet \
  --dft-dir examples/cu111_co/dft_qe \
  --output examples/cu111_co/benchmark
```

## Verified Local Benchmarks (CHGNet 0.4.2 vs. Quantum ESPRESSO 7.5)

| System | DFT Setup | Unique Sites (Valid / Filtered) | Rank-Order Match | Delta-E MAE (meV) | Force MAE / RMSE (eV/A) | Per-Site Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **2H-MoS2 (3x3) + Li** | PAW-PBE (`45/360 Ry`, `2x2x1`) | 3 / 0 | **100%** (3/3) | **30.09** | **0.0523 / 0.0740** | **519.5x** |
| **Cu(111) (3x3x3) + CO** | USPP-PBE (`40/280 Ry`, `2x2x1`) | 4 / 4 (`desorbed`) | **100%** (4/4) | **70.13** (*9.00* top-3) | **0.0763 / 0.1420** | **207.1x** |

### 1. Monolayer 2H-MoS2 + Li
![MoS2 + Li Benchmark](examples/mos2_li/benchmark/benchmark_plot.png)

### 2. Cu(111) Slab + CO (Multi-Orientation + Sanity Guardrail)
Multi-orientation screening (`upright,flipped,tilted`, 48 candidates) resolved both near-degenerate 3-fold hollows (`site_022`, `site_045`, separated by `1.05 meV` in DFT), the 2-fold bridge (`site_042`), and the 1-fold atop (`site_003`) while automatically flagging and excluding all 4 desorbed O-down states (`min_ads_host_dist_a > 3.5 A`).

![Cu(111) + CO Benchmark](examples/cu111_co/benchmark/benchmark_plot.png)

## Running Offline Tests

All 25 unit and integration tests run offline in ~1 second using ASE EMT and mocked QE frames:

```bash
pytest -v
```

## Scientific Scope, Licensing & Attribution

- **Scientific Disclaimer:** `mlip2dft` is a computational screening and benchmarking utility. Machine-learning interatomic potentials (such as CHGNet and MACE) are approximate surrogates trained on specific reference functionals (e.g., VASP PBE/PBE+U) and may exhibit systematic site-preference or dispersion biases. All screening results should be validated with converged first-principles calculations and/or experimental data before drawing physical conclusions.
- **License & Warranty:** Released under the [MIT License](LICENSE) on an "AS IS" basis without warranty of any kind.
- **Third-Party Compliance:** This repository does not bundle third-party binaries, model weights, or `.UPF` pseudopotentials. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream licenses, non-endorsement disclosures, and required scientific citations.
- **Citing:** Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff). When publishing results produced with `mlip2dft`, cite the underlying MLIP (CHGNet/MACE), ASE, Quantum ESPRESSO, and pseudopotential library alongside this package.
