# MLIP vs. DFT Benchmark Summary

- **Sites benchmarked:** 3
- **DFT calculation mode:** Single-point SCF (fixed MLIP geometries; energies & forces evaluated at identical coordinates)
- **MLIP backend:** CHGNet (CUDA GPU)
- **Ground-state site match:** Yes (MLIP: `site_004`, DFT: `site_004`)
- **Exact full rank-order match:** Yes
- **Relative energy ($\Delta E$) MAE:** 30.09 meV (0.0301 eV)
- **Force MAE / RMSE (on MLIP geometries):** 0.0523 / 0.0740 eV/Å
- **Mean structural RMSD:** N/A (single-point SCF; atomic positions fixed)
- **Per-site wall-clock speedup (local hardware):** 519.5x

| Site | Mode | MLIP ΔE (eV) | DFT ΔE (eV) | Error (meV) | Force MAE (eV/Å) | RMSD (Å) | MLIP (s) | DFT (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `site_004` | `scf` | 0.0000 | 0.0000 | +0.0 | 0.0385 | N/A (SCF) | 0.64 | 345.9 |
| `site_010` | `scf` | 0.1378 | 0.2243 | -86.5 | 0.0589 | N/A (SCF) | 0.67 | 254.2 |
| `site_003` | `scf` | 0.3966 | 0.3928 | +3.8 | 0.0595 | N/A (SCF) | 0.38 | 276.9 |
