# MLIP vs. DFT Benchmark Summary

- **Sites benchmarked:** 4
- **DFT calculation mode:** Single-point SCF (fixed MLIP geometries; energies & forces evaluated at identical coordinates)
- **MLIP backend:** CHGNet (CUDA GPU)
- **Ground-state site match:** Yes (MLIP: `site_022`, DFT: `site_022`)
- **Exact full rank-order match:** Yes
- **Relative energy ($\Delta E$) MAE:** 70.13 meV (0.0701 eV)
- **Force MAE / RMSE (on MLIP geometries):** 0.0607 / 0.1257 eV/Å
- **Mean structural RMSD:** N/A (single-point SCF; atomic positions fixed)
- **Per-site wall-clock speedup (local hardware):** 196.2x

| Site | Mode | MLIP ΔE (eV) | DFT ΔE (eV) | Error (meV) | Force MAE (eV/Å) | RMSD (Å) | MLIP (s) | DFT (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `site_022` | `scf` | 0.0000 | 0.0000 | +0.0 | 0.0658 | N/A (SCF) | 2.14 | 245.1 |
| `site_045` | `scf` | 0.0106 | 0.0010 | +9.5 | 0.0590 | N/A (SCF) | 0.64 | 177.9 |
| `site_042` | `scf` | 0.1245 | 0.1071 | +17.5 | 0.0677 | N/A (SCF) | 0.96 | 218.1 |
| `site_003` | `scf` | 0.4783 | 0.2248 | +253.5 | 0.0505 | N/A (SCF) | 0.43 | 176.9 |
