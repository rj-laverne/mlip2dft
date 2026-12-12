# MLIP vs. DFT Benchmark Summary

- **Sites benchmarked:** 4
- **Ground-state site match:** Yes (MLIP: `site_022`, DFT: `site_022`)
- **Exact full rank-order match:** Yes
- **Relative energy ($\Delta E$) MAE:** 70.13 meV (0.0701 eV)
- **Force MAE / RMSE:** 0.0607 / 0.1257 eV/Å
- **Mean structural RMSD:** 0.0000 Å
- **Per-site wall-clock speedup:** 196.2x

| Site | MLIP ΔE (eV) | DFT ΔE (eV) | Error (meV) | Force MAE (eV/Å) | RMSD (Å) | MLIP (s) | DFT (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `site_022` | 0.0000 | 0.0000 | +0.0 | 0.0658 | 0.0000 | 2.14 | 245.1 |
| `site_045` | 0.0106 | 0.0010 | +9.5 | 0.0590 | 0.0000 | 0.64 | 177.9 |
| `site_042` | 0.1245 | 0.1071 | +17.5 | 0.0677 | 0.0000 | 0.96 | 218.1 |
| `site_003` | 0.4783 | 0.2248 | +253.5 | 0.0505 | 0.0000 | 0.43 | 176.9 |
