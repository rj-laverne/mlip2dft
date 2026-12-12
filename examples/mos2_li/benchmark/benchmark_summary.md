# MLIP vs. DFT Benchmark Summary

- **Sites benchmarked:** 3
- **Ground-state site match:** Yes (MLIP: `site_004`, DFT: `site_004`)
- **Exact full rank-order match:** Yes
- **Relative energy ($\Delta E$) MAE:** 30.09 meV (0.0301 eV)
- **Force MAE / RMSE:** 0.0523 / 0.0740 eV/Å
- **Mean structural RMSD:** 0.0000 Å
- **Per-site wall-clock speedup:** 519.5x

| Site | MLIP ΔE (eV) | DFT ΔE (eV) | Error (meV) | Force MAE (eV/Å) | RMSD (Å) | MLIP (s) | DFT (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `site_004` | 0.0000 | 0.0000 | +0.0 | 0.0385 | 0.0000 | 0.64 | 345.9 |
| `site_010` | 0.1378 | 0.2243 | -86.5 | 0.0589 | 0.0000 | 0.67 | 254.2 |
| `site_003` | 0.3966 | 0.3928 | +3.8 | 0.0595 | 0.0000 | 0.38 | 276.9 |
