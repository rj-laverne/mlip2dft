"""Automated DFT input deck and runner generation (Quantum ESPRESSO)."""

from __future__ import annotations

import csv
import os
import stat
from pathlib import Path
from typing import Any

import yaml
from ase import Atoms
from ase.io import read, write


def load_dft_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file for DFT export."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"DFT config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    if "pseudopotentials" not in cfg or not isinstance(cfg["pseudopotentials"], dict):
        raise ValueError("DFT config must define a 'pseudopotentials' mapping.")

    return cfg


def validate_pseudopotentials(atoms: Atoms, pseudopotentials: dict[str, str]) -> None:
    """Ensure every chemical species in the structure has a configured pseudopotential."""
    elements = sorted(set(atoms.get_chemical_symbols()))
    missing = [el for el in elements if el not in pseudopotentials]
    if missing:
        raise ValueError(
            f"Missing pseudopotential entries in config for elements: {', '.join(missing)}"
        )


def build_qe_input_data(cfg: dict[str, Any], prefix: str) -> dict[str, dict[str, Any]]:
    """Construct nested Quantum ESPRESSO namelists from YAML config."""
    calculation = cfg.get("calculation", "scf")
    control: dict[str, Any] = {
        "calculation": calculation,
        "prefix": prefix,
        "outdir": "./outdir",
        "pseudo_dir": str(cfg.get("pseudo_dir", "./pseudos")),
        "tprnfor": True,
        "tstress": bool(cfg.get("tstress", False)),
        "disk_io": cfg.get("disk_io", "low"),
        "forc_conv_thr": float(cfg.get("forc_conv_thr", 1.0e-3)),
        "etot_conv_thr": float(cfg.get("etot_conv_thr", 1.0e-4)),
    }

    system: dict[str, Any] = {
        "ecutwfc": float(cfg.get("ecutwfc", 50.0)),
        "ecutrho": float(cfg.get("ecutrho", 400.0)),
        "occupations": cfg.get("occupations", "smearing"),
        "smearing": cfg.get("smearing", "mv"),
        "degauss": float(cfg.get("degauss", 0.01)),
    }
    if "nspin" in cfg:
        system["nspin"] = int(cfg["nspin"])
    if "vdw_corr" in cfg and cfg["vdw_corr"]:
        system["vdw_corr"] = str(cfg["vdw_corr"])

    electrons: dict[str, Any] = {
        "conv_thr": float(cfg.get("conv_thr", 1.0e-6)),
        "mixing_beta": float(cfg.get("mixing_beta", 0.4)),
        "electron_maxstep": int(cfg.get("electron_maxstep", 150)),
    }
    if "diago_david_ndim" in cfg:
        electrons["diago_david_ndim"] = int(cfg["diago_david_ndim"])
    if "diagonalization" in cfg:
        electrons["diagonalization"] = str(cfg["diagonalization"])

    input_data: dict[str, dict[str, Any]] = {
        "control": control,
        "system": system,
        "electrons": electrons,
    }
    if calculation in ("relax", "vc-relax"):
        input_data["ions"] = {
            "ion_dynamics": cfg.get("ion_dynamics", "bfgs"),
        }

    return input_data


def _write_runner_script(out_dir: Path, job_dirs: list[str], default_cmd: str) -> Path:
    """Write a portable Bash script that runs all QE jobs, times them, and cleans outdir."""
    script_path = out_dir / "run_all.sh"
    dirs_str = " ".join(f'"{d}"' for d in job_dirs)

    script_body = f"""#!/usr/bin/env bash
set -euo pipefail

# Override command for MPI or HPC clusters, e.g.:
#   QE_CMD="mpirun -np 4 pw.x" ./run_all.sh
QE_CMD="${{QE_CMD:-{default_cmd}}}"
JOBS=({dirs_str})

for job in "${{JOBS[@]}}"; do
    echo "========================================"
    echo "[mlip2dft] Running QE job: $job"
    echo "========================================"
    (
        cd "$job"
        mkdir -p outdir
        t_start=$(python3 -c "import time; print(f'{{time.perf_counter():.6f}}')")
        $QE_CMD -in pw.in > pw.out 2>&1
        t_end=$(python3 -c "import time; print(f'{{time.perf_counter():.6f}}')")
        python3 - "$job" "$t_start" "$t_end" <<'PY'
import json, sys
job, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
elapsed = t1 - t0
with open("timing.json", "w", encoding="utf-8") as fh:
    json.dump({{"job": job, "wall_time_s": round(elapsed, 3)}}, fh, indent=2)
print(f"[mlip2dft] Finished {{job}} in {{elapsed:.2f}} s")
PY
        rm -rf outdir
    )
done

echo "[mlip2dft] All QE jobs completed."
"""
    script_path.write_text(script_body, encoding="utf-8")
    current_mode = os.stat(script_path).st_mode
    os.chmod(script_path, current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script_path


def export_qe_inputs(
    screen_dir: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    top_n: int = 5,
    include_invalid: bool = False,
) -> list[Path]:
    """Export top-N valid unique MLIP structures to Quantum ESPRESSO input directories."""
    screen_path = Path(screen_dir)
    unique_csv = screen_path / "candidates_unique.csv"
    struct_dir = screen_path / "structures"

    if not unique_csv.is_file():
        raise FileNotFoundError(f"Expected {unique_csv}. Run `mlip2dft screen` first.")

    cfg = load_dft_config(config_path)
    pseudos: dict[str, str] = cfg["pseudopotentials"]
    kpts = tuple(int(k) for k in cfg.get("kpts", [3, 3, 1]))
    default_cmd = str(cfg.get("qe_cmd", "pw.x"))

    with unique_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        raise ValueError(f"No unique candidates found in {unique_csv}.")

    if include_invalid:
        eligible = rows
    else:
        eligible = [
            r for r in rows
            if r.get("sanity_valid", "True").strip().lower() != "false"
        ]

    if not eligible:
        raise ValueError(
            f"No physically valid unique candidates found in {unique_csv}. "
            "Pass --include-invalid to export flagged structures anyway."
        )

    selected = eligible[:top_n]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written_inputs: list[Path] = []
    job_dirs: list[str] = []

    for row in selected:
        rank = int(row["rank"])
        site_id = row["site_id"]
        job_name = f"rank_{rank:02d}_{site_id}"
        extxyz_path = struct_dir / f"{job_name}.extxyz"

        if not extxyz_path.is_file():
            raise FileNotFoundError(f"Missing structure file: {extxyz_path}")

        atoms = read(extxyz_path)
        validate_pseudopotentials(atoms, pseudos)

        job_dir = out_path / job_name
        job_dir.mkdir(parents=True, exist_ok=True)

        input_data = build_qe_input_data(cfg, prefix=site_id)
        pw_in = job_dir / "pw.in"
        write(
            pw_in,
            atoms,
            format="espresso-in",
            input_data=input_data,
            pseudopotentials=pseudos,
            kpts=kpts,
        )
        written_inputs.append(pw_in)
        job_dirs.append(job_name)

    _write_runner_script(out_path, job_dirs, default_cmd=default_cmd)
    return written_inputs
