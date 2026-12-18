"""Automated DFT input deck and runner generation (Quantum ESPRESSO + SLURM)."""

from __future__ import annotations

import csv
import os
import re
import shlex
import stat
import warnings
from pathlib import Path
from typing import Any

import yaml
from ase import Atoms
from ase.io import read, write

_SAFE_JOB_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_UNSAFE_SHELL_CHARS = re.compile(r"[;&|`$><\n\r]")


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


def validate_pseudopotentials(
    atoms: Atoms,
    pseudopotentials: dict[str, str],
    *,
    pseudo_dir: str | Path | None = None,
    check_files: bool = True,
    strict_files: bool = False,
) -> list[str]:
    """Ensure every species has a configured UPF and verify local UPF readability."""
    elements = sorted(set(atoms.get_chemical_symbols()))
    missing = [el for el in elements if el not in pseudopotentials]
    if missing:
        raise ValueError(
            f"Missing pseudopotential entries in config for elements: {', '.join(missing)}"
        )

    notes: list[str] = []
    if pseudo_dir is not None and check_files:
        pdir = Path(str(pseudo_dir)).expanduser()
        if pdir.is_dir():
            for el in elements:
                upf_path = pdir / str(pseudopotentials[el])
                if not upf_path.is_file() or not os.access(upf_path, os.R_OK):
                    raise FileNotFoundError(
                        f"Pseudopotential file for element '{el}' not found or unreadable: {upf_path}"
                    )
        else:
            msg = (
                f"Configured pseudo_dir '{pdir}' does not exist locally; "
                "skipping on-disk .UPF verification (pass --strict-upf to enforce)."
            )
            if strict_files:
                raise FileNotFoundError(msg)
            notes.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    return notes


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
    if "dftd3_version" in cfg and cfg["dftd3_version"] is not None:
        system["dftd3_version"] = int(cfg["dftd3_version"])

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


def _validate_shell_inputs(job_dirs: list[str], default_cmd: str) -> str:
    """Validate job directory names and qe_cmd before generating a shell runner."""
    for name in job_dirs:
        if not _SAFE_JOB_RE.fullmatch(name):
            raise ValueError(f"Unsafe job directory identifier: '{name}'")

    cmd = default_cmd.strip()
    if not cmd or _UNSAFE_SHELL_CHARS.search(cmd):
        raise ValueError(
            f"Unsafe or empty qe_cmd '{default_cmd}'. "
            "Avoid shell control characters (;, &, |, `, $, >, <)."
        )
    tokens = shlex.split(cmd)
    if not tokens:
        raise ValueError("qe_cmd must contain at least an executable name.")
    return " ".join(tokens)


def _write_runner_script(out_dir: Path, job_dirs: list[str], default_cmd: str) -> Path:
    """Write a safe, portable Bash script that runs QE jobs, verifies completion, and cleans outdir."""
    clean_cmd = _validate_shell_inputs(job_dirs, default_cmd)
    script_path = out_dir / "run_all.sh"
    dirs_str = " ".join(shlex.quote(d) for d in job_dirs)
    quoted_default_cmd = shlex.quote(clean_cmd)

    script_body = f"""#!/usr/bin/env bash
set -euo pipefail

# Override command for MPI or HPC clusters, e.g.:
#   QE_CMD="mpirun -np 4 pw.x" ./run_all.sh
DEFAULT_QE_CMD={quoted_default_cmd}
QE_CMD="${{QE_CMD:-$DEFAULT_QE_CMD}}"
read -r -a QE_ARR <<< "$QE_CMD"
JOBS=({dirs_str})

for job in "${{JOBS[@]}}"; do
    echo "========================================"
    echo "[mlip2dft] Running QE job: $job"
    echo "========================================"
    (
        cd "$job"
        mkdir -p outdir
        t_start=$(python3 -c "import time; print(f'{{time.perf_counter():.6f}}')")
        "${{QE_ARR[@]}}" -in pw.in > pw.out 2>&1
        t_end=$(python3 -c "import time; print(f'{{time.perf_counter():.6f}}')")
        if ! grep -q "JOB DONE\\." pw.out; then
            echo "[mlip2dft] ERROR: Quantum ESPRESSO did not reach 'JOB DONE.' in $job/pw.out" >&2
            exit 1
        fi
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


def _write_slurm_script(
    out_dir: Path,
    job_dirs: list[str],
    default_cmd: str,
    slurm_config: dict[str, Any] | None = None,
) -> Path:
    """Write a SLURM job-array submission script (submit.slurm) for HPC execution."""
    clean_cmd = _validate_shell_inputs(job_dirs, default_cmd)
    cfg = slurm_config or {}
    job_name = str(cfg.get("job_name", "mlip2dft_qe")).strip()
    partition = str(cfg.get("partition", "standard")).strip()
    walltime = str(cfg.get("time", "04:00:00")).strip()
    ntasks = int(cfg.get("ntasks", 8))
    mem = str(cfg.get("mem", "16G")).strip()

    for field_name, val in [
        ("job_name", job_name),
        ("partition", partition),
        ("time", walltime),
        ("mem", mem),
    ]:
        if not val or _UNSAFE_SHELL_CHARS.search(val) or " " in val:
            raise ValueError(f"Unsafe SLURM parameter {field_name}='{val}'.")

    script_path = out_dir / "submit.slurm"
    dirs_str = " ".join(shlex.quote(d) for d in job_dirs)
    quoted_default_cmd = shlex.quote(clean_cmd)
    max_idx = max(len(job_dirs) - 1, 0)

    script_body = f"""#!/usr/bin/env bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --time={walltime}
#SBATCH --ntasks={ntasks}
#SBATCH --mem={mem}
#SBATCH --array=0-{max_idx}
#SBATCH --output=slurm_%A_%a.out

set -euo pipefail

# Load your cluster's Quantum ESPRESSO module if needed, e.g.:
#   module load quantum-espresso
DEFAULT_QE_CMD={quoted_default_cmd}
QE_CMD="${{QE_CMD:-$DEFAULT_QE_CMD}}"
read -r -a QE_ARR <<< "$QE_CMD"
JOBS=({dirs_str})

job="${{JOBS[$SLURM_ARRAY_TASK_ID]}}"
echo "[mlip2dft] SLURM task $SLURM_ARRAY_TASK_ID running QE job: $job"

cd "$job"
mkdir -p outdir
t_start=$(python3 -c "import time; print(f'{{time.perf_counter():.6f}}')")
"${{QE_ARR[@]}}" -in pw.in > pw.out 2>&1
t_end=$(python3 -c "import time; print(f'{{time.perf_counter():.6f}}')")

if ! grep -q "JOB DONE\\." pw.out; then
    echo "[mlip2dft] ERROR: Quantum ESPRESSO did not reach 'JOB DONE.' in $job/pw.out" >&2
    exit 1
fi

python3 - "$job" "$t_start" "$t_end" <<'PY'
import json, sys
job, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
elapsed = t1 - t0
with open("timing.json", "w", encoding="utf-8") as fh:
    json.dump({{"job": job, "wall_time_s": round(elapsed, 3)}}, fh, indent=2)
print(f"[mlip2dft] Finished {{job}} in {{elapsed:.2f}} s")
PY
rm -rf outdir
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
    include_unconverged: bool = False,
    strict_upf: bool = False,
    include_references: bool = True,
    scheduler: str = "local",
    slurm_config: dict[str, Any] | None = None,
) -> list[Path]:
    """Export top-N converged, physically valid unique structures to Quantum ESPRESSO."""
    sched = scheduler.strip().lower()
    if sched not in ("local", "slurm"):
        raise ValueError(f"Unsupported scheduler '{scheduler}'. Use 'local' or 'slurm'.")

    screen_path = Path(screen_dir)
    unique_csv = screen_path / "candidates_unique.csv"
    struct_dir = screen_path / "structures"

    if not unique_csv.is_file():
        raise FileNotFoundError(f"Expected {unique_csv}. Run `mlip2dft screen` first.")

    cfg = load_dft_config(config_path)
    pseudos: dict[str, str] = cfg["pseudopotentials"]
    pseudo_dir = cfg.get("pseudo_dir")
    kpts = tuple(int(k) for k in cfg.get("kpts", [3, 3, 1]))
    default_cmd = str(cfg.get("qe_cmd", "pw.x"))

    with unique_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        raise ValueError(f"No unique candidates found in {unique_csv}.")

    eligible: list[dict[str, str]] = []
    for r in rows:
        is_valid = r.get("sanity_valid", "True").strip().lower() != "false"
        is_converged = r.get("converged", "True").strip().lower() != "false"
        if (include_invalid or is_valid) and (include_unconverged or is_converged):
            eligible.append(r)

    if not eligible:
        raise ValueError(
            f"No eligible (converged and physically valid) unique candidates found in {unique_csv}. "
            "Pass --include-unconverged and/or --include-invalid to override."
        )

    selected = eligible[:top_n]

    unconverged_selected = [
        r["site_id"]
        for r in selected
        if r.get("converged", "True").strip().lower() == "false"
    ]
    if unconverged_selected:
        warnings.warn(
            f"Exporting unconverged MLIP candidate(s): {', '.join(unconverged_selected)}. "
            "Interpret single-point SCF energies and forces with caution.",
            UserWarning,
            stacklevel=2,
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written_inputs: list[Path] = []
    job_dirs: list[str] = []
    checked_pseudo_dir_once = False

    for row in selected:
        rank = int(row["rank"])
        site_id = row["site_id"]
        job_name = f"rank_{rank:02d}_{site_id}"
        extxyz_path = struct_dir / f"{job_name}.extxyz"

        if not extxyz_path.is_file():
            raise FileNotFoundError(f"Missing structure file: {extxyz_path}")

        atoms = read(extxyz_path)
        validate_pseudopotentials(
            atoms,
            pseudos,
            pseudo_dir=pseudo_dir if not checked_pseudo_dir_once else None,
            check_files=True,
            strict_files=strict_upf,
        )
        checked_pseudo_dir_once = True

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

    # Optionally export clean host and isolated adsorbate reference decks when present
    ref_json = screen_path / "references.json"
    if include_references and ref_json.is_file():
        ref_specs = [
            ("ref_host", struct_dir / "ref_host.extxyz", kpts),
            ("ref_adsorbate", struct_dir / "ref_adsorbate.extxyz", (1, 1, 1)),
        ]
        for ref_name, ref_struct, ref_kpts in ref_specs:
            if not ref_struct.is_file():
                continue
            ref_atoms = read(ref_struct)
            validate_pseudopotentials(ref_atoms, pseudos, pseudo_dir=None, check_files=False)
            ref_dir = out_path / ref_name
            ref_dir.mkdir(parents=True, exist_ok=True)
            ref_input_data = build_qe_input_data(cfg, prefix=ref_name)
            ref_pw = ref_dir / "pw.in"
            write(
                ref_pw,
                ref_atoms,
                format="espresso-in",
                input_data=ref_input_data,
                pseudopotentials=pseudos,
                kpts=ref_kpts,
            )
            written_inputs.append(ref_pw)
            job_dirs.append(ref_name)

    _write_runner_script(out_path, job_dirs, default_cmd=default_cmd)
    if sched == "slurm":
        _write_slurm_script(out_path, job_dirs, default_cmd=default_cmd, slurm_config=slurm_config)
    return written_inputs
