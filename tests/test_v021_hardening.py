"""Tests for v0.2.1 GPU-only CHGNet enforcement, export/UPF guardrails, and SCF/relax benchmarking."""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

import mlip2dft.benchmark as bench_mod
from mlip2dft.benchmark import is_qe_completed, periodic_rmsd, run_benchmark_analysis
from mlip2dft.dft import _write_runner_script, export_qe_inputs, validate_pseudopotentials
from mlip2dft.mlip import load_calculator, resolve_chgnet_device
from mlip2dft.sites import generate_surface_sites, validate_slab_orientation


def test_load_calculator_rejects_mace_and_cpu_chgnet():
    with pytest.raises(ValueError, match="Unsupported model backend"):
        load_calculator("mace", device="cuda")

    with pytest.raises(ValueError, match="CUDA GPU"):
        resolve_chgnet_device("cpu")

    with pytest.raises(ValueError, match="CUDA GPU"):
        resolve_chgnet_device("mps")


def test_resolve_chgnet_device_fails_without_cuda(monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        resolve_chgnet_device("cuda")


def test_validate_slab_orientation_accepts_z_slab_and_rejects_tilted():
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    validate_slab_orientation(slab)

    tilted = slab.copy()
    cell = tilted.get_cell().array.copy()
    cell[2] = [1.0, 0.0, 15.0]
    tilted.set_cell(cell)
    with pytest.raises(ValueError, match="orthogonal to the xy-plane"):
        generate_surface_sites(tilted, "Li", grid=2)


def test_export_qe_excludes_unconverged_by_default(tmp_path: Path):
    screen_dir = tmp_path / "screen"
    struct_dir = screen_dir / "structures"
    struct_dir.mkdir(parents=True)

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    write(struct_dir / "rank_01_site_001.extxyz", slab, format="extxyz")
    write(struct_dir / "rank_02_site_002.extxyz", slab, format="extxyz")

    with (screen_dir / "candidates_unique.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["rank", "site_id", "energy_ev", "wall_time_s", "converged", "sanity_valid"],
        )
        w.writeheader()
        w.writerow({"rank": 1, "site_id": "site_001", "energy_ev": -10.0, "wall_time_s": 0.5, "converged": "False", "sanity_valid": "True"})
        w.writerow({"rank": 2, "site_id": "site_002", "energy_ev": -9.5, "wall_time_s": 0.5, "converged": "True", "sanity_valid": "True"})

    pseudo_dir = tmp_path / "pseudos"
    pseudo_dir.mkdir()
    (pseudo_dir / "Cu.UPF").write_text("dummy", encoding="utf-8")

    cfg = tmp_path / "qe.yaml"
    cfg.write_text(
        f"pseudo_dir: {pseudo_dir}\npseudopotentials:\n  Cu: Cu.UPF\nkpts: [1, 1, 1]\n",
        encoding="utf-8",
    )

    exported = export_qe_inputs(screen_dir, cfg, tmp_path / "dft_default", top_n=5)
    assert [p.parent.name for p in exported] == ["rank_02_site_002"]

    with pytest.warns(UserWarning, match="unconverged"):
        exported_all = export_qe_inputs(
            screen_dir, cfg, tmp_path / "dft_override", top_n=5, include_unconverged=True
        )
    assert [p.parent.name for p in exported_all] == ["rank_01_site_001", "rank_02_site_002"]


def test_validate_pseudopotentials_local_and_remote_dir(tmp_path: Path):
    atoms = Atoms("Cu", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    pdir = tmp_path / "pseudos"
    pdir.mkdir()

    with pytest.raises(FileNotFoundError, match="Cu"):
        validate_pseudopotentials(atoms, {"Cu": "Cu.UPF"}, pseudo_dir=pdir)

    (pdir / "Cu.UPF").write_text("ok", encoding="utf-8")
    assert validate_pseudopotentials(atoms, {"Cu": "Cu.UPF"}, pseudo_dir=pdir) == []

    missing_dir = tmp_path / "remote_hpc_pseudos"
    with pytest.warns(UserWarning, match="does not exist locally"):
        notes = validate_pseudopotentials(atoms, {"Cu": "Cu.UPF"}, pseudo_dir=missing_dir)
    assert len(notes) == 1

    with pytest.raises(FileNotFoundError):
        validate_pseudopotentials(atoms, {"Cu": "Cu.UPF"}, pseudo_dir=missing_dir, strict_files=True)


def test_runner_script_rejects_unsafe_command_and_checks_job_done(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsafe"):
        _write_runner_script(tmp_path, ["rank_01_site_001"], "pw.x; rm -rf /")

    script = _write_runner_script(tmp_path, ["rank_01_site_001"], "mpirun -np 4 pw.x")
    text = script.read_text(encoding="utf-8")
    assert "JOB DONE" in text
    assert '"${QE_ARR[@]}"' in text


def test_periodic_rmsd_hexagonal_minimum_image():
    a = 6.0
    cell = [[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3) * a, 0.0], [0.0, 0.0, 15.0]]
    atoms_a = Atoms("Cu2", scaled_positions=[[0.0, 0.0, 0.5], [0.02, 0.02, 0.5]], cell=cell, pbc=True)
    atoms_b = Atoms("Cu2", scaled_positions=[[0.0, 0.0, 0.5], [0.98, 0.98, 0.5]], cell=cell, pbc=True)

    rmsd = periodic_rmsd(atoms_a, atoms_b)
    # Fractional shift (-0.04, -0.04, 0) in 120-deg hex cell -> |dr| = 0.04 * a = 0.24 A
    # With 2 atoms after subtracting mean displacement, RMSD = 0.5 * |dr| = 0.12 A
    assert np.isclose(rmsd, 0.12, atol=1e-4)


def test_benchmark_scf_marks_rmsd_na_and_rejects_incomplete_qe(tmp_path: Path, monkeypatch):
    mlip_dir = tmp_path / "screen"
    struct_dir = mlip_dir / "structures"
    struct_dir.mkdir(parents=True)

    atoms = Atoms("Cu2", positions=[[0, 0, 5], [2, 0, 5]], cell=[6, 6, 15], pbc=True)
    atoms.arrays["mlip_forces"] = np.zeros((2, 3))
    write(struct_dir / "rank_01_site_001.extxyz", atoms, format="extxyz")

    with (mlip_dir / "candidates_unique.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "site_id", "energy_ev", "wall_time_s"])
        w.writeheader()
        w.writerow({"rank": 1, "site_id": "site_001", "energy_ev": -5.0, "wall_time_s": 0.5})

    (mlip_dir / "run_metadata.json").write_text(
        json.dumps({"device_label": "CHGNet (CUDA GPU)"}), encoding="utf-8"
    )

    dft_dir = tmp_path / "dft"
    job_dir = dft_dir / "rank_01_site_001"
    job_dir.mkdir(parents=True)
    pw_out = job_dir / "pw.out"
    pw_out.write_text("Program PWSCF\n(truncated without footer)\n", encoding="utf-8")
    assert not is_qe_completed(pw_out)

    with pytest.raises(ValueError, match="JOB DONE"):
        run_benchmark_analysis(mlip_dir, dft_dir, tmp_path / "bench_fail")

    pw_out.write_text("Program PWSCF\n   JOB DONE.\n", encoding="utf-8")
    (job_dir / "timing.json").write_text(json.dumps({"wall_time_s": 50.0}), encoding="utf-8")

    frame = atoms.copy()
    frame.calc = SinglePointCalculator(frame, energy=-100.0, forces=np.full((2, 3), 0.1))

    real_read = bench_mod.read

    def fake_read(path, *args, **kwargs):
        if kwargs.get("format") == "espresso-out":
            return [frame]
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(bench_mod, "read", fake_read)

    summary = run_benchmark_analysis(mlip_dir, dft_dir, tmp_path / "bench_scf")
    assert summary["dft_mode"] == "scf"
    assert summary["mean_rmsd_a"] is None
    assert summary["mlip_device_label"] == "CHGNet (CUDA GPU)"
    md = (tmp_path / "bench_scf" / "benchmark_summary.md").read_text(encoding="utf-8")
    assert "N/A (SCF)" in md
