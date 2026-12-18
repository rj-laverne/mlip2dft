"""Tests for v0.3.0 features: MACE auto device, D3 wrapper, E_ads, resume, SLURM, and compare."""

from __future__ import annotations

import csv
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

import mlip2dft.benchmark as bench_mod
from mlip2dft.benchmark import run_benchmark_analysis
from mlip2dft.cli import main
from mlip2dft.compare import run_model_comparison
from mlip2dft.dft import export_qe_inputs
from mlip2dft.mlip import (
    collect_runtime_metadata,
    load_calculator,
    resolve_mace_device,
    wrap_dispersion,
)


def test_resolve_mace_device_auto_cpu_and_cuda(monkeypatch):
    fake_torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_cpu)
    assert resolve_mace_device("auto") == "cpu"
    assert resolve_mace_device("cpu") == "cpu"
    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        resolve_mace_device("cuda")

    fake_torch_gpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_gpu)
    assert resolve_mace_device("auto") == "cuda"
    assert resolve_mace_device("cuda:1") == "cuda:1"
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_mace_device("tpu")


def test_load_calculator_mace_mocked_and_metadata(monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    )
    called = {}

    def fake_mace_mp(model="medium", device="cpu", default_dtype="float32"):
        called["model"] = model
        called["device"] = device
        return EMT()

    pkg_mace = types.ModuleType("mace")
    mod_calc = types.ModuleType("mace.calculators")
    mod_calc.mace_mp = fake_mace_mp

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "mace", pkg_mace)
    monkeypatch.setitem(sys.modules, "mace.calculators", mod_calc)

    calc = load_calculator("mace", device="auto", mace_model="small")
    assert isinstance(calc, EMT)
    assert called == {"model": "small", "device": "cpu"}

    meta = collect_runtime_metadata("mace", "auto", dispersion="d3", mace_model="small")
    assert meta["device"] == "cpu"
    assert meta["model_display"] == "MACE+D3"
    assert meta["device_label"] == "MACE+D3 (CPU)"
    assert meta["mace_model"] == "small"


def test_wrap_dispersion_rejects_unknown_and_mocks_d3(monkeypatch):
    with pytest.raises(ValueError, match="Unsupported dispersion"):
        wrap_dispersion(EMT(), dispersion="d99")

    class DummyD3(EMT):
        def __init__(self, device="cpu", damping="bj", xc="pbe"):
            super().__init__()
            self.d3_args = (device, damping, xc)

    pkg = types.ModuleType("torch_dftd")
    mod = types.ModuleType("torch_dftd.torch_dftd3_calculator")
    mod.TorchDFTD3Calculator = DummyD3
    monkeypatch.setitem(sys.modules, "torch_dftd", pkg)
    monkeypatch.setitem(sys.modules, "torch_dftd.torch_dftd3_calculator", mod)

    wrapped = wrap_dispersion(EMT(), dispersion="d3", device="cpu")
    sub_calcs = getattr(wrapped, "calcs", None) or wrapped.mixer.calcs
    assert len(sub_calcs) == 2
    assert sub_calcs[1].d3_args == ("cpu", "bj", "pbe")


def test_end_to_end_e_ads_resume_slurm_and_benchmark(tmp_path: Path, monkeypatch, capsys):
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    host_cif = tmp_path / "host.cif"
    write(host_cif, slab)

    screen_dir = tmp_path / "screen_e_ads"
    rc = main(
        [
            "screen",
            "--structure",
            str(host_cif),
            "--adsorbate",
            "Cu",
            "--model",
            "emt",
            "--grid",
            "2",
            "--height",
            "2.0",
            "--fmax",
            "0.1",
            "--fix-host",
            "--calc-e-ads",
            "--resume",
            "--output",
            str(screen_dir),
        ]
    )
    assert rc == 0
    assert (screen_dir / "references.json").is_file()
    assert (screen_dir / "structures" / "ref_host.extxyz").is_file()
    assert (screen_dir / "structures" / "ref_adsorbate.extxyz").is_file()
    assert (screen_dir / ".checkpoints").is_dir()

    # Second run with --resume should load every candidate from checkpoints
    capsys.readouterr()
    rc2 = main(
        [
            "screen",
            "--structure",
            str(host_cif),
            "--adsorbate",
            "Cu",
            "--model",
            "emt",
            "--grid",
            "2",
            "--height",
            "2.0",
            "--fmax",
            "0.1",
            "--fix-host",
            "--calc-e-ads",
            "--resume",
            "--output",
            str(screen_dir),
        ]
    )
    assert rc2 == 0
    assert "[RESUMED]" in capsys.readouterr().out

    # Verify e_ads_ev column exists in candidates_unique.csv
    with (screen_dir / "candidates_unique.csv").open("r", encoding="utf-8") as fh:
        unique_rows = list(csv.DictReader(fh))
    assert "e_ads_ev" in unique_rows[0]

    # Export with SLURM scheduler + automatic reference decks
    pdir = tmp_path / "pseudos"
    pdir.mkdir()
    (pdir / "Cu.UPF").write_text("dummy", encoding="utf-8")
    cfg = tmp_path / "qe.yaml"
    cfg.write_text(
        f"pseudo_dir: {pdir}\npseudopotentials:\n  Cu: Cu.UPF\nkpts: [2, 2, 1]\n",
        encoding="utf-8",
    )

    dft_dir = tmp_path / "dft_slurm"
    written = export_qe_inputs(
        screen_dir,
        cfg,
        dft_dir,
        top_n=2,
        scheduler="slurm",
        slurm_config={"partition": "gpu", "time": "02:00:00", "ntasks": 4, "mem": "8G"},
    )
    job_names = [p.parent.name for p in written]
    assert "ref_host" in job_names
    assert "ref_adsorbate" in job_names
    assert "1 1 1" in (dft_dir / "ref_adsorbate" / "pw.in").read_text(encoding="utf-8")

    slurm_script = dft_dir / "submit.slurm"
    assert slurm_script.is_file() and os.access(slurm_script, os.X_OK)
    slurm_text = slurm_script.read_text(encoding="utf-8")
    assert "#SBATCH --partition=gpu" in slurm_text
    assert f"#SBATCH --array=0-{len(job_names) - 1}" in slurm_text

    # Mock finished QE outputs for sites + ref_host + ref_adsorbate and run benchmark
    refs = json.loads((screen_dir / "references.json").read_text(encoding="utf-8"))
    frame_map: dict[str, list[Atoms]] = {}

    for ref_name, energy_val in [
        ("ref_host", refs["host_energy_ev"] - 10.0),
        ("ref_adsorbate", refs["adsorbate_energy_ev"] - 1.0),
    ]:
        pw = dft_dir / ref_name / "pw.out"
        pw.write_text("Program PWSCF\n   JOB DONE.\n", encoding="utf-8")
        ref_atoms = bench_mod.read(screen_dir / "structures" / f"{ref_name}.extxyz")
        ref_atoms.calc = SinglePointCalculator(
            ref_atoms, energy=energy_val, forces=np.zeros((len(ref_atoms), 3))
        )
        frame_map[str(pw)] = [ref_atoms]

    for row in unique_rows[:2]:
        job = f"rank_{int(row['rank']):02d}_{row['site_id']}"
        pw = dft_dir / job / "pw.out"
        pw.write_text("Program PWSCF\n   JOB DONE.\n", encoding="utf-8")
        (dft_dir / job / "timing.json").write_text(
            json.dumps({"wall_time_s": 40.0}), encoding="utf-8"
        )
        at = bench_mod.read(screen_dir / "structures" / f"{job}.extxyz")
        # Shift DFT energy by (-10 - 1) - 0.05 eV so E_ads error is exactly +50 meV
        dft_e = float(row["energy_ev"]) - 11.0 - 0.05
        at.calc = SinglePointCalculator(at, energy=dft_e, forces=np.zeros((len(at), 3)))
        frame_map[str(pw)] = [at]

    real_read = bench_mod.read

    def fake_read(path, *args, **kwargs):
        if kwargs.get("format") == "espresso-out":
            return frame_map[str(path)]
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(bench_mod, "read", fake_read)

    bench_dir = tmp_path / "bench_e_ads"
    summary = run_benchmark_analysis(screen_dir, dft_dir, bench_dir)
    assert summary["e_ads_mae_mev"] == pytest.approx(50.0, abs=1e-2)
    assert summary["e_ads_rmse_mev"] == pytest.approx(50.0, abs=1e-2)
    assert "Adsorption energy" in (bench_dir / "benchmark_summary.md").read_text(encoding="utf-8")


def test_compare_models_cli_and_report(tmp_path: Path):
    b1 = tmp_path / "bench_chgnet"
    b2 = tmp_path / "bench_mace"
    b1.mkdir()
    b2.mkdir()

    (b1 / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "n_sites": 4,
                "dft_mode": "scf",
                "mlip_device_label": "CHGNet (CUDA GPU)",
                "ground_state_match": True,
                "rank_order_exact_match": True,
                "delta_e_mae_mev": 70.13,
                "e_ads_mae_mev": 95.0,
                "force_mae_ev_a": 0.0607,
                "force_rmse_ev_a": 0.1257,
                "mean_rmsd_a": None,
                "speedup_per_site": 196.2,
            }
        ),
        encoding="utf-8",
    )
    (b2 / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "n_sites": 4,
                "dft_mode": "scf",
                "mlip_device_label": "MACE (CUDA GPU)",
                "ground_state_match": True,
                "rank_order_exact_match": True,
                "delta_e_mae_mev": 28.40,
                "e_ads_mae_mev": 42.1,
                "force_mae_ev_a": 0.0412,
                "force_rmse_ev_a": 0.0680,
                "mean_rmsd_a": None,
                "speedup_per_site": 145.0,
            }
        ),
        encoding="utf-8",
    )

    out_cmp = tmp_path / "comparison"
    rc = main(
        [
            "compare",
            "--benchmarks",
            f"CHGNet={b1}",
            f"MACE={b2}",
            "--output",
            str(out_cmp),
        ]
    )
    assert rc == 0
    cmp_json = json.loads((out_cmp / "comparison_summary.json").read_text(encoding="utf-8"))
    assert cmp_json["best_delta_e_model"] == "MACE"
    assert cmp_json["best_force_model"] == "MACE"
    md = (out_cmp / "comparison_summary.md").read_text(encoding="utf-8")
    assert "E_ads MAE (meV)" in md
    assert "`CHGNet`" in md and "`MACE`" in md

    with pytest.raises(ValueError, match="at least two"):
        run_model_comparison({"only_one": b1}, tmp_path / "cmp_fail")
