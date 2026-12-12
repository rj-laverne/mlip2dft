"""Unit and integration tests for mlip2dft benchmark analytics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as ase_read
from ase.io import write as ase_write

from mlip2dft.benchmark import periodic_rmsd, run_benchmark_analysis


def _make_mock_site(
    mlip_dir: Path,
    dft_dir: Path,
    rank: int,
    site_id: str,
    mlip_e: float,
    dft_e: float,
    mlip_f: np.ndarray,
    dft_f: np.ndarray,
    mlip_time: float,
    dft_time: float,
    shift_x: float = 0.0,
) -> dict:
    job_name = f"rank_{rank:02d}_{site_id}"
    atoms = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    atoms.arrays["mlip_forces"] = mlip_f
    ase_write(mlip_dir / "structures" / f"{job_name}.extxyz", atoms, format="extxyz")

    job_dir = dft_dir / job_name
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "pw.out").write_text("PWSCF : 1.0s CPU 10.0s WALL\n\n   JOB DONE.\n", encoding="utf-8")
    (job_dir / "timing.json").write_text(
        json.dumps({"job": job_name, "wall_time_s": dft_time}), encoding="utf-8"
    )

    dft_atoms = atoms.copy()
    dft_atoms.positions[1, 0] += shift_x
    dft_atoms.calc = SinglePointCalculator(dft_atoms, energy=dft_e, forces=dft_f)

    return {
        "row": {
            "rank": str(rank),
            "site_id": site_id,
            "energy_ev": f"{mlip_e:.6f}",
            "rel_energy_ev": "0.000000",
            "max_force_ev_a": "0.01",
            "steps": "10",
            "converged": "True",
            "wall_time_s": f"{mlip_time:.3f}",
            "is_unique": "True",
            "duplicate_of": "",
        },
        "pw_out": str(job_dir / "pw.out"),
        "dft_frame": dft_atoms,
    }


def test_periodic_rmsd_mismatched_lengths_raises() -> None:
    a = Atoms("Cu", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    b = Atoms("Cu2", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=True)
    with pytest.raises(ValueError, match="Atom count mismatch"):
        periodic_rmsd(a, b)


def test_run_benchmark_analysis_exact_metrics_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlip_dir = tmp_path / "mlip"
    (mlip_dir / "structures").mkdir(parents=True)
    dft_dir = tmp_path / "dft"
    out_dir = tmp_path / "bench"

    s1 = _make_mock_site(
        mlip_dir, dft_dir, 1, "site_001",
        mlip_e=-100.0, dft_e=-500.0,
        mlip_f=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        dft_f=np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]]),
        mlip_time=1.0, dft_time=100.0,
    )
    s2 = _make_mock_site(
        mlip_dir, dft_dir, 2, "site_002",
        mlip_e=-99.8, dft_e=-499.7,
        mlip_f=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        dft_f=np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]]),
        mlip_time=1.0, dft_time=300.0,
    )

    with (mlip_dir / "candidates_unique.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(s1["row"].keys()))
        writer.writeheader()
        writer.writerow(s1["row"])
        writer.writerow(s2["row"])

    frame_map = {s1["pw_out"]: [s1["dft_frame"]], s2["pw_out"]: [s2["dft_frame"]]}

    def fake_read(path, *args, **kwargs):
        if kwargs.get("format") == "espresso-out":
            return frame_map[str(path)]
        return ase_read(path, *args, **kwargs)

    monkeypatch.setattr("mlip2dft.benchmark.read", fake_read)

    summary = run_benchmark_analysis(mlip_dir, dft_dir, out_dir)

    assert summary["n_sites"] == 2
    assert summary["ground_state_match"] is True
    assert summary["rank_order_exact_match"] is True
    assert summary["delta_e_mae_mev"] == pytest.approx(50.0, abs=1e-3)
    assert summary["force_mae_ev_a"] == pytest.approx(0.4 / 12.0, abs=1e-4)
    assert summary["speedup_per_site"] == pytest.approx(200.0, abs=1e-2)
    assert (out_dir / "benchmark_sites.csv").is_file()
    assert (out_dir / "benchmark_summary.json").is_file()
    assert (out_dir / "benchmark_summary.md").is_file()
    assert (out_dir / "benchmark_plot.png").is_file()


def test_run_benchmark_detects_rank_order_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlip_dir = tmp_path / "mlip"
    (mlip_dir / "structures").mkdir(parents=True)
    dft_dir = tmp_path / "dft"
    out_dir = tmp_path / "bench"

    s1 = _make_mock_site(
        mlip_dir, dft_dir, 1, "site_001",
        mlip_e=-100.0, dft_e=-499.5,
        mlip_f=np.zeros((2, 3)), dft_f=np.zeros((2, 3)),
        mlip_time=1.0, dft_time=50.0,
    )
    s2 = _make_mock_site(
        mlip_dir, dft_dir, 2, "site_002",
        mlip_e=-99.9, dft_e=-500.0,
        mlip_f=np.zeros((2, 3)), dft_f=np.zeros((2, 3)),
        mlip_time=1.0, dft_time=50.0,
    )

    with (mlip_dir / "candidates_unique.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(s1["row"].keys()))
        writer.writeheader()
        writer.writerow(s1["row"])
        writer.writerow(s2["row"])

    frame_map = {s1["pw_out"]: [s1["dft_frame"]], s2["pw_out"]: [s2["dft_frame"]]}

    def fake_read(path, *args, **kwargs):
        if kwargs.get("format") == "espresso-out":
            return frame_map[str(path)]
        return ase_read(path, *args, **kwargs)

    monkeypatch.setattr("mlip2dft.benchmark.read", fake_read)

    summary = run_benchmark_analysis(mlip_dir, dft_dir, out_dir)
    assert summary["ground_state_match"] is False
    assert summary["rank_order_exact_match"] is False
    assert summary["mlip_best_site"] == "site_001"
    assert summary["dft_best_site"] == "site_002"
