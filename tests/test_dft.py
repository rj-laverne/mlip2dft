"""Unit tests for Quantum ESPRESSO configuration and input generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from mlip2dft.dft import build_qe_input_data, load_dft_config


def test_load_dft_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dft_config(tmp_path / "does_not_exist.yaml")


def test_load_dft_config_missing_pseudos_raises(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("ecutwfc: 45.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pseudopotentials"):
        load_dft_config(bad_cfg)


def test_build_qe_input_data_relax_includes_ions_and_memory_flags() -> None:
    cfg = {
        "calculation": "relax",
        "ecutwfc": 50.0,
        "ecutrho": 400.0,
        "diago_david_ndim": 2,
        "diagonalization": "cg",
        "nspin": 2,
        "vdw_corr": "dft-d3",
        "pseudopotentials": {"Mo": "Mo.UPF"},
    }
    data = build_qe_input_data(cfg, prefix="site_001")
    assert data["control"]["calculation"] == "relax"
    assert data["control"]["tprnfor"] is True
    assert data["system"]["nspin"] == 2
    assert data["system"]["vdw_corr"] == "dft-d3"
    assert data["electrons"]["diago_david_ndim"] == 2
    assert data["electrons"]["diagonalization"] == "cg"
    assert "ions" in data
    assert data["ions"]["ion_dynamics"] == "bfgs"


def test_export_qe_skips_invalid_candidates_by_default(tmp_path: Path) -> None:
    import csv

    from ase import Atoms
    from ase.io import write as ase_write

    from mlip2dft.dft import export_qe_inputs

    screen_dir = tmp_path / "screen"
    (screen_dir / "structures").mkdir(parents=True)
    atoms = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.7]], cell=[6, 6, 10], pbc=True)
    ase_write(screen_dir / "structures" / "rank_01_site_001.extxyz", atoms, format="extxyz")
    ase_write(screen_dir / "structures" / "rank_02_site_002.extxyz", atoms, format="extxyz")

    with (screen_dir / "candidates_unique.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "site_id", "sanity_valid"])
        w.writeheader()
        w.writerow({"rank": "1", "site_id": "site_001", "sanity_valid": "True"})
        w.writerow({"rank": "2", "site_id": "site_002", "sanity_valid": "False"})

    cfg = tmp_path / "qe.yaml"
    cfg.write_text("pseudopotentials:\n  Cu: Cu.UPF\n  H: H.UPF\n", encoding="utf-8")

    # Default excludes invalid site_002
    out_valid = tmp_path / "dft_valid"
    written = export_qe_inputs(screen_dir, cfg, out_valid, top_n=5)
    assert len(written) == 1
    assert "site_001" in str(written[0])

    # include_invalid=True exports both
    out_all = tmp_path / "dft_all"
    written_all = export_qe_inputs(screen_dir, cfg, out_all, top_n=5, include_invalid=True)
    assert len(written_all) == 2
