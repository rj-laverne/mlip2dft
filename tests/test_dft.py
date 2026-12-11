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
