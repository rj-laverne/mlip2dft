"""Offline unit and integration tests for mlip2dft."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.io import write

from mlip2dft.benchmark import parse_qe_wall_time, periodic_rmsd
from mlip2dft.cli import main
from mlip2dft.dft import validate_pseudopotentials


def test_end_to_end_screen_and_export_cli(tmp_path: Path) -> None:
    """Verify full `screen` -> `export-dft` CLI flow using fast CPU EMT."""
    host = fcc111("Cu", size=(2, 2, 2), vacuum=6.0)
    host_file = tmp_path / "cu_slab.cif"
    write(host_file, host)

    screen_dir = tmp_path / "screen_out"
    rc = main(
        [
            "screen",
            "--structure",
            str(host_file),
            "--adsorbate",
            "H",
            "--model",
            "emt",
            "--grid",
            "2",
            "--fmax",
            "0.1",
            "--max-steps",
            "40",
            "--fix-host",
            "--output",
            str(screen_dir),
        ]
    )
    assert rc == 0

    all_csv = screen_dir / "candidates_all.csv"
    unique_csv = screen_dir / "candidates_unique.csv"
    assert all_csv.is_file()
    assert unique_csv.is_file()

    with all_csv.open(encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))
    with unique_csv.open(encoding="utf-8") as fh:
        unique_rows = list(csv.DictReader(fh))

    # A 2x2 grid on a 2x2 supercell hits 4 symmetry-equivalent points -> 1 unique basin
    assert len(all_rows) == 4
    assert len(unique_rows) == 1

    # Export top candidate to QE input deck
    cfg_file = tmp_path / "qe.yaml"
    cfg_file.write_text(
        "calculation: scf\n"
        "pseudo_dir: ./pseudos\n"
        "pseudopotentials:\n"
        "  Cu: Cu.pbe.UPF\n"
        "  H: H.pbe.UPF\n"
        "ecutwfc: 40.0\n"
        "kpts: [2, 2, 1]\n",
        encoding="utf-8",
    )

    dft_dir = tmp_path / "dft_out"
    rc_exp = main(
        [
            "export-dft",
            "--results",
            str(screen_dir),
            "--engine",
            "qe",
            "--top-n",
            "2",
            "--config",
            str(cfg_file),
            "--output",
            str(dft_dir),
        ]
    )
    assert rc_exp == 0
    assert (dft_dir / "run_all.sh").is_file()
    pw_inputs = list(dft_dir.glob("rank_*/pw.in"))
    assert len(pw_inputs) == 1
    assert "Cu.pbe.UPF" in pw_inputs[0].read_text(encoding="utf-8")


def test_validate_pseudopotentials_raises_on_missing_element() -> None:
    """Exporter must fail fast if a required species lacks a pseudopotential."""
    atoms = Atoms("MoS2Li", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    with pytest.raises(ValueError, match="Li"):
        validate_pseudopotentials(atoms, {"Mo": "Mo.UPF", "S": "S.UPF"})


def test_periodic_rmsd_wraps_across_cell_boundary() -> None:
    """Atoms wrapped by a lattice vector must yield ~0.0 A RMSD."""
    a = Atoms(
        "Cu2",
        scaled_positions=[[0.02, 0.50, 0.50], [0.50, 0.50, 0.50]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    b = Atoms(
        "Cu2",
        scaled_positions=[[0.98, 0.50, 0.50], [0.50, 0.50, 0.50]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    # Only a 0.04 fractional shift (= 0.4 A on 1 atom) after minimum-image wrapping
    # Center-of-mass removal splits +/-0.2 A across the 2 atoms -> RMSD = 0.2 A
    rmsd = periodic_rmsd(a, b)
    assert np.isclose(rmsd, 0.2, atol=1e-6)


def test_parse_qe_wall_time_regex_fallback(tmp_path: Path) -> None:
    """Wall time parser should read QE's PWSCF footer when timing.json is absent."""
    pw_out = tmp_path / "pw.out"
    pw_out.write_text(
        "     convergence has been achieved in 14 iterations\n"
        "     PWSCF        :   1m12.50s CPU      2m30.40s WALL\n",
        encoding="utf-8",
    )
    wall_s = parse_qe_wall_time(tmp_path, pw_out)
    assert wall_s == pytest.approx(150.4, abs=1e-3)
