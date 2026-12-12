"""Unit tests for candidate site generation and deduplication."""

from __future__ import annotations

import pytest
from ase import Atoms
from ase.build import fcc111

from mlip2dft.sites import build_adsorbate, deduplicate_relaxed, generate_surface_sites


def test_build_adsorbate_single_atom_and_molecule() -> None:
    li = build_adsorbate("Li")
    co = build_adsorbate("CO")
    assert len(li) == 1
    assert li.get_chemical_symbols() == ["Li"]
    assert len(co) == 2
    assert set(co.get_chemical_symbols()) == {"C", "O"}


def test_build_adsorbate_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Unknown adsorbate"):
        build_adsorbate("NotARealMolecule123")


def test_generate_surface_sites_rejects_overlaps() -> None:
    host = fcc111("Cu", size=(2, 2, 2), vacuum=6.0)
    rejected = generate_surface_sites(host, "H", grid=2, height=0.1, min_dist=1.5)
    assert rejected == []

    accepted = generate_surface_sites(host, "CO", grid=2, height=2.2, min_dist=1.0)
    assert len(accepted) == 4
    assert all(len(c.atoms) == len(host) + 2 for c in accepted)


def test_deduplicate_separates_distinct_energies_and_merges_duplicates() -> None:
    host = fcc111("Cu", size=(2, 2, 1), vacuum=6.0)
    z_top = host.get_positions()[:, 2].max()

    a1 = host.copy() + Atoms("H", positions=[[0.0, 0.0, z_top + 1.8]])
    a2 = host.copy() + Atoms("H", positions=[[0.01, 0.0, z_top + 1.8]])
    a3 = host.copy() + Atoms("H", positions=[[1.2, 1.2, z_top + 2.5]])

    records = [
        {"site_id": "s_high", "energy_ev": -10.0, "atoms": a3},
        {"site_id": "s_low_a", "energy_ev": -10.500, "atoms": a1},
        {"site_id": "s_low_b", "energy_ev": -10.495, "atoms": a2},
    ]

    ranked = deduplicate_relaxed(records, n_host=len(host), energy_tol=0.02, dist_tol=0.15)
    assert [r["site_id"] for r in ranked] == ["s_low_a", "s_low_b", "s_high"]
    assert ranked[0]["is_unique"] is True
    assert ranked[1]["is_unique"] is False
    assert ranked[1]["duplicate_of"] == "s_low_a"
    assert ranked[2]["is_unique"] is True
    assert ranked[2]["rel_energy_ev"] == pytest.approx(0.5)


def test_generate_surface_sites_molecular_orientations() -> None:
    host = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    cands = generate_surface_sites(
        host, "CO", grid=2, height=2.2, min_dist=1.0, orientations=["upright", "flipped"]
    )
    assert len(cands) == 8
    upright = next(c for c in cands if c.orientation == "upright")
    flipped = next(c for c in cands if c.orientation == "flipped")
    # Upright vs flipped reverses the C-O z ordering
    dz_up = upright.atoms.positions[-1, 2] - upright.atoms.positions[-2, 2]
    dz_fl = flipped.atoms.positions[-1, 2] - flipped.atoms.positions[-2, 2]
    assert dz_up * dz_fl < 0.0


def test_single_atom_collapses_orientations() -> None:
    host = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    cands = generate_surface_sites(
        host, "Li", grid=2, height=2.2, orientations=["upright", "flipped", "flat"]
    )
    assert len(cands) == 4
    assert all(c.orientation == "default" for c in cands)


def test_check_grid_commensurability_detects_supercell_repeat() -> None:
    from mlip2dft.sites import check_grid_commensurability

    host = fcc111("Cu", size=(3, 3, 2), vacuum=8.0)
    warn_3 = check_grid_commensurability(host, grid=3)
    warn_4 = check_grid_commensurability(host, grid=4)
    assert warn_3 is not None and "both a and b" in warn_3
    assert warn_4 is None


def test_deduplicate_ranks_valid_before_invalid() -> None:
    host = fcc111("Cu", size=(2, 2, 1), vacuum=6.0)
    z_top = host.get_positions()[:, 2].max()
    a_valid = host.copy() + Atoms("H", positions=[[0.0, 0.0, z_top + 1.8]])
    a_desorbed = host.copy() + Atoms("H", positions=[[0.0, 0.0, z_top + 5.0]])

    records = [
        {"site_id": "s_bad", "energy_ev": -20.0, "sanity_valid": False, "atoms": a_desorbed},
        {"site_id": "s_ok", "energy_ev": -10.0, "sanity_valid": True, "atoms": a_valid},
    ]
    ranked = deduplicate_relaxed(records, n_host=len(host))
    assert ranked[0]["site_id"] == "s_ok"
    assert ranked[0]["rel_energy_ev"] == pytest.approx(0.0)
    assert ranked[1]["site_id"] == "s_bad"
