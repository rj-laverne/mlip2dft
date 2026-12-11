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
