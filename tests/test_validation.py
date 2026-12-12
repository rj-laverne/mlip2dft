"""Unit tests for post-relaxation geometry sanity checks."""

from __future__ import annotations

import pytest
from ase import Atoms
from ase.build import fcc111, molecule

from mlip2dft.validation import check_relaxed_geometry


def _cu_host() -> Atoms:
    return fcc111("Cu", size=(2, 2, 2), vacuum=8.0)


def test_valid_single_atom_and_co_molecule() -> None:
    host = _cu_host()
    z_top = host.get_positions()[:, 2].max()

    # Single atom
    h_init = host.copy() + Atoms("H", positions=[[0.0, 0.0, z_top + 1.8]])
    h_rel = host.copy() + Atoms("H", positions=[[0.0, 0.0, z_top + 1.6]])
    rep_h = check_relaxed_geometry(h_init, h_rel, n_host=len(host))
    assert rep_h.is_valid is True
    assert rep_h.status == "ok"
    assert rep_h.max_bond_stretch_ratio == pytest.approx(1.0)

    # CO molecule with realistic slight Blyholder stretch (1.15 -> 1.19 A)
    co_init = host.copy() + Atoms(
        "CO", positions=[[0.0, 0.0, z_top + 2.0], [0.0, 0.0, z_top + 3.15]]
    )
    co_rel = host.copy() + Atoms(
        "CO", positions=[[0.0, 0.0, z_top + 1.9], [0.0, 0.0, z_top + 3.09]]
    )
    rep_co = check_relaxed_geometry(co_init, co_rel, n_host=len(host))
    assert rep_co.is_valid is True
    assert rep_co.status == "ok"
    assert rep_co.max_bond_stretch_ratio == pytest.approx(1.19 / 1.15, rel=1e-3)


def test_desorbed_candidate_flagged() -> None:
    host = _cu_host()
    z_top = host.get_positions()[:, 2].max()
    init = host.copy() + Atoms("H", positions=[[0.0, 0.0, z_top + 2.0]])
    rel = host.copy() + Atoms("H", positions=[[0.0, 0.0, z_top + 4.8]])

    rep = check_relaxed_geometry(init, rel, n_host=len(host), max_ads_host_dist=3.5)
    assert rep.is_valid is False
    assert rep.status == "desorbed"
    assert rep.min_ads_host_dist_a > 4.0


def test_clashed_candidate_flagged() -> None:
    host = _cu_host()
    top_pos = host.get_positions()[host.get_positions()[:, 2].argmax()]
    init = host.copy() + Atoms("H", positions=[top_pos + [0.0, 0.0, 1.8]])
    rel = host.copy() + Atoms("H", positions=[top_pos + [0.0, 0.0, 0.5]])

    rep = check_relaxed_geometry(init, rel, n_host=len(host), min_ads_host_dist=0.9)
    assert rep.is_valid is False
    assert rep.status == "clashed"


def test_dissociated_molecule_flagged() -> None:
    host = _cu_host()
    z_top = host.get_positions()[:, 2].max()
    co_init = host.copy() + Atoms(
        "CO", positions=[[0.0, 0.0, z_top + 2.0], [0.0, 0.0, z_top + 3.15]]
    )
    # O atom ripped away to 2.30 A from C (2.0x stretch)
    co_rel = host.copy() + Atoms(
        "CO", positions=[[0.0, 0.0, z_top + 1.9], [2.3, 0.0, z_top + 1.9]]
    )
    rep = check_relaxed_geometry(co_init, co_rel, n_host=len(host), bond_stretch_tol=1.5)
    assert rep.is_valid is False
    assert "dissociated" in rep.status
    assert rep.max_bond_stretch_ratio == pytest.approx(2.3 / 1.15, rel=1e-3)


def test_h2o_nonbonded_hh_angle_change_not_flagged() -> None:
    host = _cu_host()
    z_top = host.get_positions()[:, 2].max()

    h2o = molecule("H2O")
    h2o.translate(-h2o.get_center_of_mass() + [0.0, 0.0, z_top + 2.5])
    init = host.copy() + h2o

    # Slightly flatten the H-O-H angle (O-H bond lengths unchanged, H-H increases)
    rel = init.copy()
    o_pos = rel.positions[len(host)]
    rel.positions[len(host) + 1] = o_pos + [0.96, 0.0, 0.1]
    rel.positions[len(host) + 2] = o_pos + [-0.96, 0.0, 0.1]

    rep = check_relaxed_geometry(init, rel, n_host=len(host))
    assert rep.is_valid is True
    assert rep.status == "ok"


def test_invalid_inputs_raise() -> None:
    host = _cu_host()
    with pytest.raises(ValueError, match="Atom count mismatch"):
        check_relaxed_geometry(host, host + Atoms("H"), n_host=len(host))
    with pytest.raises(ValueError, match="Invalid n_host"):
        check_relaxed_geometry(host, host, n_host=len(host))
