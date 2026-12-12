"""Candidate adsorption site generation and geometry deduplication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.data import chemical_symbols
from ase.geometry import find_mic

ORIENTATION_ANGLES: dict[str, float] = {
    "default": 0.0,
    "upright": 0.0,
    "tilted": 45.0,
    "flat": 90.0,
    "flipped": 180.0,
}


@dataclass
class CandidateSite:
    site_id: str
    atoms: Atoms
    grid_uv: tuple[float, float]
    orientation: str = "default"


def validate_slab_orientation(host: Atoms, tol: float = 1e-3) -> None:
    """Ensure the host cell is 3D with its surface normal oriented along +z."""
    cell = np.asarray(host.get_cell().array, dtype=float)
    vol = abs(float(np.linalg.det(cell)))
    if vol < 1e-8:
        raise ValueError(
            "Host structure has a zero-volume unit cell; a 3D periodic slab cell "
            "with its surface normal along +z is required."
        )

    if abs(cell[0, 2]) > tol or abs(cell[1, 2]) > tol:
        raise ValueError(
            "Host lattice vectors a and b must lie in the xy-plane (z-component ~ 0) "
            "for +z surface placement."
        )

    if cell[2, 2] <= tol or float(np.linalg.norm(cell[2, :2])) > tol:
        raise ValueError(
            "Host lattice vector c must be orthogonal to the xy-plane and point along +z "
            "(standard ASE slab convention)."
        )


def build_adsorbate(species: str) -> Atoms:
    """Create an ASE Atoms object for a single element or standard molecule."""
    if species in chemical_symbols[1:]:
        return Atoms(species, positions=[[0.0, 0.0, 0.0]])
    try:
        ads = molecule(species)
        ads.translate(-ads.get_center_of_mass())
        return ads
    except KeyError as exc:
        raise ValueError(
            f"Unknown adsorbate '{species}'. Use an element symbol (e.g., Li, H) "
            "or an ASE molecule name (e.g., CO, H2O)."
        ) from exc


def orient_adsorbate(ads: Atoms, orientation: str) -> Atoms:
    """Return a copy of a multi-atom adsorbate rotated to a named preset."""
    key = orientation.strip().lower()
    if key not in ORIENTATION_ANGLES:
        valid = ", ".join(sorted(ORIENTATION_ANGLES))
        raise ValueError(f"Unknown orientation '{orientation}'. Valid options: {valid}.")
    oriented = ads.copy()
    angle = ORIENTATION_ANGLES[key]
    if len(oriented) > 1 and angle != 0.0:
        oriented.rotate(angle, "x", center=(0.0, 0.0, 0.0))
    return oriented


def check_grid_commensurability(
    host: Atoms,
    grid: int,
    tol: float = 0.25,
) -> str | None:
    """Detect whether an NxN fractional grid aligns with host supercell periodicity."""
    if grid <= 1 or len(host) == 0 or not np.any(host.pbc[:2]):
        return None

    cell = host.get_cell()
    scaled = host.get_scaled_positions()
    symbols = np.array(host.get_chemical_symbols())
    unique_elems = sorted(set(symbols))

    def _is_invariant_shift(shift_frac: np.ndarray) -> bool:
        for el in unique_elems:
            f_el = scaled[symbols == el]
            n_el = len(f_el)
            df = (f_el + shift_frac)[:, None, :] - f_el[None, :, :]
            dcart_raw = (df @ cell.array).reshape(-1, 3)
            _, dists_flat = find_mic(dcart_raw, cell, pbc=host.pbc)
            dists = dists_flat.reshape(n_el, n_el)
            if float(np.max(np.min(dists, axis=1))) > tol:
                return False
        return True

    comm_a = _is_invariant_shift(np.array([1.0 / grid, 0.0, 0.0]))
    comm_b = _is_invariant_shift(np.array([0.0, 1.0 / grid, 0.0]))

    if comm_a and comm_b:
        return (
            f"Grid {grid}x{grid} is commensurate with host supercell periodicity along both "
            f"a and b axes; all grid points will sample symmetry-equivalent sites. "
            f"Consider --grid {grid + 1}."
        )
    if comm_a or comm_b:
        axis = "a" if comm_a else "b"
        return (
            f"Grid {grid}x{grid} is commensurate with host supercell periodicity along the "
            f"{axis}-axis, creating redundant grid points. Consider --grid {grid + 1}."
        )
    return None


def generate_surface_sites(
    host: Atoms,
    adsorbate: str,
    grid: int = 3,
    height: float = 2.0,
    min_dist: float = 1.2,
    orientations: Sequence[str] | None = None,
) -> list[CandidateSite]:
    """Generate candidate adsorption geometries on a uniform fractional (u, v) grid."""
    if grid < 1:
        raise ValueError("grid must be >= 1.")

    validate_slab_orientation(host)

    ads_template = build_adsorbate(adsorbate)
    if len(ads_template) == 1:
        orient_list = ["default"]
    else:
        orient_list = list(orientations) if orientations else ["upright"]
        for name in orient_list:
            orient_adsorbate(ads_template, name)

    host_positions = host.get_positions()
    z_top = float(np.max(host_positions[:, 2]))
    cell = host.get_cell()
    n_host = len(host)

    candidates: list[CandidateSite] = []
    idx = 0

    for i in range(grid):
        for j in range(grid):
            u = i / grid
            v = j / grid
            xy = u * cell[0] + v * cell[1]

            for orient_name in orient_list:
                ads = orient_adsorbate(ads_template, orient_name)
                ads_z_min = float(np.min(ads.get_positions()[:, 2]))
                shift = np.array([xy[0], xy[1], z_top + height - ads_z_min])
                ads.translate(shift)

                combined = host.copy()
                combined += ads

                too_close = False
                for ads_idx in range(n_host, len(combined)):
                    dists = combined.get_distances(ads_idx, range(n_host), mic=True)
                    if len(dists) > 0 and float(np.min(dists)) < min_dist:
                        too_close = True
                        break

                if not too_close:
                    idx += 1
                    candidates.append(
                        CandidateSite(
                            site_id=f"site_{idx:03d}",
                            atoms=combined,
                            grid_uv=(round(u, 4), round(v, 4)),
                            orientation=orient_name,
                        )
                    )

    return candidates


def site_fingerprint(atoms: Atoms, n_host: int, k_neighbors: int = 6) -> np.ndarray:
    """Compute a translation- and rotation-invariant local distance fingerprint."""
    symbols = np.array(atoms.get_chemical_symbols()[:n_host])
    unique_elements = sorted(set(symbols))
    ads_indices = list(range(n_host, len(atoms)))

    parts: list[np.ndarray] = []
    for ads_idx in ads_indices:
        all_dists = atoms.get_distances(ads_idx, range(n_host), mic=True)
        for elem in unique_elements:
            elem_dists = np.sort(all_dists[symbols == elem])
            take = min(k_neighbors, len(elem_dists))
            parts.append(elem_dists[:take])

    return np.concatenate(parts) if parts else np.array([], dtype=float)


def deduplicate_relaxed(
    records: Sequence[dict],
    n_host: int,
    energy_tol: float = 0.02,
    dist_tol: float = 0.15,
) -> list[dict]:
    """Rank relaxed structures (valid first, then by energy) and mark duplicates."""
    ranked = sorted(
        records,
        key=lambda r: (not bool(r.get("sanity_valid", True)), r["energy_ev"]),
    )
    unique_refs: list[tuple[str, bool, float, np.ndarray]] = []

    for rec in ranked:
        rec_valid = bool(rec.get("sanity_valid", True))
        fp = site_fingerprint(rec["atoms"], n_host=n_host)
        dup_of: str | None = None

        for ref_id, ref_valid, ref_energy, ref_fp in unique_refs:
            if rec_valid != ref_valid:
                continue
            same_energy = abs(rec["energy_ev"] - ref_energy) <= energy_tol
            same_geom = (
                fp.shape == ref_fp.shape
                and float(np.max(np.abs(fp - ref_fp))) <= dist_tol
            )
            if same_energy and same_geom:
                dup_of = ref_id
                break

        if dup_of is None:
            rec["is_unique"] = True
            rec["duplicate_of"] = ""
            unique_refs.append((rec["site_id"], rec_valid, rec["energy_ev"], fp))
        else:
            rec["is_unique"] = False
            rec["duplicate_of"] = dup_of

    valid_energies = [r["energy_ev"] for r in ranked if r.get("sanity_valid", True)]
    if valid_energies:
        min_energy = min(valid_energies)
    else:
        min_energy = ranked[0]["energy_ev"] if ranked else 0.0

    for rec in ranked:
        rec["rel_energy_ev"] = rec["energy_ev"] - min_energy

    return ranked
