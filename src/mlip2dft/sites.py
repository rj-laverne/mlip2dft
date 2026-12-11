"""Candidate adsorption site generation and geometry deduplication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.data import chemical_symbols


@dataclass
class CandidateSite:
    site_id: str
    atoms: Atoms
    grid_uv: tuple[float, float]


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


def generate_surface_sites(
    host: Atoms,
    adsorbate: str,
    grid: int = 3,
    height: float = 2.0,
    min_dist: float = 1.2,
) -> list[CandidateSite]:
    """Generate candidate adsorption geometries on a uniform fractional (u, v) grid."""
    if grid < 1:
        raise ValueError("grid must be >= 1.")

    ads_template = build_adsorbate(adsorbate)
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

            ads = ads_template.copy()
            ads_z_min = float(np.min(ads.get_positions()[:, 2]))
            shift = np.array([xy[0], xy[1], z_top + height - ads_z_min])
            ads.translate(shift)

            combined = host.copy()
            combined += ads

            # Reject unphysical overlaps using periodic minimum-image distances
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
    """Rank relaxed structures by energy and mark symmetry/geometry duplicates."""
    ranked = sorted(records, key=lambda r: r["energy_ev"])
    unique_refs: list[tuple[str, float, np.ndarray]] = []

    for rec in ranked:
        fp = site_fingerprint(rec["atoms"], n_host=n_host)
        dup_of: str | None = None

        for ref_id, ref_energy, ref_fp in unique_refs:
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
            unique_refs.append((rec["site_id"], rec["energy_ev"], fp))
        else:
            rec["is_unique"] = False
            rec["duplicate_of"] = dup_of

    min_energy = ranked[0]["energy_ev"] if ranked else 0.0
    for rec in ranked:
        rec["rel_energy_ev"] = rec["energy_ev"] - min_energy

    return ranked
