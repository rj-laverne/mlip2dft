"""Post-relaxation physical sanity checks for MLIP-screened adsorption structures."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.data import covalent_radii


@dataclass(frozen=True)
class SanityReport:
    """Result of physical validity checks on a relaxed adsorbate-host structure."""

    is_valid: bool
    status: str
    min_ads_host_dist_a: float
    max_bond_stretch_ratio: float
    reasons: list[str] = field(default_factory=list)


def check_relaxed_geometry(
    initial: Atoms,
    relaxed: Atoms,
    n_host: int,
    *,
    min_ads_host_dist: float = 0.9,
    max_ads_host_dist: float = 3.5,
    bond_stretch_tol: float = 1.5,
    bond_cutoff_scale: float = 1.25,
    min_intra_dist: float = 0.6,
) -> SanityReport:
    """Validate that a relaxed candidate did not desorb, clash, or dissociate.

    Parameters
    ----------
    initial:
        Pre-relaxation combined host + adsorbate structure.
    relaxed:
        Post-relaxation combined host + adsorbate structure.
    n_host:
        Number of atoms belonging to the host substrate (first ``n_host`` atoms).
    min_ads_host_dist:
        Minimum allowed distance (A) between any adsorbate atom and any host atom.
    max_ads_host_dist:
        Maximum allowed minimum-contact distance (A) before flagging desorption.
    bond_stretch_tol:
        Maximum allowed ratio (d_relaxed / d_initial) for initially bonded
        intramolecular adsorbate pairs before flagging dissociation.
    bond_cutoff_scale:
        Scale factor applied to the sum of covalent radii to detect initial bonds.
    min_intra_dist:
        Minimum allowed distance (A) between any two adsorbate atoms after relaxation.
    """
    if len(initial) != len(relaxed):
        raise ValueError(
            f"Atom count mismatch between initial ({len(initial)}) and relaxed ({len(relaxed)})."
        )
    if n_host <= 0 or n_host >= len(relaxed):
        raise ValueError(
            f"Invalid n_host={n_host} for structure with {len(relaxed)} atoms."
        )

    use_mic_rel = bool(np.any(relaxed.pbc))
    use_mic_init = bool(np.any(initial.pbc))

    host_idx = list(range(n_host))
    ads_idx = list(range(n_host, len(relaxed)))

    # 1. Minimum adsorbate-host contact distance
    min_contact = float("inf")
    for idx in ads_idx:
        dists = relaxed.get_distances(idx, host_idx, mic=use_mic_rel)
        local_min = float(np.min(dists))
        if local_min < min_contact:
            min_contact = local_min

    flags: list[str] = []
    reasons: list[str] = []

    if min_contact > max_ads_host_dist:
        flags.append("desorbed")
        reasons.append(
            f"min adsorbate-host distance {min_contact:.2f} A > {max_ads_host_dist:.2f} A"
        )
    elif min_contact < min_ads_host_dist:
        flags.append("clashed")
        reasons.append(
            f"min adsorbate-host distance {min_contact:.2f} A < {min_ads_host_dist:.2f} A"
        )

    # 2. Intramolecular integrity checks (for multi-atom adsorbates)
    max_stretch = 1.0
    if len(ads_idx) >= 2:
        numbers = initial.get_atomic_numbers()
        dissociated = False
        collapsed = False

        for pos_a in range(len(ads_idx)):
            i = ads_idx[pos_a]
            for pos_b in range(pos_a + 1, len(ads_idx)):
                j = ads_idx[pos_b]
                d_init = float(initial.get_distance(i, j, mic=use_mic_init))
                d_rel = float(relaxed.get_distance(i, j, mic=use_mic_rel))

                if d_rel < min_intra_dist:
                    collapsed = True
                    reasons.append(
                        f"intramolecular collapse ({i}-{j}): {d_rel:.2f} A < {min_intra_dist:.2f} A"
                    )

                r_cut = bond_cutoff_scale * (
                    float(covalent_radii[numbers[i]]) + float(covalent_radii[numbers[j]])
                )
                if d_init <= r_cut and d_init > 0.0:
                    ratio = d_rel / d_init
                    if ratio > max_stretch:
                        max_stretch = ratio
                    if ratio > bond_stretch_tol:
                        dissociated = True
                        reasons.append(
                            f"bond ({i}-{j}) stretched {ratio:.2f}x ({d_init:.2f} -> {d_rel:.2f} A)"
                        )

        if dissociated:
            flags.append("dissociated")
        if collapsed:
            flags.append("collapsed")

    is_valid = len(flags) == 0
    status = "ok" if is_valid else ",".join(flags)
    return SanityReport(
        is_valid=is_valid,
        status=status,
        min_ads_host_dist_a=min_contact,
        max_bond_stretch_ratio=max_stretch,
        reasons=reasons,
    )
