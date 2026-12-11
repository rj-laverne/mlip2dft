"""MLIP calculator wrappers and ASE geometry relaxation utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.optimize import BFGS


@dataclass
class RelaxationResult:
    site_id: str
    energy_ev: float
    max_force_ev_a: float
    steps: int
    converged: bool
    wall_time_s: float
    atoms: Atoms


def load_calculator(model: str, device: str = "auto"):
    """Load an ASE-compatible calculator for the requested backend."""
    model_key = model.lower()

    if model_key == "chgnet":
        try:
            from chgnet.model.dynamics import CHGNetCalculator
        except ImportError as exc:
            raise ImportError(
                "CHGNet is not installed. Install with: pip install chgnet"
            ) from exc
        use_device = None if device == "auto" else device
        return CHGNetCalculator(use_device=use_device)

    if model_key == "mace":
        try:
            from mace.calculators import mace_mp
        except ImportError as exc:
            raise ImportError(
                "mace-torch is not installed. Install with: pip install mace-torch"
            ) from exc
        mace_device = "cuda" if device == "auto" else device
        return mace_mp(model="medium", device=mace_device, default_dtype="float32")

    if model_key == "emt":
        from ase.calculators.emt import EMT
        return EMT()

    raise ValueError(f"Unsupported model backend: '{model}'.")


def relax_candidate(
    site_id: str,
    atoms: Atoms,
    calculator,
    n_host: int,
    fmax: float = 0.05,
    max_steps: int = 150,
    fix_host: bool = False,
) -> RelaxationResult:
    """Relax a candidate structure with BFGS and record timing and convergence."""
    work = atoms.copy()
    if fix_host:
        work.set_constraint(FixAtoms(indices=list(range(n_host))))

    work.calc = calculator
    t0 = time.perf_counter()
    opt = BFGS(work, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=max_steps))
    wall_time = time.perf_counter() - t0

    energy = float(work.get_potential_energy())
    forces = work.get_forces()
    max_force = float(np.max(np.linalg.norm(forces, axis=1)))

    # Store final energy/forces cleanly on a calculator-free copy for extxyz export
    out_atoms = work.copy()
    out_atoms.info["site_id"] = site_id
    out_atoms.info["mlip_energy_ev"] = energy
    out_atoms.info["mlip_max_force_ev_a"] = max_force
    out_atoms.info["mlip_wall_time_s"] = wall_time
    out_atoms.arrays["mlip_forces"] = forces

    return RelaxationResult(
        site_id=site_id,
        energy_ev=energy,
        max_force_ev_a=max_force,
        steps=int(opt.nsteps),
        converged=converged,
        wall_time_s=wall_time,
        atoms=out_atoms,
    )
