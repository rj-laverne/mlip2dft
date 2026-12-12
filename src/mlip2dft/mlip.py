"""CHGNet (CUDA GPU) calculator wrapper and ASE geometry relaxation utilities."""

from __future__ import annotations

import platform
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from mlip2dft import __version__


@dataclass
class RelaxationResult:
    site_id: str
    energy_ev: float
    max_force_ev_a: float
    steps: int
    converged: bool
    wall_time_s: float
    atoms: Atoms


def resolve_chgnet_device(device: str = "cuda") -> str:
    """Validate and resolve a CUDA GPU device string for CHGNet."""
    dev = device.strip().lower()
    if dev == "auto":
        dev = "cuda"

    if dev != "cuda" and not dev.startswith("cuda:"):
        raise ValueError(
            f"CHGNet in mlip2dft requires a CUDA GPU (got device='{device}'). "
            "Use --device cuda or --device cuda:<index>."
        )

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch with CUDA support is required to run CHGNet."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for CHGNet in mlip2dft, "
            "but torch.cuda.is_available() returned False."
        )

    if dev.startswith("cuda:"):
        try:
            idx = int(dev.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Invalid CUDA device specification: '{device}'.") from exc
        count = int(torch.cuda.device_count())
        if idx < 0 or idx >= count:
            raise RuntimeError(
                f"Requested CUDA device '{device}', but only {count} CUDA GPU(s) are visible."
            )

    return dev


def load_calculator(model: str = "chgnet", device: str = "cuda"):
    """Load an ASE-compatible calculator for CHGNet (CUDA GPU) or EMT (offline tests)."""
    model_key = model.strip().lower()

    if model_key == "chgnet":
        resolved_device = resolve_chgnet_device(device)
        try:
            from chgnet.model.dynamics import CHGNetCalculator
        except ImportError as exc:
            raise ImportError(
                "CHGNet is not installed. Install with: pip install -e '.[chgnet]'"
            ) from exc
        return CHGNetCalculator(use_device=resolved_device)

    if model_key == "emt":
        from ase.calculators.emt import EMT

        return EMT()

    raise ValueError(
        f"Unsupported model backend: '{model}'. "
        "Supported backends: 'chgnet' (CUDA GPU) and 'emt' (offline testing only)."
    )


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect_runtime_metadata(
    model: str,
    device: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect software and hardware provenance for a screening run."""
    model_key = model.strip().lower()
    gpu_name: str | None = None
    resolved_device = device.strip().lower()

    if model_key == "chgnet":
        resolved_device = "cuda" if resolved_device == "auto" else resolved_device
        try:
            import torch

            if torch.cuda.is_available():
                idx = int(resolved_device.split(":", 1)[1]) if ":" in resolved_device else 0
                gpu_name = str(torch.cuda.get_device_name(idx))
        except Exception:
            gpu_name = None
        device_label = "CHGNet (CUDA GPU)"
    elif model_key == "emt":
        resolved_device = "cpu"
        device_label = "EMT (CPU test)"
    else:
        device_label = f"{model} ({resolved_device})"

    return {
        "mlip2dft_version": __version__,
        "model": model_key,
        "device": resolved_device,
        "device_label": device_label,
        "gpu_name": gpu_name,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "ase_version": _pkg_version("ase"),
        "numpy_version": _pkg_version("numpy"),
        "chgnet_version": _pkg_version("chgnet") if model_key == "chgnet" else None,
        "torch_version": _pkg_version("torch") if model_key == "chgnet" else None,
        "parameters": parameters or {},
    }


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
