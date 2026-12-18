"""MLIP calculator wrappers (CHGNet, MACE, optional D3) and ASE relaxation utilities."""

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
from mlip2dft.sites import build_adsorbate


@dataclass
class RelaxationResult:
    site_id: str
    energy_ev: float
    max_force_ev_a: float
    steps: int
    converged: bool
    wall_time_s: float
    atoms: Atoms


def _validate_cuda_device(dev: str, original: str, backend_name: str) -> str:
    """Validate that PyTorch CUDA is available and that an optional GPU index is in range."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            f"PyTorch with CUDA support is required to run {backend_name} on '{original}'."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA GPU was requested for {backend_name} ('{original}'), "
            "but torch.cuda.is_available() returned False."
        )

    if dev.startswith("cuda:"):
        try:
            idx = int(dev.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Invalid CUDA device specification: '{original}'.") from exc
        count = int(torch.cuda.device_count())
        if idx < 0 or idx >= count:
            raise RuntimeError(
                f"Requested CUDA device '{original}', but only {count} CUDA GPU(s) are visible."
            )

    return dev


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

    return _validate_cuda_device(dev, device, "CHGNet")


def resolve_mace_device(device: str = "auto") -> str:
    """Resolve MACE device automatically (CUDA GPU if available, otherwise CPU)."""
    dev = device.strip().lower()
    if dev == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    if dev == "cpu":
        return "cpu"

    if dev == "cuda" or dev.startswith("cuda:"):
        return _validate_cuda_device(dev, device, "MACE")

    raise ValueError(
        f"Unsupported device '{device}' for MACE. Use 'auto', 'cuda', 'cuda:<index>', or 'cpu'."
    )


def wrap_dispersion(
    calculator,
    dispersion: str = "none",
    *,
    device: str = "cpu",
    d3_xc: str = "pbe",
    d3_damping: str = "bj",
):
    """Optionally combine an MLIP calculator with analytical DFT-D3 dispersion."""
    key = (dispersion or "none").strip().lower()
    if key in ("none", ""):
        return calculator

    if key == "d3":
        try:
            from ase.calculators.mixing import SumCalculator
            from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        except ImportError as exc:
            raise ImportError(
                "DFT-D3 dispersion requires torch-dftd. Install with: pip install -e '.[d3]'"
            ) from exc

        d3_calc = TorchDFTD3Calculator(
            device=device,
            damping=d3_damping,
            xc=d3_xc,
        )
        return SumCalculator([calculator, d3_calc])

    raise ValueError(
        f"Unsupported dispersion correction: '{dispersion}'. Supported options: 'none', 'd3'."
    )


def load_calculator(
    model: str = "chgnet",
    device: str = "auto",
    *,
    mace_model: str = "medium",
    dispersion: str = "none",
    d3_xc: str = "pbe",
    d3_damping: str = "bj",
):
    """Load an ASE-compatible calculator for CHGNet (CUDA GPU), MACE (auto GPU/CPU), or EMT."""
    model_key = model.strip().lower()

    if model_key == "chgnet":
        resolved_device = resolve_chgnet_device(device)
        try:
            from chgnet.model.dynamics import CHGNetCalculator
        except ImportError as exc:
            raise ImportError(
                "CHGNet is not installed. Install with: pip install -e '.[chgnet]'"
            ) from exc
        base_calc = CHGNetCalculator(use_device=resolved_device)
        return wrap_dispersion(
            base_calc, dispersion, device=resolved_device, d3_xc=d3_xc, d3_damping=d3_damping
        )

    if model_key == "mace":
        resolved_device = resolve_mace_device(device)
        try:
            from mace.calculators import mace_mp
        except ImportError as exc:
            raise ImportError(
                "mace-torch is not installed. Install with: pip install -e '.[mace]'"
            ) from exc
        base_calc = mace_mp(model=mace_model, device=resolved_device, default_dtype="float32")
        return wrap_dispersion(
            base_calc, dispersion, device=resolved_device, d3_xc=d3_xc, d3_damping=d3_damping
        )

    if model_key == "emt":
        from ase.calculators.emt import EMT

        return wrap_dispersion(
            EMT(), dispersion, device="cpu", d3_xc=d3_xc, d3_damping=d3_damping
        )

    raise ValueError(
        f"Unsupported model backend: '{model}'. "
        "Supported backends: 'chgnet' (CUDA GPU), 'mace' (auto GPU/CPU), and 'emt' (offline tests)."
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
    *,
    dispersion: str = "none",
    mace_model: str | None = None,
) -> dict[str, Any]:
    """Collect software and hardware provenance for a screening run."""
    model_key = model.strip().lower()
    disp_key = (dispersion or "none").strip().lower()
    disp_suffix = "+D3" if disp_key == "d3" else ""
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
        model_display = f"CHGNet{disp_suffix}"
        device_label = f"{model_display} (CUDA GPU)"
    elif model_key == "mace":
        resolved_device = resolve_mace_device(device)
        if resolved_device.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    idx = int(resolved_device.split(":", 1)[1]) if ":" in resolved_device else 0
                    gpu_name = str(torch.cuda.get_device_name(idx))
            except Exception:
                gpu_name = None
            hw_tag = "CUDA GPU"
        else:
            hw_tag = "CPU"
        model_display = f"MACE{disp_suffix}"
        device_label = f"{model_display} ({hw_tag})"
    elif model_key == "emt":
        resolved_device = "cpu"
        model_display = f"EMT{disp_suffix}"
        device_label = f"{model_display} (CPU test)"
    else:
        model_display = f"{model}{disp_suffix}"
        device_label = f"{model_display} ({resolved_device})"

    return {
        "mlip2dft_version": __version__,
        "model": model_key,
        "model_display": model_display,
        "mace_model": mace_model if model_key == "mace" else None,
        "dispersion": disp_key,
        "device": resolved_device,
        "device_label": device_label,
        "gpu_name": gpu_name,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "ase_version": _pkg_version("ase"),
        "numpy_version": _pkg_version("numpy"),
        "chgnet_version": _pkg_version("chgnet") if model_key == "chgnet" else None,
        "mace_version": _pkg_version("mace-torch") if model_key == "mace" else None,
        "torch_version": _pkg_version("torch") if model_key in ("chgnet", "mace") else None,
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


def evaluate_reference_states(
    host: Atoms,
    adsorbate: str,
    calculator,
    *,
    relax_host: bool = False,
    relax_adsorbate: bool = True,
    fmax: float = 0.05,
    max_steps: int = 150,
    box_size: float = 15.0,
) -> dict[str, Any]:
    """Evaluate clean host slab and isolated adsorbate box references for E_ads."""
    # 1. Clean host slab
    host_work = host.copy()
    host_work.calc = calculator
    t0 = time.perf_counter()
    if relax_host:
        opt_h = BFGS(host_work, logfile=None)
        host_conv = bool(opt_h.run(fmax=fmax, steps=max_steps))
        host_steps = int(opt_h.nsteps)
    else:
        host_conv = True
        host_steps = 0
    host_energy = float(host_work.get_potential_energy())
    host_forces = host_work.get_forces()
    host_time = time.perf_counter() - t0

    host_out = host_work.copy()
    host_out.info["ref_role"] = "ref_host"
    host_out.info["mlip_energy_ev"] = host_energy
    host_out.arrays["mlip_forces"] = host_forces

    # 2. Isolated adsorbate centered in a cubic vacuum box
    ads_work = build_adsorbate(adsorbate)
    ads_work.set_cell([box_size, box_size, box_size])
    ads_work.set_pbc(True)
    ads_work.center()
    ads_work.calc = calculator

    t1 = time.perf_counter()
    if relax_adsorbate and len(ads_work) > 1:
        opt_a = BFGS(ads_work, logfile=None)
        ads_conv = bool(opt_a.run(fmax=fmax, steps=max_steps))
        ads_steps = int(opt_a.nsteps)
    else:
        ads_conv = True
        ads_steps = 0
    ads_energy = float(ads_work.get_potential_energy())
    ads_forces = ads_work.get_forces()
    ads_time = time.perf_counter() - t1

    ads_out = ads_work.copy()
    ads_out.info["ref_role"] = "ref_adsorbate"
    ads_out.info["mlip_energy_ev"] = ads_energy
    ads_out.arrays["mlip_forces"] = ads_forces

    return {
        "adsorbate": adsorbate,
        "box_size_a": float(box_size),
        "host_energy_ev": host_energy,
        "host_converged": host_conv,
        "host_steps": host_steps,
        "host_wall_time_s": round(host_time, 4),
        "adsorbate_energy_ev": ads_energy,
        "adsorbate_converged": ads_conv,
        "adsorbate_steps": ads_steps,
        "adsorbate_wall_time_s": round(ads_time, 4),
        "host_atoms": host_out,
        "adsorbate_atoms": ads_out,
    }
