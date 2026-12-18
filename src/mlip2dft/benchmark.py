"""Benchmark MLIP predictions (CHGNet, MACE) against completed Quantum ESPRESSO DFT runs."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.io import read

_QE_WALL_RE = re.compile(
    r"PWSCF\s*:\s*.*?CPU\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*([\d.]+)s\s+WALL"
)


def is_qe_completed(pw_out: Path) -> bool:
    """Return True if Quantum ESPRESSO printed its standard 'JOB DONE.' footer."""
    text = pw_out.read_text(encoding="utf-8", errors="ignore")
    return "JOB DONE." in text


def _detect_qe_mode(pw_out: Path, n_frames: int) -> str:
    """Classify a QE output as ionic relaxation ('relax') or single-point ('scf')."""
    if n_frames > 1:
        return "relax"
    text = pw_out.read_text(encoding="utf-8", errors="ignore")
    if "BFGS Geometry Optimization" in text or "Begin final coordinates" in text:
        return "relax"
    return "scf"


def parse_qe_wall_time(job_dir: Path, pw_out: Path) -> float | None:
    """Read wall time from timing.json if present, else parse QE's WALL footer."""
    timing_file = job_dir / "timing.json"
    if timing_file.is_file():
        data = json.loads(timing_file.read_text(encoding="utf-8"))
        if "wall_time_s" in data:
            return float(data["wall_time_s"])

    text = pw_out.read_text(encoding="utf-8", errors="ignore")
    matches = _QE_WALL_RE.findall(text)
    if not matches:
        return None
    hours, minutes, seconds = matches[-1]
    total = float(seconds)
    if minutes:
        total += 60.0 * int(minutes)
    if hours:
        total += 3600.0 * int(hours)
    return total


def periodic_rmsd(atoms_a: Atoms, atoms_b: Atoms) -> float:
    """Compute true minimum-image RMSD (Angstrom) using ASE find_mic after removing translation."""
    if len(atoms_a) != len(atoms_b):
        raise ValueError("Atom count mismatch between MLIP and DFT structures.")
    if len(atoms_a) == 0:
        return 0.0

    dcart_raw = atoms_b.get_positions() - atoms_a.get_positions()
    pbc = atoms_a.pbc if np.any(atoms_a.pbc) else (abs(atoms_a.get_volume()) > 1e-8)
    if np.any(pbc):
        dcart, _ = find_mic(dcart_raw, atoms_a.get_cell(), pbc=pbc)
    else:
        dcart = dcart_raw
    dcart = dcart - np.mean(dcart, axis=0)
    return float(np.sqrt(np.mean(np.sum(dcart**2, axis=1))))


def _load_device_label(mlip_path: Path) -> str:
    meta_file = mlip_path / "run_metadata.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            label = str(meta.get("device_label", "")).strip()
            if label:
                return label
        except Exception:
            pass
    return "CHGNet (CUDA GPU)"


def _load_model_display(mlip_path: Path, device_label: str) -> str:
    meta_file = mlip_path / "run_metadata.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            disp = str(meta.get("model_display", "")).strip()
            if disp:
                return disp
        except Exception:
            pass
    return device_label.split(" (", 1)[0].strip() or "MLIP"


def _load_reference_energies(
    mlip_path: Path,
    dft_path: Path,
    *,
    require_job_done: bool = True,
) -> dict[str, float] | None:
    """Load MLIP and DFT reference energies for E_ads when both reference decks exist."""
    ref_json = mlip_path / "references.json"
    host_pw = dft_path / "ref_host" / "pw.out"
    ads_pw = dft_path / "ref_adsorbate" / "pw.out"
    if not (ref_json.is_file() and host_pw.is_file() and ads_pw.is_file()):
        return None

    for pw_file in (host_pw, ads_pw):
        if require_job_done and not is_qe_completed(pw_file):
            raise ValueError(
                f"Incomplete reference Quantum ESPRESSO output (missing 'JOB DONE.'): {pw_file}"
            )

    ref_data = json.loads(ref_json.read_text(encoding="utf-8"))
    host_frames = read(host_pw, format="espresso-out", index=":")
    ads_frames = read(ads_pw, format="espresso-out", index=":")
    if not isinstance(host_frames, list):
        host_frames = [host_frames]
    if not isinstance(ads_frames, list):
        ads_frames = [ads_frames]
    if not host_frames or not ads_frames:
        raise ValueError("Failed to parse converged DFT reference frames for E_ads.")

    return {
        "mlip_host_ev": float(ref_data["host_energy_ev"]),
        "mlip_ads_ev": float(ref_data["adsorbate_energy_ev"]),
        "dft_host_ev": float(host_frames[-1].get_potential_energy()),
        "dft_ads_ev": float(ads_frames[-1].get_potential_energy()),
    }


def _generate_plot(
    rows: list[dict[str, Any]],
    all_mlip_f: np.ndarray,
    all_dft_f: np.ndarray,
    summary: dict[str, Any],
    out_png: Path,
) -> bool:
    """Generate a publication-grade 3-panel MLIP vs. DFT benchmark figure (300 DPI)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    model_name = summary.get("mlip_model_display", "MLIP")

    with plt.rc_context({"font.size": 9.5}):
        fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), dpi=300)

        # Panel 1: Site Ranking (paired marker + residual stem plot; keeps 0.00 eV ground state visible)
        ax = axes[0]
        labels = [r["site_id"] for r in rows]
        x = np.arange(len(labels))
        mlip_y = np.array([r["mlip_rel_ev"] for r in rows], dtype=float)
        dft_y = np.array([r["dft_rel_ev"] for r in rows], dtype=float)
        y_max = float(max(mlip_y.max(), dft_y.max(), 0.05))

        ax.axhline(0.0, color="#718096", linestyle=":", linewidth=1.1, zorder=1)
        for xi, ym, yd in zip(x, mlip_y, dft_y):
            ax.plot([xi, xi], [ym, yd], color="#a0aec0", linewidth=2.0, zorder=2)

        ax.scatter(
            x,
            dft_y,
            s=105,
            marker="D",
            color="#dd6b20",
            edgecolor="white",
            linewidth=0.8,
            label="DFT (QE)",
            zorder=4,
        )
        ax.scatter(
            x,
            mlip_y,
            s=58,
            marker="o",
            color="#2b6cb0",
            edgecolor="white",
            linewidth=0.8,
            label=model_name,
            zorder=5,
        )

        for xi, r, ym, yd in zip(x, rows, mlip_y, dft_y):
            top_y = max(ym, yd)
            if abs(ym) < 1e-6 and abs(yd) < 1e-6:
                ax.annotate(
                    "GS\n(0 meV)",
                    xy=(xi, 0.0),
                    xytext=(0, 12),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#2d3748",
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "#edf2f7",
                        "edgecolor": "#cbd5e0",
                        "lw": 0.8,
                    },
                )
            else:
                err = r["rel_err_mev"]
                ax.annotate(
                    f"{err:+.1f} meV",
                    xy=(xi, top_y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#4a5568",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right")
        ax.set_xlim(-0.55, len(labels) - 0.45)
        ax.set_ylim(-0.12 * y_max, 1.25 * y_max)
        ax.set_ylabel(r"Relative Energy $\Delta E = E - E_{\min}$ (eV)")
        ax.set_title(f"Site Ranking (MAE = {summary['delta_e_mae_mev']:.1f} meV)", fontweight="bold")
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Panel 2: Atomic force parity on MLIP-relaxed geometries
        ax = axes[1]
        if all_mlip_f.size > 0 and all_dft_f.size > 0:
            f_min = float(min(all_mlip_f.min(), all_dft_f.min()))
            f_max = float(max(all_mlip_f.max(), all_dft_f.max()))
            pad = max(0.08 * (f_max - f_min), 0.06)
            lims = [f_min - pad, f_max + pad]
            ax.axhspan(
                -0.05,
                0.05,
                color="#bee3f8",
                alpha=0.45,
                zorder=0,
                label=r"$|F_{\mathrm{MLIP}}| \leq 0.05$ eV/Å",
            )
            ax.axhline(0.0, color="#cbd5e0", linewidth=0.8, zorder=1)
            ax.axvline(0.0, color="#cbd5e0", linewidth=0.8, zorder=1)
            ax.plot(lims, lims, "--", color="#718096", linewidth=1.2, zorder=2, label="y = x")
            ax.scatter(
                all_dft_f,
                all_mlip_f,
                s=22,
                alpha=0.75,
                color="#2f855a",
                edgecolors="white",
                linewidth=0.3,
                zorder=3,
            )
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.text(
                0.05,
                0.94,
                f"MAE:  {summary['force_mae_ev_a']:.3f} eV/Å\nRMSE: {summary['force_rmse_ev_a']:.3f} eV/Å",
                transform=ax.transAxes,
                va="top",
                fontsize=8.3,
                bbox={
                    "boxstyle": "round,pad=0.32",
                    "facecolor": "white",
                    "edgecolor": "#cbd5e0",
                    "alpha": 0.92,
                },
            )
            ax.legend(frameon=False, loc="lower right", fontsize=7.8)
        ax.set_xlabel("DFT Residual Force Component (eV/Å)")
        ax.set_ylabel(f"{model_name} Force Component (eV/Å)")
        ax.set_title("Force Parity on MLIP Geometries", fontweight="bold")
        ax.grid(linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Panel 3: Wall-clock timing (log scale)
        ax = axes[2]
        width = 0.36
        mlip_times = [r["mlip_wall_time_s"] for r in rows]
        dft_times = [r["dft_wall_time_s"] for r in rows]
        mlip_label = summary.get("mlip_device_label", "CHGNet (CUDA GPU)")
        if all(t is not None and t > 0 for t in dft_times):
            bars_m = ax.bar(
                x - width / 2,
                mlip_times,
                width,
                label=mlip_label,
                color="#2b6cb0",
                edgecolor="white",
                linewidth=0.5,
            )
            bars_d = ax.bar(
                x + width / 2,
                dft_times,
                width,
                label="DFT (QE)",
                color="#dd6b20",
                edgecolor="white",
                linewidth=0.5,
            )
            ax.set_yscale("log")
            y_lo = min(min(mlip_times), min(dft_times)) * 0.45
            y_hi = max(max(mlip_times), max(dft_times)) * 5.5
            ax.set_ylim(y_lo, y_hi)

            for b in bars_m:
                h = b.get_height()
                ax.annotate(
                    f"{h:.2f}s",
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#2b6cb0",
                )
            for b in bars_d:
                h = b.get_height()
                ax.annotate(
                    f"{h:.0f}s",
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#c05621",
                )

            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=18, ha="right")
            ax.set_ylabel("Wall-Clock Time (s, log scale)")
            speedup = summary.get("speedup_per_site")
            title_s = f"Speedup ({speedup:.0f}x faster)" if speedup else "Wall-Clock Time"
            ax.set_title(title_s, fontweight="bold")
            ax.legend(frameon=False, loc="upper right", fontsize=8.0)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        else:
            ax.text(0.5, 0.5, "DFT wall times\nnot available", ha="center", va="center")
            ax.set_axis_off()

        fig.tight_layout(w_pad=2.2)
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return True


def _write_markdown_report(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    out_md: Path,
) -> None:
    dft_mode = summary.get("dft_mode", "scf")
    if dft_mode == "scf":
        mode_desc = "Single-point SCF (fixed MLIP geometries; energies & forces evaluated at identical coordinates)"
    elif dft_mode == "relax":
        mode_desc = "Ionic relaxation (forces compared on initial MLIP geometry; energy & RMSD on final DFT-relaxed geometry)"
    else:
        mode_desc = "Mixed (single-point SCF and ionic relaxation jobs)"

    mean_rmsd = summary.get("mean_rmsd_a")
    rmsd_line = (
        f"{mean_rmsd:.4f} Å"
        if mean_rmsd is not None
        else "N/A (single-point SCF; atomic positions fixed)"
    )

    lines = [
        "# MLIP vs. DFT Benchmark Summary",
        "",
        f"- **Sites benchmarked:** {summary['n_sites']}",
        f"- **DFT calculation mode:** {mode_desc}",
        f"- **MLIP backend:** {summary.get('mlip_device_label', 'CHGNet (CUDA GPU)')}",
        f"- **Ground-state site match:** {'Yes' if summary['ground_state_match'] else 'No'} "
        f"(MLIP: `{summary['mlip_best_site']}`, DFT: `{summary['dft_best_site']}`)",
        f"- **Exact full rank-order match:** {'Yes' if summary['rank_order_exact_match'] else 'No'}",
        f"- **Relative energy ($\\Delta E$) MAE:** {summary['delta_e_mae_mev']:.2f} meV "
        f"({summary['delta_e_mae_ev']:.4f} eV)",
    ]
    if summary.get("e_ads_mae_mev") is not None:
        lines.append(
            f"- **Adsorption energy ($E_{{\\text{{ads}}}}$) MAE / RMSE:** "
            f"{summary['e_ads_mae_mev']:.2f} / {summary['e_ads_rmse_mev']:.2f} meV"
        )
    lines.extend(
        [
            f"- **Force MAE / RMSE (on MLIP geometries):** {summary['force_mae_ev_a']:.4f} / {summary['force_rmse_ev_a']:.4f} eV/Å",
            f"- **Mean structural RMSD:** {rmsd_line}",
        ]
    )
    if summary.get("speedup_per_site") is not None:
        lines.append(
            f"- **Per-site wall-clock speedup (local hardware):** {summary['speedup_per_site']:.1f}x"
        )

    has_e_ads = summary.get("e_ads_mae_mev") is not None
    if has_e_ads:
        lines.extend(
            [
                "",
                "| Site | Mode | MLIP ΔE (eV) | DFT ΔE (eV) | ΔE Err (meV) | MLIP E_ads (eV) | DFT E_ads (eV) | E_ads Err (meV) | Force MAE (eV/Å) | RMSD (Å) | MLIP (s) | DFT (s) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "| Site | Mode | MLIP ΔE (eV) | DFT ΔE (eV) | Error (meV) | Force MAE (eV/Å) | RMSD (Å) | MLIP (s) | DFT (s) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )

    for r in rows:
        dft_t = f"{r['dft_wall_time_s']:.1f}" if r["dft_wall_time_s"] is not None else "N/A"
        rmsd_s = f"{r['rmsd_a']:.4f}" if r["rmsd_a"] is not None else "N/A (SCF)"
        if has_e_ads:
            lines.append(
                f"| `{r['site_id']}` | `{r['dft_mode']}` | {r['mlip_rel_ev']:.4f} | {r['dft_rel_ev']:.4f} | "
                f"{r['rel_err_mev']:+.1f} | {r['mlip_e_ads_ev']:.4f} | {r['dft_e_ads_ev']:.4f} | "
                f"{r['e_ads_err_mev']:+.1f} | {r['force_mae_ev_a']:.4f} | {rmsd_s} | "
                f"{r['mlip_wall_time_s']:.2f} | {dft_t} |"
            )
        else:
            lines.append(
                f"| `{r['site_id']}` | `{r['dft_mode']}` | {r['mlip_rel_ev']:.4f} | {r['dft_rel_ev']:.4f} | "
                f"{r['rel_err_mev']:+.1f} | {r['force_mae_ev_a']:.4f} | {rmsd_s} | "
                f"{r['mlip_wall_time_s']:.2f} | {dft_t} |"
            )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark_analysis(
    mlip_dir: str | Path,
    dft_dir: str | Path,
    output_dir: str | Path,
    *,
    require_job_done: bool = True,
) -> dict[str, Any]:
    """Compare MLIP screening results against finished QE pw.out calculations."""
    mlip_path = Path(mlip_dir)
    dft_path = Path(dft_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    unique_csv = mlip_path / "candidates_unique.csv"
    struct_dir = mlip_path / "structures"
    if not unique_csv.is_file():
        raise FileNotFoundError(f"Missing {unique_csv}.")

    device_label = _load_device_label(mlip_path)
    model_display = _load_model_display(mlip_path, device_label)
    ref_energies = _load_reference_energies(
        mlip_path, dft_path, require_job_done=require_job_done
    )

    with unique_csv.open("r", encoding="utf-8") as fh:
        unique_rows = list(csv.DictReader(fh))

    matched: list[dict[str, Any]] = []
    all_mlip_forces: list[np.ndarray] = []
    all_dft_forces: list[np.ndarray] = []

    for row in unique_rows:
        rank = int(row["rank"])
        site_id = row["site_id"]
        job_name = f"rank_{rank:02d}_{site_id}"
        job_dir = dft_path / job_name
        pw_out = job_dir / "pw.out"

        if not pw_out.is_file():
            continue

        if require_job_done and not is_qe_completed(pw_out):
            raise ValueError(
                f"Incomplete Quantum ESPRESSO output (missing 'JOB DONE.'): {pw_out}"
            )

        extxyz = struct_dir / f"{job_name}.extxyz"
        if not extxyz.is_file():
            raise FileNotFoundError(f"Missing MLIP structure file: {extxyz}")

        mlip_atoms = read(extxyz)
        dft_frames = read(pw_out, format="espresso-out", index=":")
        if not isinstance(dft_frames, list):
            dft_frames = [dft_frames]
        if not dft_frames:
            raise ValueError(f"No converged DFT frames parsed from {pw_out}")

        dft_mode = _detect_qe_mode(pw_out, len(dft_frames))
        first_frame = dft_frames[0]
        final_frame = dft_frames[-1]

        dft_energy = float(final_frame.get_potential_energy())
        mlip_energy = float(row["energy_ev"])

        dft_forces = np.asarray(first_frame.get_forces(), dtype=float)
        mlip_forces = np.asarray(mlip_atoms.arrays["mlip_forces"], dtype=float)
        f_diff = mlip_forces - dft_forces
        f_mae = float(np.mean(np.abs(f_diff)))
        f_rmse = float(np.sqrt(np.mean(f_diff**2)))

        all_mlip_forces.append(mlip_forces.ravel())
        all_dft_forces.append(dft_forces.ravel())

        rmsd: float | None = (
            periodic_rmsd(mlip_atoms, final_frame) if dft_mode == "relax" else None
        )
        dft_wall = parse_qe_wall_time(job_dir, pw_out)

        entry: dict[str, Any] = {
            "mlip_rank": rank,
            "site_id": site_id,
            "dft_mode": dft_mode,
            "mlip_energy_ev": mlip_energy,
            "dft_energy_ev": dft_energy,
            "force_mae_ev_a": f_mae,
            "force_rmse_ev_a": f_rmse,
            "rmsd_a": rmsd,
            "mlip_wall_time_s": float(row["wall_time_s"]),
            "dft_wall_time_s": dft_wall,
        }
        if ref_energies is not None:
            mlip_eads = mlip_energy - ref_energies["mlip_host_ev"] - ref_energies["mlip_ads_ev"]
            dft_eads = dft_energy - ref_energies["dft_host_ev"] - ref_energies["dft_ads_ev"]
            entry["mlip_e_ads_ev"] = mlip_eads
            entry["dft_e_ads_ev"] = dft_eads
            entry["e_ads_err_ev"] = mlip_eads - dft_eads
            entry["e_ads_err_mev"] = 1000.0 * (mlip_eads - dft_eads)
        matched.append(entry)

    if not matched:
        raise FileNotFoundError(
            f"No completed QE pw.out files found under {dft_path} matching {unique_csv}."
        )

    min_mlip = min(r["mlip_energy_ev"] for r in matched)
    min_dft = min(r["dft_energy_ev"] for r in matched)

    for r in matched:
        r["mlip_rel_ev"] = r["mlip_energy_ev"] - min_mlip
        r["dft_rel_ev"] = r["dft_energy_ev"] - min_dft
        r["rel_err_ev"] = r["mlip_rel_ev"] - r["dft_rel_ev"]
        r["rel_err_mev"] = 1000.0 * r["rel_err_ev"]

    mlip_order = [r["site_id"] for r in sorted(matched, key=lambda x: x["mlip_energy_ev"])]
    dft_order = [r["site_id"] for r in sorted(matched, key=lambda x: x["dft_energy_ev"])]

    pooled_mlip_f = np.concatenate(all_mlip_forces)
    pooled_dft_f = np.concatenate(all_dft_forces)
    pooled_diff = pooled_mlip_f - pooled_dft_f

    modes = {r["dft_mode"] for r in matched}
    overall_mode = next(iter(modes)) if len(modes) == 1 else "mixed"

    relax_rmsds = [r["rmsd_a"] for r in matched if r["rmsd_a"] is not None]
    mean_rmsd = round(float(np.mean(relax_rmsds)), 5) if relax_rmsds else None

    delta_e_mae_ev = float(np.mean([abs(r["rel_err_ev"]) for r in matched]))
    valid_dft_times = [r["dft_wall_time_s"] for r in matched if r["dft_wall_time_s"] is not None]
    speedup = None
    if len(valid_dft_times) == len(matched):
        total_mlip_t = sum(r["mlip_wall_time_s"] for r in matched)
        total_dft_t = sum(valid_dft_times)
        if total_mlip_t > 0:
            speedup = round(total_dft_t / total_mlip_t, 2)

    summary: dict[str, Any] = {
        "n_sites": len(matched),
        "dft_mode": overall_mode,
        "mlip_device_label": device_label,
        "mlip_model_display": model_display,
        "mlip_best_site": mlip_order[0],
        "dft_best_site": dft_order[0],
        "ground_state_match": mlip_order[0] == dft_order[0],
        "rank_order_exact_match": mlip_order == dft_order,
        "delta_e_mae_ev": round(delta_e_mae_ev, 6),
        "delta_e_mae_mev": round(1000.0 * delta_e_mae_ev, 3),
        "force_mae_ev_a": round(float(np.mean(np.abs(pooled_diff))), 5),
        "force_rmse_ev_a": round(float(np.sqrt(np.mean(pooled_diff**2))), 5),
        "mean_rmsd_a": mean_rmsd,
        "speedup_per_site": speedup,
    }

    if ref_energies is not None:
        e_ads_errs = np.array([r["e_ads_err_ev"] for r in matched], dtype=float)
        summary["e_ads_mae_ev"] = round(float(np.mean(np.abs(e_ads_errs))), 6)
        summary["e_ads_mae_mev"] = round(float(1000.0 * np.mean(np.abs(e_ads_errs))), 3)
        summary["e_ads_rmse_mev"] = round(float(1000.0 * np.sqrt(np.mean(e_ads_errs**2))), 3)

    csv_fields = [
        "mlip_rank",
        "site_id",
        "dft_mode",
        "mlip_energy_ev",
        "dft_energy_ev",
        "mlip_rel_ev",
        "dft_rel_ev",
        "rel_err_mev",
    ]
    if ref_energies is not None:
        csv_fields.extend(["mlip_e_ads_ev", "dft_e_ads_ev", "e_ads_err_mev"])
    csv_fields.extend(
        [
            "force_mae_ev_a",
            "force_rmse_ev_a",
            "rmsd_a",
            "mlip_wall_time_s",
            "dft_wall_time_s",
        ]
    )

    with (out_path / "benchmark_sites.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for r in matched:
            row_out = {k: ("" if r.get(k) is None else r[k]) for k in csv_fields}
            writer.writerow(row_out)

    (out_path / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_markdown_report(matched, summary, out_path / "benchmark_summary.md")
    plotted = _generate_plot(
        matched, pooled_mlip_f, pooled_dft_f, summary, out_path / "benchmark_plot.png"
    )
    summary["plot_generated"] = plotted
    return summary
