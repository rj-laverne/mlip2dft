"""Benchmark MLIP predictions against completed Quantum ESPRESSO DFT runs."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read

_QE_WALL_RE = re.compile(
    r"PWSCF\s*:\s*.*?CPU\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*([\d.]+)s\s+WALL"
)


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
    """Compute minimum-image RMSD (Angstrom) after removing global translation."""
    if len(atoms_a) != len(atoms_b):
        raise ValueError("Atom count mismatch between MLIP and DFT structures.")

    dfrac = atoms_b.get_scaled_positions() - atoms_a.get_scaled_positions()
    dfrac -= np.round(dfrac)
    dcart = dfrac @ atoms_a.get_cell().array
    dcart -= np.mean(dcart, axis=0)
    return float(np.sqrt(np.mean(np.sum(dcart**2, axis=1))))


def _generate_plot(
    rows: list[dict[str, Any]],
    all_mlip_f: np.ndarray,
    all_dft_f: np.ndarray,
    summary: dict[str, Any],
    out_png: Path,
) -> bool:
    """Generate a 3-panel MLIP vs. DFT benchmark figure (300 DPI)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)

    # Panel 1: Relative energies (Delta E)
    ax = axes[0]
    labels = [r["site_id"] for r in rows]
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, [r["mlip_rel_ev"] for r in rows], width, label="MLIP", color="#2b6cb0")
    ax.bar(x + width / 2, [r["dft_rel_ev"] for r in rows], width, label="DFT (QE)", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(r"Relative Energy $\Delta E$ (eV)")
    ax.set_title(f"Site Ranking (MAE = {summary['delta_e_mae_mev']:.1f} meV)")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Atomic force component parity
    ax = axes[1]
    if all_mlip_f.size > 0 and all_dft_f.size > 0:
        f_min = float(min(all_mlip_f.min(), all_dft_f.min()))
        f_max = float(max(all_mlip_f.max(), all_dft_f.max()))
        pad = max(0.05 * (f_max - f_min), 0.05)
        lims = [f_min - pad, f_max + pad]
        ax.plot(lims, lims, "--", color="gray", linewidth=1.2, label="y = x")
        ax.scatter(all_dft_f, all_mlip_f, s=18, alpha=0.7, color="#2f855a", edgecolors="none")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.text(
            0.05,
            0.92,
            f"MAE:  {summary['force_mae_ev_a']:.3f} eV/Å\nRMSE: {summary['force_rmse_ev_a']:.3f} eV/Å",
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
        )
    ax.set_xlabel(r"DFT Force Component (eV/Å)")
    ax.set_ylabel(r"MLIP Force Component (eV/Å)")
    ax.set_title("Force Parity on MLIP Geometries")
    ax.grid(linestyle="--", alpha=0.35)

    # Panel 3: Wall-clock timing (log scale)
    ax = axes[2]
    mlip_times = [r["mlip_wall_time_s"] for r in rows]
    dft_times = [r["dft_wall_time_s"] for r in rows]
    if all(t is not None and t > 0 for t in dft_times):
        ax.bar(x - width / 2, mlip_times, width, label="MLIP (GPU)", color="#2b6cb0")
        ax.bar(x + width / 2, dft_times, width, label="DFT (QE)", color="#dd6b20")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Wall-Clock Time (s, log scale)")
        speedup = summary.get("speedup_per_site")
        title_s = f"Speedup ({speedup:.0f}x faster)" if speedup else "Wall-Clock Time"
        ax.set_title(title_s)
        ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    else:
        ax.text(0.5, 0.5, "DFT wall times\nnot available", ha="center", va="center")
        ax.set_axis_off()

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def _write_markdown_report(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    out_md: Path,
) -> None:
    lines = [
        "# MLIP vs. DFT Benchmark Summary",
        "",
        f"- **Sites benchmarked:** {summary['n_sites']}",
        f"- **Ground-state site match:** {'Yes' if summary['ground_state_match'] else 'No'} "
        f"(MLIP: `{summary['mlip_best_site']}`, DFT: `{summary['dft_best_site']}`)",
        f"- **Exact full rank-order match:** {'Yes' if summary['rank_order_exact_match'] else 'No'}",
        f"- **Relative energy ($\Delta E$) MAE:** {summary['delta_e_mae_mev']:.2f} meV "
        f"({summary['delta_e_mae_ev']:.4f} eV)",
        f"- **Force MAE / RMSE:** {summary['force_mae_ev_a']:.4f} / {summary['force_rmse_ev_a']:.4f} eV/Å",
        f"- **Mean structural RMSD:** {summary['mean_rmsd_a']:.4f} Å",
    ]
    if summary.get("speedup_per_site") is not None:
        lines.append(f"- **Per-site wall-clock speedup:** {summary['speedup_per_site']:.1f}x")
    lines.extend(
        [
            "",
            "| Site | MLIP ΔE (eV) | DFT ΔE (eV) | Error (meV) | Force MAE (eV/Å) | RMSD (Å) | MLIP (s) | DFT (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in rows:
        dft_t = f"{r['dft_wall_time_s']:.1f}" if r["dft_wall_time_s"] is not None else "N/A"
        lines.append(
            f"| `{r['site_id']}` | {r['mlip_rel_ev']:.4f} | {r['dft_rel_ev']:.4f} | "
            f"{r['rel_err_mev']:+.1f} | {r['force_mae_ev_a']:.4f} | {r['rmsd_a']:.4f} | "
            f"{r['mlip_wall_time_s']:.2f} | {dft_t} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark_analysis(
    mlip_dir: str | Path,
    dft_dir: str | Path,
    output_dir: str | Path,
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

        extxyz = struct_dir / f"{job_name}.extxyz"
        if not extxyz.is_file():
            raise FileNotFoundError(f"Missing MLIP structure file: {extxyz}")

        mlip_atoms = read(extxyz)
        dft_frames = read(pw_out, format="espresso-out", index=":")
        if not isinstance(dft_frames, list):
            dft_frames = [dft_frames]
        if not dft_frames:
            raise ValueError(f"No converged DFT frames parsed from {pw_out}")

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

        rmsd = periodic_rmsd(mlip_atoms, final_frame)
        dft_wall = parse_qe_wall_time(job_dir, pw_out)

        matched.append(
            {
                "mlip_rank": rank,
                "site_id": site_id,
                "mlip_energy_ev": mlip_energy,
                "dft_energy_ev": dft_energy,
                "force_mae_ev_a": f_mae,
                "force_rmse_ev_a": f_rmse,
                "rmsd_a": rmsd,
                "mlip_wall_time_s": float(row["wall_time_s"]),
                "dft_wall_time_s": dft_wall,
            }
        )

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
        "mlip_best_site": mlip_order[0],
        "dft_best_site": dft_order[0],
        "ground_state_match": mlip_order[0] == dft_order[0],
        "rank_order_exact_match": mlip_order == dft_order,
        "delta_e_mae_ev": round(delta_e_mae_ev, 6),
        "delta_e_mae_mev": round(1000.0 * delta_e_mae_ev, 3),
        "force_mae_ev_a": round(float(np.mean(np.abs(pooled_diff))), 5),
        "force_rmse_ev_a": round(float(np.sqrt(np.mean(pooled_diff**2))), 5),
        "mean_rmsd_a": round(float(np.mean([r["rmsd_a"] for r in matched])), 5),
        "speedup_per_site": speedup,
    }

    # Save per-site CSV
    csv_fields = [
        "mlip_rank",
        "site_id",
        "mlip_energy_ev",
        "dft_energy_ev",
        "mlip_rel_ev",
        "dft_rel_ev",
        "rel_err_mev",
        "force_mae_ev_a",
        "force_rmse_ev_a",
        "rmsd_a",
        "mlip_wall_time_s",
        "dft_wall_time_s",
    ]
    with (out_path / "benchmark_sites.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for r in matched:
            writer.writerow({k: r[k] for k in csv_fields})

    (out_path / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_markdown_report(matched, summary, out_path / "benchmark_summary.md")
    plotted = _generate_plot(
        matched, pooled_mlip_f, pooled_dft_f, summary, out_path / "benchmark_plot.png"
    )
    summary["plot_generated"] = plotted
    return summary
