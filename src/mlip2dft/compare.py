"""Head-to-head comparison of multiple MLIP benchmark runs (e.g., CHGNet vs. MACE)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _generate_comparison_plot(rows: list[dict[str, Any]], out_png: Path) -> bool:
    """Generate a 3-panel multi-model comparison chart (300 DPI)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    palette = ["#2b6cb0", "#2f855a", "#805ad5", "#dd6b20", "#319795", "#c53030"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    with plt.rc_context({"font.size": 9.5}):
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), dpi=300)

        # Panel 1: Relative energy MAE (and E_ads MAE if present across all models)
        ax = axes[0]
        de_maes = [r["delta_e_mae_mev"] for r in rows]
        has_eads = all(r.get("e_ads_mae_mev") is not None for r in rows)
        if has_eads:
            w = 0.35
            b1 = ax.bar(x - w / 2, de_maes, w, label=r"$\Delta E$ MAE", color="#2b6cb0")
            eads_maes = [float(r["e_ads_mae_mev"]) for r in rows]
            b2 = ax.bar(x + w / 2, eads_maes, w, label=r"$E_{\mathrm{ads}}$ MAE", color="#dd6b20")
            for bars in (b1, b2):
                for b in bars:
                    h = b.get_height()
                    ax.annotate(
                        f"{h:.1f}",
                        xy=(b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                    )
            ax.legend(frameon=False, fontsize=8.0)
        else:
            bars = ax.bar(x, de_maes, width=0.52, color=colors)
            for b in bars:
                h = b.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=16, ha="right")
        ax.set_ylabel("Energy MAE (meV)")
        ax.set_title("Energy Accuracy (Lower is Better)", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Panel 2: Force MAE & RMSE
        ax = axes[1]
        w = 0.35
        f_maes = [r["force_mae_ev_a"] for r in rows]
        f_rmses = [r["force_rmse_ev_a"] for r in rows]
        b_mae = ax.bar(x - w / 2, f_maes, w, label="Force MAE", color="#2f855a")
        b_rmse = ax.bar(x + w / 2, f_rmses, w, label="Force RMSE", color="#68d391")
        for bars in (b_mae, b_rmse):
            for b in bars:
                h = b.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=16, ha="right")
        ax.set_ylabel("Force Error (eV/Å)")
        ax.set_title("Force Parity on MLIP Geometries", fontweight="bold")
        ax.legend(frameon=False, fontsize=8.0)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Panel 3: Local Per-Site Speedup (or Mean RMSD if speedup unavailable)
        ax = axes[2]
        speedups = [r.get("speedup_per_site") for r in rows]
        if all(s is not None and s > 0 for s in speedups):
            bars = ax.bar(x, speedups, width=0.52, color=colors)
            for b in bars:
                h = b.get_height()
                ax.annotate(
                    f"{h:.0f}x",
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=16, ha="right")
            ax.set_ylabel("Per-Site Wall-Clock Speedup (x)")
            ax.set_title("Local Speedup vs. DFT", fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        else:
            ax.text(0.5, 0.5, "Speedup metrics\nnot available for all runs", ha="center", va="center")
            ax.set_axis_off()

        fig.tight_layout(w_pad=2.0)
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return True


def run_model_comparison(
    benchmarks: dict[str, str | Path],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Aggregate two or more `mlip2dft benchmark` directories into a side-by-side report."""
    if len(benchmarks) < 2:
        raise ValueError("Provide at least two labeled benchmark directories to compare.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for label, bench_dir in benchmarks.items():
        summary_file = Path(bench_dir) / "benchmark_summary.json"
        if not summary_file.is_file():
            raise FileNotFoundError(
                f"Missing benchmark_summary.json for '{label}': {summary_file}"
            )
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "label": label,
                "benchmark_dir": str(bench_dir),
                "backend": data.get("mlip_device_label", label),
                "n_sites": int(data["n_sites"]),
                "dft_mode": data.get("dft_mode", "scf"),
                "ground_state_match": bool(data["ground_state_match"]),
                "rank_order_exact_match": bool(data["rank_order_exact_match"]),
                "delta_e_mae_mev": float(data["delta_e_mae_mev"]),
                "e_ads_mae_mev": data.get("e_ads_mae_mev"),
                "force_mae_ev_a": float(data["force_mae_ev_a"]),
                "force_rmse_ev_a": float(data["force_rmse_ev_a"]),
                "mean_rmsd_a": data.get("mean_rmsd_a"),
                "speedup_per_site": data.get("speedup_per_site"),
            }
        )

    best_de = min(rows, key=lambda r: r["delta_e_mae_mev"])["label"]
    best_force = min(rows, key=lambda r: r["force_mae_ev_a"])["label"]
    has_eads = any(r["e_ads_mae_mev"] is not None for r in rows)

    md_lines = [
        "# Multi-MLIP Head-to-Head Benchmark Comparison",
        "",
        f"- **Models compared:** {', '.join(r['label'] for r in rows)}",
        f"- **Lowest $\\Delta E$ MAE:** `{best_de}`",
        f"- **Lowest Force MAE:** `{best_force}`",
        "",
    ]

    if has_eads:
        md_lines.extend(
            [
                "| Model | Backend | Sites | Mode | GS Match | Exact Rank | ΔE MAE (meV) | E_ads MAE (meV) | Force MAE / RMSE (eV/Å) | Mean RMSD (Å) | Speedup |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
    else:
        md_lines.extend(
            [
                "| Model | Backend | Sites | Mode | GS Match | Exact Rank | ΔE MAE (meV) | Force MAE / RMSE (eV/Å) | Mean RMSD (Å) | Speedup |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )

    for r in rows:
        gs = "Yes" if r["ground_state_match"] else "No"
        rk = "Yes" if r["rank_order_exact_match"] else "No"
        rmsd_s = f"{r['mean_rmsd_a']:.4f}" if r["mean_rmsd_a"] is not None else "N/A (SCF)"
        spd_s = f"{r['speedup_per_site']:.1f}x" if r["speedup_per_site"] is not None else "N/A"
        f_str = f"{r['force_mae_ev_a']:.4f} / {r['force_rmse_ev_a']:.4f}"
        if has_eads:
            eads_s = f"{r['e_ads_mae_mev']:.2f}" if r["e_ads_mae_mev"] is not None else "N/A"
            md_lines.append(
                f"| `{r['label']}` | {r['backend']} | {r['n_sites']} | `{r['dft_mode']}` | "
                f"{gs} | {rk} | {r['delta_e_mae_mev']:.2f} | {eads_s} | {f_str} | {rmsd_s} | {spd_s} |"
            )
        else:
            md_lines.append(
                f"| `{r['label']}` | {r['backend']} | {r['n_sites']} | `{r['dft_mode']}` | "
                f"{gs} | {rk} | {r['delta_e_mae_mev']:.2f} | {f_str} | {rmsd_s} | {spd_s} |"
            )

    (out_path / "comparison_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    plotted = _generate_comparison_plot(rows, out_path / "comparison_plot.png")
    result: dict[str, Any] = {
        "n_models": len(rows),
        "best_delta_e_model": best_de,
        "best_force_model": best_force,
        "models": rows,
        "plot_generated": plotted,
    }
    (out_path / "comparison_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
