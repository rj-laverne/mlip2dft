"""Command-line interface for mlip2dft."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

from ase.io import read, write

from mlip2dft import __version__
from mlip2dft.benchmark import run_benchmark_analysis
from mlip2dft.dft import export_qe_inputs
from mlip2dft.mlip import collect_runtime_metadata, load_calculator, relax_candidate
from mlip2dft.sites import (
    check_grid_commensurability,
    deduplicate_relaxed,
    generate_surface_sites,
)
from mlip2dft.validation import check_relaxed_geometry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlip2dft",
        description="Screen candidate adsorption sites with CHGNet (CUDA GPU) and validate top hits with Quantum ESPRESSO.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_screen = subparsers.add_parser(
        "screen",
        help="Generate candidate sites, relax with CHGNet (CUDA GPU), and deduplicate.",
    )
    p_screen.add_argument("--structure", required=True, help="Host structure file (CIF, POSCAR, XYZ; +z surface normal).")
    p_screen.add_argument("--adsorbate", required=True, help="Adsorbate species (e.g., Li, CO).")
    p_screen.add_argument(
        "--model",
        default="chgnet",
        choices=["chgnet", "emt"],
        help="Calculator backend: 'chgnet' (CUDA GPU) or 'emt' (offline testing only).",
    )
    p_screen.add_argument(
        "--device",
        default="cuda",
        help="CUDA GPU device for CHGNet (e.g., 'cuda' or 'cuda:0').",
    )
    p_screen.add_argument("--grid", type=int, default=3, help="NxN fractional surface grid (default: 3).")
    p_screen.add_argument("--height", type=float, default=2.0, help="Initial adsorbate height in Angstrom.")
    p_screen.add_argument(
        "--orientations",
        default="upright",
        help="Comma-separated molecular orientations (upright,flipped,tilted,flat or 'all').",
    )
    p_screen.add_argument("--fmax", type=float, default=0.05, help="Force convergence threshold (eV/A).")
    p_screen.add_argument("--max-steps", type=int, default=150, help="Max BFGS relaxation steps.")
    p_screen.add_argument("--fix-host", action="store_true", help="Keep host atoms fixed during MLIP relaxation.")
    p_screen.add_argument("--energy-tol", type=float, default=0.02, help="Deduplication energy tolerance (eV).")
    p_screen.add_argument("--dist-tol", type=float, default=0.15, help="Deduplication fingerprint tolerance (A).")
    p_screen.add_argument("--min-ads-dist", type=float, default=0.9, help="Min valid adsorbate-host distance (A).")
    p_screen.add_argument("--max-ads-dist", type=float, default=3.5, help="Max valid adsorbate-host distance before flagging desorption (A).")
    p_screen.add_argument("--bond-stretch-tol", type=float, default=1.5, help="Max intramolecular bond stretch ratio before flagging dissociation.")
    p_screen.add_argument("--output", default="results/screen", help="Output directory.")

    p_export = subparsers.add_parser(
        "export-dft",
        help="Export top-N converged, physically valid unique candidates to Quantum ESPRESSO.",
    )
    p_export.add_argument("--results", required=True, help="Directory from `mlip2dft screen`.")
    p_export.add_argument("--engine", default="qe", choices=["qe"], help="Target DFT code.")
    p_export.add_argument("--top-n", type=int, default=5, help="Number of lowest-energy unique sites.")
    p_export.add_argument("--config", required=True, help="YAML file with DFT settings.")
    p_export.add_argument(
        "--include-invalid",
        action="store_true",
        help="Also export candidates flagged by post-relaxation sanity checks.",
    )
    p_export.add_argument(
        "--include-unconverged",
        action="store_true",
        help="Also export candidates that did not reach fmax convergence (not recommended).",
    )
    p_export.add_argument(
        "--strict-upf",
        action="store_true",
        help="Fail if pseudo_dir does not exist locally on this machine.",
    )
    p_export.add_argument("--output", default="results/dft_inputs", help="Output directory.")

    p_bench = subparsers.add_parser(
        "benchmark",
        help="Compare CHGNet predictions against completed Quantum ESPRESSO outputs.",
    )
    p_bench.add_argument("--mlip-dir", required=True, help="Directory with MLIP screening results.")
    p_bench.add_argument("--dft-dir", required=True, help="Directory with finished DFT outputs.")
    p_bench.add_argument("--output", default="results/benchmark", help="Output directory.")

    return parser


def _parse_orientations(raw: str) -> list[str]:
    cleaned = raw.strip().lower()
    if cleaned == "all":
        return ["upright", "flipped", "tilted", "flat"]
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    return items or ["upright"]


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "rank",
        "site_id",
        "orientation",
        "energy_ev",
        "rel_energy_ev",
        "max_force_ev_a",
        "steps",
        "converged",
        "wall_time_s",
        "sanity_valid",
        "sanity_status",
        "min_ads_host_dist_a",
        "max_bond_stretch_ratio",
        "is_unique",
        "duplicate_of",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "site_id": row["site_id"],
                    "orientation": row.get("orientation", "default"),
                    "energy_ev": f"{row['energy_ev']:.6f}",
                    "rel_energy_ev": f"{row['rel_energy_ev']:.6f}",
                    "max_force_ev_a": f"{row['max_force_ev_a']:.5f}",
                    "steps": row["steps"],
                    "converged": row["converged"],
                    "wall_time_s": f"{row['wall_time_s']:.3f}",
                    "sanity_valid": row.get("sanity_valid", True),
                    "sanity_status": row.get("sanity_status", "ok"),
                    "min_ads_host_dist_a": f"{row.get('min_ads_host_dist_a', 0.0):.3f}",
                    "max_bond_stretch_ratio": f"{row.get('max_bond_stretch_ratio', 1.0):.3f}",
                    "is_unique": row["is_unique"],
                    "duplicate_of": row["duplicate_of"],
                }
            )


def run_screen(args: argparse.Namespace) -> int:
    host = read(args.structure)
    n_host = len(host)
    out_dir = Path(args.output)
    struct_dir = out_dir / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)

    for stale in struct_dir.glob("rank_*.extxyz"):
        stale.unlink()

    comm_warning = check_grid_commensurability(host, args.grid)
    if comm_warning:
        print(f"[mlip2dft] WARNING: {comm_warning}")

    orientations = _parse_orientations(args.orientations)
    candidates = generate_surface_sites(
        host=host,
        adsorbate=args.adsorbate,
        grid=args.grid,
        height=args.height,
        orientations=orientations,
    )
    print(f"[mlip2dft] Generated {len(candidates)} candidate sites on {Path(args.structure).name}.")
    print(f"[mlip2dft] Loading '{args.model}' calculator (device={args.device})...")
    calc = load_calculator(args.model, device=args.device)

    records: list[dict] = []
    for cand in candidates:
        res = relax_candidate(
            site_id=cand.site_id,
            atoms=cand.atoms,
            calculator=calc,
            n_host=n_host,
            fmax=args.fmax,
            max_steps=args.max_steps,
            fix_host=args.fix_host,
        )
        sanity = check_relaxed_geometry(
            initial=cand.atoms,
            relaxed=res.atoms,
            n_host=n_host,
            min_ads_host_dist=args.min_ads_dist,
            max_ads_host_dist=args.max_ads_dist,
            bond_stretch_tol=args.bond_stretch_tol,
        )
        res.atoms.info["orientation"] = cand.orientation
        res.atoms.info["sanity_valid"] = sanity.is_valid
        res.atoms.info["sanity_status"] = sanity.status

        conv_tag = "OK" if res.converged else "MAX_STEPS"
        sanity_tag = "" if sanity.is_valid else f" | SANITY={sanity.status.upper()}"
        print(
            f"  {res.site_id} ({cand.orientation}): E = {res.energy_ev:10.4f} eV | "
            f"Fmax = {res.max_force_ev_a:.4f} eV/A | "
            f"{res.steps:3d} steps | {res.wall_time_s:.2f}s [{conv_tag}{sanity_tag}]"
        )
        records.append(
            {
                "site_id": res.site_id,
                "orientation": cand.orientation,
                "energy_ev": res.energy_ev,
                "max_force_ev_a": res.max_force_ev_a,
                "steps": res.steps,
                "converged": res.converged,
                "wall_time_s": res.wall_time_s,
                "sanity_valid": sanity.is_valid,
                "sanity_status": sanity.status,
                "min_ads_host_dist_a": sanity.min_ads_host_dist_a,
                "max_bond_stretch_ratio": sanity.max_bond_stretch_ratio,
                "atoms": res.atoms,
            }
        )

    ranked = deduplicate_relaxed(
        records,
        n_host=n_host,
        energy_tol=args.energy_tol,
        dist_tol=args.dist_tol,
    )
    unique_rows = [r for r in ranked if r["is_unique"]]
    valid_unique = [r for r in unique_rows if r["sanity_valid"] and r["converged"]]

    _write_csv(out_dir / "candidates_all.csv", ranked)
    _write_csv(out_dir / "candidates_unique.csv", unique_rows)

    for rank, row in enumerate(unique_rows, start=1):
        out_file = struct_dir / f"rank_{rank:02d}_{row['site_id']}.extxyz"
        write(out_file, row["atoms"], format="extxyz")

    meta = collect_runtime_metadata(
        model=args.model,
        device=args.device,
        parameters={
            "structure": Path(args.structure).name,
            "adsorbate": args.adsorbate,
            "grid": args.grid,
            "height": args.height,
            "orientations": orientations,
            "fmax": args.fmax,
            "max_steps": args.max_steps,
            "fix_host": args.fix_host,
            "energy_tol": args.energy_tol,
            "dist_tol": args.dist_tol,
        },
    )
    (out_dir / "run_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"[mlip2dft] Done: {len(unique_rows)} unique sites ({len(valid_unique)} converged & valid) "
        f"out of {len(ranked)} relaxed."
    )
    print(f"[mlip2dft] Saved CSVs, metadata, and structures to: {out_dir}")
    return 0


def run_export_dft(args: argparse.Namespace) -> int:
    if args.engine != "qe":
        raise ValueError(f"Unsupported DFT engine: {args.engine}")

    written = export_qe_inputs(
        screen_dir=args.results,
        config_path=args.config,
        output_dir=args.output,
        top_n=args.top_n,
        include_invalid=args.include_invalid,
        include_unconverged=args.include_unconverged,
        strict_upf=args.strict_upf,
    )
    print(f"[mlip2dft] Exported {len(written)} Quantum ESPRESSO input deck(s) to: {args.output}")
    for path in written:
        print(f"  - {path}")
    print(f"[mlip2dft] Run all jobs with: cd {args.output} && ./run_all.sh")
    return 0


def run_benchmark(args: argparse.Namespace) -> int:
    summary = run_benchmark_analysis(
        mlip_dir=args.mlip_dir,
        dft_dir=args.dft_dir,
        output_dir=args.output,
    )
    print(f"[mlip2dft] Benchmarked {summary['n_sites']} sites against DFT ({summary['dft_mode']}):")
    print(f"  Ground-state match : {summary['ground_state_match']} (MLIP={summary['mlip_best_site']}, DFT={summary['dft_best_site']})")
    print(f"  Delta-E MAE        : {summary['delta_e_mae_mev']:.2f} meV")
    print(f"  Force MAE / RMSE   : {summary['force_mae_ev_a']:.4f} / {summary['force_rmse_ev_a']:.4f} eV/A")
    if summary.get("mean_rmsd_a") is not None:
        print(f"  Mean RMSD          : {summary['mean_rmsd_a']:.4f} A")
    else:
        print("  Mean RMSD          : N/A (single-point SCF; atomic positions fixed)")
    if summary.get("speedup_per_site") is not None:
        print(f"  Speedup (per site) : {summary['speedup_per_site']:.1f}x")
    print(f"[mlip2dft] Saved report to: {args.output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "screen":
        return run_screen(args)
    if args.command == "export-dft":
        return run_export_dft(args)
    if args.command == "benchmark":
        return run_benchmark(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
