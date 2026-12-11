"""Command-line interface for mlip2dft."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

from ase.io import read, write

from mlip2dft import __version__
from mlip2dft.benchmark import run_benchmark_analysis
from mlip2dft.dft import export_qe_inputs
from mlip2dft.mlip import load_calculator, relax_candidate
from mlip2dft.sites import deduplicate_relaxed, generate_surface_sites


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlip2dft",
        description="Screen candidate atomic sites with MLIPs and export top hits to DFT.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_screen = subparsers.add_parser(
        "screen",
        help="Generate candidate sites, relax with an MLIP, and deduplicate.",
    )
    p_screen.add_argument("--structure", required=True, help="Host structure file (CIF, POSCAR, XYZ).")
    p_screen.add_argument("--adsorbate", required=True, help="Adsorbate species (e.g., Li, CO).")
    p_screen.add_argument("--model", default="chgnet", choices=["chgnet", "mace", "emt"], help="MLIP backend.")
    p_screen.add_argument("--device", default="auto", help="Compute device (auto, cuda, cpu).")
    p_screen.add_argument("--grid", type=int, default=3, help="NxN fractional surface grid (default: 3).")
    p_screen.add_argument("--height", type=float, default=2.0, help="Initial adsorbate height in Angstrom.")
    p_screen.add_argument("--fmax", type=float, default=0.05, help="Force convergence threshold (eV/A).")
    p_screen.add_argument("--max-steps", type=int, default=150, help="Max BFGS relaxation steps.")
    p_screen.add_argument("--fix-host", action="store_true", help="Keep host atoms fixed during MLIP relaxation.")
    p_screen.add_argument("--output", default="results/screen", help="Output directory.")

    p_export = subparsers.add_parser(
        "export-dft",
        help="Export top-N unique MLIP candidates to ready-to-run DFT input decks.",
    )
    p_export.add_argument("--results", required=True, help="Directory from `mlip2dft screen`.")
    p_export.add_argument("--engine", default="qe", choices=["qe"], help="Target DFT code.")
    p_export.add_argument("--top-n", type=int, default=5, help="Number of lowest-energy unique sites.")
    p_export.add_argument("--config", required=True, help="YAML file with DFT settings.")
    p_export.add_argument("--output", default="results/dft_inputs", help="Output directory.")

    p_bench = subparsers.add_parser(
        "benchmark",
        help="Compare MLIP predictions against completed DFT calculations.",
    )
    p_bench.add_argument("--mlip-dir", required=True, help="Directory with MLIP screening results.")
    p_bench.add_argument("--dft-dir", required=True, help="Directory with finished DFT outputs.")
    p_bench.add_argument("--output", default="results/benchmark", help="Output directory.")

    return parser


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "rank",
        "site_id",
        "energy_ev",
        "rel_energy_ev",
        "max_force_ev_a",
        "steps",
        "converged",
        "wall_time_s",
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
                    "energy_ev": f"{row['energy_ev']:.6f}",
                    "rel_energy_ev": f"{row['rel_energy_ev']:.6f}",
                    "max_force_ev_a": f"{row['max_force_ev_a']:.5f}",
                    "steps": row["steps"],
                    "converged": row["converged"],
                    "wall_time_s": f"{row['wall_time_s']:.3f}",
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

    candidates = generate_surface_sites(
        host=host,
        adsorbate=args.adsorbate,
        grid=args.grid,
        height=args.height,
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
        status = "OK" if res.converged else "MAX_STEPS"
        print(
            f"  {res.site_id}: E = {res.energy_ev:10.4f} eV | "
            f"Fmax = {res.max_force_ev_a:.4f} eV/A | "
            f"{res.steps:3d} steps | {res.wall_time_s:.2f}s [{status}]"
        )
        records.append(
            {
                "site_id": res.site_id,
                "energy_ev": res.energy_ev,
                "max_force_ev_a": res.max_force_ev_a,
                "steps": res.steps,
                "converged": res.converged,
                "wall_time_s": res.wall_time_s,
                "atoms": res.atoms,
            }
        )

    ranked = deduplicate_relaxed(records, n_host=n_host)
    unique_rows = [r for r in ranked if r["is_unique"]]

    _write_csv(out_dir / "candidates_all.csv", ranked)
    _write_csv(out_dir / "candidates_unique.csv", unique_rows)

    for rank, row in enumerate(unique_rows, start=1):
        out_file = struct_dir / f"rank_{rank:02d}_{row['site_id']}.extxyz"
        write(out_file, row["atoms"], format="extxyz")

    print(
        f"[mlip2dft] Done: {len(unique_rows)} unique sites found out of {len(ranked)} relaxed."
    )
    print(f"[mlip2dft] Saved CSVs and structures to: {out_dir}")
    return 0


def run_export_dft(args: argparse.Namespace) -> int:
    if args.engine != "qe":
        raise ValueError(f"Unsupported DFT engine: {args.engine}")

    written = export_qe_inputs(
        screen_dir=args.results,
        config_path=args.config,
        output_dir=args.output,
        top_n=args.top_n,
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
    print(f"[mlip2dft] Benchmarked {summary['n_sites']} sites against DFT:")
    print(f"  Ground-state match : {summary['ground_state_match']} (MLIP={summary['mlip_best_site']}, DFT={summary['dft_best_site']})")
    print(f"  Delta-E MAE        : {summary['delta_e_mae_mev']:.2f} meV")
    print(f"  Force MAE / RMSE   : {summary['force_mae_ev_a']:.4f} / {summary['force_rmse_ev_a']:.4f} eV/A")
    print(f"  Mean RMSD          : {summary['mean_rmsd_a']:.4f} A")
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
