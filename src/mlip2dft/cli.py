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
from mlip2dft.compare import run_model_comparison
from mlip2dft.dft import export_qe_inputs
from mlip2dft.mlip import (
    collect_runtime_metadata,
    evaluate_reference_states,
    load_calculator,
    relax_candidate,
)
from mlip2dft.sites import (
    check_grid_commensurability,
    deduplicate_relaxed,
    generate_surface_sites,
)
from mlip2dft.validation import check_relaxed_geometry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlip2dft",
        description="Screen candidate adsorption sites with MLIPs (CHGNet, MACE) and validate with Quantum ESPRESSO.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_screen = subparsers.add_parser(
        "screen",
        help="Generate candidate sites, relax with CHGNet/MACE, and deduplicate.",
    )
    p_screen.add_argument("--structure", required=True, help="Host structure file (CIF, POSCAR, XYZ; +z surface normal).")
    p_screen.add_argument("--adsorbate", required=True, help="Adsorbate species (e.g., Li, CO, H2O).")
    p_screen.add_argument(
        "--model",
        default="chgnet",
        choices=["chgnet", "mace", "emt"],
        help="Calculator backend: 'chgnet' (CUDA GPU), 'mace' (auto GPU/CPU), or 'emt' (offline tests).",
    )
    p_screen.add_argument(
        "--device",
        default="auto",
        help="Compute device ('auto', 'cuda', 'cuda:<idx>', or 'cpu' for MACE/EMT).",
    )
    p_screen.add_argument(
        "--mace-model",
        default="medium",
        help="MACE-MP foundation model size or local checkpoint path (default: medium).",
    )
    p_screen.add_argument(
        "--dispersion",
        default="none",
        choices=["none", "d3"],
        help="Optional analytical dispersion correction ('none' or 'd3' via torch-dftd).",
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
    p_screen.add_argument(
        "--calc-e-ads",
        action="store_true",
        help="Evaluate clean host and isolated adsorbate references to compute E_ads.",
    )
    p_screen.add_argument(
        "--relax-host-ref",
        action="store_true",
        help="Relax the clean host reference when --calc-e-ads is active (default: single-point).",
    )
    p_screen.add_argument(
        "--ads-box",
        type=float,
        default=15.0,
        help="Cubic box length (A) for isolated adsorbate reference (default: 15.0).",
    )
    p_screen.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted screening run from per-site checkpoints in output/.checkpoints.",
    )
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
    p_export.add_argument(
        "--no-references",
        action="store_true",
        help="Skip exporting ref_host and ref_adsorbate decks even when references.json exists.",
    )
    p_export.add_argument(
        "--scheduler",
        default="local",
        choices=["local", "slurm"],
        help="Runner target: 'local' (run_all.sh) or 'slurm' (run_all.sh + submit.slurm).",
    )
    p_export.add_argument("--slurm-partition", default="standard", help="SLURM partition name.")
    p_export.add_argument("--slurm-time", default="04:00:00", help="SLURM walltime limit (HH:MM:SS).")
    p_export.add_argument("--slurm-ntasks", type=int, default=8, help="SLURM MPI tasks per array job.")
    p_export.add_argument("--slurm-mem", default="16G", help="SLURM memory per array job.")
    p_export.add_argument("--output", default="results/dft_inputs", help="Output directory.")

    p_bench = subparsers.add_parser(
        "benchmark",
        help="Compare MLIP predictions against completed Quantum ESPRESSO outputs.",
    )
    p_bench.add_argument("--mlip-dir", required=True, help="Directory with MLIP screening results.")
    p_bench.add_argument("--dft-dir", required=True, help="Directory with finished DFT outputs.")
    p_bench.add_argument("--output", default="results/benchmark", help="Output directory.")

    p_cmp = subparsers.add_parser(
        "compare",
        help="Compare two or more completed MLIP benchmark directories side by side.",
    )
    p_cmp.add_argument(
        "--benchmarks",
        nargs="+",
        required=True,
        help="Two or more LABEL=BENCHMARK_DIR pairs (e.g., CHGNet=bench_chgnet MACE=bench_mace).",
    )
    p_cmp.add_argument("--output", default="results/comparison", help="Output directory.")

    return parser


def _parse_orientations(raw: str) -> list[str]:
    cleaned = raw.strip().lower()
    if cleaned == "all":
        return ["upright", "flipped", "tilted", "flat"]
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    return items or ["upright"]


def _parse_labeled_benchmarks(items: Sequence[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"Expected LABEL=BENCHMARK_DIR format for --benchmarks, got '{item}'."
            )
        label, path_str = item.split("=", 1)
        label = label.strip()
        path_str = path_str.strip()
        if not label or not path_str:
            raise ValueError(f"Invalid benchmark entry: '{item}'.")
        parsed[label] = Path(path_str)
    return parsed


def _write_csv(path: Path, rows: list[dict], *, include_e_ads: bool = False) -> None:
    fieldnames = [
        "rank",
        "site_id",
        "orientation",
        "energy_ev",
        "rel_energy_ev",
    ]
    if include_e_ads:
        fieldnames.append("e_ads_ev")
    fieldnames.extend(
        [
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
    )
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            out = {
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
            if include_e_ads:
                out["e_ads_ev"] = f"{row['e_ads_ev']:.6f}"
            writer.writerow(out)


def _save_checkpoint(ckpt_dir: Path, rec: dict) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    site_id = rec["site_id"]
    write(ckpt_dir / f"{site_id}.extxyz", rec["atoms"], format="extxyz")
    meta = {k: v for k, v in rec.items() if k != "atoms"}
    (ckpt_dir / f"{site_id}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _load_checkpoint(ckpt_dir: Path, site_id: str) -> dict | None:
    meta_file = ckpt_dir / f"{site_id}.json"
    xyz_file = ckpt_dir / f"{site_id}.extxyz"
    if not (meta_file.is_file() and xyz_file.is_file()):
        return None
    rec = json.loads(meta_file.read_text(encoding="utf-8"))
    rec["atoms"] = read(xyz_file)
    return rec


def run_screen(args: argparse.Namespace) -> int:
    host = read(args.structure)
    n_host = len(host)
    out_dir = Path(args.output)
    struct_dir = out_dir / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / ".checkpoints"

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
    print(
        f"[mlip2dft] Loading '{args.model}' calculator "
        f"(device={args.device}, dispersion={args.dispersion})..."
    )
    calc = load_calculator(
        args.model,
        device=args.device,
        mace_model=args.mace_model,
        dispersion=args.dispersion,
    )

    ref_sum_ev: float | None = None
    if args.calc_e_ads:
        print(
            f"[mlip2dft] Evaluating reference states (clean host + isolated '{args.adsorbate}' "
            f"in {args.ads_box:.1f} A box)..."
        )
        refs = evaluate_reference_states(
            host=host,
            adsorbate=args.adsorbate,
            calculator=calc,
            relax_host=args.relax_host_ref,
            relax_adsorbate=True,
            fmax=args.fmax,
            max_steps=args.max_steps,
            box_size=args.ads_box,
        )
        write(struct_dir / "ref_host.extxyz", refs["host_atoms"], format="extxyz")
        write(struct_dir / "ref_adsorbate.extxyz", refs["adsorbate_atoms"], format="extxyz")
        ref_meta = {k: v for k, v in refs.items() if k not in ("host_atoms", "adsorbate_atoms")}
        (out_dir / "references.json").write_text(
            json.dumps(ref_meta, indent=2) + "\n", encoding="utf-8"
        )
        ref_sum_ev = refs["host_energy_ev"] + refs["adsorbate_energy_ev"]
        print(
            f"  ref_host: E = {refs['host_energy_ev']:.4f} eV | "
            f"ref_adsorbate: E = {refs['adsorbate_energy_ev']:.4f} eV"
        )

    records: list[dict] = []
    resumed_count = 0
    for cand in candidates:
        cached = _load_checkpoint(ckpt_dir, cand.site_id) if args.resume else None
        if cached is not None and cached.get("orientation") == cand.orientation:
            resumed_count += 1
            if ref_sum_ev is not None:
                cached["e_ads_ev"] = cached["energy_ev"] - ref_sum_ev
            print(
                f"  {cached['site_id']} ({cand.orientation}): "
                f"E = {cached['energy_ev']:10.4f} eV [RESUMED]"
            )
            records.append(cached)
            continue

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
        e_ads_tag = ""
        rec: dict = {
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
        if ref_sum_ev is not None:
            rec["e_ads_ev"] = res.energy_ev - ref_sum_ev
            e_ads_tag = f" | E_ads = {rec['e_ads_ev']:+.3f} eV"

        print(
            f"  {res.site_id} ({cand.orientation}): E = {res.energy_ev:10.4f} eV{e_ads_tag} | "
            f"Fmax = {res.max_force_ev_a:.4f} eV/A | "
            f"{res.steps:3d} steps | {res.wall_time_s:.2f}s [{conv_tag}{sanity_tag}]"
        )
        if args.resume:
            _save_checkpoint(ckpt_dir, rec)
        records.append(rec)

    ranked = deduplicate_relaxed(
        records,
        n_host=n_host,
        energy_tol=args.energy_tol,
        dist_tol=args.dist_tol,
    )
    unique_rows = [r for r in ranked if r["is_unique"]]
    valid_unique = [r for r in unique_rows if r["sanity_valid"] and r["converged"]]

    include_e_ads = ref_sum_ev is not None
    _write_csv(out_dir / "candidates_all.csv", ranked, include_e_ads=include_e_ads)
    _write_csv(out_dir / "candidates_unique.csv", unique_rows, include_e_ads=include_e_ads)

    for rank, row in enumerate(unique_rows, start=1):
        out_file = struct_dir / f"rank_{rank:02d}_{row['site_id']}.extxyz"
        write(out_file, row["atoms"], format="extxyz")

    meta = collect_runtime_metadata(
        model=args.model,
        device=args.device,
        dispersion=args.dispersion,
        mace_model=args.mace_model,
        parameters={
            "structure": Path(args.structure).name,
            "adsorbate": args.adsorbate,
            "grid": args.grid,
            "height": args.height,
            "orientations": orientations,
            "fmax": args.fmax,
            "max_steps": args.max_steps,
            "fix_host": args.fix_host,
            "calc_e_ads": args.calc_e_ads,
            "resumed_sites": resumed_count,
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

    slurm_cfg = {
        "partition": args.slurm_partition,
        "time": args.slurm_time,
        "ntasks": args.slurm_ntasks,
        "mem": args.slurm_mem,
    }
    written = export_qe_inputs(
        screen_dir=args.results,
        config_path=args.config,
        output_dir=args.output,
        top_n=args.top_n,
        include_invalid=args.include_invalid,
        include_unconverged=args.include_unconverged,
        strict_upf=args.strict_upf,
        include_references=not args.no_references,
        scheduler=args.scheduler,
        slurm_config=slurm_cfg,
    )
    print(f"[mlip2dft] Exported {len(written)} Quantum ESPRESSO input deck(s) to: {args.output}")
    for path in written:
        print(f"  - {path}")
    if args.scheduler == "slurm":
        print(f"[mlip2dft] Submit SLURM array with: cd {args.output} && sbatch submit.slurm")
    else:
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
    if summary.get("e_ads_mae_mev") is not None:
        print(
            f"  E_ads MAE / RMSE   : {summary['e_ads_mae_mev']:.2f} / "
            f"{summary['e_ads_rmse_mev']:.2f} meV"
        )
    print(f"  Force MAE / RMSE   : {summary['force_mae_ev_a']:.4f} / {summary['force_rmse_ev_a']:.4f} eV/A")
    if summary.get("mean_rmsd_a") is not None:
        print(f"  Mean RMSD          : {summary['mean_rmsd_a']:.4f} A")
    else:
        print("  Mean RMSD          : N/A (single-point SCF; atomic positions fixed)")
    if summary.get("speedup_per_site") is not None:
        print(f"  Speedup (per site) : {summary['speedup_per_site']:.1f}x")
    print(f"[mlip2dft] Saved report to: {args.output}")
    return 0


def run_compare(args: argparse.Namespace) -> int:
    labeled = _parse_labeled_benchmarks(args.benchmarks)
    result = run_model_comparison(labeled, output_dir=args.output)
    print(f"[mlip2dft] Compared {result['n_models']} MLIP benchmark runs:")
    print(f"  Best Delta-E MAE : {result['best_delta_e_model']}")
    print(f"  Best Force MAE   : {result['best_force_model']}")
    print(f"[mlip2dft] Saved comparison report to: {args.output}")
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
    if args.command == "compare":
        return run_compare(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
