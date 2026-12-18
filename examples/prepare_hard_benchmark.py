"""Prepare a lower-symmetry benchmark: H2O on S-vacancy defective 2H-MoS2 (3x3) with QE relax."""

from __future__ import annotations

import argparse
from pathlib import Path

from ase.build import mx2
from ase.io import write

QE_RELAX_TEMPLATE = """# Quantum ESPRESSO ionic relaxation template for H2O on S-vacancy 2H-MoS2 (3x3)
# Download PBE pseudopotentials independently (e.g., from PSlibrary / SSSP) and set pseudo_dir.
calculation: relax
pseudo_dir: /path/to/your/pseudopotentials
qe_cmd: "mpirun -np 4 pw.x"

pseudopotentials:
  Mo: Mo_ONCV_PBE-1.0.oncvpsp.upf
  S:  S_pbe_v1.4.uspp.F.UPF
  O:  O.pbe-n-kjpaw_psl.0.1.UPF
  H:  H.pbe-rrkjus_psl.1.0.0.UPF

ecutwfc: 45.0
ecutrho: 360.0
kpts: [2, 2, 1]
occupations: smearing
smearing: mv
degauss: 0.01
vdw_corr: dft-d3
conv_thr: 1.0e-6
forc_conv_thr: 1.0e-3
etot_conv_thr: 1.0e-4
mixing_beta: 0.4
"""


def build_defective_mos2_host(out_dir: str | Path) -> Path:
    """Create a 3x3 2H-MoS2 monolayer with one top-layer sulfur vacancy (26 atoms)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    slab = mx2(formula="MoS2", kind="2H", a=3.184, thickness=3.13, size=(3, 3, 1), vacuum=9.0)
    # Remove one top-layer sulfur atom near the center to break translational symmetry
    z_top_s = max(atom.position[2] for atom in slab if atom.symbol == "S")
    top_s_indices = [
        atom.index for atom in slab if atom.symbol == "S" and abs(atom.position[2] - z_top_s) < 0.2
    ]
    center_xy = 0.5 * (slab.cell[0, :2] + slab.cell[1, :2])
    vac_idx = min(
        top_s_indices,
        key=lambda i: float(((slab.positions[i, :2] - center_xy) ** 2).sum()),
    )
    del slab[vac_idx]

    cif_path = out_path / "host_mos2_sv.cif"
    write(cif_path, slab)
    (out_path / "qe_relax_config.template.yaml").write_text(QE_RELAX_TEMPLATE, encoding="utf-8")
    return cif_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="examples/mos2_sv_h2o",
        help="Output directory for host_mos2_sv.cif and QE relax config template.",
    )
    args = parser.parse_args()
    cif = build_defective_mos2_host(args.output)
    print(f"[mlip2dft] Wrote defective 2H-MoS2 host (26 atoms) to: {cif}")
    print(f"[mlip2dft] Wrote QE relax + D3 template to: {Path(args.output) / 'qe_relax_config.template.yaml'}")
    print("\nNext step (screen with CHGNet + E_ads + resume):")
    print(
        f"  mlip2dft screen --structure {cif} --adsorbate H2O --model chgnet --device cuda \\\n"
        f"    --grid 4 --orientations all --height 2.2 --fmax 0.03 --fix-host \\\n"
        f"    --calc-e-ads --resume --output {args.output}/screen_chgnet"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
