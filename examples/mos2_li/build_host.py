"""Generate the 3x3 monolayer 2H-MoS2 host structure used in the benchmark."""

from pathlib import Path
from ase.build import mx2
from ase.io import write


def main() -> None:
    mos2 = mx2(formula="MoS2", kind="2H", a=3.18, thickness=3.19, size=(3, 3, 1), vacuum=7.5)
    out = Path(__file__).with_name("host_mos2.cif")
    write(out, mos2)
    print(f"Wrote {out} ({len(mos2)} atoms)")


if __name__ == "__main__":
    main()
