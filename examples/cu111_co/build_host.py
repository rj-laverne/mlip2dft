"""Generate the 3x3x3 fcc Cu(111) slab used in the CO adsorption benchmark."""

from pathlib import Path
from ase.build import fcc111
from ase.io import write


def main() -> None:
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=7.5)
    out = Path(__file__).with_name("host_cu111.cif")
    write(out, slab)
    print(f"Wrote {out} ({len(slab)} atoms)")


if __name__ == "__main__":
    main()
