# Third-Party Licenses, Attribution, and Non-Endorsement Notice

`mlip2dft` is an independent open-source workflow package distributed under the MIT License (see `LICENSE`). It does **not** bundle, modify, or redistribute the source code, compiled binaries, pretrained neural network weights, or pseudopotential files of any third-party package listed below. Users install and obtain those external tools and data files directly from their respective upstream maintainers under their respective licenses.

## External Dependencies and Interfacing Tools

1. **Atomic Simulation Environment (ASE)**
   - License: GNU Lesser General Public License v2.1 or later (LGPL-2.1-or-later)
   - Usage: Imported as an unmodified external Python library for structure manipulation, optimization, and file I/O.
   - Reference: A. H. Larsen et al., *J. Phys.: Condens. Matter* **29**, 273002 (2017).

2. **CHGNet**
   - License: Modified BSD-3-Clause License (Copyright (c) 2023, The Regents of the University of California, through Lawrence Berkeley National Laboratory and UC Berkeley)
   - Usage: Optional runtime Python dependency (`--model chgnet`).
   - Reference: B. Deng et al., *Nature Machine Intelligence* **5**, 1031-1041 (2023).

3. **MACE (`mace-torch`)**
   - License: MIT License (code and MACE-MP-0 checkpoints; note that certain separate foundation checkpoints such as MACE-OFF23 carry distinct academic licenses—users are responsible for reviewing the license of any checkpoint they load).
   - Usage: Optional runtime Python dependency (`--model mace`).
   - Reference: I. Batatia et al., *arXiv:2401.00096* (2024).

4. **Quantum ESPRESSO (`pw.x`)**
   - License: GNU General Public License v2 or later (GPL-2.0-or-later)
   - Usage: Invoked strictly as an independent external executable via generated plain-text input files (`pw.in`), shell runner scripts, and parsed text output files (`pw.out`). No Quantum ESPRESSO code is linked into or redistributed by `mlip2dft`.
   - Reference: P. Giannozzi et al., *J. Phys.: Condens. Matter* **29**, 465901 (2017).

5. **PSlibrary Pseudopotentials (`.UPF`)**
   - License: GNU General Public License v2 (GPL-2.0)
   - Usage: Referenced by filename only in example YAML configuration templates. No `.UPF` files are included in this repository; users must download them independently from the official Quantum ESPRESSO / PSlibrary distribution.
   - Reference: A. Dal Corso, *Comput. Mater. Sci.* **95**, 337-350 (2014).

6. **Core Scientific Python Ecosystem**
   - NumPy (BSD-3-Clause), Matplotlib (PSF-based), PyYAML (MIT), pytest (MIT).

## Non-Endorsement Statement

`mlip2dft` is an independent project and is not affiliated with, sponsored by, or endorsed by the University of California, Lawrence Berkeley National Laboratory, the U.S. Department of Energy, the Quantum ESPRESSO Foundation, the ASE developers, or the MACE authors. All product names and trademarks belong to their respective owners.
