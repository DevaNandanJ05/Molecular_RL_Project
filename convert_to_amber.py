#!/usr/bin/env python3
"""
Convert GROMACS topol.top + em.gro into stripped Amber prmtop files with mbondi2 radii
for OpenMM OBC2 MM-GBSA analysis.
"""

import argparse
import os
import parmed as pmd
from parmed.tools import changeRadii


def main():
    parser = argparse.ArgumentParser(description="Prepare mbondi2 Amber prmtop files for MM-GBSA")
    parser.add_argument("--workdir", default="/home/devanandanj/drd2_md_10ns", help="WSL MD working directory")
    parser.add_argument("--top", default="topol.top", help="GROMACS topology filename")
    parser.add_argument("--gro", default="em.gro", help="GROMACS coordinate filename")
    args = parser.parse_args()

    os.chdir(args.workdir)
    ff_link = "amber99sb-ildn.ff"
    ff_target = "/opt/conda/envs/md_env/share/gromacs/top/amber99sb-ildn.ff"
    if not os.path.exists(ff_link) and os.path.exists(ff_target):
        os.symlink(ff_target, ff_link)

    print(f"Loading {args.top} + {args.gro} in {args.workdir} with ParmEd...")
    top = pmd.load_file(args.top, xyz=args.gro)
    print(f"Loaded {len(top.atoms)} atoms.")

    print("Stripping solvent and ions (:SOL, :NA, :CL)...")
    top.strip(":SOL,NA,CL")
    print(f"Stripped complex: {len(top.atoms)} atoms, {len(top.residues)} residues.")

    print("Applying mbondi2 radii for OBC2 Generalized Born...")
    changeRadii(top, "mbondi2").execute()

    top.save("complex_mbondi2.prmtop", overwrite=True)
    top.save("complex_nowat.prmtop", overwrite=True)
    top.save("complex_nowat.inpcrd", overwrite=True)

    # Identify ligand residue (non-standard residue, typically last residue UNL/LIG)
    lig_res_idx = None
    for idx, res in enumerate(top.residues, start=1):
        if res.name in ("UNL", "LIG", "MOL", "DRG"):
            lig_res_idx = idx
            break
    if lig_res_idx is None:
        lig_res_idx = len(top.residues)

    receptor = top[f":1-{lig_res_idx - 1}"]
    changeRadii(receptor, "mbondi2").execute()
    receptor.save("receptor_mbondi2.prmtop", overwrite=True)
    receptor.save("receptor_nowat.prmtop", overwrite=True)
    print(f"Receptor system: {len(receptor.atoms)} atoms.")

    ligand = top[f":{lig_res_idx}"]
    changeRadii(ligand, "mbondi2").execute()
    ligand.save("ligand_mbondi2.prmtop", overwrite=True)
    ligand.save("ligand_nowat.prmtop", overwrite=True)
    print(f"Ligand system ({ligand.residues[0].name}): {len(ligand.atoms)} atoms.")
    print("ALL mbondi2 PRMTOP TOPOLOGIES READY FOR MM-GBSA!")


if __name__ == "__main__":
    main()
