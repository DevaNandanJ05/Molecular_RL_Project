#!/bin/bash
# ==============================================================================
# 10 NANOSECOND GROMACS MD PIPELINE FOR DRD2 + MOLECULE 1 (RTX 3050 LAP GPU)
# ==============================================================================
set -e

export PATH="/opt/conda/envs/md_env/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export GMX_MAXCONSTRWARN=-1

WORKDIR="$HOME/drd2_md_10ns"
PROJECT_DIR="/mnt/c/Users/devan/OneDrive/Desktop/final project"
OUTPUT_DIR="$PROJECT_DIR/md_simulation_10ns"

mkdir -p "$WORKDIR"
mkdir -p "$OUTPUT_DIR"
cd "$WORKDIR"

echo "=========================================================================="
echo " STARTING AUTOMATED 10 NS GROMACS SIMULATION ON LOCAL RTX 3050"
echo " Working directory: $WORKDIR"
echo " Output directory: $OUTPUT_DIR"
echo "=========================================================================="

# --- 1. Prepare Ligand Topology (Skip if cached) ---
if [ -f "ligand_GMX.gro" ] && [ -f "ligand_GMX.itp" ]; then
    echo "=== Step 1/7: Ligand topology already generated, using cached files ==="
else
    echo "=== Step 1/7: Parameterizing Molecule 1 with ACPYPE (AM1-BCC + GAFF2) ==="
    cp "$PROJECT_DIR/gromacs_colab_ready/ligand_H.pdb" "$WORKDIR/ligand_H.pdb"
    obabel -ipdb ligand_H.pdb -omol2 -O ligand_h.mol2 -h
    acpype -i ligand_h.mol2 -c bcc -n 0 -a gaff2 -o gmx -f
    cp ligand_h.acpype/ligand_h_GMX.gro ./ligand_GMX.gro
    cp ligand_h.acpype/ligand_h_GMX.itp ./ligand_GMX.itp
fi

# --- 2. Clean and Repair DRD2 Structure (6LUQ) ---
echo "=== Step 2/7: Repairing DRD2 Receptor Structure & Generating AMBER99SB Topology ==="
grep '^ATOM  ' "$PROJECT_DIR/data/raw/6luq.pdb" > drd2_from_6luq.pdb

python3 - << 'EOF'
from pdbfixer import PDBFixer
from openmm.app import PDBFile

print("Fixing DRD2 incomplete sidechains with PDBFixer...")
fixer = PDBFixer(filename='drd2_from_6luq.pdb')
fixer.findMissingResidues()
fixer.findMissingAtoms()
print(f"Found and repaired missing atoms in {len(fixer.missingAtoms)} residues.")
fixer.addMissingAtoms()
with open('drd2_repaired.pdb', 'w') as f:
    PDBFile.writeFile(fixer.topology, fixer.positions, f)
print("DRD2 receptor repaired successfully.")
EOF

# Build protein topology using Amber99sb-ildn and TIP3P water
echo -e "8\n1" | gmx pdb2gmx -f drd2_repaired.pdb -o protein_processed.gro -water tip3p -ignh

# --- 3. Assemble Complex ---
echo "=== Step 3/7: Merging Receptor and Ligand into Complex ==="
python3 - << 'EOF'
with open('protein_processed.gro') as f:
    p_lines = f.readlines()
with open('ligand_GMX.gro') as f:
    l_lines = f.readlines()

p_atoms = int(p_lines[1].strip())
l_atoms = int(l_lines[1].strip())

with open('complex.gro', 'w') as f:
    f.write('DRD2 Molecule 1 Complex\n')
    f.write(f'{p_atoms + l_atoms}\n')
    for line in p_lines[2:-1]:
        f.write(line)
    for line in l_lines[2:-1]:
        f.write(line)
    f.write(p_lines[-1])

with open('topol.top') as f:
    t_lines = f.readlines()

with open('topol.top', 'w') as f:
    for line in t_lines:
        f.write(line)
        if 'forcefield.itp"' in line:
            f.write('; Include ligand topology\n')
            f.write('#include "ligand_GMX.itp"\n\n')
    f.write('ligand_h           1\n')
EOF

# Create combined index group (Protein + Ligand)
printf '1 | 13\nname 14 Protein_Ligand\nq\n' | gmx make_ndx -f complex.gro -o index.ndx

# --- 4. Solvation and Ion Neutralization ---
echo "=== Step 4/7: Solvating (1.0nm Box) & Neutralizing (0.15M NaCl) ==="
gmx editconf -f complex.gro -o newbox.gro -c -d 1.0 -bt cubic
gmx solvate -cp newbox.gro -cs spc216.gro -o solv.gro -p topol.top

cat << 'EOF' > ions.mdp
integrator  = steep
emtol       = 1000.0
emstep      = 0.01
nsteps      = 50000
nstlist     = 1
cutoff-scheme = Verlet
ns_type     = grid
coulombtype = cutoff
rcoulomb    = 1.0
rvdw        = 1.0
pbc         = xyz
EOF

gmx grompp -f ions.mdp -c solv.gro -p topol.top -o ions.tpr -maxwarn 2
echo "SOL" | gmx genion -s ions.tpr -o solv_ions.gro -p topol.top -pname NA -nname CL -neutral -conc 0.15

# --- 5. Energy Minimization ---
echo "=== Step 5/7: Running Energy Minimization (Steepest Descent) ==="
cat << 'EOF' > minim.mdp
integrator  = steep
emtol       = 1000.0
emstep      = 0.01
nsteps      = 50000
nstlist     = 1
cutoff-scheme = Verlet
ns_type     = grid
coulombtype = PME
rcoulomb    = 1.0
rvdw        = 1.0
pbc         = xyz
EOF

gmx grompp -f minim.mdp -c solv_ions.gro -p topol.top -o em.tpr -maxwarn 2
gmx mdrun -v -deffnm em

# --- 6. Equilibration (NVT and NPT at 310 K) ---
echo "=== Step 6/7: Running NVT and NPT Equilibration (310 K, 1 Bar) ==="
cat << 'EOF' > nvt.mdp
title       = NVT equilibration 
define      = -DPOSRES
integrator  = md
nsteps      = 50000     ; 100 ps
dt          = 0.002
nstxout     = 0
nstvout     = 0
nstenergy   = 1000
nstlog      = 1000
continuation = no
constraint_algorithm = lincs
constraints = h-bonds
lincs_iter  = 1
lincs_order = 4
cutoff-scheme = Verlet
ns_type     = grid
nstlist     = 10
rcoulomb    = 1.0
rvdw        = 1.0
coulombtype = PME
pme_order   = 4
fourierspacing = 0.16
tcoupl      = V-rescale
tc-grps     = Protein_Ligand Water_and_Ions
tau_t       = 0.1     0.1
ref_t       = 310     310
pcoupl      = no
pbc         = xyz
DispCorr    = EnerPres
gen_vel     = yes
gen_temp    = 310
gen_seed    = -1
EOF

gmx grompp -f nvt.mdp -c em.gro -r em.gro -p topol.top -n index.ndx -o nvt.tpr -maxwarn 2
gmx mdrun -v -deffnm nvt -nb gpu -pme gpu -bonded gpu || gmx mdrun -v -deffnm nvt

cat << 'EOF' > npt.mdp
title       = NPT equilibration 
define      = -DPOSRES
integrator  = md
nsteps      = 50000     ; 100 ps
dt          = 0.002
nstxout     = 0
nstvout     = 0
nstenergy   = 1000
nstlog      = 1000
continuation = yes
constraint_algorithm = lincs
constraints = h-bonds
lincs_iter  = 1
lincs_order = 4
cutoff-scheme = Verlet
ns_type     = grid
nstlist     = 10
rcoulomb    = 1.0
rvdw        = 1.0
coulombtype = PME
pme_order   = 4
fourierspacing = 0.16
tcoupl      = V-rescale
tc-grps     = Protein_Ligand Water_and_Ions
tau_t       = 0.1     0.1
ref_t       = 310     310
pcoupl      = C-rescale
pcoupltype  = isotropic
tau_p       = 2.0
ref_p       = 1.0
compressibility = 4.5e-5
pbc         = xyz
DispCorr    = EnerPres
gen_vel     = no
EOF

gmx grompp -f npt.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p topol.top -n index.ndx -o npt.tpr -maxwarn 2
gmx mdrun -v -deffnm npt -nb gpu -pme gpu -bonded gpu || gmx mdrun -v -deffnm npt

# --- 7. Production 10 ns MD Simulation ---
echo "=== Step 7/7: RUNNING 10-NANOSECOND PRODUCTION MD (5,000,000 STEPS) ==="
cat << 'EOF' > md_10ns.mdp
title       = DRD2 Molecule 1 10ns Production MD
integrator  = md
nsteps      = 5000000   ; 10 ns (5 million steps * 2fs)
dt          = 0.002
nstxout     = 0
nstvout     = 0
nstfout     = 0
nstenergy   = 5000
nstlog      = 5000
nstxout-compressed  = 5000
compressed-x-grps   = System
continuation = yes
constraint_algorithm = lincs
constraints = h-bonds
lincs_iter  = 1
lincs_order = 4
cutoff-scheme = Verlet
ns_type     = grid
nstlist     = 10
rcoulomb    = 1.0
rvdw        = 1.0
coulombtype = PME
pme_order   = 4
fourierspacing = 0.16
tcoupl      = V-rescale
tc-grps     = Protein_Ligand Water_and_Ions
tau_t       = 0.1     0.1
ref_t       = 310     310
pcoupl      = Parrinello-Rahman
pcoupltype  = isotropic
tau_p       = 2.0
ref_p       = 1.0
compressibility = 4.5e-5
pbc         = xyz
DispCorr    = EnerPres
gen_vel     = no
EOF

gmx grompp -f md_10ns.mdp -c npt.gro -t npt.cpt -p topol.top -n index.ndx -o md_10ns.tpr -maxwarn 2
gmx mdrun -v -deffnm md_10ns -nb gpu -pme gpu -bonded gpu || gmx mdrun -v -deffnm md_10ns

# --- 8. Final Trajectory Processing & RMSD Analysis ---
echo "=== Analyzing Trajectory and Extracting RMSD Data ==="
echo -e "1\n0" | gmx trjconv -s md_10ns.tpr -f md_10ns.xtc -o md_10ns_noPBC.xtc -pbc nojump -ur compact
echo -e "1\n13" | gmx rms -s md_10ns.tpr -f md_10ns_noPBC.xtc -o rmsd_ligand.xvg -tu ns -n index.ndx
echo -e "4\n4" | gmx rms -s md_10ns.tpr -f md_10ns_noPBC.xtc -o rmsd_protein.xvg -tu ns

# Copy all key deliverables to Windows workspace
cp rmsd_ligand.xvg "$OUTPUT_DIR/"
cp rmsd_protein.xvg "$OUTPUT_DIR/"
cp md_10ns_noPBC.xtc "$OUTPUT_DIR/trajectory_10ns.xtc"
cp md_10ns.tpr "$OUTPUT_DIR/"
cp complex.gro "$OUTPUT_DIR/"
cp md_10ns.log "$OUTPUT_DIR/"

echo "=========================================================================="
echo " 10 NS SIMULATION COMPLETED SUCCESSFULLY!"
echo " Results safely saved to: $OUTPUT_DIR"
echo "=========================================================================="
