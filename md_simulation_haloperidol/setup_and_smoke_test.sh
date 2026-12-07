#!/bin/bash
set -e

export PATH="/opt/conda/envs/md_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:$PATH"
export GMX_MAXCONSTRWARN=-1

WORKDIR="$HOME/drd2_md_haloperidol"
PROJECT_DIR="/mnt/c/Users/devan/OneDrive/Desktop/final project"
WIN_DIR="$PROJECT_DIR/md_simulation_haloperidol"

mkdir -p "$WORKDIR"
cd "$WORKDIR"

echo "=== [1/6] Extracting MODEL 1 of Haloperidol & Parameterizing via ACPYPE ==="
if [ -f "ligand_GMX.gro" ] && [ -f "ligand_GMX.itp" ]; then
    echo "Using cached ligand_GMX.gro and ligand_GMX.itp"
else
    python3 - << EOF
with open("$PROJECT_DIR/data/reference/haloperidol_docked_pose.pdb") as f:
    lines = []
    for line in f:
        if line.startswith("MODEL") and "2" in line.split():
            break
        if line.startswith(("ATOM", "HETATM", "CONECT")):
            lines.append(line)
with open("haloperidol_model1.pdb", "w") as out:
    out.writelines(lines)
    out.write("END\n")
print("Extracted haloperidol_model1.pdb")
EOF

    obabel -ipdb haloperidol_model1.pdb -omol2 -O haloperidol_h.mol2 -h
    acpype -i haloperidol_h.mol2 -c bcc -n 0 -a gaff2 -o gmx -f
    cp haloperidol_h.acpype/haloperidol_h_GMX.gro ./ligand_GMX.gro
    cp haloperidol_h.acpype/haloperidol_h_GMX.itp ./ligand_GMX.itp
fi

echo "=== [2/6] Loading Repaired DRD2 Receptor (6LUQ) AMBER99SB-ILDN Topology ==="
if [ -f "$HOME/drd2_md_analog_1b/protein_processed.gro" ] && [ -f "$HOME/drd2_md_analog_1b/protein_topol.top" ]; then
    cp "$HOME/drd2_md_analog_1b/protein_processed.gro" ./protein_processed.gro
    cp "$HOME/drd2_md_analog_1b/protein_topol.top" ./topol.top
    echo "Reused identical repaired DRD2 receptor topology from drd2_md_analog_1b."
else
    grep '^ATOM  ' "$PROJECT_DIR/data/raw/6luq.pdb" > drd2_from_6luq.pdb
    echo -e "8\n1" | gmx pdb2gmx -f drd2_from_6luq.pdb -o protein_processed.gro -water tip3p -ignh -missing
fi

echo "=== [3/6] Merging Complex & Updating topol.top ==="
python3 - << 'EOF'
with open('protein_processed.gro') as f:
    p_lines = f.readlines()
with open('ligand_GMX.gro') as f:
    l_lines = f.readlines()

p_atoms = int(p_lines[1].strip())
l_atoms = int(l_lines[1].strip())

with open('complex.gro', 'w') as f:
    f.write('DRD2 Haloperidol Complex\n')
    f.write(f'{p_atoms + l_atoms}\n')
    for line in p_lines[2:-1]:
        f.write(line)
    for line in l_lines[2:-1]:
        f.write(line)
    f.write(p_lines[-1])

with open('topol.top') as f:
    t_lines = [
        line for line in f
        if not line.strip().startswith(('ligand_h', 'SOL', 'NA ', 'NA\t', 'CL ', 'CL\t'))
    ]
t_text = ''.join(t_lines)

if '#include "ligand_GMX.itp"' not in t_text:
    t_text = t_text.replace(
        '#include "amber99sb-ildn.ff/forcefield.itp"',
        '#include "amber99sb-ildn.ff/forcefield.itp"\n; Include ligand topology\n#include "ligand_GMX.itp"'
    )

with open('topol.top', 'w') as f:
    f.write(t_text)
    if not t_text.endswith('\n'):
        f.write('\n')
    f.write('haloperidol_h      1\n')
EOF

echo "=== [4/6] Solvating (1.0 nm Cubic Box) & Adding 0.15 M NaCl ==="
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

echo "=== [5/6] Energy Minimization (Steepest Descent) ==="
cat << 'EOF' > em.mdp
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

gmx grompp -f em.mdp -c solv_ions.gro -p topol.top -o em.tpr -maxwarn 2
gmx mdrun -v -deffnm em

echo "=== [6/6] Installing OpenMM Production Script & Running CUDA Smoke Test ==="
cp "$WIN_DIR/run_production_openmm_gpu_haloperidol.py" "$WORKDIR/run_production_openmm_gpu.py"
chmod +x "$WORKDIR/run_production_openmm_gpu.py"

python3 - << 'EOF'
import openmm
import openmm.app as app
from openmm import unit

gro = app.GromacsGroFile("em.gro")
top = app.GromacsTopFile(
    "topol.top",
    periodicBoxVectors=gro.getPeriodicBoxVectors(),
    includeDir="/opt/conda/envs/md_env/share/gromacs/top"
)
print(f"Total solvated atoms: {len(gro.positions):,}")
system = top.createSystem(
    nonbondedMethod=app.PME,
    nonbondedCutoff=1.0 * unit.nanometer,
    constraints=app.HBonds,
    rigidWater=True,
    ewaldErrorTolerance=0.0005
)
system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 310.0 * unit.kelvin, 25))
integrator = openmm.LangevinMiddleIntegrator(310.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
plat = openmm.Platform.getPlatformByName("CUDA")
sim = app.Simulation(top.topology, system, integrator, plat, {"Precision": "mixed", "DeviceIndex": "0"})
sim.context.setPositions(gro.positions)
sim.context.setVelocitiesToTemperature(310.0 * unit.kelvin)
e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
sim.step(1000)
e1 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
sim.saveCheckpoint("smoke_test.chk")
print(f"SMOKE TEST PASSED! E_init={e0:.2f} kJ/mol -> E_post={e1:.2f} kJ/mol")
EOF
