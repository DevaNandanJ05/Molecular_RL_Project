#!/usr/bin/env python3
"""
==============================================================================
HIGH-PERFORMANCE 10 NS PRODUCTION MOLECULAR DYNAMICS PIPELINE
Target: DRD2 GPCR (6LUQ) + Clinical Reference Haloperidol
Engine: OpenMM 8.1.2 with CUDA FP16/FP32 Mixed Precision on NVIDIA RTX 3050
==============================================================================
"""

import os
import sys
import time
import shutil
import openmm
import openmm.app as app
from openmm import unit

WORKDIR = os.path.expanduser("~/drd2_md_haloperidol")
WINDOWS_OUTPUT_DIR = "/mnt/c/Users/devan/OneDrive/Desktop/final project/md_simulation_haloperidol"
TOPOL_PATH = os.path.join(WORKDIR, "topol.top")
GRO_PATH = os.path.join(WORKDIR, "em.gro")
GMX_TOP_DIR = "/opt/conda/envs/md_env/share/gromacs/top"

os.makedirs(WINDOWS_OUTPUT_DIR, exist_ok=True)
os.chdir(WORKDIR)

print("=" * 80)
print("  DRD2 + HALOPERIDOL (REFERENCE CONTROL): 10 NS PRODUCTION MD ON RTX 3050")
print("=" * 80)
print(f"  Working Directory: {WORKDIR}")
print(f"  Windows Output:    {WINDOWS_OUTPUT_DIR}")

# 1. Load Coordinates & Topology
print("\n[1/6] Loading Energy-Minimized Coordinates and GROMACS Topology...")
gro = app.GromacsGroFile(GRO_PATH)
top = app.GromacsTopFile(
    TOPOL_PATH,
    periodicBoxVectors=gro.getPeriodicBoxVectors(),
    includeDir=GMX_TOP_DIR
)
total_atoms = len(gro.positions)
print(f"  --> Successfully loaded solvated system ({total_atoms:,} total atoms).")

# 2. Build CUDA Physics System
print("\n[2/6] Building OpenMM Thermodynamic Physics System...")
system = top.createSystem(
    nonbondedMethod=app.PME,
    nonbondedCutoff=1.0 * unit.nanometer,
    constraints=app.HBonds,
    rigidWater=True,
    ewaldErrorTolerance=0.0005
)

barostat = openmm.MonteCarloBarostat(1.0 * unit.bar, 310.0 * unit.kelvin, 25)
system.addForce(barostat)

integrator = openmm.LangevinMiddleIntegrator(
    310.0 * unit.kelvin,
    1.0 / unit.picosecond,
    0.002 * unit.picosecond
)

platform = openmm.Platform.getPlatformByName("CUDA")
properties = {"Precision": "mixed", "DeviceIndex": "0"}

sim = app.Simulation(top.topology, system, integrator, platform, properties)
sim.context.setPositions(gro.positions)
print("  --> System compiled onto NVIDIA RTX 3050 (CUDA Mixed Precision).")

# 3. 100 ps Equilibration
print("\n[3/6] Running NPT Equilibration (100 ps at 310 K, 1.0 bar)...")
t0 = time.time()
sim.context.setVelocitiesToTemperature(310.0 * unit.kelvin)
sim.step(50000)
print(f"  --> Equilibration complete in {time.time() - t0:.1f} seconds.")

# 4. Production Setup (10 Nanoseconds)
TOTAL_STEPS = 5000000
REPORT_FREQ = 5000
LOG_FREQ = 2500

DCD_PATH = os.path.join(WORKDIR, "trajectory_haloperidol_10ns.dcd")
PROGRESS_CSV = os.path.join(WORKDIR, "md_progress.csv")
CHECKPOINT_PATH = os.path.join(WORKDIR, "checkpoint.chk")

sim.reporters.append(app.DCDReporter(DCD_PATH, REPORT_FREQ))
sim.reporters.append(app.StateDataReporter(
    PROGRESS_CSV,
    LOG_FREQ,
    step=True,
    time=True,
    potentialEnergy=True,
    kineticEnergy=True,
    totalEnergy=True,
    temperature=True,
    speed=True,
    separator=","
))

print("\n" + "=" * 80)
print("  [4/6] LAUNCHING 10-NANOSECOND PRODUCTION RUN (5,000,000 STEPS)")
print(f"  Trajectory output: {DCD_PATH}")
print(f"  Progress log:      {PROGRESS_CSV}")
print("=" * 80)

CHUNK_SIZE = 50000
chunks_total = TOTAL_STEPS // CHUNK_SIZE
start_prod_time = time.time()

for chunk_idx in range(1, chunks_total + 1):
    chunk_start = time.time()
    sim.step(CHUNK_SIZE)
    chunk_end = time.time()

    current_step = chunk_idx * CHUNK_SIZE
    simulated_ns = (current_step * 0.002) / 1000.0
    elapsed_chunk = chunk_end - chunk_start
    chunk_speed = (CHUNK_SIZE * 0.002 / 1000.0) / (elapsed_chunk / 86400.0)
    remaining_hours = ((TOTAL_STEPS - current_step) / CHUNK_SIZE) * elapsed_chunk / 3600.0

    sim.saveCheckpoint(CHECKPOINT_PATH)
    if chunk_idx % 5 == 0 or chunk_idx == chunks_total:
        try:
            shutil.copy(PROGRESS_CSV, os.path.join(WINDOWS_OUTPUT_DIR, "md_progress.csv"))
        except Exception:
            pass

    print(
        f"  [Progress: {simulated_ns:5.2f} / 10.00 ns] "
        f"Step {current_step:,}/{TOTAL_STEPS:,} | "
        f"Speed: {chunk_speed:5.1f} ns/day | "
        f"ETA: {remaining_hours:4.1f} hours"
    )
    sys.stdout.flush()

print(f"\n[5/6] Production MD Completed! Total time: {(time.time() - start_prod_time)/3600.0:.2f} hours.")

# 5. Save Final Coordinates
final_pdb_path = os.path.join(WORKDIR, "md_haloperidol_10ns_final.pdb")
state = sim.context.getState(getPositions=True)
with open(final_pdb_path, "w") as f:
    app.PDBFile.writeFile(sim.topology, state.getPositions(), f)

# 6. Mirror completed deliverables to Windows directory
print("\n[6/6] Mirroring deliverables to Windows final project folder...")
for fname in ["trajectory_haloperidol_10ns.dcd", "md_haloperidol_10ns_final.pdb", "md_progress.csv", "checkpoint.chk"]:
    src = os.path.join(WORKDIR, fname)
    dst = os.path.join(WINDOWS_OUTPUT_DIR, fname)
    if os.path.exists(src):
        shutil.copy(src, dst)
        print(f"  --> Copied {fname} ({os.path.getsize(dst):,} bytes).")

print("\n" + "=" * 80)
print("  HALOPERIDOL CONTROL MD COMPLETE & DELIVERABLES MIRRORED!")
print("=" * 80)
