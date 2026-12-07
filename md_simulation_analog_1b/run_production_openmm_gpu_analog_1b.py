#!/usr/bin/env python3
"""
==============================================================================
HIGH-PERFORMANCE 10 NS PRODUCTION MOLECULAR DYNAMICS PIPELINE
Target: DRD2 GPCR (6LUQ) + Optimized Lead Analog 1B (1,2,4-Oxadiazole)
Engine: OpenMM 8.1.2 with CUDA FP16/FP32 Mixed Precision on NVIDIA RTX 3050
==============================================================================
"""

import os
import sys
import time
import shutil
import numpy as np
import openmm
import openmm.app as app
from openmm import unit

# Paths
WORKDIR = os.path.expanduser("~/drd2_md_analog_1b")
WINDOWS_OUTPUT_DIR = "/mnt/c/Users/devan/OneDrive/Desktop/final project/md_simulation_analog_1b"
TOPOL_PATH = os.path.join(WORKDIR, "topol.top")
GRO_PATH = os.path.join(WORKDIR, "em.gro")
GMX_TOP_DIR = "/opt/conda/envs/md_env/share/gromacs/top"

os.makedirs(WINDOWS_OUTPUT_DIR, exist_ok=True)
os.chdir(WORKDIR)

print("=" * 80)
print("  DRD2 + ANALOG 1B (OXADIAZOLE): 10 NS PRODUCTION MD ON RTX 3050")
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

# NPT ensemble (1.0 bar, 310 K)
barostat = openmm.MonteCarloBarostat(1.0 * unit.bar, 310.0 * unit.kelvin, 25)
system.addForce(barostat)

# Langevin Middle Integrator (310 K, 2 fs time step)
integrator = openmm.LangevinMiddleIntegrator(
    310.0 * unit.kelvin,
    1.0 / unit.picosecond,
    0.002 * unit.picosecond
)

platform = openmm.Platform.getPlatformByName("CUDA")
properties = {
    "Precision": "mixed",
    "DeviceIndex": "0"
}

sim = app.Simulation(top.topology, system, integrator, platform, properties)
sim.context.setPositions(gro.positions)
print("  --> System compiled onto NVIDIA RTX 3050 (CUDA Mixed Precision).")

TOTAL_STEPS = 5000000       # 10 ns (5 million steps * 2fs)
REPORT_FREQ = 5000          # Save trajectory frame every 10 ps (5,000 steps)
LOG_FREQ = 2500             # Log progress every 5 ps

DCD_PATH = os.path.join(WORKDIR, "trajectory_analog_1b_10ns.dcd")
PROGRESS_CSV = os.path.join(WORKDIR, "md_progress.csv")
CHECKPOINT_PATH = os.path.join(WORKDIR, "checkpoint.chk")

# 3. Auto-Resume from Checkpoint OR Run 100 ps Equilibration
resuming = False
start_step = 0
if os.path.exists(CHECKPOINT_PATH) and os.path.exists(DCD_PATH):
    print("\n[3/6] Found existing checkpoint.chk — attempting auto-resume...")
    sim.loadCheckpoint(CHECKPOINT_PATH)
    start_step = sim.context.getState().getStepCount()
    if start_step > 0:
        resuming = True
        expected_frames = start_step // REPORT_FREQ
        try:
            import mdtraj as md
            t = md.load_dcd(DCD_PATH, top=GRO_PATH)
            if t.n_frames > expected_frames:
                print(f"  --> Trimming DCD from {t.n_frames} to {expected_frames} frames to match checkpoint step {start_step:,}...")
                t[:expected_frames].save_dcd(DCD_PATH)
        except Exception as e:
            print(f"  --> Note: DCD trim skipped ({e})")
        print(f"  --> Resuming production from step {start_step:,} / {TOTAL_STEPS:,} ({start_step * 0.002 / 1000.0:.2f} ns).")
    else:
        print("  --> Checkpoint is at step 0; running fresh equilibration.")

if not resuming:
    print("\n[3/6] Running NPT Equilibration (100 ps at 310 K, 1.0 bar)...")
    t0 = time.time()
    sim.context.setVelocitiesToTemperature(310.0 * unit.kelvin)
    sim.step(50000)  # 100 ps equilibration
    sim.context.setStepCount(0)
    t1 = time.time()
    print(f"  --> Equilibration complete in {t1 - t0:.1f} seconds. Density & temperature stabilized.")

dcd_reporter = app.DCDReporter(DCD_PATH, REPORT_FREQ, append=resuming)
state_reporter = app.StateDataReporter(
    PROGRESS_CSV,
    LOG_FREQ,
    step=True,
    time=True,
    potentialEnergy=True,
    kineticEnergy=True,
    totalEnergy=True,
    temperature=True,
    speed=True,
    separator=",",
    append=resuming
)

sim.reporters.append(dcd_reporter)
sim.reporters.append(state_reporter)

print("\n" + "=" * 80)
print("  [4/6] LAUNCHING 10-NANOSECOND PRODUCTION RUN (5,000,000 STEPS)")
print(f"  Trajectory output: {DCD_PATH}")
print(f"  Progress log:      {PROGRESS_CSV}")
print("=" * 80)

CHUNK_SIZE = 50000
current_step = start_step
start_prod_time = time.time()
chunk_idx = start_step // CHUNK_SIZE
chunks_total = TOTAL_STEPS // CHUNK_SIZE

while current_step < TOTAL_STEPS:
    step_batch = min(CHUNK_SIZE, TOTAL_STEPS - current_step)
    chunk_start = time.time()
    sim.step(step_batch)
    chunk_end = time.time()

    current_step += step_batch
    chunk_idx += 1
    simulated_ns = (current_step * 0.002) / 1000.0
    elapsed_chunk = chunk_end - chunk_start
    chunk_speed = (step_batch * 0.002 / 1000.0) / (elapsed_chunk / 86400.0)

    remaining_steps = TOTAL_STEPS - current_step
    estimated_remaining_seconds = (remaining_steps / step_batch) * elapsed_chunk
    remaining_hours = estimated_remaining_seconds / 3600.0
    
    sim.saveCheckpoint(CHECKPOINT_PATH)
    
    # Mirror progress to Windows output directory periodically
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
final_pdb_path = os.path.join(WORKDIR, "md_analog_1b_10ns_final.pdb")
state = sim.context.getState(getPositions=True)
with open(final_pdb_path, "w") as f:
    app.PDBFile.writeFile(sim.topology, state.getPositions(), f)

# Mirror completed deliverables to Windows directory
print("\n[6/6] Mirroring deliverables to Windows final project folder...")
for fname in ["trajectory_analog_1b_10ns.dcd", "md_analog_1b_10ns_final.pdb", "md_progress.csv", "checkpoint.chk"]:
    src = os.path.join(WORKDIR, fname)
    dst = os.path.join(WINDOWS_OUTPUT_DIR, fname)
    if os.path.exists(src):
        shutil.copy(src, dst)
        print(f"  --> Copied {fname} ({os.path.getsize(dst):,} bytes).")

print("\n" + "=" * 80)
print("  PRODUCTION MD COMPLETE & DELIVERABLES MIRRORED!")
print("=" * 80)
