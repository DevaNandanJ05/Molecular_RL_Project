# 🚀 DRD2 + Analog 1B (Oxadiazole) 10 ns Production MD Pipeline

This directory contains the complete, pre-configured, and smoke-tested **10.0 Nanosecond Molecular Dynamics Pipeline** for **Analog 1B (1,2,4-oxadiazole lead)** bound to human **Dopamine Receptor D2 (`6LUQ`)**.

---

## 🔬 System Specifications

* **Protein Target:** Human DRD2 Class-A GPCR (`6LUQ`, 6,844 atoms).
* **Ligand:** Optimized Lead Analog 1B ($C_{23}H_{18}ClN_{3}O_{2}$, 47 atoms, GAFF2 / AM1-BCC).
* **Solvent Box:** Cubic periodic box with $1.0\text{ nm}$ buffer, $48,000+$ TIP3P water molecules.
* **Ionic Neutralization:** $0.15\text{ M NaCl}$ ($140\text{ Na}^+, 157\text{ Cl}^-$).
* **Total System Size:** **$152,166\text{ Atoms}$**.
* **Ensemble:** NPT ($310.0\text{ K}$, $1.0\text{ bar}$ Monte Carlo Barostat).
* **Simulation Engine:** OpenMM 8.1.2 with CUDA Mixed Precision on NVIDIA GeForce RTX 3050 Laptop GPU.

---

## ⚡ Smoke Test Status

* **Smoke Test Run:** **100% PASSED** on RTX 3050 CUDA.
* **Initial Potential Energy:** $-2,519,461.00\text{ kJ/mol}$ (Stable, zero atomic clashes).
* **Post-Equilibration Energy:** $-2,145,810.34\text{ kJ/mol}$.
* **Test Checkpoint:** Verified and written successfully ($22.6\text{ MB}$).

---

## 🌙 How to Launch the Full 10 ns Run Overnight

Whenever you are ready to leave your laptop running while you sleep:

### Option 1: Double-Click from Windows
Simply double-click the launcher script:
```
md_simulation_analog_1b/launch_overnight_10ns.bat
```

### Option 2: Run via Terminal (PowerShell or Bash)
```powershell
wsl -e bash -c "export PATH='/opt/conda/envs/md_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:$PATH'; cd ~/drd2_md_analog_1b && python3 run_production_openmm_gpu.py"
```

---

## 📦 Output Deliverables (Generated Automatically Upon Completion)
All trajectory and checkpoint files will be automatically mirrored to this directory:
1. `trajectory_analog_1b_10ns.dcd` (~1.8 GB, 1,000 frames sampled every 10 ps).
2. `md_analog_1b_10ns_final.pdb` (Final equilibrated 3D coordinates).
3. `md_progress.csv` (Time, energy, temperature, and speed logging).
4. `checkpoint.chk` (Full binary simulation state).
