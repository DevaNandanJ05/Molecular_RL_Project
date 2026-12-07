# DRD2 + Haloperidol (Clinical Reference Control) 10 ns MD Pipeline

This directory (`md_simulation_haloperidol/`) contains the **10.0 ns Molecular Dynamics Control** for **Haloperidol** bound to human **Dopamine Receptor D2 (`6LUQ`)**, using the exact same Amber99SB-ILDN / GAFF2 / AM1-BCC / TIP3P / OpenMM 8.1.2 protocol as Molecule 1 and Analog 1B.

## Launch 10 ns Production Run
Double-click [`launch_overnight_10ns.bat`](launch_overnight_10ns.bat), or run in PowerShell:
```powershell
wsl -e bash -c "export PATH='/opt/conda/envs/md_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:$PATH'; cd ~/drd2_md_haloperidol && python3 run_production_openmm_gpu.py"
```

## Post-Processing (After 10 ns Completes)
Run the generalized analysis suite inside WSL2 `md_env` to generate RMSD, Asp114 persistence, RMSF, and 1,000-frame MM-GBSA results in `md_simulation_haloperidol/`.
