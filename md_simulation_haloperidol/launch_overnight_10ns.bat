@echo off
title DRD2 + Haloperidol (Reference Control) 10ns Production MD Simulation
color 0B
echo ==============================================================================
echo   LAUNCHING 10 NS PRODUCTION RUN FOR HALOPERIDOL CONTROL ON RTX 3050 CUDA
echo ==============================================================================
echo.
echo Target: Dopamine Receptor D2 (6LUQ) + Clinical Reference Haloperidol
echo Steps:  5,000,000 steps (10.0 Nanoseconds)
echo GPU:    NVIDIA GeForce RTX 3050 Laptop GPU (CUDA Mixed Precision)
echo.
echo Starting simulation in WSL2...
echo ==============================================================================
echo.

wsl -e bash -c "export PATH='/opt/conda/envs/md_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:$PATH'; cd ~/drd2_md_haloperidol && python3 run_production_openmm_gpu.py"

echo.
echo ==============================================================================
echo Simulation completed!
pause
