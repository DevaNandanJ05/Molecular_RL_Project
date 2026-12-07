@echo off
title DRD2 + Analog 1B (Oxadiazole) 10ns Production MD Simulation
color 0A
echo ==============================================================================
echo   LAUNCHING 10 NS PRODUCTION RUN FOR ANALOG 1B ON RTX 3050 CUDA
echo ==============================================================================
echo.
echo Target: Dopamine Receptor D2 (6LUQ) + Optimized Lead Analog 1B
echo Steps:  5,000,000 steps (10.0 Nanoseconds)
echo GPU:    NVIDIA GeForce RTX 3050 Laptop GPU (CUDA Mixed Precision)
echo.
echo Starting simulation in WSL2...
echo You can minimize this window and let your laptop run overnight.
echo ==============================================================================
echo.

wsl -e bash -c "export PATH='/opt/conda/envs/md_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:$PATH'; cd ~/drd2_md_analog_1b && python3 run_production_openmm_gpu.py"

echo.
echo ==============================================================================
echo Simulation completed!
pause
