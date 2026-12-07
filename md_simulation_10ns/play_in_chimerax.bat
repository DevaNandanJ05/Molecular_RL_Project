@echo off
title DRD2 - Molecule 1 10ns MD Trajectory Playback
echo ===============================================================================
echo            DRD2 GPCR : Molecule 1 (10 ns MD Trajectory Interactive Playback)
echo ===============================================================================
echo [INFO] Launching ChimeraX 3D Molecular Graphics Engine...
echo [INFO] Loading Dry Complex Topology: dry_complex.pdb (6,888 atoms)
echo [INFO] Streaming Aligned Trajectory: trajectory_dry_aligned.dcd (1,000 frames)
echo.

set CHIMERAX_EXE=C:\Program Files\ChimeraX 1.12\bin\ChimeraX.exe

if not exist "%CHIMERAX_EXE%" (
    echo [ERROR] ChimeraX not found at "%CHIMERAX_EXE%".
    echo Please install ChimeraX or open simulation_10ns_movie_200frames.pdb in PyMOL / VMD.
    pause
    exit /b 1
)

start "" "%CHIMERAX_EXE%" "%~dp0launch_playback.cxc"
echo [SUCCESS] ChimeraX launched! Use the Coordinate Set slider at the bottom of ChimeraX to play, scrub, or pause the 10 ns trajectory.
echo.
exit /b 0
