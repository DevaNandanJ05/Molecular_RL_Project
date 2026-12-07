@echo off
setlocal enabledelayedexpansion

set TIMESTEPS=250000
set BATCH_SIZE=256
set WORKERS=16

if not "%1"=="" set TIMESTEPS=%1
if not "%2"=="" set BATCH_SIZE=%2
if not "%3"=="" set WORKERS=%3

echo ==============================================================================
echo   STARTING 3-SEED MOLECULAR RL EXPERIMENTAL TRIALS (WINDOWS DOCKER)
echo   Timesteps per Seed : %TIMESTEPS%
echo   Batch Size         : %BATCH_SIZE%
echo   CPU Docking Workers: %WORKERS%
echo ==============================================================================

REM 1. Verify/Build Docker GPU image
echo Checking for mol-rl:gpu image...
docker image inspect mol-rl:gpu >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Building mol-rl:gpu image...
    docker build -f Dockerfile.gpu -t mol-rl:gpu .
)

REM 2. Run Seeds sequentially
for %%S in (42 123 2024) do (
    echo.
    echo ==============================================================================
    echo   LAUNCHING RUN: SEED %%S
    echo ==============================================================================
    docker run --gpus all --rm ^
        -v "%cd%\checkpoints:/app/checkpoints/hpc_max_run" ^
        -v "%cd%\logs:/app/logs/hpc_max_run" ^
        mol-rl:gpu ^
        --timesteps %TIMESTEPS% ^
        --batch-size %BATCH_SIZE% ^
        --workers %WORKERS% ^
        --seed %%S

    echo   COMPLETED SEED %%S!
)

echo.
echo ==============================================================================
echo   ALL 3 SEED TRIALS COMPLETE! READY FOR STATISTICAL COMPILATION.
echo   Checkpoints in checkpoints\hpc_max_run\seed_42\, seed_123\, seed_2024\
echo   Logs in logs\hpc_max_run\seed_42\, seed_123\, seed_2024\
echo ==============================================================================
pause
