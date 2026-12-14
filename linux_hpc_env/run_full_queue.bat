@echo off
setlocal enabledelayedexpansion

set BATCH_SIZE=256
set WORKERS=24
if not "%~1"=="" set BATCH_SIZE=%~1
if not "%~2"=="" set WORKERS=%~2

cd /d "%~dp0"

echo ==============================================================================
echo   CONTINUOUS HPC QUEUE LAUNCHER (3x150k Seeds + 150k --no-ifars + 150k REINVENT)
echo   Batch Size: %BATCH_SIZE% ^| CPU Workers: %WORKERS%
echo ==============================================================================

REM Ensure distinct host output folders exist before mounting
if not exist "checkpoints\seeds_150k" mkdir "checkpoints\seeds_150k"
if not exist "checkpoints\ablation_no_ifars_150k" mkdir "checkpoints\ablation_no_ifars_150k"
if not exist "checkpoints\baseline_reinvent_150k" mkdir "checkpoints\baseline_reinvent_150k"
if not exist "logs\seeds_150k" mkdir "logs\seeds_150k"
if not exist "logs\ablation_no_ifars_150k" mkdir "logs\ablation_no_ifars_150k"
if not exist "logs\baseline_reinvent_150k" mkdir "logs\baseline_reinvent_150k"

REM Build base GPU image and queue image (Docker layer cache keeps this fast
REM while ensuring COPY . /app picks up any latest code/reference updates)
echo Building mol-rl:gpu...
docker build -f Dockerfile.gpu -t mol-rl:gpu .
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to build mol-rl:gpu!
    exit /b 1
)

echo Building mol-rl:queue...
docker build -f Dockerfile.queue -t mol-rl:queue .
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to build mol-rl:queue!
    exit /b 1
)

echo Launching continuous queue container...
docker run --gpus all --rm ^
    -e BATCH_SIZE=%BATCH_SIZE% ^
    -e WORKERS=%WORKERS% ^
    -v "%cd%\checkpoints\seeds_150k:/app/checkpoints/seeds_150k" ^
    -v "%cd%\checkpoints\ablation_no_ifars_150k:/app/checkpoints/ablation_no_ifars_150k" ^
    -v "%cd%\checkpoints\baseline_reinvent_150k:/app/checkpoints/baseline_reinvent_150k" ^
    -v "%cd%\logs\seeds_150k:/app/logs/seeds_150k" ^
    -v "%cd%\logs\ablation_no_ifars_150k:/app/logs/ablation_no_ifars_150k" ^
    -v "%cd%\logs\baseline_reinvent_150k:/app/logs/baseline_reinvent_150k" ^
    mol-rl:queue
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Continuous queue container exited with error code %ERRORLEVEL%!
    exit /b %ERRORLEVEL%
)

echo ==============================================================================
echo   CONTINUOUS QUEUE FINISHED!
echo   Outputs in:
echo     checkpoints\seeds_150k\seed_42,123,2024\       and logs\seeds_150k\
echo     checkpoints\ablation_no_ifars_150k\seed_42\    and logs\ablation_no_ifars_150k\
echo     checkpoints\baseline_reinvent_150k\seed_42\    and logs\baseline_reinvent_150k\
echo ==============================================================================
pause
