@echo off
setlocal enabledelayedexpansion

set BATCH_SIZE=256
set WORKERS=24
if not "%~1"=="" set BATCH_SIZE=%~1
if not "%~2"=="" set WORKERS=%~2

cd /d "%~dp0"

echo ==============================================================================
echo   CONTINUOUS HPC QUEUE LAUNCHER (500k Grand Run + 3 x 250k Seeds)
echo   Batch Size: %BATCH_SIZE% ^| CPU Workers: %WORKERS%
echo ==============================================================================

REM Ensure distinct host output folders exist before mounting
if not exist "checkpoints\grand_run_500k" mkdir "checkpoints\grand_run_500k"
if not exist "checkpoints\seeds_250k" mkdir "checkpoints\seeds_250k"
if not exist "logs\grand_run_500k" mkdir "logs\grand_run_500k"
if not exist "logs\seeds_250k" mkdir "logs\seeds_250k"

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
    -v "%cd%\checkpoints\grand_run_500k:/app/checkpoints/grand_run_500k" ^
    -v "%cd%\checkpoints\seeds_250k:/app/checkpoints/seeds_250k" ^
    -v "%cd%\logs\grand_run_500k:/app/logs/grand_run_500k" ^
    -v "%cd%\logs\seeds_250k:/app/logs/seeds_250k" ^
    mol-rl:queue
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Continuous queue container exited with error code %ERRORLEVEL%!
    exit /b %ERRORLEVEL%
)

echo ==============================================================================
echo   CONTINUOUS QUEUE FINISHED!
echo   Outputs in:
echo     checkpoints\grand_run_500k\seed_42\  and  logs\grand_run_500k\seed_42\
echo     checkpoints\seeds_250k\seed_42,123,2024\ and logs\seeds_250k\seed_42,123,2024\
echo ==============================================================================
pause
