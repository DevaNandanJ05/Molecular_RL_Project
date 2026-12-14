#!/bin/bash
# ==============================================================================
# Continuous HPC Publication Queue Runner:
#   Stages 1-3: 3 x 150k IF-ARS Seeds (42, 123, 2024) -> seeds_150k/
#   Stage 4:    1 x 150k --no-ifars Ablation (Seed 42) -> ablation_no_ifars_150k/
#   Stage 5:    1 x 150k REINVENT Baseline (Seed 42)  -> baseline_reinvent_150k/
#
# Crash-safe:
#   - Skips any stage that already has ppo_hpc_max_final.pt
#   - Auto-resumes any in-progress stage from its latest ppo_hpc_max_iter_*.pt
# ==============================================================================
set -e

BATCH_SIZE=${BATCH_SIZE:-256}
WORKERS=${WORKERS:-24}
SEED_STEPS=${SEED_STEPS:-150000}
ABLATION_STEPS=${ABLATION_STEPS:-150000}
REINVENT_STEPS=${REINVENT_STEPS:-150000}
EXHAUSTIVENESS=${EXHAUSTIVENESS:-}

run_stage() {
    local RUN_NAME="$1"
    local TIMESTEPS="$2"
    local SEED="$3"
    shift 3
    local FINAL_CKPT="/app/checkpoints/${RUN_NAME}/seed_${SEED}/ppo_hpc_max_final.pt"

    echo ""
    echo "=============================================================================="
    echo "  [$(date '+%Y-%m-%d %H:%M:%S')] STAGE: ${RUN_NAME} | Seed: ${SEED} | Steps: ${TIMESTEPS} | Args: $*"
    echo "=============================================================================="

    if [ -f "$FINAL_CKPT" ]; then
        echo "  [SKIP] Found completed checkpoint: $FINAL_CKPT"
        return 0
    fi

    local CMD=(
        python -u /app/scripts/train_ppo_hpc_max.py
        --run-name "$RUN_NAME"
        --timesteps "$TIMESTEPS"
        --batch-size "$BATCH_SIZE"
        --workers "$WORKERS"
        --seed "$SEED"
    )
    if [ -n "$EXHAUSTIVENESS" ]; then
        CMD+=(--exhaustiveness "$EXHAUSTIVENESS")
    fi
    if [ "$#" -gt 0 ]; then
        CMD+=("$@")
    fi

    "${CMD[@]}"

    echo "  [$(date '+%Y-%m-%d %H:%M:%S')] COMPLETED: ${RUN_NAME} (seed_${SEED})"
}

echo "=============================================================================="
echo "  STARTING CONTINUOUS MOLECULAR RL HPC PUBLICATION QUEUE"
echo "  Batch Size: ${BATCH_SIZE} | CPU Workers: ${WORKERS}"
echo "  Stages 1-3: seeds_150k             (${SEED_STEPS} steps x 3 seeds: 42, 123, 2024)"
echo "  Stage 4:    ablation_no_ifars_150k (${ABLATION_STEPS} steps, seed 42, --no-ifars)"
echo "  Stage 5:    baseline_reinvent_150k (${REINVENT_STEPS} steps, seed 42, --algo reinvent)"
echo "=============================================================================="

run_stage "seeds_150k"             "$SEED_STEPS"     42
run_stage "seeds_150k"             "$SEED_STEPS"     123
run_stage "seeds_150k"             "$SEED_STEPS"     2024
run_stage "ablation_no_ifars_150k" "$ABLATION_STEPS" 42 --no-ifars
run_stage "baseline_reinvent_150k" "$REINVENT_STEPS" 42 --algo reinvent

echo ""
echo "=============================================================================="
echo "  ALL QUEUED RUNS COMPLETE! (3x150k Seeds + 150k --no-ifars + 150k REINVENT)"
echo "=============================================================================="
