#!/bin/bash
# ==============================================================================
# Continuous HPC Queue Runner:
#   Stage 1: 500,000-step Grand Run (Seed 42) -> checkpoints/grand_run_500k/seed_42
#   Stage 2: 250,000-step 3-Seed Suite (Seeds 42, 123, 2024) -> checkpoints/seeds_250k/seed_<N>
#
# Crash-safe:
#   - Skips any stage that already has ppo_hpc_max_final.pt
#   - Auto-resumes any in-progress stage from its latest ppo_hpc_max_iter_*.pt
# ==============================================================================
set -e

BATCH_SIZE=${BATCH_SIZE:-256}
WORKERS=${WORKERS:-24}
GRAND_STEPS=${GRAND_STEPS:-500000}
SEED_STEPS=${SEED_STEPS:-250000}

run_stage() {
    local RUN_NAME="$1"
    local TIMESTEPS="$2"
    local SEED="$3"
    local FINAL_CKPT="/app/checkpoints/${RUN_NAME}/seed_${SEED}/ppo_hpc_max_final.pt"

    echo ""
    echo "=============================================================================="
    echo "  [$(date '+%Y-%m-%d %H:%M:%S')] STAGE: ${RUN_NAME} | Seed: ${SEED} | Steps: ${TIMESTEPS}"
    echo "=============================================================================="

    if [ -f "$FINAL_CKPT" ]; then
        echo "  [SKIP] Found completed checkpoint: $FINAL_CKPT"
        return 0
    fi

    python -u /app/scripts/train_ppo_hpc_max.py \
        --run-name "$RUN_NAME" \
        --timesteps "$TIMESTEPS" \
        --batch-size "$BATCH_SIZE" \
        --workers "$WORKERS" \
        --seed "$SEED"

    echo "  [$(date '+%Y-%m-%d %H:%M:%S')] COMPLETED: ${RUN_NAME} (seed_${SEED})"
}

echo "=============================================================================="
echo "  STARTING CONTINUOUS MOLECULAR RL HPC QUEUE"
echo "  Batch Size: ${BATCH_SIZE} | CPU Workers: ${WORKERS}"
echo "  Stage 1: grand_run_500k (500,000 steps, seed 42)"
echo "  Stage 2: seeds_250k     (250,000 steps x 3 seeds: 42, 123, 2024)"
echo "=============================================================================="

run_stage "grand_run_500k" "$GRAND_STEPS" 42
run_stage "seeds_250k"     "$SEED_STEPS"  42
run_stage "seeds_250k"     "$SEED_STEPS"  123
run_stage "seeds_250k"     "$SEED_STEPS"  2024

echo ""
echo "=============================================================================="
echo "  ALL QUEUED RUNS COMPLETE! (500k Grand Run + 3x250k Seed Suite)"
echo "=============================================================================="
