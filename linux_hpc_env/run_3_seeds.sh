#!/bin/bash
# ==============================================================================
# Automated 3-Seed Experiment Runner for Research Paper Publishing
# Runs 3 independent PPO training runs (Seeds: 42, 123, 2024)
# Saves each run into checkpoints/hpc_max_run/seed_<SEED>/
# ==============================================================================

set -e

TIMESTEPS=${1:-250000}
BATCH_SIZE=${2:-256}
WORKERS=${3:-16}

SEEDS=(42 123 2024)

echo "=============================================================================="
echo "  STARTING 3-SEED MOLECULAR RL EXPERIMENTAL TRIALS"
echo "  Timesteps per Seed : $TIMESTEPS"
echo "  Batch Size         : $BATCH_SIZE"
echo "  CPU Docking Workers: $WORKERS"
echo "=============================================================================="

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "=============================================================================="
    echo "  [$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING RUN: SEED $SEED"
    echo "=============================================================================="

    # Run inside Docker if docker is available, otherwise run directly with python
    if command -v docker &> /dev/null && docker info &> /dev/null; then
        echo "Running via Docker GPU container..."
        docker run --gpus all --rm \
            -v "$(pwd)/checkpoints:/app/checkpoints/run_december_1st_week" \
            -v "$(pwd)/logs:/app/logs/run_december_1st_week" \
            mol-rl:gpu \
            --timesteps "$TIMESTEPS" \
            --batch-size "$BATCH_SIZE" \
            --workers "$WORKERS" \
            --seed "$SEED"
    else
        echo "Running via local Python environment..."
        python scripts/train_ppo_hpc_max.py \
            --timesteps "$TIMESTEPS" \
            --batch-size "$BATCH_SIZE" \
            --workers "$WORKERS" \
            --seed "$SEED"
    fi

    echo "  [$(date '+%Y-%m-%d %H:%M:%S')] COMPLETED SEED $SEED SUCCESSFULLY!"
done

echo ""
echo "=============================================================================="
echo "  ALL 3 SEED TRIALS COMPLETE! READY FOR STATISTICAL COMPILATION."
echo "  Results stored in logs/seed_42/, seed_123/, seed_2024/"
echo "=============================================================================="
