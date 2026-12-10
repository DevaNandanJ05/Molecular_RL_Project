# Linux HPC & Workstation Execution Guide (GPU Accelerated)

This directory (`linux_hpc_env/`) contains the complete, self-contained Linux environment for high-throughput Molecular RL training with full NVIDIA GPU acceleration (CUDA) and parallel CPU docking (AutoDock Vina + PLIP).

---

## 📁 What's Included

- **`scripts/train_ppo_hpc_max.py`**: The 3-phase curriculum PPO training engine (Warmup, IF-ARS Ramp, ASP114 Exploitation).
- **`scripts/smoke_test.py`**: Quick validation test ensuring GPU, PyTorch, RDKit, PLIP, and checkpoints are functional.
- **`Dockerfile.gpu`**: Production Linux Docker image with CUDA 12.1, AutoDock Vina, and OpenBabel.
- **`checkpoints/molgpt_drd2_sft/best_model`**: Offline SFT weights (no HuggingFace download needed).
- **`data/raw/drd2_clean.pdbqt`**: Prepared DRD2 target receptor.
- **`data/reference/haloperidol_fingerprint.json`**: PLIP interaction reference fingerprint.

---

## 🚀 Option 1: Run with Docker (Recommended for HPC)

Docker eliminates all dependency compilation and runs identically on any Linux server with NVIDIA GPUs.

### Step 1: Build the GPU Image
```bash
cd linux_hpc_env
docker build -f Dockerfile.gpu -t mol-rl:gpu .
```

### Step 2: Run Training with Full GPU + 16 CPU Workers
```bash
docker run --gpus all --rm \
  -v $(pwd)/checkpoints:/app/checkpoints/run_december_1st_week \
  -v $(pwd)/logs:/app/logs/run_december_1st_week \
  mol-rl:gpu \
  --timesteps 500000 --batch-size 256 --workers 16
```

- **GPU:** Handles MolGPT batch autoregressive token generation & PPO surrogate optimization in FP16/TF32.
- **16 CPU Workers:** Evaluates 256 molecules per batch in ~10 seconds.
- **Output:** Checkpoints and CSV logs are written directly to your host's `checkpoints/` and `logs/` folders.

---

## ⚡ Option 2: Run with Singularity / Apptainer (Cluster SLURM HPCs)

If your lab cluster does not give you `sudo` / Docker permissions, use Apptainer:

```bash
# Build the .sif container
apptainer build mol-rl-gpu.sif docker-daemon:mol-rl:gpu

# Run with GPU support inside a SLURM script
apptainer run --nv \
  --bind $(pwd)/checkpoints:/app/checkpoints/run_december_1st_week \
  --bind $(pwd)/logs:/app/logs/run_december_1st_week \
  mol-rl-gpu.sif \
  --timesteps 500000 --batch-size 256 --workers 16
```

---

## 🧪 Option 3: Run Standalone Python on Linux Host

If your Linux HPC already has CUDA and Python/Conda:

```bash
# 1. Run the smoke test
python scripts/smoke_test.py

# 2. Run training
python scripts/train_ppo_hpc_max.py --timesteps 50000 --batch-size 256 --workers 16
```
