# ==============================================================================
# Linux Docker Container for Molecular RL (MolGPT + PPO + AutoDock Vina + PLIP)
# Base: Debian 12 (Bookworm) with Python 3.10
# ==============================================================================

FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Install system utilities and Linux OpenBabel (Active Bookworm repositories)
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    curl \
    build-essential \
    openbabel \
    libopenbabel-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 2. Download official static AutoDock Vina 1.2.5 binary for Linux
RUN wget -q https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.5/vina_1.2.5_linux_x86_64 -O /usr/local/bin/vina \
    && chmod +x /usr/local/bin/vina

# 3. Upgrade pip tooling
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# 4. Install PyTorch (CPU-optimized for fast builds and cloud CPU execution)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 5. Install RDKit, OpenBabel Python bindings, and Molecular RL dependencies
# Pin transformers==4.57.3 / tokenizers==0.22.1 / numpy<2 and install plip with --no-deps
RUN pip install --no-cache-dir \
    "numpy>=1.24.0,<2.0.0" \
    rdkit \
    openbabel-wheel \
    "transformers==4.57.3" \
    "tokenizers==0.22.1" \
    lxml \
    pandas \
    scikit-learn \
    tensorboard \
    biopython \
    && pip install --no-cache-dir --no-deps "plip>=2.3.0"

# 6. Copy project source code into container
COPY . /app

# 7. Create output directories and symlink Linux Vina to bin/vina
RUN mkdir -p /app/bin /app/checkpoints/run_december_1st_week /app/logs/run_december_1st_week /app/data/temp \
    && ln -sf /usr/local/bin/vina /app/bin/vina

# 8. Entrypoint runs training with unbuffered real-time stdout
ENTRYPOINT ["python", "-u", "scripts/train_ppo_hpc_max.py"]

# Default arguments for 200,000 steps on 4 CPU cores
CMD ["--timesteps", "200000", "--batch-size", "128", "--workers", "4", "--cpu"]
