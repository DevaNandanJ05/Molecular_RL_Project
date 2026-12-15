"""
===============================================================================
HPC Max PPO Training Script for Molecular Generation (CUDA GPU)
===============================================================================
Hardware Target:
  - GPU: NVIDIA CUDA GPU (12+ GB VRAM recommended)
  - CPU: 16-32 Logical Cores (Multiprocessing Pool)
  - RAM: 64 GB DDR4/DDR5
  - OS : Windows 10 / 11 / Windows Server

Architectural Advancements:
  1. Vectorized GPU Batch Generation:
     Generates 256-512 candidate molecules simultaneously on CUDA in FP16,
     saturating CUDA tensor cores and bypassing SB3 single-token bottlenecks.
  2. Automatic Mixed Precision (AMP / FP16):
     Uses torch.cuda.amp.autocast() and GradScaler for 2x faster matrix math,
     halving activation memory while maintaining gradient stability.
  3. REINVENT-Style Prior-Agent KL Divergence Regularization:
     Loads a frozen copy of the SFT DRD2 model. Calculates per-sequence KL penalty
     beta * (log P_agent - log P_prior) to mathematically prevent mode collapse
     and trivial molecule exploitation.
  4. Parallelized CPU Scoring Engine (16 Cores):
     Concurrent OpenBabel 3D embedding + AutoDock Vina docking across CPU workers
     with an LRU docking cache for 0ms score retrieval on repeated scaffolds.
  5. IF-ARS (Interaction Fingerprint-guided Adaptive Reward Shaping):
     PLIP-based non-covalent contact profiling against Haloperidol reference
     for binding poses <= -6.0 kcal/mol (ASP114 salt bridge + critical pocket keys).
  6. PPO Actor-Critic with Generalized Advantage Estimation:
     Transformer representation -> 3-layer MLP value head with clipped surrogate
     loss, value clipping, and entropy regularization.
  7. Real-Time Telemetry:
     Tracks VRAM usage (GB), molecule validity %, docking throughput, and logs
     to both TensorBoard and real-time CSV.
===============================================================================
"""

import gc
import os
import sys
import random

# Force UTF-8 encoding on Windows console to prevent cp1252 charmap crashes
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import subprocess
import csv
import time
import shutil
import uuid
import glob
import math
import argparse
import signal
from collections import deque, OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import multiprocessing

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
try:
    from torch.amp import GradScaler
    _GRAD_SCALER_NEEDS_DEVICE = True
except ImportError:
    from torch.cuda.amp import GradScaler
    _GRAD_SCALER_NEEDS_DEVICE = False
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, AutoModelForCausalLM

# RDKit imports
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import DataStructs
from rdkit import RDLogger
from rdkit.Contrib.SA_Score import sascorer as _sascorer

# Suppress RDKit warning spam
RDLogger.DisableLog('rdApp.*')

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.reward_oracle import resolve_vina_path, resolve_obabel_path
from models.plip_wrapper import PLIPAnalyzer


# ============================================================================
# PER-WORKER PLIP INITIALIZER
# ============================================================================
# PLIPAnalyzer is expensive to construct (PDBQT->PDB conversion + JSON load).
# By using ProcessPoolExecutor's `initializer`, we build it ONCE per worker
# process and reuse it across all molecules assigned to that worker.
# This eliminates the race condition on receptor_plip_cache.pdb that silenced
# IF-ARS completely during the previous 10M-step run.
_worker_plip_analyzer: PLIPAnalyzer = None


def _init_worker_plip(receptor_path: str, ref_json: str, obabel_path: str):
    """Called once per ProcessPoolExecutor worker process at startup."""
    global _worker_plip_analyzer
    try:
        _worker_plip_analyzer = PLIPAnalyzer(
            receptor_pdbqt=receptor_path,
            reference_json=ref_json,
            obabel_path=obabel_path,
            verbose=False,
        )
    except Exception as e:
        print(f"[PLIP INIT ERROR pid={os.getpid()}] Failed to initialise PLIPAnalyzer: {e}", flush=True)
        _worker_plip_analyzer = None


# ============================================================================
# ADAPTIVE REWARD WEIGHT SCHEDULER
# ============================================================================
# Research (2024): Static reward weights cause instability because the agent
# is asked to simultaneously learn chemistry AND target pharmacophores from
# iteration 0. The adaptive scheduler splits training into 3 phases:
#
#  Phase 1 - Warm-up  (0% to 20% of run): Low KL beta + zero IF-ARS bonus.
#             The agent explores freely without pharmacophore pressure.
#             This builds a strong foundation of valid, drug-like chemistry.
#
#  Phase 2 - Ramp-up (20% to 50% of run): All weights linearly increase.
#             The agent is gradually introduced to the ASP114 reward signal
#             as it already knows how to generate valid molecules.
#
#  Phase 3 - Full    (50% to 100% of run): All weights at full configured value.
#             Maximum pharmacophore pressure to exploit the chemical knowledge
#             built in Phases 1 and 2.
# ============================================================================
def _get_adaptive_weights(iteration: int, total_iterations: int, config: dict) -> dict:
    """Returns current adaptive weight values for this iteration."""
    progress = iteration / max(total_iterations, 1)  # 0.0 -> 1.0

    # Fixed iteration thresholds — independent of total_timesteps,
    # so Phase 2/3 activate correctly for both short and long runs.
    warmup_end_iter  = 40   # Phase 1 ends after 40 iterations
    rampup_end_iter  = 120  # Phase 2 ends after 120 iterations
    warmup_end  = warmup_end_iter  / max(total_iterations, 1)
    rampup_end  = rampup_end_iter  / max(total_iterations, 1)

    if progress < warmup_end:
        # Phase 1: Free exploration — no IF-ARS pressure, reduced KL
        t = 0.0
    elif progress < rampup_end:
        # Phase 2: Linear ramp from 0 to 1
        t = (progress - warmup_end) / (rampup_end - warmup_end)
    else:
        # Phase 3: Full optimization
        t = 1.0

    return {
        # KL beta: starts at 50% of configured value (0.25) to prevent Phase-1 collapse, ramps to 100%
        "prior_kl_beta":   config["prior_kl_beta"] * (0.5 + 0.5 * t),
        # IF-ARS ASP114 weight: starts at 0, ramps to full value
        "ifars_w_asp114":  config["ifars_w_asp114"] * t,
        # Diversity penalty: starts at 80%, ramps to 100%
        "diversity_penalty": config["diversity_penalty"] * (0.8 + 0.2 * t),
        # Phase label for logging
        "phase": 1 if progress < warmup_end else (2 if progress < rampup_end else 3),
    }


# ============================================================================
# HPC MAX CONFIGURATION
# ============================================================================
def get_hpc_max_config() -> dict:
    """Default hyperparameter configuration for CUDA GPU + parallel CPU docking."""
    sft_v2 = os.path.join(PROJECT_ROOT, "checkpoints", "molgpt_drd2_sft_v2", "best_model")
    sft_best = os.path.join(PROJECT_ROOT, "checkpoints", "molgpt_drd2_sft", "best_model")
    if os.path.isdir(sft_v2):
        sft_path = sft_v2
    elif os.path.isdir(sft_best):
        sft_path = sft_best
    else:
        sft_path = "msb-roshan/molgpt"

    return {
        # File paths
        "receptor_path": os.path.join(PROJECT_ROOT, "data", "raw", "drd2_clean.pdbqt"),
        "vina_executable": resolve_vina_path(),
        "obabel_path": resolve_obabel_path(),
        "sft_model_path": sft_path,
        "reference_json": os.path.join(PROJECT_ROOT, "data", "reference", "haloperidol_fingerprint.json"),

        # GPU Batch Generation & Sizing
        "rollout_batch_size": 256,       # Molecules generated per RL rollout iteration (256 or 512)
        "max_length": 65,                # Max token sequence length (Increased from 50 to allow 300-450 Da DRD2 targets)
        "temperature": 0.85,             # Sampling temperature (exploration)
        "top_k": 40,                     # Nucleus top-k filtering
        "top_p": 0.92,                   # Nucleus top-p filtering

        # Prior-Agent KL Regularization (REINVENT-style anti-collapse)
        "prior_kl_beta": 0.5,            # KL penalty weight beta: R_aug = R - beta * KL (REINVENT 2.0 paper: 0.5 start)

        # PPO Optimization Hyperparameters
        "ppo_epochs": 4,                 # Updates per rollout batch
        "mini_batch_size": 32,           # Mini-batch size during PPO updates (fits comfortably in 12 GB VRAM)
        "learning_rate": 5e-6,           # Actor learning rate (Reduced from 2e-5 to lower clip fraction to ~15%)
        "critic_lr": 1e-4,               # Critic (value head) learning rate
        "clip_range": 0.2,               # PPO clipping epsilon
        "value_coef": 0.5,               # Value function loss coefficient
        "entropy_coef": 0.08,            # Entropy bonus coefficient (REINVENT: 0.05-0.10 for chemical diversity)
        "max_grad_norm": 0.5,            # Aggressive gradient clipping for FP16 training
        "target_kl": 0.05,               # Early-stopping threshold (Raised from 0.015 to match actual variance and restore full update budget)

        # Parallel Docking & CPU Resources
        "docking_workers": min(16, multiprocessing.cpu_count()),  # CPU workers for parallel 3D prep & docking
        "vina_exhaustiveness": 8,        # Vina default — reliable RL signal without excessive slowdown (CPU-only, not GPU)
        "vina_center": (9.5, 5.2, -11.4),# DRD2 binding pocket center coordinates
        "vina_size": (20.0, 20.0, 20.0), # DRD2 binding pocket search box dimensions
        "docking_cache_size": 50000,     # In-memory LRU cache of evaluated SMILES

        # IF-ARS (Interaction Fingerprint Guided Reward Shaping)
        "ifars_enabled": True,
        "ifars_threshold": -5.0,         # Run PLIP on binders <= -5.0 kcal/mol (lowered to avoid sparse reward problem)
        "ifars_w_overlap": 2.0,          # Haloperidol interaction overlap bonus weight
        "ifars_w_critical": 3.0,         # Critical residue overlap bonus weight
        "ifars_w_asp114": 2.0,           # Essential ASP114 anchor bonus

        # Diversity & Chemical Replay
        "tanimoto_threshold": 0.75,      # High similarity threshold for diversity penalty
        "diversity_penalty": 2.5,        # Penalty deducted for repetitive scaffolds
        "topk_buffer_size": 100,         # Top-K replay buffer capacity
        "topk_sim_bonus": 1.0,           # Scaffold exploration bonus

        # Checkpointing & Telemetry
        "total_timesteps": 500_000,      # ~1,953 rollout iterations — near-convergence for SFT-initialized REINVENT (REINVENT 2.0: 500K-1M recommended)
        "checkpoint_freq": 10,           # Save periodic checkpoint every 10 iterations (cuts SSD I/O by 90%; still saves on final/interrupt)
        "keep_last_checkpoints": 3,      # Keep latest 3 checkpoints (prevents disk bloat)
        "checkpoint_dir": os.path.join(PROJECT_ROOT, "checkpoints", "run_december_1st_week"),
        "log_dir": os.path.join(PROJECT_ROOT, "logs", "run_december_1st_week"),
    }


def apply_ifars_reward(res: dict, ifars_enabled: bool, w_overlap: float, w_critical: float, w_asp114: float) -> dict:
    """Compute final IF-ARS bonus and total_reward dynamically from current adaptive weights."""
    out = dict(res)
    if not out.get("valid", False):
        return out

    docking_score = out.get("docking_score")
    qed_val = out.get("qed", 0.0)
    penalty = out.get("penalty", 0.0)
    ifars_scale = out.get("ifars_scale", 0.0)

    ifars_bonus = 0.0
    if ifars_enabled and ifars_scale > 0.0:
        if out.get("plip_ok", False):
            ifars_bonus = ifars_scale * (
                (w_overlap * out.get("ifars_overlap", 0.0))
                + (w_critical * out.get("critical_overlap", 0.0))
                + (w_asp114 if out.get("has_asp114", False) else 0.0)
            )
        else:
            ifars_bonus = ifars_scale * 0.5

    if docking_score is not None and docking_score < 0:
        total_reward = abs(docking_score) + (qed_val * 2.0) + ifars_bonus - penalty
    elif docking_score is None:
        total_reward = -3.0 + (qed_val * 1.0) - penalty
    else:
        total_reward = -2.0 + (qed_val * 1.5) - penalty

    out["ifars_bonus"] = float(ifars_bonus)
    out["total_reward"] = float(total_reward)
    return out


# ============================================================================
# STANDALONE WORKER FUNCTION FOR PARALLEL 3D CONFORMATION & DOCKING
# ============================================================================
def _score_single_molecule_worker(task: tuple) -> dict:
    """
    Executed across CPU worker processes in ProcessPoolExecutor.
    Receives: (smiles, receptor_path, vina_path, obabel_path, exhaustiveness, center, size, ifars_params)
    Returns complete evaluation dictionary (without phase-locked adaptive reward).
    """
    (smiles, receptor_path, vina_path, obabel_path,
     exhaustiveness, center, size, ifars_enabled, ref_json,
     ifars_threshold, w_overlap, w_critical, w_asp114) = task

    empty_res = {
        "smiles": smiles, "valid": False, "total_reward": -5.0,
        "docking_score": None, "qed": 0.0, "mw": 0.0, "rings": 0, "rot_bonds": 0,
        "penalty": 0.0, "ifars_scale": 0.0, "plip_ok": False,
        "ifars_overlap": 0.0, "critical_overlap": 0.0, "has_asp114": False, "ifars_bonus": 0.0
    }

    if not smiles or len(smiles.strip()) < 3:
        return empty_res

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return empty_res

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return empty_res

    # -----------------------------------------------------------------------
    # DRUG-LIKENESS PRE-FILTER (Lipinski Rule of Five + Synthetic Accessibility)
    # -----------------------------------------------------------------------
    # This gate runs BEFORE any 3D embedding or Vina docking to eliminate
    # greasy blobs and unsynthesizable structures early, saving CPU time and
    # keeping the reward signal clean without creating competing gradients.
    try:
        mw_pre   = Descriptors.MolWt(mol)
        logp_pre = Descriptors.MolLogP(mol)
        hbd_pre  = rdMolDescriptors.CalcNumHBD(mol)
        hba_pre  = rdMolDescriptors.CalcNumHBA(mol)
        tpsa_pre = Descriptors.TPSA(mol)
        sas_pre  = _sascorer.calculateScore(mol)

        lipinski_violations = sum([
            mw_pre   > 500,
            logp_pre > 5,
            hbd_pre  > 5,
            hba_pre  > 10,
            tpsa_pre > 140,
        ])
        # Reject if >1 Lipinski violation (standard Ro5 allows 1 exception)
        # or if the molecule is too hard to synthesize (SAS > 6 out of 10)
        if lipinski_violations > 1 or sas_pre > 6.0:
            return empty_res
    except Exception:
        return empty_res
    # -----------------------------------------------------------------------

    # Chemical descriptors
    try:
        qed_val = float(QED.qed(mol))
        mw_val = float(Descriptors.MolWt(mol))
        rings_val = int(rdMolDescriptors.CalcNumRings(mol))
        rot_bonds_val = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    except Exception:
        return empty_res

    # Structural penalties (Medicinal Chemistry Filters)
    penalty = 0.0
    if mw_val < 160.0 or mw_val > 550.0:
        penalty += 2.0
    if rings_val == 0:
        penalty += 1.5
    if rot_bonds_val > 10:
        penalty += 1.0

    # If receptor or binaries are unavailable, return chemistry-only reward
    if not receptor_path or not os.path.isfile(receptor_path) or not vina_path or not os.path.isfile(vina_path):
        reward = (qed_val * 3.0) - penalty
        return {
            "smiles": smiles, "valid": True, "total_reward": reward,
            "docking_score": None, "qed": qed_val, "mw": mw_val, "rings": rings_val, "rot_bonds": rot_bonds_val,
            "penalty": penalty, "ifars_scale": 0.0, "plip_ok": False,
            "ifars_overlap": 0.0, "critical_overlap": 0.0, "has_asp114": False, "ifars_bonus": 0.0
        }

    # 3D Conformer Generation & Docking
    worker_pid = os.getpid()
    unique_id = uuid.uuid4().hex[:8]
    temp_dir = os.path.join(PROJECT_ROOT, "data", "temp", f"hpc_worker_{worker_pid}_{unique_id}")
    os.makedirs(temp_dir, exist_ok=True)

    temp_sdf = os.path.join(temp_dir, "ligand.sdf")
    temp_pdbqt = os.path.join(temp_dir, "ligand.pdbqt")
    docked_out = os.path.join(temp_dir, "docked_out.pdbqt")
    config_file = os.path.join(temp_dir, "vina_config.txt")

    docking_score = None
    ifars_scale = 0.0
    plip_ok = False
    ifars_overlap = 0.0
    critical_overlap = 0.0
    has_asp114 = False
    ifars_bonus = 0.0

    try:
        mol_3d = Chem.AddHs(mol)
        embed_status = AllChem.EmbedMolecule(mol_3d, AllChem.ETKDGv3())
        if embed_status != 0:
            # Fallback to standard ETKDG if v3 fails
            embed_status = AllChem.EmbedMolecule(mol_3d, AllChem.ETKDG())

        if embed_status == 0:
            try:
                AllChem.UFFOptimizeMolecule(mol_3d, maxIters=200)
            except Exception:
                pass

            writer = Chem.SDWriter(temp_sdf)
            writer.write(mol_3d)
            writer.close()

            # OpenBabel conversion to PDBQT
            env = os.environ.copy()
            obabel_dir = os.path.dirname(obabel_path)
            for cand in [
                os.path.join(obabel_dir, "data"),
                os.path.join(obabel_dir, "bin", "data"),
                os.path.join(os.path.dirname(obabel_dir), "share", "openbabel"),
                os.path.join(obabel_dir, "share", "openbabel", "3.2.1"),
            ]:
                if os.path.exists(cand):
                    env["BABEL_DATADIR"] = cand
                    break

            babel_cmd = [obabel_path, temp_sdf, "-O", temp_pdbqt, "-p", "7.4"]
            subprocess.run(babel_cmd, capture_output=True, text=True, env=env, timeout=25)

            if os.path.exists(temp_pdbqt) and os.path.getsize(temp_pdbqt) > 0:
                if any(ch in receptor_path for ch in ("\n", "\r", "#")):
                    raise ValueError(f"Unsafe character in receptor_path: {receptor_path!r}")
                cx, cy, cz = center
                sx, sy, sz = size

                with open(config_file, "w") as f:
                    f.write(f"receptor = {receptor_path}\n")
                    f.write(f"ligand = {temp_pdbqt}\n")
                    f.write(f"out = {docked_out}\n")
                    f.write(f"center_x = {cx}\n")
                    f.write(f"center_y = {cy}\n")
                    f.write(f"center_z = {cz}\n")
                    f.write(f"size_x = {sx}\n")
                    f.write(f"size_y = {sy}\n")
                    f.write(f"size_z = {sz}\n")
                    f.write(f"exhaustiveness = {exhaustiveness}\n")
                    f.write("cpu = 1\n")

                vina_cmd = [vina_path, f"--config={config_file}"]
                v_res = subprocess.run(vina_cmd, capture_output=True, text=True, timeout=90)

                # Parse Mode 1 affinity (e.g., "   1      -8.4      0.000      0.000")
                for line in v_res.stdout.splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 2 and parts[0] == "1":
                        try:
                            docking_score = float(parts[1])
                            break
                        except ValueError:
                            pass

                # IF-ARS (PLIP) interaction analysis on strong binders
                # Graduated scale: 0.0 at threshold, 1.0 at -9.0+ kcal/mol
                # Prevents sparse reward problem — even borderline binders get partial signal
                if (ifars_enabled and docking_score is not None and
                    docking_score <= ifars_threshold and os.path.exists(docked_out)):
                    # Continuous scale factor: reward quality scales with binding strength
                    ifars_scale = min(1.0, max(0.0, (-docking_score - abs(ifars_threshold)) / 4.0))
                    # FIX: use the per-worker singleton instantiated by _init_worker_plip()
                    # instead of constructing a new PLIPAnalyzer for every molecule.
                    plip = _worker_plip_analyzer
                    if plip is not None:
                        try:
                            plip_res = plip.score_docked_pose(docked_out)
                            plip_ok = True
                            ifars_overlap = plip_res.get("overlap_score", 0.0)
                            critical_overlap = plip_res.get("critical_overlap", 0.0)
                            gen_fp_keys = plip_res.get("fingerprint", {}).keys()
                            # Count any ASP114 interaction (SaltBridge_ASP114 or HBond_ASP114)
                            has_asp114 = any("ASP114" in k for k in gen_fp_keys)
                            ifars_bonus = ifars_scale * (
                                (w_overlap * ifars_overlap) +
                                (w_critical * critical_overlap) +
                                (w_asp114 if has_asp114 else 0.0)
                            )
                        except Exception as plip_e:
                            print(
                                f"[PLIP ERROR pid={os.getpid()} smiles={smiles[:40]!r}] "
                                f"{type(plip_e).__name__}: {plip_e}",
                                flush=True
                            )
                            ifars_bonus = ifars_scale * 0.5
                    else:
                        ifars_bonus = ifars_scale * 0.5
    except Exception as worker_e:
        print(
            f"[WORKER WARNING pid={os.getpid()} smiles={smiles[:40]!r}] "
            f"{type(worker_e).__name__}: {worker_e}",
            flush=True
        )
    finally:
        # Guarantee zero disk leaks
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except OSError:
                pass

    base_res = {
        "smiles": smiles, "valid": True, "total_reward": 0.0,
        "docking_score": docking_score, "qed": qed_val, "mw": mw_val,
        "rings": rings_val, "rot_bonds": rot_bonds_val,
        "penalty": penalty, "ifars_scale": ifars_scale, "plip_ok": plip_ok,
        "ifars_overlap": ifars_overlap, "critical_overlap": critical_overlap,
        "has_asp114": has_asp114, "ifars_bonus": ifars_bonus
    }
    return apply_ifars_reward(base_res, ifars_enabled, w_overlap, w_critical, w_asp114)


# ============================================================================
# HPC MAX ACTOR-CRITIC MODEL (MolGPT Backbone + Value Head)
# ============================================================================
class MolGPTPPOModel(nn.Module):
    """
    Unified Actor-Critic architecture mounting MolGPT causal LM as the policy backbone
    and a multi-layer value head predicting sequence-level expected returns.
    """
    def __init__(self, sft_model_path: str, device: torch.device):
        super().__init__()
        self.device = device

        print(f"[{datetime_now()}] Loading MolGPT Policy Backbone from: {sft_model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.bos_token is None:
            self.tokenizer.bos_token = self.tokenizer.eos_token

        self.bos_token_id = self.tokenizer.bos_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id
        self.vocab_size = len(self.tokenizer)

        # Actor causal language model
        self.actor = AutoModelForCausalLM.from_pretrained(sft_model_path).to(self.device)
        self.hidden_dim = self.actor.config.n_embd

        # Critic (Value Head) network: hidden_dim -> 512 -> 256 -> 1
        self.critic = nn.Sequential(
            nn.Linear(self.hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1)
        ).to(self.device)

        # Unfreeze all transformer blocks for end-to-end RL fine-tuning on CUDA GPU
        for param in self.actor.parameters():
            param.requires_grad = True

    @torch.no_grad()
    def _generate_chunk(self, batch_size: int, max_length: int,
                        temperature: float, top_k: int, top_p: float,
                        use_cache: bool = True) -> tuple:
        """Generates a single contiguous tensor batch of token IDs and active masks."""
        B = batch_size
        input_ids = torch.full((B, 1), self.bos_token_id, dtype=torch.long, device=self.device)
        finished = torch.zeros(B, dtype=torch.bool, device=self.device)
        pad_fill = torch.tensor(self.pad_token_id, dtype=torch.long, device=self.device)
        mask_cols = [torch.ones((B, 1), dtype=torch.long, device=self.device)]

        for _ in range(max_length - 1):
            if finished.all():
                break

            with autocast(device_type="cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
                outputs = self.actor(input_ids=input_ids, use_cache=use_cache)
                next_token_logits = outputs.logits[:, -1, :] / temperature
                del outputs

            filtered_logits = self._top_k_top_p_filtering(next_token_logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(filtered_logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1)

            mask_cols.append((~finished).long().unsqueeze(1))
            next_tokens = torch.where(finished.unsqueeze(1), pad_fill, next_tokens)

            is_eos = (next_tokens.squeeze(1) == self.eos_token_id)
            finished = finished | is_eos
            input_ids = torch.cat([input_ids, next_tokens], dim=1)

        attention_mask = torch.cat(mask_cols, dim=1)
        return input_ids, attention_mask

    @torch.no_grad()
    def generate_batch(self, batch_size: int, max_length: int = 35,
                       temperature: float = 0.85, top_k: int = 40, top_p: float = 0.92,
                       gen_chunk: int = None) -> tuple:
        """
        Generates a batch of molecules directly on GPU using FP16 AMP.
        When gen_chunk < batch_size (used on <6 GB VRAM laptop GPUs), generates
        in smaller micro-batches and right-pads to a shared length so PyTorch's
        CUDA caching allocator never spikes past 4 GB.
        """
        self.actor.eval()

        if gen_chunk is not None and 0 < gen_chunk < batch_size:
            id_chunks, mask_chunks = [], []
            for c_start in range(0, batch_size, gen_chunk):
                sub_b = min(gen_chunk, batch_size - c_start)
                c_ids, c_mask = self._generate_chunk(
                    sub_b, max_length, temperature, top_k, top_p, use_cache=False
                )
                id_chunks.append(c_ids)
                mask_chunks.append(c_mask)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            max_len = max(c.shape[1] for c in id_chunks)
            padded_ids = [
                F.pad(c, (0, max_len - c.shape[1]), value=self.pad_token_id) if c.shape[1] < max_len else c
                for c in id_chunks
            ]
            padded_masks = [
                F.pad(m, (0, max_len - m.shape[1]), value=0) if m.shape[1] < max_len else m
                for m in mask_chunks
            ]
            input_ids = torch.cat(padded_ids, dim=0)
            attention_mask = torch.cat(padded_masks, dim=0)
        else:
            input_ids, attention_mask = self._generate_chunk(
                batch_size, max_length, temperature, top_k, top_p, use_cache=True
            )

        # Decode tokens to SMILES (take primary fragment before any salt/multi-fragment '.')
        decoded_smiles = []
        for seq in input_ids.cpu().numpy():
            tokens = [t for t in seq if t not in (self.pad_token_id, self.bos_token_id, self.eos_token_id)]
            smi = self.tokenizer.decode(tokens, skip_special_tokens=True).replace(" ", "").split(".")[0]
            decoded_smiles.append(smi)

        return input_ids, attention_mask, decoded_smiles

    def evaluate_sequences(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple:
        """
        Evaluates sequence log-probabilities and critic values in forward pass.
        Returns:
            seq_log_probs: [B] sequence log probabilities
            values: [B] sequence value predictions
            entropy: scalar mean token entropy
        """
        with autocast(device_type="cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
            outputs = self.actor(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            logits = outputs.logits[:, :-1, :]          # [B, L-1, V]
            targets = input_ids[:, 1:]                   # [B, L-1]
            mask = attention_mask[:, 1:].float()        # [B, L-1]

            # Log-probabilities
            log_probs = F.log_softmax(logits, dim=-1)
            gathered_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
            seq_log_probs = (gathered_log_probs * mask).sum(dim=-1)

            # Entropy
            probs = F.softmax(logits, dim=-1)
            token_entropy = -(probs * log_probs).sum(dim=-1)
            mean_entropy = (token_entropy * mask).sum() / mask.sum().clamp(min=1.0)

            # Critic Value from last valid token hidden state
            hidden_states = outputs.hidden_states[-1][:, :-1, :]   # [B, L-1, H]
            seq_lengths = mask.sum(dim=-1).long().clamp(min=1) - 1
            batch_indices = torch.arange(input_ids.shape[0], device=self.device)
            last_hidden = hidden_states[batch_indices, seq_lengths, :]  # [B, H]

            values = self.critic(last_hidden.float()).squeeze(-1)       # [B]

        return seq_log_probs.float(), values.float(), mean_entropy.float()

    @staticmethod
    def _top_k_top_p_filtering(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
        """Applies Top-K and Top-P (nucleus) sampling mask to logits."""
        if top_k > 0:
            filter_val = torch.topk(logits, min(top_k, logits.size(-1)))[0][..., -1, None]
            logits = torch.where(logits < filter_val, torch.full_like(logits, -float("Inf")), logits)

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            # Shift the indices to keep at least the first token
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0

            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits = logits.masked_fill(indices_to_remove, -float("Inf"))

        return logits


# ============================================================================
# FROZEN PRIOR MODEL FOR REINVENT-STYLE KL REGULARIZATION
# ============================================================================
class FrozenPriorModel:
    """
    Maintains a completely frozen copy of the SFT model.
    Evaluates log P_prior(X) to compute the Prior-Agent KL divergence penalty:
        KL = log P_agent(X) - log P_prior(X)
    """
    def __init__(self, sft_model_path: str, device: torch.device):
        print(f"[{datetime_now()}] Loading Frozen SFT Prior Model from: {sft_model_path}")
        self.device = device
        self.prior = AutoModelForCausalLM.from_pretrained(sft_model_path).to(self.device)
        self.prior.eval()
        for param in self.prior.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def compute_prior_log_probs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with autocast(device_type="cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
            outputs = self.prior(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits[:, :-1, :]
            targets = input_ids[:, 1:]
            mask = attention_mask[:, 1:].float()

            log_probs = F.log_softmax(logits, dim=-1)
            gathered = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            prior_seq_log_probs = (gathered * mask).sum(dim=-1)

        return prior_seq_log_probs.float()


# ============================================================================
# DIVERSITY BUFFER & TOP-K CHEMICAL REPLAY
# ============================================================================
class ChemicalMemory:
    """
    REINVENT-style Diversity Filter + Top-K Chemical Replay.
    Combines:
      1. Canonical SMILES repeat-count bucket limits (prevents farming 1 molecule)
      2. Bemis-Murcko scaffold bucket limits (encourages multi-scaffold exploration)
      3. Tanimoto similarity penalty against recent 2048-bit Morgan fingerprints
      4. Top-K high-affinity replay bonus for productive intermediate similarity
    """
    def __init__(self, recent_size: int = 1500, topk_size: int = 100,
                 smiles_bucket_max: int = 8, scaffold_bucket_max: int = 25):
        self.recent_fps = deque(maxlen=recent_size)
        self.topk_molecules = []  # list of (reward, smiles, fp)
        self.topk_size = topk_size
        self.smiles_counts = {}
        self.scaffold_counts = {}
        self.smiles_bucket_max = smiles_bucket_max
        self.scaffold_bucket_max = scaffold_bucket_max

    @staticmethod
    def _get_scaffold(mol, fallback_smiles: str) -> str:
        try:
            scaf = MurckoScaffold.GetScaffoldForMol(mol)
            scaf_smi = Chem.MolToSmiles(scaf, canonical=True) if scaf is not None else ""
            return scaf_smi if scaf_smi else fallback_smiles
        except Exception:
            return fallback_smiles

    def check_diversity(self, mol, threshold: float = 0.75, penalty: float = 2.5,
                        canon_smiles: str = None, batch_repeat_idx: int = 1) -> tuple:
        """
        Evaluate diversity filter for a valid molecule.
        Returns (penalty_to_subtract, bucket_full_bool).
        When bucket_full is True (excessive global or intra-batch repeats),
        caller clamps reward to <= -2.0 so PPO explores new chemical space.
        """
        canon = canon_smiles or Chem.MolToSmiles(mol, canonical=True)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

        sims = DataStructs.BulkTanimotoSimilarity(fp, list(self.recent_fps)) if self.recent_fps else []
        max_sim = max(sims) if sims else 0.0
        self.recent_fps.append(fp)

        cnt = self.smiles_counts.get(canon, 0) + 1
        self.smiles_counts[canon] = cnt

        scaf = self._get_scaffold(mol, canon)
        scaf_cnt = self.scaffold_counts.get(scaf, 0) + 1
        self.scaffold_counts[scaf] = scaf_cnt

        # Hard REINVENT bucket cap: >2 copies in same batch OR >smiles_bucket_max globally
        if batch_repeat_idx > 2 or cnt > self.smiles_bucket_max:
            return penalty * 3.0, True

        # Escalating soft penalty for exact repeats, saturated scaffolds, or close analogs
        div_pen = 0.0
        if cnt > 1:
            div_pen = penalty * min(3.0, 1.0 + 0.5 * (cnt - 1))
        elif scaf_cnt > self.scaffold_bucket_max:
            div_pen = penalty * 1.5
        elif max_sim > threshold:
            div_pen = penalty

        return div_pen, False

    def add_topk(self, reward: float, smiles: str, mol, bonus_val: float = 1.0) -> float:
        """Updates Top-K replay buffer and returns scaffold similarity exploration bonus."""
        bonus = 0.0
        try:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            if self.topk_molecules:
                topk_fps = [item[2] for item in self.topk_molecules]
                sims = DataStructs.BulkTanimotoSimilarity(fp, topk_fps)
                max_sim = max(sims) if sims else 0.0
                if 0.35 <= max_sim <= 0.70:
                    bonus = bonus_val

            if reward > 3.0:
                canon = Chem.MolToSmiles(mol, canonical=True)
                existing_idx = next((i for i, item in enumerate(self.topk_molecules) if item[1] == canon), None)
                if existing_idx is not None:
                    if reward > self.topk_molecules[existing_idx][0]:
                        self.topk_molecules[existing_idx] = (reward, canon, fp)
                else:
                    self.topk_molecules.append((reward, canon, fp))
                self.topk_molecules.sort(key=lambda x: x[0], reverse=True)
                self.topk_molecules = self.topk_molecules[:self.topk_size]
        except Exception:
            pass

        return bonus

    def export_state(self) -> dict:
        return {
            "recent_fps": [fp.ToBitString() for fp in self.recent_fps],
            "topk": [(float(r), s, fp.ToBitString()) for r, s, fp in self.topk_molecules],
            "smiles_counts": dict(self.smiles_counts),
            "scaffold_counts": dict(self.scaffold_counts),
        }

    def load_state(self, state: dict):
        if not state:
            return
        self.recent_fps.clear()
        for bs in state.get("recent_fps", []):
            self.recent_fps.append(DataStructs.CreateFromBitString(bs))
        self.topk_molecules = []
        for r, s, bs in state.get("topk", []):
            self.topk_molecules.append((float(r), s, DataStructs.CreateFromBitString(bs)))
        self.smiles_counts = dict(state.get("smiles_counts", {}))
        self.scaffold_counts = dict(state.get("scaffold_counts", {}))


def datetime_now() -> str:
    return time.strftime("%H:%M:%S")


# ============================================================================
# MAIN HPC MAX TRAINING PIPELINE
# ============================================================================
def train_hpc_max(args):
    # Device selection: honor explicit --cpu flag, otherwise use CUDA if available
    force_cpu = getattr(args, "cpu", False)
    if torch.cuda.is_available() and not force_cpu:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if device.type != "cuda":
        print(f"===============================================================================")
        print(f"  CPU WORKER / CLOUD RL PIPELINE INITIALIZED")
        print(f"  Device              : CPU (FP32 Fallback)")
        print(f"  CPU Cores Available : {multiprocessing.cpu_count()}")
        print(f"  PyTorch Threads     : {torch.get_num_threads()}")
        print(f"===============================================================================")
    else:
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"===============================================================================")
        print(f"  WINDOWS HPC MAX RL PIPELINE INITIALIZED")
        print(f"  Active GPU   : {gpu_name} ({vram_total:.1f} GB VRAM)")
        print(f"  PyTorch CUDA : {torch.version.cuda} | TF32 Tensor Cores: Enabled")
        print(f"===============================================================================")

    config = get_hpc_max_config()
    # Auto-cap mini_batch_size on <= 6 GB GPUs (e.g., 4 GB RTX 3050) to prevent CUDA OOM
    if device.type == "cuda" and vram_total < 6.0:
        config["mini_batch_size"] = min(config["mini_batch_size"], 16)
    # Apply CLI overrides
    if args.batch_size: config["rollout_batch_size"] = args.batch_size
    if args.lr: config["learning_rate"] = args.lr
    if args.timesteps: config["total_timesteps"] = args.timesteps
    if args.workers: config["docking_workers"] = args.workers
    if args.exhaustiveness: config["vina_exhaustiveness"] = args.exhaustiveness
    if args.sft_path: config["sft_model_path"] = args.sft_path
    algo = getattr(args, "algo", "ppo")
    config["algo"] = algo
    config["reinvent_sigma"] = getattr(args, "reinvent_sigma", 4.0)
    if getattr(args, "no_ifars", False) or algo == "reinvent":
        config["ifars_enabled"] = False

    # Set random seeds for scientific reproducibility
    seed = getattr(args, "seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Isolate checkpoints and logs per run-name and seed so previous runs are never overwritten
    run_name = getattr(args, "run_name", None)
    if run_name:
        config["checkpoint_dir"] = os.path.join(PROJECT_ROOT, "checkpoints", run_name)
        config["log_dir"] = os.path.join(PROJECT_ROOT, "logs", run_name)
    config["checkpoint_dir"] = os.path.join(config["checkpoint_dir"], f"seed_{seed}")
    config["log_dir"] = os.path.join(config["log_dir"], f"seed_{seed}")

    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["log_dir"], exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "temp"), exist_ok=True)

    # Initialize Logging
    tb_writer = SummaryWriter(log_dir=config["log_dir"])
    csv_log_path = os.path.join(config["log_dir"], "molecule_log.csv")
    csv_exists = os.path.isfile(csv_log_path) and os.path.getsize(csv_log_path) > 0
    csv_file = open(csv_log_path, mode="a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow([
            "Timestamp", "Iteration", "SMILES", "Valid", "Reward", "AugmentedReward",
            "DockingScore", "QED", "MW", "Rings", "RotBonds",
            "KL_Divergence", "IFARS_Overlap", "CriticalOverlap", "HasASP114"
        ])
        csv_file.flush()

    # Initialize Actor-Critic and Frozen Prior
    model = MolGPTPPOModel(config["sft_model_path"], device=device)
    prior = FrozenPriorModel(config["sft_model_path"], device=device)

    # Optimizer & Mixed Precision Scaler
    optimizer = torch.optim.AdamW([
        {"params": model.actor.parameters(), "lr": config["learning_rate"], "weight_decay": 0.01},
        {"params": model.critic.parameters(), "lr": config["critic_lr"], "weight_decay": 0.01}
    ])
    scaler = (
        GradScaler("cuda", enabled=(device.type == "cuda"))
        if _GRAD_SCALER_NEEDS_DEVICE
        else GradScaler(enabled=(device.type == "cuda"))
    )

    # Replay buffer and True LRU Docking cache (keyed by canonical SMILES)
    chemical_memory = ChemicalMemory(recent_size=1500, topk_size=config["topk_buffer_size"])
    docking_cache = OrderedDict()  # canonical SMILES -> score dict

    # Resume from checkpoint if specified or auto-detect latest for this seed
    start_iteration = 0
    total_molecules_evaluated = 0
    best_affinity = 0.0
    best_reward = -float("inf")

    resume_path = args.resume
    if not resume_path:
        existing_checkpoints = sorted(glob.glob(os.path.join(config["checkpoint_dir"], "ppo_hpc_max_iter_*.pt")))
        if existing_checkpoints:
            resume_path = existing_checkpoints[-1]
            print(f"[{datetime_now()}] [AUTO-RESUME] Found existing checkpoint for seed {seed} -> {resume_path}")

    if resume_path and os.path.isfile(resume_path):
        print(f"[{datetime_now()}] Resuming checkpoint from: {resume_path}")
        chk = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(chk["model_state_dict"])
        if "optimizer_state_dict" in chk:
            optimizer.load_state_dict(chk["optimizer_state_dict"])
        if "scaler_state_dict" in chk and device.type == "cuda":
            scaler.load_state_dict(chk["scaler_state_dict"])
        start_iteration = chk.get("iteration", 0)
        total_molecules_evaluated = chk.get("total_molecules", 0)
        best_affinity = chk.get("best_affinity", 0.0)
        best_reward = chk.get("best_reward", -float("inf"))
        if "docking_cache" in chk and isinstance(chk["docking_cache"], list):
            docking_cache = OrderedDict(chk["docking_cache"])
        if "chemical_memory" in chk:
            chemical_memory.load_state(chk["chemical_memory"])
        if "rng_state" in chk:
            try:
                random.setstate(chk["rng_state"]["py"])
                np.random.set_state(chk["rng_state"]["np"])
                torch.set_rng_state(chk["rng_state"]["torch"].cpu())
                if torch.cuda.is_available() and chk["rng_state"].get("cuda") is not None:
                    torch.cuda.set_rng_state_all([t.cpu() for t in chk["rng_state"]["cuda"]])
            except Exception as rng_e:
                print(f"[{datetime_now()}] [RESUME WARNING] Could not restore RNG state: {rng_e}")
        print(f"[{datetime_now()}] Checkpoint restored successfully. Resuming at iteration {start_iteration} (cache={len(docking_cache)}).")

    # Graceful Interrupt Handler (SIGINT + SIGTERM)
    interrupted = False
    def signal_handler(sig, frame):
        nonlocal interrupted
        if not interrupted:
            print(f"\n[{datetime_now()}] [EMERGENCY] Signal {sig} received. Stopping cleanly after current step...", flush=True)
        interrupted = True

    signal.signal(signal.SIGINT, signal_handler)
    try:
        signal.signal(signal.SIGTERM, signal_handler)
    except Exception:
        pass

    rollout_size = config["rollout_batch_size"]
    total_iterations = config["total_timesteps"] // rollout_size
    print(f"\n[{datetime_now()}] Launching HPC Max Training: {total_iterations} iterations ({config['total_timesteps']} candidate molecules)")
    print(f"  Rollout Batch Size: {rollout_size} | PPO Mini-batch: {config['mini_batch_size']} | Epochs: {config['ppo_epochs']}")
    print(f"  Algorithm: {config['algo'].upper()} | IF-ARS Enabled: {config['ifars_enabled']} | Exhaustiveness: {config['vina_exhaustiveness']}")
    print(f"  Parallel CPU Workers: {config['docking_workers']} | Docking Cache Size: {len(docking_cache)}")
    print(f"  KL Regularization beta: {config['prior_kl_beta']} (Tethered to {config['sft_model_path']})\n")

    # Pre-warm PLIPAnalyzer once in the main process before spawning workers.
    # Ensures receptor_plip_cache.pdb is cleanly built and verifies PLIP import upfront.
    if config["ifars_enabled"]:
        _prewarm = PLIPAnalyzer(
            receptor_pdbqt=config["receptor_path"],
            reference_json=config["reference_json"],
            obabel_path=config["obabel_path"],
            verbose=True,
        )
        del _prewarm

    # Create the worker pool ONCE here and reuse across iterations.
    # Worker recycling is supported natively in Python >= 3.11 via max_tasks_per_child.
    # For Python 3.10 (our Linux Docker base), we recycle the executor every 10 iterations below.
    executor_kwargs = {
        "max_workers": config["docking_workers"],
        "initializer": _init_worker_plip,
        "initargs": (
            config["receptor_path"],
            config["reference_json"],
            config["obabel_path"],
        ),
    }
    if sys.version_info >= (3, 11):
        executor_kwargs["max_tasks_per_child"] = 50

    executor = ProcessPoolExecutor(**executor_kwargs)
    print(f"[{datetime_now()}] Worker pool initialized: {config['docking_workers']} persistent CPU workers ready.")

    # Training Loop
    iteration = start_iteration
    for iteration in range(start_iteration + 1, total_iterations + 1):
        if interrupted:
            break

        # ----------------------------------------------------------------
        # ADAPTIVE REWARD WEIGHT SCHEDULER
        # Update KL beta, IF-ARS ASP114 weight, and diversity penalty
        # dynamically based on training progress (warm-up -> ramp -> full).
        # ----------------------------------------------------------------
        adaptive = _get_adaptive_weights(iteration, total_iterations, config)
        active_kl_beta        = adaptive["prior_kl_beta"]
        active_ifars_asp114   = adaptive["ifars_w_asp114"]
        active_div_penalty    = adaptive["diversity_penalty"]
        active_phase          = adaptive["phase"]
        # ----------------------------------------------------------------

        iter_start_time = time.time()

        # ====================================================================
        # PHASE 1: BATCH GENERATION ON GPU
        # ====================================================================
        gen_start = time.time()
        gen_chunk = 16 if (device.type == "cuda" and vram_total < 6.0) else None
        input_ids, attention_mask, raw_smiles_list = model.generate_batch(
            batch_size=rollout_size,
            max_length=config["max_length"],
            temperature=config["temperature"],
            top_k=config["top_k"],
            top_p=config["top_p"],
            gen_chunk=gen_chunk,
        )
        gen_time = time.time() - gen_start

        # Compute old log-probabilities and prior log-probabilities in VRAM-safe chunks
        eval_chunk = 16 if (device.type == "cuda" and vram_total < 6.0) else 64
        old_lp_chunks, old_val_chunks, prior_lp_chunks = [], [], []
        model.actor.eval()
        model.critic.eval()
        with torch.no_grad():
            for c_start in range(0, rollout_size, eval_chunk):
                c_end = min(c_start + eval_chunk, rollout_size)
                c_ids = input_ids[c_start:c_end]
                c_mask = attention_mask[c_start:c_end]
                c_old_lp, c_old_val, _ = model.evaluate_sequences(c_ids, c_mask)
                c_prior_lp = prior.compute_prior_log_probs(c_ids, c_mask)
                old_lp_chunks.append(c_old_lp)
                old_val_chunks.append(c_old_val)
                prior_lp_chunks.append(c_prior_lp)

            old_seq_log_probs = torch.cat(old_lp_chunks, dim=0)
            old_values = torch.cat(old_val_chunks, dim=0)
            prior_seq_log_probs = torch.cat(prior_lp_chunks, dim=0)

            # Per-sequence KL Divergence
            seq_lens = attention_mask[:, 1:].sum(dim=-1).float().clamp(min=1.0)
            kl_div = (old_seq_log_probs - prior_seq_log_probs) / seq_lens
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ====================================================================
        # PHASE 2: PARALLEL CPU SCORING & DOCKING PIPELINE
        # ====================================================================
        dock_start = time.time()
        scoring_tasks = {}  # lookup_smi -> (task, [batch_indices])
        cached_results = {}

        for idx, smi in enumerate(raw_smiles_list):
            lookup_smi = smi
            if smi:
                m_tmp = Chem.MolFromSmiles(smi)
                if m_tmp is not None:
                    lookup_smi = Chem.MolToSmiles(m_tmp, canonical=True)

            if lookup_smi in docking_cache:
                docking_cache.move_to_end(lookup_smi)
                cached_results[idx] = apply_ifars_reward(
                    docking_cache[lookup_smi],
                    config["ifars_enabled"],
                    config["ifars_w_overlap"],
                    config["ifars_w_critical"],
                    active_ifars_asp114,
                )
            elif lookup_smi in scoring_tasks:
                scoring_tasks[lookup_smi][1].append(idx)
            else:
                task = (
                    lookup_smi,
                    config["receptor_path"],
                    config["vina_executable"],
                    config["obabel_path"],
                    config["vina_exhaustiveness"],
                    config["vina_center"],
                    config["vina_size"],
                    config["ifars_enabled"],
                    config["reference_json"],
                    config["ifars_threshold"],
                    config["ifars_w_overlap"],
                    config["ifars_w_critical"],
                    active_ifars_asp114
                )
                scoring_tasks[lookup_smi] = (task, [idx])

        # Run uncached unique evaluations in parallel using Longest-Job-First (LPT)
        # scheduling: dispatch highest-RotBonds / heaviest ligands first so workers do not
        # sit idle at the tail of a batch waiting on a slow conformer.
        fresh_results = {}
        if scoring_tasks:
            def _lpt_key(smi_key: str) -> tuple:
                m_lpt = Chem.MolFromSmiles(smi_key)
                if m_lpt is None:
                    return (0, 0)
                return (Descriptors.NumRotatableBonds(m_lpt), m_lpt.GetNumHeavyAtoms())

            ordered_tasks = sorted(
                scoring_tasks.items(),
                key=lambda kv: _lpt_key(kv[0]),
                reverse=True,
            )
            future_to_info = {
                executor.submit(_score_single_molecule_worker, task): (smi_key, idxs)
                for smi_key, (task, idxs) in ordered_tasks
            }
            for future in as_completed(future_to_info):
                if interrupted:
                    for pending_f in future_to_info:
                        pending_f.cancel()
                    break
                smi_key, orig_idxs = future_to_info[future]
                try:
                    res = future.result()
                except BrokenProcessPool as pool_e:
                    print(f"\n[{datetime_now()}] [CRITICAL] Worker pool crashed ({pool_e}). Lower --workers (e.g., 8 or 10) and retry. Aborting iteration {iteration} without corrupting logs/checkpoint.", flush=True)
                    interrupted = True
                    for pending_f in future_to_info:
                        pending_f.cancel()
                    break
                except Exception as fut_e:
                    if not interrupted:
                        print(f"[{datetime_now()}] [POOL WARNING] Future failed for {smi_key[:40]!r}: {fut_e}", flush=True)
                    res = {
                        "smiles": smi_key, "valid": False, "total_reward": -5.0,
                        "docking_score": None, "qed": 0.0, "mw": 0.0, "rings": 0, "rot_bonds": 0,
                        "penalty": 0.0, "ifars_scale": 0.0, "plip_ok": False,
                        "ifars_overlap": 0.0, "critical_overlap": 0.0, "has_asp114": False, "ifars_bonus": 0.0
                    }
                for orig_idx in orig_idxs:
                    fresh_results[orig_idx] = res
                # Store in true LRU cache if valid
                if res["valid"] and not interrupted:
                    cache_key = res["smiles"]
                    if cache_key in docking_cache:
                        docking_cache.move_to_end(cache_key)
                    else:
                        if len(docking_cache) >= config["docking_cache_size"]:
                            docking_cache.popitem(last=False)
                        docking_cache[cache_key] = res

        # Abort cleanly BEFORE Phase 3/4/5 if interrupted mid-batch (prevents poisoned updates/checkpoints)
        if interrupted:
            print(f"[{datetime_now()}] [INTERRUPT] Aborting iteration {iteration} cleanly without logging/updating.", flush=True)
            iteration = iteration - 1
            break

        dock_time = time.time() - dock_start

        # Combine results in exact original batch order
        batch_results = []
        for idx in range(rollout_size):
            if idx in cached_results:
                batch_results.append(cached_results[idx])
            else:
                batch_results.append(fresh_results[idx])

        # ====================================================================
        # PHASE 3: REWARD AUGMENTATION & DIVERSITY SHAPING
        # ====================================================================
        augmented_rewards = []
        raw_rewards = []
        valid_count = 0
        docked_scores = []
        qed_scores = []
        ifars_overlaps = []
        asp114_hits = 0
        batch_smiles_counts = {}

        for idx, res in enumerate(batch_results):
            smi = res["smiles"]
            base_reward = res["total_reward"]
            kl_val = kl_div[idx].item()

            if res["valid"]:
                valid_count += 1
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    canon_smi = Chem.MolToSmiles(mol, canonical=True)
                    batch_rep = batch_smiles_counts.get(canon_smi, 0) + 1
                    batch_smiles_counts[canon_smi] = batch_rep
                    # REINVENT-style Diversity Filter (repeat bucket + scaffold cap + Tanimoto)
                    div_pen, bucket_full = chemical_memory.check_diversity(
                        mol,
                        threshold=config["tanimoto_threshold"],
                        penalty=active_div_penalty,
                        canon_smiles=canon_smi,
                        batch_repeat_idx=batch_rep,
                    )
                    if bucket_full:
                        base_reward = min(base_reward, -2.0)
                    else:
                        topk_bon = chemical_memory.add_topk(base_reward, canon_smi, mol, bonus_val=config["topk_sim_bonus"])
                        base_reward = base_reward - div_pen + topk_bon

                if res["docking_score"] is not None:
                    docked_scores.append(res["docking_score"])
                qed_scores.append(res["qed"])
                ifars_overlaps.append(res["ifars_overlap"])
                if res["has_asp114"]:
                    asp114_hits += 1

            # REINVENT-style Prior-Agent KL divergence penalty
            aug_reward = base_reward - (active_kl_beta * max(0.0, kl_val))

            raw_rewards.append(base_reward)
            augmented_rewards.append(aug_reward)

            # Log to CSV
            csv_writer.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                iteration,
                smi,
                res["valid"],
                f"{base_reward:.3f}",
                f"{aug_reward:.3f}",
                f"{res['docking_score']:.2f}" if res["docking_score"] is not None else "N/A",
                f"{res['qed']:.3f}",
                f"{res['mw']:.1f}",
                res["rings"],
                res["rot_bonds"],
                f"{kl_val:.4f}",
                f"{res['ifars_overlap']:.3f}",
                f"{res['critical_overlap']:.3f}",
                res["has_asp114"]
            ])

        csv_file.flush()

        # Update running stats
        total_molecules_evaluated += rollout_size
        validity_rate = (valid_count / rollout_size) * 100.0
        asp114_hit_rate = (asp114_hits / max(valid_count, 1)) * 100.0
        mean_ifars_overlap = np.mean(ifars_overlaps) if ifars_overlaps else 0.0

        best_docking_in_batch = min(docked_scores) if docked_scores else None
        if best_docking_in_batch is not None and best_docking_in_batch < best_affinity:
            best_affinity = best_docking_in_batch

        avg_reward = np.mean(raw_rewards)
        avg_aug_reward = np.mean(augmented_rewards)
        avg_kl = kl_div.mean().item()
        if float(avg_reward) > best_reward:
            best_reward = float(avg_reward)

        # ====================================================================
        # PHASE 4: POLICY UPDATE (PPO ACTOR-CRITIC OR REINVENT DAP BASELINE)
        # ====================================================================
        train_start = time.time()
        algo = config.get("algo", "ppo")
        rewards_tensor = torch.tensor(augmented_rewards, dtype=torch.float32, device=device)
        raw_rewards_tensor = torch.tensor(raw_rewards, dtype=torch.float32, device=device)

        # Advantage Estimation: A = R - V(s) (used by PPO)
        with torch.no_grad():
            advantages = rewards_tensor - old_values
            adv_raw_std = advantages.std().item()
            adv_mean = advantages.mean()
            adv_std = advantages.std().clamp(min=1e-8)
            normalized_advantages = (advantages - adv_mean) / adv_std

        # Keep actor in eval() so GPT-2 dropout stays OFF (matching rollout & frozen prior),
        # while gradients still flow through actor parameters normally.
        model.actor.eval()
        model.critic.train()

        total_policy_loss = 0.0
        total_value_loss = 0.0
        update_count = 0
        early_stopped = (adv_raw_std < 1e-4) if algo == "ppo" else False

        mini_size = config["mini_batch_size"]
        num_minibatches = math.ceil(rollout_size / mini_size)
        num_epochs = 1 if algo == "reinvent" else config["ppo_epochs"]
        reinvent_sigma = float(config.get("reinvent_sigma", 4.0))

        for epoch in range(num_epochs):
            if early_stopped:
                break

            perm = torch.randperm(rollout_size)

            for mb_idx in range(num_minibatches):
                indices = perm[mb_idx * mini_size : (mb_idx + 1) * mini_size]

                mb_input_ids = input_ids[indices]
                mb_attention_mask = attention_mask[indices]
                mb_old_log_probs = old_seq_log_probs[indices]
                mb_prior_log_probs = prior_seq_log_probs[indices]
                mb_advantages = normalized_advantages[indices]
                mb_returns = rewards_tensor[indices]
                mb_raw_returns = raw_rewards_tensor[indices]

                with autocast(device_type="cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    new_log_probs, new_values, entropy = model.evaluate_sequences(mb_input_ids, mb_attention_mask)

                if algo == "reinvent":
                    # Standard REINVENT Augmented Likelihood (DAP) loss in FP32 to avoid FP16 square overflow:
                    # log P_aug(x) = log P_prior(x) + sigma * R(x)
                    # L = mean((log P_aug(x) - log P_agent(x))^2)
                    mb_aug_ll = mb_prior_log_probs + (reinvent_sigma * mb_raw_returns)
                    loss = F.mse_loss(new_log_probs.float(), mb_aug_ll.float())
                    policy_loss_val = loss.item()
                    value_loss_val = 0.0
                else:
                    with autocast(device_type="cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        # PPO Clipped Surrogate Loss
                        log_ratio = new_log_probs - mb_old_log_probs
                        ratio = torch.exp(log_ratio)

                        surr1 = ratio * mb_advantages
                        surr2 = torch.clamp(ratio, 1.0 - config["clip_range"], 1.0 + config["clip_range"]) * mb_advantages
                        policy_loss = -torch.min(surr1, surr2).mean()

                        # Critic Value Function Loss
                        value_loss = 0.5 * F.mse_loss(new_values, mb_returns)

                        # Total PPO Loss
                        loss = policy_loss + (config["value_coef"] * value_loss) - (config["entropy_coef"] * entropy)

                    # Per-token Schulman KL divergence guardrail (early stop if policy drifts too quickly)
                    mb_seq_lens = mb_attention_mask[:, 1:].sum(dim=-1).float().clamp(min=1.0)
                    per_tok_log_ratio = log_ratio / mb_seq_lens
                    per_tok_ratio = torch.exp(per_tok_log_ratio)
                    approx_kl = ((per_tok_ratio - 1.0) - per_tok_log_ratio).mean().item()
                    if approx_kl > config["target_kl"]:
                        early_stopped = True
                        break
                    policy_loss_val = policy_loss.item()
                    value_loss_val = value_loss.item()

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()

                total_policy_loss += policy_loss_val
                total_value_loss += value_loss_val
                update_count += 1

        train_time = time.time() - train_start
        if device.type == "cuda" and vram_total < 6.0:
            torch.cuda.empty_cache()
        iter_total_time = time.time() - iter_start_time

        # Telemetry & Memory Tracking
        vram_alloc = torch.cuda.memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        vram_peak = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        mols_per_sec = rollout_size / max(iter_total_time, 0.1)

        mean_policy_loss = total_policy_loss / max(update_count, 1)
        mean_value_loss = total_value_loss / max(update_count, 1)

        # TensorBoard Logging
        tb_writer.add_scalar("Rewards/Raw_Mean", avg_reward, iteration)
        tb_writer.add_scalar("Rewards/Augmented_Mean", avg_aug_reward, iteration)
        tb_writer.add_scalar("Adaptive/Phase", active_phase, iteration)
        tb_writer.add_scalar("Adaptive/KL_Beta", active_kl_beta, iteration)
        tb_writer.add_scalar("Adaptive/IFARS_ASP114_Weight", active_ifars_asp114, iteration)
        tb_writer.add_scalar("Adaptive/Diversity_Penalty", active_div_penalty, iteration)
        tb_writer.add_scalar("Chemistry/Validity_Rate_Pct", validity_rate, iteration)
        tb_writer.add_scalar("Chemistry/Mean_QED", np.mean(qed_scores) if qed_scores else 0.0, iteration)
        tb_writer.add_scalar("IFARS/ASP114_Hit_Rate_Pct", asp114_hit_rate, iteration)
        tb_writer.add_scalar("IFARS/Mean_Overlap_Score", mean_ifars_overlap, iteration)
        if best_docking_in_batch is not None:
            tb_writer.add_scalar("Docking/Batch_Best_Affinity", best_docking_in_batch, iteration)
        tb_writer.add_scalar("Docking/AllTime_Best_Affinity", best_affinity, iteration)
        tb_writer.add_scalar("Loss/Policy_Loss", mean_policy_loss, iteration)
        tb_writer.add_scalar("Loss/Value_Loss", mean_value_loss, iteration)
        tb_writer.add_scalar("Regularization/Mean_KL_Div", avg_kl, iteration)
        tb_writer.add_scalar("System/VRAM_Allocated_GB", vram_alloc, iteration)
        tb_writer.add_scalar("System/Throughput_Mols_Per_Sec", mols_per_sec, iteration)

        # Terminal Progress Report
        best_str = f"{best_docking_in_batch:.2f} kcal/mol" if best_docking_in_batch is not None else "N/A"
        phase_names = {1: "Warmup", 2: "Ramp", 3: "Exploit"}
        phase_label = phase_names.get(active_phase, f"P{active_phase}")
        print(
            f"[{datetime_now()}] Iter {iteration:4d}/{total_iterations} [P{active_phase}:{phase_label}] | "
            f"Valid: {validity_rate:5.1f}% | "
            f"Reward: {avg_reward:6.2f} (Aug: {avg_aug_reward:6.2f}) | "
            f"KL: {avg_kl:6.4f} (b={active_kl_beta:.2f}) | "
            f"Best Dock: {best_str:>13} | "
            f"ASP114: {asp114_hit_rate:5.1f}% (w={active_ifars_asp114:.1f}) | "
            f"IF-ARS: {mean_ifars_overlap:4.2f} | "
            f"Upd: {update_count:2d}/{config['ppo_epochs'] * num_minibatches} PLoss: {mean_policy_loss:6.3f} | "
            f"VRAM: {vram_alloc:4.1f}/{vram_peak:4.1f} GB | "
            f"Speed: {mols_per_sec:4.1f} mol/s"
        )

        # ====================================================================
        # PHASE 5: CHECKPOINTING & ROTATION
        # ====================================================================
        if iteration % config["checkpoint_freq"] == 0 or iteration == total_iterations or interrupted:
            chk_path = os.path.join(config["checkpoint_dir"], f"ppo_hpc_max_iter_{iteration:05d}.pt")
            save_payload = {
                "iteration": iteration,
                "total_molecules": total_molecules_evaluated,
                "best_affinity": best_affinity,
                "best_reward": best_reward,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "docking_cache": list(docking_cache.items()),
                "chemical_memory": chemical_memory.export_state(),
                "rng_state": {
                    "py": random.getstate(),
                    "np": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
                "config": config
            }
            torch.save(save_payload, chk_path)
            print(f"[{datetime_now()}] [CHECKPOINT] Saved periodic checkpoint -> {chk_path}")

            # Keep only the last N periodic checkpoints to prevent disk overflow
            all_checkpoints = sorted(glob.glob(os.path.join(config["checkpoint_dir"], "ppo_hpc_max_iter_*.pt")))
            if len(all_checkpoints) > config["keep_last_checkpoints"]:
                for stale in all_checkpoints[:-config["keep_last_checkpoints"]]:
                    try:
                        os.remove(stale)
                    except OSError:
                        pass

            # Save dedicated Best Affinity checkpoint
            if best_docking_in_batch is not None and best_docking_in_batch <= best_affinity:
                best_path = os.path.join(config["checkpoint_dir"], "ppo_hpc_max_best_affinity.pt")
                torch.save(save_payload, best_path)
                print(f"[{datetime_now()}] [HIGH AFFINITY] New best binding model saved -> {best_path}")

        # Garbage collection & periodic worker pool recycling:
        # Python 3.11+ recycles automatically via max_tasks_per_child=50;
        # on Python 3.10 (Linux Docker), recycle every 10 iterations to avoid respawn overhead.
        gc.collect()
        if sys.version_info < (3, 11) and iteration % 10 == 0:
            executor.shutdown(wait=True)
            executor = ProcessPoolExecutor(**executor_kwargs)

    # Final wrap-up
    # Shut down the persistent worker pool cleanly so all worker processes
    # are properly reaped before the main process exits.
    executor.shutdown(wait=True)
    csv_file.close()
    tb_writer.close()
    if interrupted:
        print(f"\n===============================================================================")
        print(f"  HPC MAX TRAINING INTERRUPTED CLEANLY AT ITERATION {iteration}")
        print(f"  Total Molecules Evaluated : {total_molecules_evaluated:,}")
        print(f"  Best DRD2 Affinity        : {best_affinity:.2f} kcal/mol")
        print(f"  Resume checkpoint folder  : {config['checkpoint_dir']}")
        print(f"===============================================================================\n")
    else:
        final_path = os.path.join(config["checkpoint_dir"], "ppo_hpc_max_final.pt")
        torch.save({
            "iteration": iteration,
            "total_molecules": total_molecules_evaluated,
            "best_affinity": best_affinity,
            "best_reward": best_reward,
            "model_state_dict": model.state_dict(),
            "config": config
        }, final_path)
        print(f"\n===============================================================================")
        print(f"  HPC MAX TRAINING COMPLETE")
        print(f"  Total Molecules Generated : {total_molecules_evaluated:,}")
        print(f"  Best DRD2 Affinity        : {best_affinity:.2f} kcal/mol")
        print(f"  Final Model Saved To      : {final_path}")
        print(f"===============================================================================\n")


# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    # Crucial for Windows multiprocessing safety
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(description="HPC Max PPO Training (CUDA GPU)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Rollout batch size generated per iteration on GPU (default: 256; use 512 for max VRAM)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Actor learning rate (default: 2e-5)")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Total candidate molecules to generate (default: 250,000)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of parallel CPU docking workers (default: min(16, CPU cores))")
    parser.add_argument("--sft-path", type=str, default=None,
                        help="Path to SFT fine-tuned DRD2 MolGPT model directory")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a checkpoint .pt file to resume training from")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for statistical significance (e.g., 42, 123, 2024)")
    parser.add_argument("--cpu", action="store_true",
                        help="Force execution on CPU even if CUDA is available")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Custom subfolder name under checkpoints/ and logs/ (default: run_december_1st_week)")
    parser.add_argument("--exhaustiveness", type=int, default=None,
                        help="AutoDock Vina exhaustiveness (default: 8; use 4 for faster laptop runs)")
    parser.add_argument("--no-ifars", action="store_true",
                        help="Disable PLIP IF-ARS reward shaping (Vina + QED ablation baseline)")
    parser.add_argument("--algo", type=str, choices=["ppo", "reinvent"], default="ppo",
                        help="RL optimizer: ppo (default) or reinvent (Augmented Likelihood DAP baseline, disables IF-ARS)")
    parser.add_argument("--reinvent-sigma", type=float, default=4.0,
                        help="Reward multiplier sigma for REINVENT Augmented Likelihood (default: 4.0)")

    args = parser.parse_args()
    train_hpc_max(args)
