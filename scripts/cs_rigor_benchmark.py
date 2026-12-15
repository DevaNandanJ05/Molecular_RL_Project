"""
Offline Computer Science & AI Algorithmic Rigor Benchmark Suite
===============================================================
Standalone post-hoc evaluation & visualization pipeline that operates strictly
read-only on generated `molecule_log.csv` logs and saved PPO/REINVENT/SFT
checkpoints (zero changes to training scripts or Docker queue).

Implements 4 core CS/ML modules:
  1. TDC / MOSES / GuacaMol Generative Benchmark (Validity, Uniqueness@k,
     Novelty, Internal Diversity IntDiv1/IntDiv2, Scaffolds/1k, Top-k AUC)
  2. Uncertainty-Aware Surrogate Active-Learning Oracle Benchmark
     (Chronological train/test split, HistGradientBoosting ensemble with
      epistemic std, UCB prefilter Speedup vs. Top-100 Recall Pareto curve)
  3. Multi-Objective Pareto Frontier, 3D Hypervolume & Reward-Hacking
     Diagnostics (KL vs. MW/RotBonds/Timeouts/QED/ASP114 alignment)
  4. Token-Level Policy Attribution (Delta log pi = log pi_RL - log pi_SFT)
     comparing fine-tuned RL policy tokens against the frozen SFT prior.

Example (Single 15k Laptop Run):
  python scripts/cs_rigor_benchmark.py ^
    --runs Laptop15k=logs/laptop_overnight_15k/seed_42/molecule_log.csv ^
    --checkpoint checkpoints/laptop_overnight_15k/seed_42/ppo_hpc_max_iter_00365.pt ^
    --out-dir reports/cs_rigor_laptop_15k

Example (5-Stage HPC Multi-Run Comparison):
  python scripts/cs_rigor_benchmark.py ^
    --runs IFARS_s42=logs/seeds_150k/seed_42/molecule_log.csv ^
           IFARS_s123=logs/seeds_150k/seed_123/molecule_log.csv ^
           IFARS_s2024=logs/seeds_150k/seed_2024/molecule_log.csv ^
           NoIFARS=logs/ablation_no_ifars_150k/seed_42/molecule_log.csv ^
           REINVENT=logs/baseline_reinvent_150k/seed_42/molecule_log.csv ^
    --checkpoint checkpoints/seeds_150k/seed_42/ppo_hpc_max_final.pt ^
    --out-dir reports/cs_rigor_hpc_150k
"""

import argparse
import math
import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=UserWarning)

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_ACTIVES = os.path.join(PROJECT_ROOT, "data", "processed", "drd2_actives.txt")
DEFAULT_SFT = os.path.join(PROJECT_ROOT, "checkpoints", "molgpt_drd2_sft_v2", "best_model")
FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# =============================================================================
# SHARED DATA & CHEMISTRY HELPERS
# =============================================================================
def load_reference_actives(actives_path: str) -> Tuple[set, List]:
    """Loads canonical SMILES set and Morgan fingerprints of known DRD2 actives."""
    if not os.path.isfile(actives_path):
        return set(), []
    ref_canon = set()
    ref_fps = []
    with open(actives_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            mol = Chem.MolFromSmiles(parts[0])
            if mol is not None:
                ref_canon.add(Chem.MolToSmiles(mol, isomericSmiles=False))
                ref_fps.append(FP_GEN.GetFingerprint(mol))
    return ref_canon, ref_fps


def load_and_enrich_run(csv_path: str, ref_canon: set) -> pd.DataFrame:
    """Loads molecule_log.csv and precomputes canonical SMILES, scaffolds, and descriptors."""
    df = pd.read_csv(csv_path)
    df["OracleIdx"] = np.arange(1, len(df) + 1)
    df["IsValid"] = df["Valid"].astype(str).str.lower() == "true"
    df["IsASP114"] = df["HasASP114"].astype(str).str.lower() == "true"
    df["Dock"] = pd.to_numeric(df["DockingScore"], errors="coerce")
    df["IsTimeout"] = df["IsValid"] & (df["Dock"].isna() | (df["Dock"] >= 0))

    canons, scafs, sas_vals, logps, tpsas, is_novel = [], [], [], [], [], []
    mol_cache: Dict[str, Tuple[str, str, float, float, float, bool]] = {}

    for is_v, smi in zip(df["IsValid"], df["SMILES"]):
        s_str = str(smi)
        if not is_v:
            canons.append(None)
            scafs.append(None)
            sas_vals.append(np.nan)
            logps.append(np.nan)
            tpsas.append(np.nan)
            is_novel.append(False)
            continue

        if s_str in mol_cache:
            c, sc, sa, lp, tp, nv = mol_cache[s_str]
        else:
            mol = Chem.MolFromSmiles(s_str)
            if mol is None:
                c, sc, sa, lp, tp, nv = None, None, np.nan, np.nan, np.nan, False
            else:
                c = Chem.MolToSmiles(mol, isomericSmiles=False)
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                sa = float(sascorer.calculateScore(mol))
                lp = float(Crippen.MolLogP(mol))
                tp = float(rdMolDescriptors.CalcTPSA(mol))
                nv = c not in ref_canon
            mol_cache[s_str] = (c, sc, sa, lp, tp, nv)

        canons.append(c)
        scafs.append(sc)
        sas_vals.append(sa)
        logps.append(lp)
        tpsas.append(tp)
        is_novel.append(nv)

    df["Canon"] = canons
    df["Scaffold"] = scafs
    df["SAS"] = sas_vals
    df["LogP"] = logps
    df["TPSA"] = tpsas
    df["IsNovel"] = is_novel
    return df


def compute_internal_diversity(smiles_list: List[str], max_sample: int = 1500, seed: int = 42) -> Tuple[float, float]:
    """
    Computes MOSES/TDC Internal Diversity IntDiv1 and IntDiv2:
      IntDiv_p = 1 - ( (1 / |G|^2) * sum_{x,y} Tanimoto(x,y)^p )^(1/p)
    """
    if len(smiles_list) < 2:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    sample = smiles_list if len(smiles_list) <= max_sample else list(rng.choice(smiles_list, size=max_sample, replace=False))

    fps = []
    for s in sample:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(FP_GEN.GetFingerprint(m))
    n = len(fps)
    if n < 2:
        return 0.0, 0.0

    sum_p1 = float(n)  # diagonal T(x,x) = 1.0
    sum_p2 = float(n)
    for i in range(n - 1):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]), dtype=np.float64)
        sum_p1 += 2.0 * float(sims.sum())
        sum_p2 += 2.0 * float((sims ** 2).sum())

    denom = float(n * n)
    intdiv1 = 1.0 - (sum_p1 / denom)
    intdiv2 = 1.0 - math.sqrt(max(0.0, sum_p2 / denom))
    return float(intdiv1), float(intdiv2)


def compute_uniqueness_at_k(valid_canons: List[str], k: int) -> Optional[float]:
    if len(valid_canons) < k:
        return None
    sub = valid_canons[:k]
    return 100.0 * len(set(sub)) / float(k)


# =============================================================================
# MODULE 1: TDC / MOSES GENERATIVE BENCHMARK & SAMPLE EFFICIENCY
# =============================================================================
def run_module1_tdc_benchmark(runs: Dict[str, pd.DataFrame], out_dir: str) -> Dict:
    print("\n[Module 1] Computing TDC/MOSES diversity, uniqueness@k, and Top-k AUC...")
    summary_rows = []
    curves = {}

    for name, df in runs.items():
        valid_df = df[df["IsValid"] & df["Canon"].notna()].copy()
        valid_canons = valid_df["Canon"].tolist()
        uniq_canons = valid_df["Canon"].drop_duplicates().tolist()
        uniq_scafs = valid_df["Scaffold"].dropna().unique().tolist()
        novel_uniq = valid_df[valid_df["IsNovel"]]["Canon"].nunique()
        docked = valid_df[valid_df["Dock"].notna() & (valid_df["Dock"] < 0)]

        intdiv1, intdiv2 = compute_internal_diversity(uniq_canons, max_sample=1500)
        uniq_1k = compute_uniqueness_at_k(valid_canons, 1000)
        uniq_5k = compute_uniqueness_at_k(valid_canons, 5000)
        uniq_10k = compute_uniqueness_at_k(valid_canons, 10000)

        # Cumulative Top-10 / Top-100 & Scaffold Discovery Curves every N/25 steps
        n_total = len(df)
        grid_step = max(250, n_total // 25)
        eval_points = list(range(grid_step, n_total + 1, grid_step))
        if eval_points[-1] != n_total:
            eval_points.append(n_total)

        top10_curve, top100_curve, scaf_curve = [], [], []
        best_dock_per_canon: Dict[str, float] = {}
        seen_scafs = set()
        prev_idx = 0

        for pt in eval_points:
            chunk = df.iloc[prev_idx:pt]
            for _, row in chunk.iterrows():
                if row["IsValid"] and row["Canon"] is not None:
                    if row["Scaffold"]:
                        seen_scafs.add(row["Scaffold"])
                    d = row["Dock"]
                    if pd.notna(d) and d < 0:
                        c = row["Canon"]
                        if c not in best_dock_per_canon or d < best_dock_per_canon[c]:
                            best_dock_per_canon[c] = float(d)
            prev_idx = pt
            sorted_aff = sorted(best_dock_per_canon.values())
            top10_curve.append(float(np.mean(sorted_aff[:10])) if sorted_aff else np.nan)
            top100_curve.append(float(np.mean(sorted_aff[:100])) if sorted_aff else np.nan)
            scaf_curve.append(len(seen_scafs) / (pt / 1000.0))

        # Normalized Top-10 / Top-100 Affinity AUC (higher = better affinity achieved earlier)
        t10_pos = np.nan_to_num(-np.array(top10_curve), nan=0.0)
        t100_pos = np.nan_to_num(-np.array(top100_curve), nan=0.0)
        x_norm = np.array(eval_points, dtype=float) / float(max(1, n_total))
        trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        auc_top10 = float(trapz_fn(t10_pos, x_norm))
        auc_top100 = float(trapz_fn(t100_pos, x_norm))

        curves[name] = {
            "x": eval_points,
            "top10": top10_curve,
            "top100": top100_curve,
            "scaf_per_1k": scaf_curve,
        }

        summary_rows.append({
            "Run": name,
            "OracleCalls": n_total,
            "ValidPct": round(100.0 * len(valid_df) / max(1, n_total), 2),
            "TimeoutPct": round(100.0 * df["IsTimeout"].sum() / max(1, len(valid_df)), 2),
            "UniqueAllPct": round(100.0 * len(uniq_canons) / max(1, len(valid_canons)), 2),
            "Uniq@1k": round(uniq_1k, 2) if uniq_1k is not None else np.nan,
            "Uniq@5k": round(uniq_5k, 2) if uniq_5k is not None else np.nan,
            "Uniq@10k": round(uniq_10k, 2) if uniq_10k is not None else np.nan,
            "NovelPct": round(100.0 * novel_uniq / max(1, len(uniq_canons)), 2),
            "UniqueScaffolds": len(uniq_scafs),
            "ScaffoldsPer1kCalls": round(len(uniq_scafs) / (n_total / 1000.0), 1),
            "IntDiv1": round(intdiv1, 4),
            "IntDiv2": round(intdiv2, 4),
            "MeanDock": round(float(docked["Dock"].mean()), 3),
            "Top10MeanDock": round(top10_curve[-1], 3),
            "Top100MeanDock": round(top100_curve[-1], 3),
            "Top10AffinityAUC": round(auc_top10, 3),
            "Top100AffinityAUC": round(auc_top100, 3),
            "ASP114Pct": round(100.0 * valid_df["IsASP114"].mean(), 2),
            "MeanQED": round(float(valid_df["QED"].mean()), 3),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "module1_tdc_benchmark.csv"), index=False)

    # Pairwise statistical significance (Mann-Whitney U on final-quarter docked scores & IF-ARS)
    stat_tests = []
    run_names = list(runs.keys())
    if len(run_names) >= 2:
        for i in range(len(run_names)):
            for j in range(i + 1, len(run_names)):
                r1, r2 = runs[run_names[i]], runs[run_names[j]]
                d1 = r1[r1["IsValid"] & (r1["Dock"] < 0)]["Dock"].dropna()
                d2 = r2[r2["IsValid"] & (r2["Dock"] < 0)]["Dock"].dropna()
                if len(d1) > 20 and len(d2) > 20:
                    _, p_dock = mannwhitneyu(d1, d2, alternative="two-sided")
                    _, p_if = mannwhitneyu(
                        r1[r1["IsValid"]]["IFARS_Overlap"],
                        r2[r2["IsValid"]]["IFARS_Overlap"],
                        alternative="two-sided",
                    )
                    stat_tests.append({
                        "Pair": f"{run_names[i]} vs {run_names[j]}",
                        "Dock_p_value": float(p_dock),
                        "IFARS_p_value": float(p_if),
                    })

    # Plot Figure 1
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, c in curves.items():
        axes[0].plot(c["x"], c["top100"], marker="o", markersize=3, linewidth=2, label=f"{name} (Top-100 Mean)")
        axes[0].plot(c["x"], c["top10"], linestyle="--", linewidth=1.6, alpha=0.85, label=f"{name} (Top-10 Mean)")
        axes[1].plot(c["x"], c["scaf_per_1k"], marker="s", markersize=3, linewidth=2, label=f"{name} Scaffolds/1k")

    axes[0].set_title("TDC Sample Efficiency: Top-k Affinity vs. Oracle Calls", fontweight="bold")
    axes[0].set_xlabel("Oracle Evaluations (Molecules)")
    axes[0].set_ylabel("Mean Docking Score (kcal/mol, lower = better)")
    axes[0].invert_yaxis()
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Exploration Rate: Cumulative Unique Scaffolds / 1k Calls", fontweight="bold")
    axes[1].set_xlabel("Oracle Evaluations (Molecules)")
    axes[1].set_ylabel("Unique Murcko Scaffolds per 1,000 Calls")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_sample_efficiency_and_diversity.png"), dpi=200)
    plt.close(fig)

    return {"summary_df": summary_df, "stat_tests": stat_tests}


# =============================================================================
# MODULE 2: SURROGATE ACTIVE-LEARNING SPEEDUP ORACLE
# =============================================================================
def _featurize_smiles_batch(smiles_list: List[str]) -> np.ndarray:
    """Fast <1ms/mol Morgan bit-FP (2048) + 6 physicochemical descriptors."""
    feats = np.zeros((len(smiles_list), 2048 + 6), dtype=np.float32)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        arr = np.zeros((2048,), dtype=np.float32)
        fp = FP_GEN.GetFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, arr)
        feats[idx, :2048] = arr
        feats[idx, 2048:] = [
            Descriptors.MolWt(mol) / 500.0,
            Crippen.MolLogP(mol) / 5.0,
            rdMolDescriptors.CalcTPSA(mol) / 100.0,
            Lipinski.NumHDonors(mol) / 5.0,
            Lipinski.NumHAcceptors(mol) / 10.0,
            Lipinski.NumRotatableBonds(mol) / 10.0,
        ]
    return feats


def run_module2_surrogate_active_learning(df: pd.DataFrame, run_name: str, out_dir: str) -> Dict:
    print(f"\n[Module 2] Benchmarking Surrogate Active-Learning Speedup on {run_name}...")
    docked = df[df["IsValid"] & df["Dock"].notna() & (df["Dock"] < 0) & df["Canon"].notna()].copy()
    docked = docked.sort_values("Iteration").drop_duplicates("Canon", keep="first").reset_index(drop=True)

    # Chronological 70% Train / 30% Future Test split (tests generalization to later RL iterations)
    split_idx = int(0.70 * len(docked))
    train_df = docked.iloc[:split_idx].reset_index(drop=True)
    test_df = docked.iloc[split_idx:].reset_index(drop=True)

    X_train = _featurize_smiles_batch(train_df["Canon"].tolist())
    y_train_dock = train_df["Dock"].values.astype(np.float32)
    y_train_asp = train_df["IsASP114"].values.astype(np.int32)

    X_test = _featurize_smiles_batch(test_df["Canon"].tolist())
    y_test_dock = test_df["Dock"].values.astype(np.float32)
    y_test_asp = test_df["IsASP114"].values.astype(np.int32)

    # 5-model Bootstrap Ensemble for Epistemic Uncertainty (mu_hat, sigma_hat)
    n_ens = 5
    rng = np.random.default_rng(42)
    dock_preds = np.zeros((n_ens, len(test_df)), dtype=np.float64)
    asp_probs = np.zeros((n_ens, len(test_df)), dtype=np.float64)

    for k in range(n_ens):
        boot_idx = rng.integers(0, len(train_df), size=len(train_df))
        reg = HistGradientBoostingRegressor(
            max_iter=150, max_depth=6, learning_rate=0.08, l2_regularization=1.0, random_state=42 + k
        )
        reg.fit(X_train[boot_idx], y_train_dock[boot_idx])
        dock_preds[k] = reg.predict(X_test)

        clf = HistGradientBoostingClassifier(
            max_iter=120, max_depth=6, learning_rate=0.08, random_state=42 + k
        )
        clf.fit(X_train[boot_idx], y_train_asp[boot_idx])
        asp_probs[k] = clf.predict_proba(X_test)[:, 1]

    mu_dock = dock_preds.mean(axis=0)
    sigma_dock = dock_preds.std(axis=0)
    p_asp = asp_probs.mean(axis=0)

    rmse = float(math.sqrt(mean_squared_error(y_test_dock, mu_dock)))
    mae = float(mean_absolute_error(y_test_dock, mu_dock))
    pear_r, _ = pearsonr(y_test_dock, mu_dock)
    spear_rho, _ = spearmanr(y_test_dock, mu_dock)
    asp_auc = float(roc_auc_score(y_test_asp, p_asp)) if len(np.unique(y_test_asp)) > 1 else np.nan

    # Evaluate UCB Pre-Filter Active Learning Trade-Off:
    # Score candidates by predicted potency + epistemic exploration + ASP114 bonus
    # True Top-100 Hit Definition in held-out test set: top 100 strongest real Vina scores (with ASP114 or overall)
    true_top100_idx = set(np.argsort(y_test_dock)[:100])
    true_asp_top50 = set(np.argsort(np.where(y_test_asp == 1, y_test_dock, 99.0))[:50])

    ucb_affinity_score = (-mu_dock) + 1.0 * sigma_dock
    ucb_cns_score = ucb_affinity_score + 1.5 * p_asp

    budget_fracs = [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]
    speedup_rows = []
    for frac in budget_fracs:
        keep_n = max(100, int(round(frac * len(test_df))))
        sel_aff = set(np.argsort(-ucb_affinity_score)[:keep_n])
        sel_cns = set(np.argsort(-ucb_cns_score)[:keep_n])
        recall_top100 = 100.0 * len(sel_aff & true_top100_idx) / float(len(true_top100_idx))
        recall_asp50 = 100.0 * len(sel_cns & true_asp_top50) / float(len(true_asp_top50))
        speedup_rows.append({
            "OracleBudgetPct": int(round(frac * 100)),
            "SpeedupX": round(1.0 / frac, 2),
            "MolsDocked": keep_n,
            "Top100_Affinity_RecallPct": round(recall_top100, 1),
            "Top50_ASP114_Hit_RecallPct": round(recall_asp50, 1),
        })

    speedup_df = pd.DataFrame(speedup_rows)
    speedup_df.to_csv(os.path.join(out_dir, "module2_surrogate_speedup.csv"), index=False)

    # Plot Figure 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sc = axes[0].scatter(y_test_dock, mu_dock, c=sigma_dock, cmap="viridis", s=10, alpha=0.65)
    lims = [min(y_test_dock.min(), mu_dock.min()) - 0.3, max(y_test_dock.max(), mu_dock.max()) + 0.3]
    axes[0].plot(lims, lims, "r--", linewidth=1.5, label="Ideal y = x")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_title(
        f"Held-Out Future Iterations (N={len(test_df)}): Spearman r={spear_rho:.3f}, RMSE={rmse:.2f}",
        fontweight="bold",
    )
    axes[0].set_xlabel("Actual AutoDock Vina Score (kcal/mol)")
    axes[0].set_ylabel("Surrogate Ensemble Prediction (kcal/mol)")
    cbar = fig.colorbar(sc, ax=axes[0])
    cbar.set_label("Epistemic Uncertainty (sigma)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(speedup_df["SpeedupX"], speedup_df["Top100_Affinity_RecallPct"], "o-", linewidth=2, label="Top-100 Affinity Recall %")
    axes[1].plot(speedup_df["SpeedupX"], speedup_df["Top50_ASP114_Hit_RecallPct"], "s--", linewidth=2, label="Top-50 ASP114 Hit Recall %")
    axes[1].axhline(90.0, color="gray", linestyle=":", label="90% Recall Threshold")
    axes[1].set_title("UCB Speculative Pre-Filter: Speedup vs. Hit Recall", fontweight="bold")
    axes[1].set_xlabel("Docking Oracle Speedup (1 / Fraction Docked)")
    axes[1].set_ylabel("True Elite Hit Recall (%)")
    axes[1].set_ylim(40, 103)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_surrogate_active_learning.png"), dpi=200)
    plt.close(fig)

    return {
        "train_n": len(train_df),
        "test_n": len(test_df),
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "pearson_r": round(float(pear_r), 3),
        "spearman_rho": round(float(spear_rho), 3),
        "asp114_roc_auc": round(asp_auc, 3),
        "speedup_df": speedup_df,
    }


# =============================================================================
# MODULE 3: PARETO HYPERVOLUME & REWARD-HACKING ALIGNMENT
# =============================================================================
def _is_pareto_efficient_max(pts: np.ndarray) -> np.ndarray:
    """Finds boolean mask of non-dominated rows (maximizing all columns)."""
    is_eff = np.ones(pts.shape[0], dtype=bool)
    for i, c in enumerate(pts):
        if is_eff[i]:
            is_eff[is_eff] = np.any(pts[is_eff] > c, axis=1)
            is_eff[i] = True
    return is_eff


def compute_3d_hypervolume_mc(pts: np.ndarray, ref: np.ndarray, upper: np.ndarray, n_samples: int = 100000, seed: int = 42) -> float:
    """Deterministic Monte Carlo hypervolume of normalized 3D Pareto set inside [ref, upper]."""
    valid_pts = pts[np.all(pts > ref, axis=1)]
    if len(valid_pts) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    probes = rng.uniform(low=ref, high=upper, size=(n_samples, pts.shape[1]))
    dominated = np.zeros(n_samples, dtype=bool)
    for p in valid_pts:
        dominated |= np.all(p >= probes, axis=1)
    box_vol = float(np.prod(upper - ref))
    return float(dominated.mean() * box_vol)


def run_module3_pareto_alignment(runs: Dict[str, pd.DataFrame], out_dir: str) -> Dict:
    print("\n[Module 3] Computing Pareto Frontiers, 3D Hypervolume & Reward-Hacking Trajectory...")
    hv_rows = []
    drift_rows = []

    ref = np.array([0.0, 0.4, 0.0], dtype=np.float64)   # norm_Aff (8->15 => 0->1), QED>=0.4, IFARS>=0
    upper = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for idx, (name, df) in enumerate(runs.items()):
        sub = df[df["IsValid"] & df["Dock"].notna() & (df["Dock"] < 0) & df["Canon"].notna()].copy()
        sub = sub.sort_values("Dock").drop_duplicates("Canon", keep="first")

        norm_aff = np.clip((-sub["Dock"].values - 8.0) / 7.0, 0.0, 1.0)
        qed_vals = np.clip(sub["QED"].values, 0.0, 1.0)
        ifars_vals = np.clip(sub["IFARS_Overlap"].values, 0.0, 1.0)
        pts = np.column_stack([norm_aff, qed_vals, ifars_vals])

        pareto_mask = _is_pareto_efficient_max(pts)
        pareto_pts = pts[pareto_mask]
        hv = compute_3d_hypervolume_mc(pareto_pts, ref=ref, upper=upper)

        hv_rows.append({
            "Run": name,
            "ParetoFrontierSize": int(pareto_mask.sum()),
            "Normalized_3D_HV": round(hv, 4),
            "MaxBoxHV": round(float(np.prod(upper - ref)), 4),
            "HV_OccupancyPct": round(100.0 * hv / float(np.prod(upper - ref)), 1),
        })

        # Windowed Goodhart/Alignment Drift
        max_it = int(df["Iteration"].max())
        edges = np.linspace(1, max_it + 1, 6, dtype=int)
        for b in range(len(edges) - 1):
            w = df[(df["Iteration"] >= edges[b]) & (df["Iteration"] < edges[b + 1])]
            wv = w[w["IsValid"]]
            wd = wv[wv["Dock"].notna() & (wv["Dock"] < 0)]
            drift_rows.append({
                "Run": name,
                "IterWindow": f"{edges[b]}-{edges[b+1]-1}",
                "MeanKL": round(float(wv["KL_Divergence"].mean()), 3),
                "MeanMW": round(float(wv["MW"].mean()), 1),
                "MeanRotB": round(float(wv["RotBonds"].mean()), 2),
                "TimeoutPct": round(100.0 * w["IsTimeout"].sum() / max(1, len(wv)), 2),
                "MeanQED": round(float(wv["QED"].mean()), 3),
                "MeanDock": round(float(wd["Dock"].mean()), 3) if len(wd) else np.nan,
                "ASP114Pct": round(100.0 * wv["IsASP114"].mean(), 1),
            })

        # Plot Pareto & Alignment on first/all runs
        if idx == 0:
            sc = axes[0].scatter(-sub["Dock"], sub["QED"], c=sub["IFARS_Overlap"], cmap="plasma", s=10, alpha=0.35, label="Generated Molecules")
            p_df = sub[pareto_mask].sort_values("Dock")
            axes[0].scatter(-p_df["Dock"], p_df["QED"], color="black", edgecolor="white", s=45, zorder=5, label=f"{name} 3D Pareto ({pareto_mask.sum()} pts)")
            cbar = fig.colorbar(sc, ax=axes[0])
            cbar.set_label("IF-ARS Overlap")
        else:
            p_df = sub[pareto_mask].sort_values("Dock")
            axes[0].scatter(-p_df["Dock"], p_df["QED"], s=35, zorder=5, label=f"{name} Pareto ({pareto_mask.sum()} pts)")

        run_drift = [r for r in drift_rows if r["Run"] == name]
        axes[1].plot([r["MeanKL"] for r in run_drift], [r["MeanMW"] for r in run_drift], "o-", linewidth=2, label=f"{name}: MW vs KL")

    axes[0].set_title("Multi-Objective Pareto Frontier (-Docking vs. QED)", fontweight="bold")
    axes[0].set_xlabel("-Docking Score (kcal/mol, higher = stronger)")
    axes[0].set_ylabel("Drug-Likeness (QED)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    ax2_twin = axes[1].twinx()
    first_name = list(runs.keys())[0]
    first_drift = [r for r in drift_rows if r["Run"] == first_name]
    ax2_twin.plot([r["MeanKL"] for r in first_drift], [r["ASP114Pct"] for r in first_drift], "s--", color="tab:green", linewidth=2, label=f"{first_name}: ASP114 %")
    axes[1].axhline(450.0, color="tab:red", linestyle=":", linewidth=1.2, label="450 Da CNS MW Ceiling")
    axes[1].set_title("Reward-Hacking Diagnostics: Policy Drift (KL) vs. MW & ASP114", fontweight="bold")
    axes[1].set_xlabel("Mean KL Divergence vs. SFT Prior (nats)")
    axes[1].set_ylabel("Mean Molecular Weight (Da)")
    ax2_twin.set_ylabel("ASP114 Engagement (%)", color="tab:green")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=8)
    ax2_twin.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_pareto_and_reward_hacking.png"), dpi=200)
    plt.close(fig)

    hv_df = pd.DataFrame(hv_rows)
    drift_df = pd.DataFrame(drift_rows)
    hv_df.to_csv(os.path.join(out_dir, "module3_pareto_hypervolume.csv"), index=False)
    drift_df.to_csv(os.path.join(out_dir, "module3_alignment_drift.csv"), index=False)

    return {"hv_df": hv_df, "drift_df": drift_df}


# =============================================================================
# MODULE 4: TOKEN-LEVEL POLICY ATTRIBUTION (DELTA LOG PI)
# =============================================================================
def _token_log_probs(model, tokenizer, smi: str, device: torch.device) -> Tuple[List[str], np.ndarray]:
    enc = tokenizer.encode(smi, add_special_tokens=False)
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos = tokenizer.eos_token_id
    seq = [bos] + enc + [eos]
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[:, :-1, :]
        targets = input_ids[:, 1:]
        lp = F.log_softmax(logits.float(), dim=-1)
        tok_lp = lp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).squeeze(0).cpu().numpy()

    tok_labels = [tokenizer.decode([tid]).replace(" ", "") or f"<{tid}>" for tid in seq[1:-1]] + ["<EOS>"]
    return tok_labels, tok_lp


def run_module4_token_attribution(df: pd.DataFrame, ckpt_path: str, sft_path: str, out_dir: str) -> Optional[Dict]:
    if not ckpt_path or not os.path.isfile(ckpt_path):
        print("\n[Module 4] Skipping token attribution (no checkpoint found).")
        return None
    if not os.path.isdir(sft_path):
        print(f"\n[Module 4] Skipping token attribution (SFT dir missing: {sft_path}).")
        return None

    print(f"\n[Module 4] Running Delta log pi Token Attribution ({os.path.basename(ckpt_path)} vs SFT v2)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(sft_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token

    prior_model = AutoModelForCausalLM.from_pretrained(sft_path).to(device).eval()
    rl_model = AutoModelForCausalLM.from_pretrained(sft_path).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"]
    actor_sd = {k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")}
    rl_model.load_state_dict(actor_sd, strict=True)
    rl_model.eval()

    # Select Top 6 diverse novel elite molecules for attribution
    cands = df[
        df["IsValid"] & df["IsNovel"] & df["IsASP114"]
        & (df["Dock"] <= -11.5) & (df["QED"] >= 0.65) & (df["IFARS_Overlap"] >= 0.50)
        & (df["MW"] <= 450)
    ].sort_values(["Dock", "QED"], ascending=[True, False]).drop_duplicates("Scaffold", keep="first").head(6)

    if len(cands) == 0:
        cands = df[df["IsValid"] & (df["Dock"] < 0)].sort_values("Dock").head(6)

    attr_records = []
    fig, axes = plt.subplots(len(cands), 1, figsize=(13, 2.2 * max(1, len(cands))))
    if len(cands) == 1:
        axes = [axes]

    for idx, (_, row) in enumerate(cands.iterrows()):
        smi = str(row["SMILES"])
        toks, lp_rl = _token_log_probs(rl_model, tokenizer, smi, device)
        _, lp_sft = _token_log_probs(prior_model, tokenizer, smi, device)
        delta = lp_rl - lp_sft

        top_pos_idx = np.argsort(-delta)[:5]
        top_pos_str = ", ".join(f"{toks[i]}({delta[i]:+.2f})" for i in top_pos_idx)
        attr_records.append({
            "Iter": int(row["Iteration"]),
            "Dock": float(row["Dock"]),
            "IFARS": float(row["IFARS_Overlap"]),
            "QED": float(row["QED"]),
            "TotalDeltaLogP": round(float(delta.sum()), 3),
            "MeanDeltaLogP": round(float(delta.mean()), 4),
            "TopAmplifiedTokens": top_pos_str,
            "SMILES": smi,
        })

        ax = axes[idx]
        colors = ["tab:blue" if d >= 0 else "tab:orange" for d in delta]
        ax.bar(np.arange(len(toks)), delta, color=colors, width=0.75)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(np.arange(len(toks)))
        ax.set_xticklabels(toks, fontsize=7, rotation=0)
        ax.set_ylabel("Delta log p", fontsize=8)
        ax.set_title(
            f"Iter {int(row['Iteration'])} | Dock={row['Dock']:.2f} | IF-ARS={row['IFARS_Overlap']:.2f} | Sum Delta={delta.sum():+.2f} | {smi}",
            fontsize=8.5, fontweight="bold", loc="left",
        )
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_token_attribution.png"), dpi=200)
    plt.close(fig)

    attr_df = pd.DataFrame(attr_records)
    attr_df.to_csv(os.path.join(out_dir, "module4_token_attribution.csv"), index=False)

    del prior_model, rl_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"attr_df": attr_df}


# =============================================================================
# MARKDOWN REPORT WRITER
# =============================================================================
def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep] + rows)


def write_markdown_report(out_dir: str, m1: Dict, m2: Dict, m3: Dict, m4: Optional[Dict]):
    md_path = os.path.join(out_dir, "cs_rigor_report.md")
    lines = [
        "# CS & AI Algorithmic Rigor Benchmark Report",
        "",
        "## 1. Generative RL Benchmark (TDC / MOSES / Sample Efficiency)",
        _df_to_md(m1["summary_df"]),
        "",
        "![Sample Efficiency and Diversity](fig1_sample_efficiency_and_diversity.png)",
        "",
    ]
    if m1["stat_tests"]:
        lines += [
            "### Statistical Significance (Mann-Whitney U)",
            _df_to_md(pd.DataFrame(m1["stat_tests"])),
            "",
        ]

    lines += [
        "## 2. Surrogate Active-Learning Speedup (Chronological 70% Train / 30% Held-Out Future Test)",
        f"- **Train / Held-Out Split:** `{m2['train_n']}` train molecules -> `{m2['test_n']}` unseen future molecules",
        f"- **Docking Surrogate Ensemble (`n=5`):** RMSE = `{m2['rmse']} kcal/mol` | MAE = `{m2['mae']} kcal/mol` | Pearson $r$ = `{m2['pearson_r']}` | Spearman $\\rho$ = `{m2['spearman_rho']}`",
        f"- **`ASP114` Classifier Ensemble:** ROC-AUC = `{m2['asp114_roc_auc']}`",
        "",
        _df_to_md(m2["speedup_df"]),
        "",
        "![Surrogate Active Learning Speedup](fig2_surrogate_active_learning.png)",
        "",
        "## 3. Multi-Objective 3D Pareto Hypervolume & Reward-Hacking Diagnostics",
        _df_to_md(m3["hv_df"]),
        "",
        "### Alignment & Goodhart Drift Trajectory",
        _df_to_md(m3["drift_df"]),
        "",
        "![Pareto Frontier and Reward Hacking](fig3_pareto_and_reward_hacking.png)",
        "",
    ]

    if m4 is not None:
        lines += [
            "## 4. Token-Level Policy Attribution ($\\Delta \\log \\pi = \\log \\pi_{\\text{RL}} - \\log \\pi_{\\text{SFT}}$)",
            _df_to_md(m4["attr_df"]),
            "",
            "![Token Attribution](fig4_token_attribution.png)",
            "",
        ]

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[DONE] Full CS/AI benchmark report saved to: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Offline CS/AI Algorithmic Rigor Benchmark Suite")
    parser.add_argument(
        "--runs", nargs="+", required=True,
        help="One or more NAME=path/to/molecule_log.csv entries",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Trained PPO/REINVENT checkpoint for Delta log pi attribution")
    parser.add_argument("--sft-path", type=str, default=DEFAULT_SFT, help="Frozen SFT prior path")
    parser.add_argument("--actives", type=str, default=DEFAULT_ACTIVES, help="Known DRD2 actives SMILES file")
    parser.add_argument("--out-dir", type=str, default=os.path.join(PROJECT_ROOT, "reports", "cs_rigor_benchmark"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ref_canon, _ = load_reference_actives(args.actives)
    print(f"Loaded {len(ref_canon)} canonical ChEMBL DRD2 actives for novelty checks.")

    runs: Dict[str, pd.DataFrame] = {}
    for item in args.runs:
        if "=" not in item:
            raise ValueError(f"Expected NAME=CSV_PATH, got: {item}")
        name, path = item.split("=", 1)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CSV not found: {path}")
        print(f"Loading {name} -> {path}")
        runs[name] = load_and_enrich_run(path, ref_canon)

    first_name = list(runs.keys())[0]
    m1 = run_module1_tdc_benchmark(runs, args.out_dir)
    m2 = run_module2_surrogate_active_learning(runs[first_name], first_name, args.out_dir)
    m3 = run_module3_pareto_alignment(runs, args.out_dir)
    m4 = run_module4_token_attribution(runs[first_name], args.checkpoint, args.sft_path, args.out_dir)
    write_markdown_report(args.out_dir, m1, m2, m3, m4)


if __name__ == "__main__":
    main()
