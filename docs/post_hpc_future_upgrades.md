# Post-HPC Future Upgrades (24 GB Founders Edition GPU)

Run these **after** the 5-stage HPC RL queue (`3 × 150k` IF-ARS seeds + `150k --no-ifars` + `150k REINVENT`) finishes. Both take only **~15–30 minutes total** on the `24 GB` VRAM Founders Edition GPU, require zero changes to the primary RL training runs, and close two major gaps for CS/ML reviewers.

---

## 1. Deep Surrogate Models (`GNN / Transformer` vs. `GBDT` on `150k–450k` Docked Molecules)

- **Why GBDT hits a ceiling:** Currently, `scripts/cs_rigor_benchmark.py` (Module 2) uses fixed 2D Morgan bit-vectors (`2048` hashed bits), which lose exact ring topology, linker lengths, and stereochemistry (`Spearman = 0.724`, `ASP114 ROC-AUC = 0.782` on `11.6k` rows).
- **What `150k–450k` real docked poses unlock:** That dataset scale is large enough for **end-to-end Deep Representation Learning** (a PyTorch Geometric MPNN/GIN graph network or fine-tuned SMILES Transformer) to outperform tabular fingerprints.
- **How it helps the project:**
  1. **True ML Benchmark Table:** Provides CS examiners a clean **Model Representation Comparison** (`HistGBDT/LightGBM` vs. `GNN` vs. `Transformer`) on held-out future docking scores and `ASP114` classification — zero biology jargon needed.
  2. **Stronger Systems Contribution:** Tests whether a neural surrogate pushes UCB active-learning speedup further (`3.3×–5×` speedup while keeping `>=96%` elite hit recall).
  3. **Reusable ML Artifact:** Turns the HPC docking log into a trained **`<1 ms` neural `DRD2` + `ASP114` affinity predictor**.

---

## 2. Large-Scale Unconstrained Policy Sampling (`50,000` Molecules in ~2 Minutes)

- **Fixes a hidden flaw in `molecule_log.csv`:** During RL training, `molecule_log.csv` records molecules from a *moving* policy (`Iter 1` is basically SFT, `Iter 585` is converged PPO). It does **not** cleanly test the *final* converged model's stationary generative distribution.
- **What sampling `50,000` SMILES from `ppo_hpc_max_final.pt` proves:**
  1. **Unbiased Final-Policy Metrics (`Validity@50k`, `Uniqueness@50k`, `IntDiv@50k`, `FCD`):** Proves that even when forced to generate `50,000` molecules *after* convergence, `IF-ARS` hasn't collapsed onto 20 repeated strings (compared directly against `SFT v2`, `--no-ifars`, and `REINVENT`). Standard **Fréchet ChemNet Distance (`FCD`)** specifically expects `10k+` samples from the final generator.
  2. **Clean `chemical_space_galaxy` t-SNE Plots:** Produces dense, publication-grade chemical space maps showing how `IF-ARS` shifts away from `SFT v2` toward novel scaffolds compared to `REINVENT`.
  3. **Bonus Ultra-Clean Hit Mining:** Generating `50,000` SMILES at `BATCH_SIZE=1024` takes `~2 minutes` (no docking). Filtering those `50k` by strict RDKit rules (`QED >= 0.75`, `SAS <= 2.5`, `MW <= 420`, `Basic Amine`, `Tmax < 0.55`, `PAINS = 0`) leaves `~500` elite structures that can be docked directly at **`exhaustiveness = 64`** in ~20 minutes — often surfacing even cleaner `CID = 0` leads than during RL exploration.

---

## Effort vs. Payoff
- **When to run:** After the 5-stage RL queue finishes (`<30 min` on the `24 GB` card).
- **Combined outcome:** Upgrades the final project from an applied RL run into a **complete Generative AI + Representation Learning + Active-Learning Systems benchmark** alongside `50 ns` MD validation.
