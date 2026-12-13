"""
Phase 2: Supervised Fine-Tuning of MolGPT on DRD2-Active Molecules
====================================================================
This script implements the critical missing phase identified in the research
analysis.  Every state-of-the-art molecular RL pipeline (REINVENT 4, FREED,
DrugGPT) trains the language model on known target-active molecules *before*
launching reinforcement learning.

Pipeline position:
    Phase 1  (done)  — Pretrained MolGPT on generic chemistry
    Phase 2  (THIS)  — SFT on ~3-5K known DRD2 binders from ChEMBL
    Phase 3  (PPO)   — RL optimization with docking + IF-ARS rewards

What this script does:
    1. Downloads DRD2-active compounds from ChEMBL (target CHEMBL217)
       with Ki or IC50 < 1000 nM, filters for drug-like properties.
    2. Fine-tunes the MolGPT causal language model on these SMILES using
       standard next-token prediction (teacher forcing).
    3. Saves the fine-tuned model checkpoint to  checkpoints/molgpt_drd2_sft/

After running this script, update train_ppo_vina_gpu.py to load the
fine-tuned model instead of the raw msb-roshan/molgpt.

Usage:
    python scripts/finetune_molgpt_drd2.py
    python scripts/finetune_molgpt_drd2.py --epochs 10 --lr 1e-5
    python scripts/finetune_molgpt_drd2.py --smiles-file data/processed/drd2_actives.txt
"""

import os
import sys
import csv
import json
import argparse
import random
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# RDKit for SMILES validation and canonicalization
from rdkit import Chem
from rdkit.Chem import Descriptors, QED
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from transformers import AutoTokenizer, AutoModelForCausalLM

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ============================================================================
# STEP 1: DOWNLOAD DRD2 ACTIVES FROM CHEMBL
# ============================================================================

def download_drd2_actives_chembl(
    output_path: str,
    max_ic50_nm: float = 1000.0,
    min_mw: float = 200.0,
    max_mw: float = 600.0,
) -> list:
    """
    Downloads DRD2-active molecules from ChEMBL using their REST API.
    Filters for compounds with Ki or IC50 < max_ic50_nm (nanomolar).
    Returns a list of canonical SMILES strings.

    Target: CHEMBL217 (Dopamine D2 receptor)
    """
    try:
        from chembl_webresource_client.new_client import new_client
        # The EBI API sometimes throws 500 Internal Server Error when its spore schema is down.
        # This will trigger an Exception on initialization.
        _ = new_client.activity
    except Exception as e:
        print(f"[SFT] ChEMBL API is currently down or unreachable: {e}")
        print("      Falling back to local file if available...")
        return _load_local_smiles(output_path)

    print(f"\n{'='*70}")
    print("  DOWNLOADING DRD2-ACTIVE MOLECULES FROM ChEMBL")
    print(f"{'='*70}")
    print(f"  Target           : CHEMBL217 (Dopamine D2 Receptor)")
    print(f"  Activity Cutoff  : Ki/IC50 < {max_ic50_nm} nM")
    print(f"  MW Range         : {min_mw} - {max_mw} Da")

    # Query ChEMBL for DRD2 bioactivity data
    activity = new_client.activity
    results = activity.filter(
        target_chembl_id='CHEMBL217',
        standard_type__in=['Ki', 'IC50'],
        standard_relation__in=['=', '<', '<='],
        standard_units='nM',
    ).only([
        'molecule_chembl_id',
        'canonical_smiles',
        'standard_value',
        'standard_type',
    ])

    print(f"  Fetching bioactivity data from ChEMBL API...")

    # Collect and deduplicate
    seen_smiles = set()
    valid_molecules = []

    try:
        for record in results:
            smi = record.get('canonical_smiles')
            val = record.get('standard_value')

            if not smi or not val:
                continue

            try:
                activity_nm = float(val)
            except (ValueError, TypeError):
                continue

            if activity_nm > max_ic50_nm:
                continue

            # Validate and canonicalize with RDKit
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue

            canon_smi = Chem.MolToSmiles(mol)
            if canon_smi in seen_smiles:
                continue

            # Drug-likeness filters
            mw = Descriptors.MolWt(mol)
            if mw < min_mw or mw > max_mw:
                continue

            # Filter out salts and multi-fragment molecules
            if '.' in canon_smi:
                continue

            seen_smiles.add(canon_smi)
            valid_molecules.append(canon_smi)
            
    except Exception as e:
        print(f"\n[SFT] ChEMBL API crashed during download (Server 500 Error): {e}")
        print("      Falling back to local file if available...")
        return _load_local_smiles(output_path)

    print(f"  Total unique DRD2 actives found: {len(valid_molecules)}")

    # Save to file
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w') as f:
        for smi in valid_molecules:
            f.write(smi + '\n')

    print(f"  Saved to: {output_path}")
    return valid_molecules


def _load_local_smiles(path: str) -> list:
    """Load SMILES from a local file, or download the TDC DRD2 dataset as a fallback."""
    if not os.path.exists(path):
        print(f"\n[WARNING] No local SMILES file found at {path}")
        print("[WARNING] Since the ChEMBL API is down, automatically switching to the Therapeutics Data Commons (TDC) dataset...")
        print("          Downloading DRD2 actives from Harvard Dataverse...")
        
        import urllib.request
        import csv
        
        # TDC DRD2 Dataset (PairMolGen) hosted on Harvard Dataverse
        tdc_url = "https://dataverse.harvard.edu/api/access/datafile/4170957"
        temp_tsv = path + ".tmp.tsv"
        
        try:
            req = urllib.request.Request(tdc_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response, open(temp_tsv, 'wb') as out_file:
                out_file.write(response.read())
            print("          Parsing dataset for unique SMILES...")
            unique_smiles = set()
            with open(temp_tsv, 'r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter='\t')
                next(reader) # skip header
                for row in reader:
                    if len(row) >= 2:
                        unique_smiles.add(row[0].strip())
                        unique_smiles.add(row[1].strip())
            
            # Write out the curated SMILES
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, 'w') as f:
                for smi in unique_smiles:
                    if smi:
                        f.write(smi + '\n')
                        
            print(f"[SFT] Successfully extracted {len(unique_smiles)} DRD2 SMILES from TDC dataset.")
            # Clean up temp file
            if os.path.exists(temp_tsv):
                os.remove(temp_tsv)
                
        except Exception as e:
            print(f"[ERROR] Failed to download TDC fallback dataset: {e}")
            print("        Generating 20-molecule emergency dataset...")
            # A curated list of known, high-affinity DRD2 ligands
            fallback_smiles = [
                "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1",      # Haloperidol
                "Cc1nc2n(c(=O)c1CCN1CCC(c3noc4cc(F)ccc34)CC1)CCCC2", # Risperidone
                "O=C1CCc2ccc(OCCCCN3CCN(c4cccc(Cl)c4Cl)CC3)cc2N1",   # Aripiprazole
                "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",             # Clozapine
                "Cc1cc2c(s1)Nc1ccccc1N=C2N1CCN(C)CC1",               # Olanzapine
                "O=C(CCCN1CCN(c2c[nH]c3ccccc23)CC1)c1ccc(F)cc1",     # Droperidol-class butyrophenone
                "CN1CCN(c2ccc(C(F)(F)F)cc2)CC1",                     # TFMPP (partial)
                "Clc1ccc(N2CCN(CCCNC(=O)c3cc4ccccc4[nH]3)CC2)cc1Cl", # Lurasidone fragment
                "CC1CN(C2CCN(c3nsc4ccccc34)CC2)CCO1",                # Isomer/Fragment
                "O=C(c1ccc(F)cc1)CCCN1CCC(c2c[nH]c3ccccc23)CC1",     # Fragment
                "CN(C)CCC=C1c2ccccc2Sc3ccc(Cl)cc31",                 # Chlorprothixene
                "CN1CCN(CCCN2c3ccccc3Sc3ccc(Cl)cc32)CC1",            # Prochlorperazine
                "CN1CCN(C2=Nc3ccccc3Oc3ccc(Cl)cc32)CC1",             # Loxapine
                "CN1CCN(CCCN2c3ccccc3Sc3ccc(C(F)(F)F)cc32)CC1",      # Fluphenazine
                "CN(C)CCCN1c2ccccc2Sc2ccccc21",                      # Promazine
                "O=C(CCCN1CCC(c2ccccc2)(c2ccccc2)CC1)c1ccc(F)cc1",   # Fragment
                "CN1CCN(C2=Nc3cc(C(F)(F)F)ccc3Nc3ccccc32)CC1",       # Flibanserin-like
                "Cc1onc(c2ccccc2)c1C1CCN(Cc2ccccc2)CC1",             # Fragment
                "O=C(CCCN1CCC(n2c(=O)[nH]c3ccccc32)CC1)c1ccc(F)cc1", # Benperidol
                "CN1CCN(C2=Nc3ccccc3Sc3cc(Cl)ccc32)CC1",             # Clotiapine
            ]
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, 'w') as f:
                for smi in fallback_smiles:
                    f.write(smi + '\n')
            print(f"[SFT] Wrote {len(fallback_smiles)} emergency fallback SMILES to {path}")

    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        raw_smiles = [line.strip() for line in f if line.strip()]

    # Clean, uncharge, salt-strip, and canonical-deduplicate
    uncharger = rdMolStandardize.Uncharger()
    seen = set()
    cleaned = []
    for s in raw_smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        if '.' in s:
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            if not frags:
                continue
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        try:
            mol = uncharger.uncharge(mol)
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        mw = Descriptors.MolWt(mol)
        if mw < 120.0 or mw > 650.0:
            continue
        canon = Chem.MolToSmiles(mol, canonical=True)
        if canon not in seen:
            seen.add(canon)
            cleaned.append(canon)

    print(f"  Loaded {len(raw_smiles)} raw SMILES -> {len(cleaned)} clean unique neutral canonical SMILES from: {path}")
    return cleaned


# ============================================================================
# STEP 2: SMILES DATASET FOR TEACHER FORCING
# ============================================================================

class SMILESDataset(Dataset):
    """
    Dataset for next-token prediction (teacher forcing) on SMILES strings.
    Each SMILES is tokenized into token IDs, padded/truncated to max_length,
    and returns (input_ids, labels, attention_mask).

    Labels are the same as input_ids shifted by one position (standard
    causal LM training), with padding positions set to -100 (ignored by
    CrossEntropyLoss).
    """

    def __init__(self, smiles_list: list, tokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.smiles_list = smiles_list

        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id

        # Pre-tokenize all SMILES for speed, explicitly wrapping with <bos> and <eos>
        self.encoded = []
        skipped = 0
        for smi in smiles_list:
            tokens = tokenizer.encode(smi, add_special_tokens=False)
            if len(tokens) < 1:
                skipped += 1
                continue
            if len(tokens) > self.max_length - 2:
                tokens = tokens[: self.max_length - 2]
            self.encoded.append([bos_id] + tokens + [eos_id])

        if skipped > 0:
            print(f"  [Dataset] Skipped {skipped} empty SMILES")
        print(f"  [Dataset] Prepared {len(self.encoded)} training sequences (with <bos>={bos_id} & <eos>={eos_id})")

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, idx):
        tokens = self.encoded[idx]
        seq_len = len(tokens)

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        pad_length = self.max_length - seq_len
        attention_mask = [1] * seq_len + [0] * pad_length
        padded = tokens + [pad_id] * pad_length

        input_ids = torch.tensor(padded, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)

        # Keep <bos> and <eos> inside labels; mask ONLY trailing padding positions to -100
        labels = input_ids.clone()
        labels[seq_len:] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }


# ============================================================================
# STEP 3: FINE-TUNING LOOP
# ============================================================================

def finetune(
    smiles_list: list,
    model_name: str = "msb-roshan/molgpt",
    output_dir: str = None,
    epochs: int = 10,
    lr: float = 1e-5,
    batch_size: int = 16,
    max_length: int = 128,
    val_split: float = 0.1,
    seed: int = 42,
):
    """
    Fine-tunes MolGPT on the given SMILES list using standard causal LM
    training (teacher forcing / next-token prediction).

    This is the supervised fine-tuning (SFT) phase that biases the model's
    generation toward DRD2-like chemical space.
    """
    if output_dir is None:
        output_dir = os.path.join(project_root, "checkpoints", "molgpt_drd2_sft_v2")

    os.makedirs(output_dir, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}")
    print("  SUPERVISED FINE-TUNING: MolGPT → DRD2 Specialist")
    print(f"{'='*70}")
    print(f"  Base Model     : {model_name}")
    print(f"  Device         : {device}")
    print(f"  Training Set   : {len(smiles_list)} DRD2-active SMILES")
    print(f"  Epochs         : {epochs}")
    print(f"  Learning Rate  : {lr}")
    print(f"  Batch Size     : {batch_size}")
    print(f"  Max Length      : {max_length} tokens")
    print(f"  Output Dir     : {output_dir}")
    print(f"{'='*70}\n")

    # Load tokenizer and model
    print("[SFT] Loading base MolGPT model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.train()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[SFT] Total parameters     : {total_params:,}")
    print(f"[SFT] Trainable parameters : {trainable_params:,}")

    # Train/validation split on deduplicated copy
    shuffled_smiles = list(smiles_list)
    random.shuffle(shuffled_smiles)
    val_size = max(1, int(len(shuffled_smiles) * val_split))
    train_smiles = shuffled_smiles[val_size:]
    val_smiles = shuffled_smiles[:val_size]

    print(f"[SFT] Training   : {len(train_smiles)} molecules")
    print(f"[SFT] Validation : {len(val_smiles)} molecules")

    train_dataset = SMILESDataset(train_smiles, tokenizer, max_length)
    val_dataset = SMILESDataset(val_smiles, tokenizer, max_length)

    use_pin = (device.type == "cuda")
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=use_pin, drop_last=(len(train_dataset) >= batch_size),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=use_pin,
    )

    # Optimizer, scheduler & AMP scaler
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=use_amp)

    # Training metrics
    best_val_loss = float('inf')
    training_log = []

    print(f"\n[SFT] Starting fine-tuning (AMP FP16={use_amp})...\n")

    for epoch in range(1, epochs + 1):
        # ── Training Phase ────────────────────────────────────────────
        model.train()
        total_train_loss = 0.0
        train_steps = 0

        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp, dtype=torch.float16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
            train_steps += 1
            if train_steps % 200 == 0:
                print(f"    [Epoch {epoch}/{epochs}] step {train_steps}/{len(train_loader)} | loss={total_train_loss/train_steps:.4f}", flush=True)

        avg_train_loss = total_train_loss / max(train_steps, 1)

        # ── Validation Phase ──────────────────────────────────────────
        model.eval()
        total_val_loss = 0.0
        val_steps = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                total_val_loss += outputs.loss.item()
                val_steps += 1

        avg_val_loss = total_val_loss / max(val_steps, 1)

        # ── Perplexity ────────────────────────────────────────────────
        train_ppl = torch.exp(torch.tensor(avg_train_loss)).item()
        val_ppl = torch.exp(torch.tensor(avg_val_loss)).item()

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # ── Sample Generation (quality check) ─────────────────────────
        n_samples = 20
        n_valid = 0
        sample_smiles = []
        model.eval()
        with torch.no_grad():
            for _ in range(n_samples):
                bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
                input_ids = torch.tensor([[bos_id]], device=device)
                output = model.generate(
                    input_ids,
                    max_new_tokens=64,
                    do_sample=True,
                    top_k=50,
                    top_p=0.95,
                    temperature=1.0,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
                decoded = tokenizer.decode(output[0], skip_special_tokens=True).strip()
                cleaned = decoded.replace(" ", "")
                if "." in cleaned:
                    continue
                mol = Chem.MolFromSmiles(cleaned)
                if mol is not None:
                    n_valid += 1
                    sample_smiles.append(Chem.MolToSmiles(mol))

        validity = n_valid / n_samples

        # ── Logging ───────────────────────────────────────────────────
        log_entry = {
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'train_ppl': train_ppl,
            'val_ppl': val_ppl,
            'lr': current_lr,
            'validity': validity,
        }
        training_log.append(log_entry)

        print(f"  Epoch {epoch:2d}/{epochs}  │  "
              f"Train Loss: {avg_train_loss:.4f}  │  Val Loss: {avg_val_loss:.4f}  │  "
              f"Train PPL: {train_ppl:.1f}  │  Val PPL: {val_ppl:.1f}  │  "
              f"Validity: {validity:.0%}  │  LR: {current_lr:.2e}")

        if sample_smiles:
            print(f"    Sample: {sample_smiles[0]}")

        # ── Save Best Model ───────────────────────────────────────────
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(output_dir, "best_model")
            model.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
            print(f"    ★ New best model saved (val_loss={avg_val_loss:.4f})")

    # ── Save Final Model ──────────────────────────────────────────────
    final_path = os.path.join(output_dir, "final_model")
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)

    # ── Save Training Log ─────────────────────────────────────────────
    log_path = os.path.join(output_dir, "training_log.json")
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)

    print(f"\n{'='*70}")
    print("  SUPERVISED FINE-TUNING COMPLETE")
    print(f"{'='*70}")
    print(f"  Best Validation Loss : {best_val_loss:.4f}")
    print(f"  Best Model Saved To  : {os.path.join(output_dir, 'best_model')}")
    print(f"  Final Model Saved To : {final_path}")
    print(f"  Training Log         : {log_path}")
    print(f"\n  Next Step: Update train_ppo_vina_gpu.py to load the fine-tuned model:")
    print(f"    \"sft_model_path\": \"{os.path.join(output_dir, 'best_model')}\"")
    print(f"{'='*70}\n")

    return output_dir


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 2: Supervised Fine-Tuning of MolGPT on DRD2 Actives"
    )
    parser.add_argument(
        "--smiles-file", type=str, default=None,
        help="Path to a text file with one SMILES per line. "
             "If not provided, downloads from ChEMBL automatically."
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--max-length", type=int, default=128, help="Max token length per SMILES")
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for the fine-tuned model"
    )
    parser.add_argument("--model-name", type=str, default="msb-roshan/molgpt")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Step 1: Get DRD2 active SMILES
    smiles_path = args.smiles_file or os.path.join(
        project_root, "data", "processed", "drd2_actives.txt"
    )

    if args.smiles_file and os.path.exists(args.smiles_file):
        smiles_list = _load_local_smiles(args.smiles_file)
    elif os.path.exists(smiles_path):
        print(f"[SFT] Found existing DRD2 actives file: {smiles_path}")
        smiles_list = _load_local_smiles(smiles_path)
    else:
        smiles_list = download_drd2_actives_chembl(smiles_path)

    if len(smiles_list) < 100:
        print(f"[WARNING] Only {len(smiles_list)} SMILES found. Minimum recommended: 500")
        print("          Results may be poor with insufficient training data.")

    # Step 2: Fine-tune
    finetune(
        smiles_list=smiles_list,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        max_length=args.max_length,
        seed=args.seed,
    )
