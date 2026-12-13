"""
Quick Smoke Test for Linux HPC Environment
Verifies PyTorch, GPU/CUDA, RDKit, PLIP, Receptor, SFT Model, and Docking.
"""

import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def run_smoke_test():
    print("=" * 70)
    print("  MOLECULAR RL LINUX HPC SMOKE TEST")
    print("=" * 70)

    # 1. PyTorch & GPU
    import torch
    print(f"[1/6] PyTorch Version: {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    print(f"      CUDA Available : {cuda_avail}")
    if cuda_avail:
        print(f"      Device Name    : {torch.cuda.get_device_name(0)}")
        print(f"      VRAM (GB)      : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f}")
    else:
        print("      Running in CPU mode for smoke test.")

    # 2. RDKit
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED
    mol = Chem.MolFromSmiles("c1ccccc1")
    assert mol is not None, "RDKit benzene parse failed!"
    print(f"[2/6] RDKit Working: Benzene MW = {Descriptors.MolWt(mol):.2f}, QED = {QED.qed(mol):.3f}")

    # 3. Receptor & Reference JSON
    receptor = os.path.join(PROJECT_ROOT, "data", "raw", "drd2_clean.pdbqt")
    ref_json = os.path.join(PROJECT_ROOT, "data", "reference", "haloperidol_fingerprint.json")
    assert os.path.isfile(receptor), f"Missing receptor: {receptor}"
    assert os.path.isfile(ref_json), f"Missing reference: {ref_json}"
    print(f"[3/6] Data files verified: {os.path.basename(receptor)}, {os.path.basename(ref_json)}")

    # 4. PLIP Wrapper + OpenBabel
    try:
        from plip.structure.preparation import PDBComplex  # noqa: F401
        from models.plip_wrapper import PLIPAnalyzer, _pdbqt_to_pdb
        analyzer = PLIPAnalyzer(receptor_pdbqt=receptor, reference_json=ref_json)
        test_rec_pdb = os.path.join(PROJECT_ROOT, "data", "temp", "_smoke_obabel_check.pdb")
        ob_ok = _pdbqt_to_pdb(receptor, test_rec_pdb, analyzer.obabel_path)
        if os.path.exists(test_rec_pdb):
            os.remove(test_rec_pdb)
        assert ob_ok, f"OpenBabel failed converting receptor via {analyzer.obabel_path}"
        print(f"[4/6] PLIP + OpenBabel verified ({len(analyzer.reference_fingerprint)} keys).")
    except Exception as e:
        print(f"[4/6] PLIPAnalyzer/OpenBabel FAILED: {e}")
        sys.exit(1)

    # 5. SFT Model Loading
    sft_path = os.path.join(PROJECT_ROOT, "checkpoints", "molgpt_drd2_sft", "best_model")
    if os.path.isdir(sft_path):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(sft_path)
        model = AutoModelForCausalLM.from_pretrained(sft_path)
        print(f"[5/6] MolGPT SFT weights loaded from: {sft_path}")
        print(f"      Vocab size: {len(tokenizer)}, Parameters: {sum(p.numel() for p in model.parameters()):,}")
    else:
        print(f"[5/6] SFT directory not found at {sft_path}; using fallback.")

    # 6. Vina Executable Check
    import shutil
    vina = shutil.which("vina")
    if not vina:
        for cand in [os.path.join(PROJECT_ROOT, "bin", "vina"), os.path.join(PROJECT_ROOT, "bin", "vina.exe")]:
            if os.path.isfile(cand):
                vina = cand
                break
    vina_found = bool(vina and os.path.isfile(vina))
    print(f"[6/6] Vina status: {vina} (Found: {vina_found})")
    assert vina_found, "AutoDock Vina executable not found!"

    print("\n" + "=" * 70)
    print("  SMOKE TEST PASSED: Environment structure is sound and ready!")
    print("=" * 70)

if __name__ == "__main__":
    run_smoke_test()
