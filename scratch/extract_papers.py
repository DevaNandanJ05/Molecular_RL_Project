import os
import glob
from pypdf import PdfReader

folder = os.path.join("docs", "research papers reference")
pdf_files = sorted(glob.glob(os.path.join(folder, "*.pdf")))

print(f"Total PDFs found: {len(pdf_files)}\n")

for idx, p in enumerate(pdf_files, 1):
    fname = os.path.basename(p)
    print("=" * 80)
    print(f"[{idx}/{len(pdf_files)}] FILE: {fname}")
    try:
        reader = PdfReader(p)
        info = reader.metadata
        print("METADATA:", {k: str(v) for k, v in info.items() if v} if info else "None")
        txt = ""
        if len(reader.pages) > 0:
            txt = reader.pages[0].extract_text() or ""
        lines = [l.strip() for l in txt.split("\n") if l.strip()]
        print("FIRST 12 LINES OF TEXT:")
        for l in lines[:12]:
            print("  |", l)
    except Exception as e:
        print("ERROR:", e)
    print()
