import os, glob
from pypdf import PdfReader

folder = os.path.join("docs", "research papers reference")
pdf_files = sorted(glob.glob(os.path.join(folder, "*.pdf")))

out = []
for idx, p in enumerate(pdf_files, 1):
    fname = os.path.basename(p)
    out.append(f"[{idx}] {fname}")
    try:
        reader = PdfReader(p)
        info = reader.metadata or {}
        title = info.get('/Title', 'Unknown Title')
        author = info.get('/Author', 'Unknown Author')
        subject = info.get('/Subject', '')
        doi = info.get('/doi', info.get('/prism:doi', ''))
        mod = info.get('/ModDate', info.get('/CreationDate', ''))
        out.append(f"   Title: {title}")
        out.append(f"   Author: {author}")
        out.append(f"   Subject/DOI: {subject} | {doi}")
        out.append(f"   Date: {mod}")
        
        # Also grab first 5 lines of text
        txt = reader.pages[0].extract_text() or ""
        lines = [l.strip() for l in txt.splitlines() if l.strip()][:5]
        out.append("   First lines: " + " // ".join(lines))
    except Exception as e:
        out.append(f"   ERROR: {e}")
    out.append("-" * 50)

with open("scratch/all_papers_summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("Saved summary to scratch/all_papers_summary.txt")
