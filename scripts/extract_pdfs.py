import glob
import json
import os
import unicodedata
from pathlib import Path

import fitz

PDF_DIR = os.environ.get("CORPUS_PDF_DIR", "data/pdfs")
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "data/source_texts.jsonl"
n = 0
with open(out, "w") as f:
    for p in sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf"))):
        doc = fitz.open(p)
        parts = []
        for page in doc:
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            blocks.sort(key=lambda b: (b[0] > page.rect.width / 2, b[1]))
            parts += [b[4] for b in blocks]
        text = unicodedata.normalize("NFKC", "\n".join(parts))
        f.write(json.dumps({"paper": Path(p).stem, "text": text}, ensure_ascii=False) + "\n")
        n += 1
print(f"{n} PDFs -> {out}")
