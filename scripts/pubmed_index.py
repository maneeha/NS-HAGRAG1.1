import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import nshagrag.source_index as si
txt = ROOT / "data/pubmed_cache/pubmed_texts.jsonl"
seen = set()
with open(txt, "w") as f:
    for r in map(json.loads, open(ROOT / "data/pubmed_cache/abstracts.jsonl")):
        if r["pmid"] in seen or not r["abstract"].strip():
            continue
        seen.add(r["pmid"])
        f.write(json.dumps({"paper": r["pmid"], "text": (r["title"].rstrip(".") + ". " + r["abstract"]).strip()}) + "\n")
si.TEXTS = str(txt)
print(si.build(ROOT / "data/pubmed_index"))
