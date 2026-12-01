import os
import json, pickle, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
h = pickle.load(open(os.path.join(os.environ.get("HAGRAG_CHECKPOINTS", "data/hagrag"), "hierarchical_communities.pkl"), "rb"))
n = lambda s: " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))
kids = {c["id"]: list(c["members"]) for comms in h.values() for c in comms}
memo = {}
def ents(cid):
    if cid not in memo:
        memo[cid] = set()
        for m in kids.get(cid, []):
            memo[cid] |= ents(m) if m in kids else {n(m)}
    return memo[cid]
out = {}
for ds in ("pubmedqa_ai", "pubmedqa_o", "bioasq"):
    c = dict(claims=0, overlap_any=0, overlap_L0=0, entailed=0)
    for r in map(json.loads, open(ROOT / f"results/answers/nshagrag/{ds}/eval_results.jsonl")):
        ids = [i for L in r["evidence_ids"].values() for i in L]
        l0 = {n(i) for i in r["evidence_ids"].get("0", []) if i not in kids}
        allent = set(l0).union(*[ents(i) for i in ids if i in kids]) if ids else set()
        for d in r["verification_details"]:
            e = {n(d["subject"]), n(d["object"])}
            c["claims"] += 1
            c["overlap_any"] += bool(e & allent)
            c["overlap_L0"] += bool(e & l0)
            c["entailed"] += any(any((x.get("meta") or {}).get("match") == "nli_entailed" for x in v)
                                 for v in (d.get("hierarchical_proof") or {}).values())
    out[ds] = c
(ROOT / "results/analysis").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "results/analysis/rq1_graph_evidence.json", "w"), indent=1); print(out)
