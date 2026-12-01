import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nshagrag.claims import Claim
from nshagrag.query_engine import QueryEngine
from nshagrag.store import GraphStore
from nshagrag.umls_db import UMLSDB
from nshagrag.verifier_base import SymbolicVerifier, UMLSOntology
from nshagrag.verifier_text import NLIScorer, TextVerifier, claim_sentence

V1MAP = {"supported": "D", "novel": "H", "unsupported": "U", "contradicted": "C"}
STATES = ["D", "H", "U", "C", "I"]


def confusion(rows, key):
    m = {g: Counter() for g in STATES}
    for r in rows:
        m[r["expected"]][r[key]] += 1
    return m


def write_cm(path, m):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["expected \\ predicted"] + STATES)
        for g in STATES:
            if sum(m[g].values()):
                w.writerow([g] + [m[g][p] for p in STATES])


def main():
    out = ROOT / "results" / os.environ.get("STRESS_OUT", "stress")
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(ROOT / "data" / "stress_set.jsonl") if l.strip()]
    umls = UMLSOntology(umls_dir=os.environ.get("UMLS_DIR", "data/umls/"), load_mrhier=True,
                        mrhier_sabs=("MSH", "RXNORM", "SNOMEDCT_US"),
                        mrrel_max_rows=2_000_000, mrhier_max_rows=5_000_000)
    store = GraphStore()
    qe = QueryEngine(store, llm=None)
    base_ver = SymbolicVerifier(store, umls, enable_mrhier_lifting=True)
    udb, nli = UMLSDB(), NLIScorer()
    v2s = TextVerifier(store, udb, nli, mode="text", lifting="strict")
    v2r = TextVerifier(store, udb, nli, mode="text", lifting="relaxed")
    base = TextVerifier(store, udb, nli, mode="nli_baseline")
    res = []
    for r in rows:
        query = claim_sentence(r["subject"], r["relation"], r["object"], True)
        ev = qe.retrieve_hierarchical_info(query, k=5)
        c = Claim(subject=r["subject"], relation=r["relation"], object=r["object"],
                  polarity=(r["polarity"] == "+"), source_text="")
        c.polarity_source = "stress_set"
        a = base_ver.verify([c], ev)[0]
        b = v2s.verify([c], ev)[0]
        d = v2r.verify([c], ev)[0]
        e = base.verify([c], ev)[0]
        res.append({**r, "base": V1MAP.get(a.status, a.status), "base_raw": a.status, "base_reason": a.reason,
                    "text": b.status, "text_route": b.reason, "text_relaxed": d.status, "text_relaxed_route": d.reason,
                    "nli_baseline": e.status, "proof_record_v2": b.proof_record})
        print(r["id"], r["expected"], "base", res[-1]["base"], "text", b.status, b.reason, "relaxed", d.status, "nli", e.status, flush=True)
    with open(out / "predictions.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
    summ = {}
    for key in ("base", "text", "text_relaxed", "nli_baseline"):
        m = confusion(res, key)
        write_cm(out / f"confusion_{key}.csv", m)
        acc = sum(m[g][g] for g in STATES) / len(res)
        per = {}
        for g in STATES:
            tp = m[g][g]
            pred = sum(m[x][g] for x in STATES)
            gold = sum(m[g].values())
            if gold or pred:
                per[g] = {"precision": round(tp / pred, 3) if pred else None,
                          "recall": round(tp / gold, 3) if gold else None, "gold": gold, "pred": pred}
        by_group = {grp: dict(Counter(x[key] for x in res if x["group"] == grp)) for grp in sorted({x["group"] for x in res})}
        summ[key] = {"accuracy": round(acc, 3), "per_state": per, "by_group": by_group}
    summ["n"] = len(res)
    summ["labels"] = "generated from corpus KG"
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
