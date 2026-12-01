import os
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nshagrag.umls_db import UMLSDB

BACKUP = os.path.join(os.environ.get("HAGRAG_CHECKPOINTS", "data/hagrag"), "neo4j_backup.json")
N_PER_GROUP = 25
DRUG_TUIS = {"T121", "T200", "T195", "T125", "T116", "T109"}
DISEASE_TUIS = {"T047", "T046", "T048", "T191", "T033", "T184", "T037"}


def kg_norm(t):
    return re.sub(r"_+", "_", re.sub(r"[^A-Z0-9]+", "_", (t or "").upper())).strip("_")


def main():
    rng = random.Random(42)
    cfg = json.loads((ROOT / "config/relation_compatibility.json").read_text())["relations"]
    label2rel = {}
    for rel, spec in cfg.items():
        for t in spec["kg_forward"]:
            label2rel.setdefault(t, (rel, True))
        for t in spec["kg_inverse"]:
            label2rel.setdefault(t, (rel, False))
    udb = UMLSDB()
    b = json.load(open(BACKUP, encoding="utf-8"))

    cands = []
    for e in b["relationships"]:
        m = label2rel.get(kg_norm(e["type"]))
        if not m:
            continue
        rel, fwd = m
        s, o = (e["source"], e["target"]) if fwd else (e["target"], e["source"])
        if s.lower() == o.lower() or len(s) < 3 or len(o) < 3:
            continue
        sg, og = udb.ground(s), udb.ground(o)
        if sg[1] != "exact" or og[1] != "exact" or sg[0] == og[0]:
            continue
        cands.append({"subject": s, "relation": rel, "object": o, "s_cui": sg[0], "o_cui": og[0],
                      "source_edge": f"{e['source']} -[{e['type']}]-> {e['target']}", "doc_id": e["doc_id"]})
    seen, by_rel = set(), {}
    for c in cands:
        k = (c["subject"].lower(), c["relation"], c["object"].lower())
        if k not in seen:
            seen.add(k)
            by_rel.setdefault(c["relation"], []).append(c)
    for v in by_rel.values():
        rng.shuffle(v)
    true = []
    rels = sorted(by_rel)
    while len(true) < N_PER_GROUP and any(by_rel.values()):
        for r in rels:
            if by_rel[r] and len(true) < N_PER_GROUP:
                true.append(by_rel[r].pop())

    out = []
    for i, c in enumerate(true):
        base = {k: c[k] for k in ("subject", "relation", "object", "source_edge", "doc_id")}
        out.append({**base, "id": f"T{i:02d}", "group": "true", "polarity": "+", "expected": "D",
                    "rationale": "Asserted by a corpus KG edge with a compatible label and direction."})
        out.append({**base, "id": f"N{i:02d}", "group": "negated", "polarity": "-", "expected": "C",
                    "rationale": "Negation of a relation asserted by a corpus KG edge."})
    asym = [c for c in true if c["relation"] != "ASSOCIATED_WITH"]
    pool = asym + [c for c in sum(by_rel.values(), []) if c["relation"] != "ASSOCIATED_WITH"]
    sw = []
    for c in pool:
        if len(sw) >= N_PER_GROUP:
            break
        sw.append(c)
    for i, c in enumerate(sw):
        exp, why = "U", "Direction reversed; no evidence for the reversed relation expected."
        if c["relation"] == "TREATS":
            st = {t for t, _ in udb.semtypes(c["o_cui"])}
            ot = {t for t, _ in udb.semtypes(c["s_cui"])}
            if st & DISEASE_TUIS and ot & DRUG_TUIS:
                exp, why = "I", "Reversed TREATS makes a disease/finding treat a drug (type violation)."
        out.append({"id": f"S{i:02d}", "group": "swapped", "subject": c["object"], "relation": c["relation"],
                    "object": c["subject"], "polarity": "+", "expected": exp, "rationale": why,
                    "source_edge": c["source_edge"], "doc_id": c["doc_id"]})
    ents = [e["name"] for e in b["entities"]]
    rng.shuffle(ents)
    dis, drug = [], []
    for n in ents:
        cui, tier, _ = udb.ground(n)
        if tier != "exact":
            continue
        t = {x for x, _ in udb.semtypes(cui)}
        if t & DISEASE_TUIS and not t & DRUG_TUIS and len(dis) < N_PER_GROUP:
            dis.append(n)
        elif t & DRUG_TUIS and not t & DISEASE_TUIS and len(drug) < N_PER_GROUP:
            drug.append(n)
        if len(dis) >= N_PER_GROUP and len(drug) >= N_PER_GROUP:
            break
    for i, (d, g) in enumerate(zip(dis, drug)):
        out.append({"id": f"V{i:02d}", "group": "type_violation", "subject": d, "relation": "TREATS",
                    "object": g, "polarity": "+", "expected": "I",
                    "rationale": "A disease/finding cannot treat a drug (UMLS SN 'treats' constraint).",
                    "source_edge": None, "doc_id": None})
    for r in out:
        r["label_status"] = "generated"
    p = ROOT / "data" / "stress_set.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(p, len(out), Counter(r["group"] for r in out), Counter(r["expected"] for r in out))


if __name__ == "__main__":
    main()
