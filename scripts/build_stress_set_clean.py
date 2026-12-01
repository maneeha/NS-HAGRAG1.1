import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from nshagrag.umls_db import UMLSDB
from build_stress_set import BACKUP, DISEASE_TUIS, DRUG_TUIS

REPL = {
    "T05": ("Ramipril", "TREATS", "HyperTension", "Ramipril -[TREATS]-> HyperTension", "S04"),
    "T06": ("C-reactive protein", "ASSOCIATED_WITH", "Inflammation", "C-reactive protein -[IS ASSOCIATED WITH]-> Inflammation", None),
    "T09": ("Exercise", "INCREASES", "Insulin Sensitivity", "Insulin Sensitivity -[increased by]-> Exercise", "S07"),
    "T10": ("Hypercholesterolemia", "IS_A", "dyslipidemia", "Hypercholesterolemia -[IS A TYPE OF]-> dyslipidemia", "S08"),
    "T11": ("Antidepressants", "TREATS", "Major Depressive Disorder", "Antidepressants -[TREATS]-> Major Depressive Disorder", "S09"),
    "T14": ("low-fat diet", "DECREASES", "A1C", "A1C -[DECREASED BY]-> low-fat diet", "S11"),
    "T17": ("Pioglitazone", "TREATS", "Diabetes Mellitus Type 2", "Pioglitazone -[treats]-> Diabetes Mellitus Type 2", "S14"),
    "T18": ("Hepatitis C", "ASSOCIATED_WITH", "insulin resistance", "Hepatitis C -[ASSOCIATED WITH]-> insulin resistance", None),
    "T22": ("Heart failure", "IS_A", "Cardiovascular Disease", "Heart failure -[IS_A]-> Cardiovascular Disease", "S18"),
}


def main():
    b = json.load(open(BACKUP, encoding="utf-8"))
    edges = {f"{e['source']} -[{e['type']}]-> {e['target']}": e for e in b["relationships"]}
    def other_edges(a, c, src):
        return [k for k, e in edges.items() if k != src and {e["source"].lower(), e["target"].lower()} == {a.lower(), c.lower()}]
    udb = UMLSDB()
    rows = [json.loads(l) for l in open(ROOT / "data/stress_set.jsonl")]
    by_id = {r["id"]: r for r in rows}
    status = "replacement"
    for tid, (s, rel, o, src, sid) in REPL.items():
        e = edges[src]
        base = {"subject": s, "relation": rel, "object": o, "source_edge": src, "doc_id": e["doc_id"],
                "replaces": f"{by_id[tid]['subject']} {by_id[tid]['relation']} {by_id[tid]['object']}"}
        by_id[tid] = {**base, "id": tid, "group": "true", "polarity": "+", "expected": "D", "label_status": status,
                      "rationale": "Asserted by a corpus KG edge with a compatible label and direction."}
        base["other_edges_same_pair"] = other_edges(s, o, src)
        nid = "N" + tid[1:]
        by_id[nid] = {**base, "id": nid, "group": "negated", "polarity": "-", "expected": "C", "label_status": status,
                      "rationale": "Negation of a relation asserted by a corpus KG edge."}
        if sid:
            exp, why = "U", "Direction reversed; no evidence for the reversed relation expected."
            if rel == "TREATS":
                st = {t for t, _ in udb.semtypes(udb.ground(o)[0])}
                ot = {t for t, _ in udb.semtypes(udb.ground(s)[0])}
                if st & DISEASE_TUIS and ot & DRUG_TUIS:
                    exp, why = "I", "Reversed TREATS makes a disease/finding treat a drug (type violation)."
            by_id[sid] = {"id": sid, "group": "swapped", "subject": o, "relation": rel, "object": s, "polarity": "+",
                          "expected": exp, "rationale": why, "source_edge": src, "doc_id": e["doc_id"],
                          "replaces": f"{by_id[sid]['subject']} {by_id[sid]['relation']} {by_id[sid]['object']}",
                          "label_status": status}
    with open(ROOT / "data/stress_set_clean.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(by_id[r["id"]], ensure_ascii=False) + "\n")
    for r in rows:
        n = by_id[r["id"]]
        if "replaces" in n:
            print(f"{n['id']:4} {n['group']:8} exp={n['expected']}  {n['subject']} {n['relation']} {n['object']}"
                  f"   [was: {n['replaces']}]   edge: {n['source_edge']} ({n['doc_id']})"
                  + (f"  OTHER: {n.get('other_edges_same_pair')}" if n.get('other_edges_same_pair') else ""))


if __name__ == "__main__":
    main()
