import json, re
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TXT = ("source_sentence", "community_text", "own_abstract", "pubmed_sentence")
out = {}
for ds in ("pubmedqa_ai", "pubmedqa_o", "bioasq"):
    det = [d for l in open(ROOT / f"results/verified_all_evidence/nshagrag/{ds}/eval_results.jsonl")
           for d in json.loads(l)["verification_details"]]
    c = Counter(); hops = []; ic = []
    for d in det:
        cr = d.get("check_record") or {}; ch = {x["check"]: x for x in cr.get("checks", [])}
        c["claims"] += 1
        c["record_complete"] += all(k in ch for k in ("source_sentence", "type", "graph_edge", "umls_relation",
                                                      "community_text", "lifting")) and bool(cr.get("decisive"))
        t = ch.get("type", {})
        c["type_rule_applied"] += "skipped" not in (t.get("detail") or "") and "no defined constraint" not in (t.get("detail") or "")
        if d["state"] == "D":
            c["D"] += 1; c["D_cited"] += bool(d.get("source_citations")) or cr.get("decisive") in ("graph_edge", "umls_relation")
        if d["state"] == "H":
            c["H"] += 1
            why = (ch.get("lifting") or {}).get("reason") or ""
            c["H_path"] += bool(why)
            h = [int(x) for x in re.findall(r"hop (\d+)", why)]
            if h: hops.append(max(h))
            m = re.search(r"IC=([0-9]+(?:\.[0-9]+)?)", why)
            if m: ic.append(float(m.group(1)))
        if d["state"] in ("U", "I"):
            c[d["state"]] += 1
            st = [x.get("stats", x) for k, x in ch.items() if k in TXT and x.get("evaluated")]
            g = lambda k: sum(int(s.get(k, 0) or 0) for s in st)
            if g("rejected_by_llm_confirm"): stage = "entailed_rejected_by_llm"
            elif g("reverse_direction_stronger") or g("association_only"): stage = "reverse_or_association_only"
            elif g("mention_both"): stage = "named_not_entailed"
            else: stage = "no_passage_names_both"
            c[f"{d['state']}_{stage}"] += 1
    c = dict(c); c["H_max_hops"] = dict(Counter(hops)); c["H_mean_IC"] = round(sum(ic) / len(ic), 3) if ic else None
    out[ds] = c
(ROOT / "results/analysis").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "results/analysis/rq1_profile.json", "w"), indent=1)
print(json.dumps(out, indent=1))
