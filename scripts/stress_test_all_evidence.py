import os
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from stress_test import ARMS, GROUPS, correct

OLD, OUT = ROOT / "results/stress", ROOT / "results/stress_all_evidence"


def main():
    from nshagrag.claims import Claim
    from nshagrag.llm import load_generator
    from nshagrag.query_engine import QueryEngine
    from nshagrag.source_index import SourceIndex
    from nshagrag.store import GraphStore
    from nshagrag.umls_db import UMLSDB
    from nshagrag.verifier_external import NSVerifierAllEvidence
    from nshagrag.verifier import SoftTypeView
    from nshagrag.verifier_nli import NLI, UMLSOntologyTyped, state_dhui
    from nshagrag.verifier_source import SharedConfirmer
    from nshagrag.verifier_text import claim_sentence as text_query_sentence
    OUT.mkdir(parents=True, exist_ok=True)
    store = GraphStore()
    umls = UMLSOntologyTyped(umls_dir=os.environ.get("UMLS_DIR", "data/umls/"), load_mrhier=True, mrhier_sabs=("MSH", "RXNORM", "SNOMEDCT_US"),
                             mrrel_max_rows=2_000_000, mrhier_max_rows=5_000_000)
    pipe = load_generator("fp16")
    v = NSVerifierAllEvidence(store, SoftTypeView(umls), NLI(), SourceIndex(ROOT / "data/source_index"), UMLSDB(),
                               SharedConfirmer(pipe.model, pipe.tokenizer), src_rule="D", lifting="strict",
                               pubmed_index=SourceIndex(ROOT / "data/pubmed_index"))
    qe = QueryEngine(store, llm=None)
    res = []
    for r in (json.loads(l) for l in open(OLD / "predictions.jsonl")):
        ev = qe.retrieve_hierarchical_info(text_query_sentence(r["subject"], r["relation"], r["object"], True), k=5)
        c = Claim(subject=r["subject"], relation=r["relation"], object=r["object"], polarity=r["polarity"] != "-")
        v.set_context("")
        vr = v.verify([c], ev)[0]
        r["pred_nshagrag_pubmed"], r["nshagrag_pubmed_reason"] = state_dhui(vr), vr.reason
        r["nshagrag_pubmed_citations"] = getattr(vr, "source_citations", [])
        res.append(r)
        print(r["id"], r["group"], r["pred_nshagrag"], "->", r["pred_nshagrag_pubmed"], flush=True)
    with open(OUT / "predictions.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
    summ, lines = {"n": len(res)}, ["| Verifier | " + " | ".join(g for _, g in GROUPS) + " | Overall acc. | Precision of D | D predicted |"]
    for arm in list(ARMS) + ["nshagrag_pubmed"]:
        k = f"pred_{arm}"
        per = {name: {"n": len(rs), "correct": sum(correct(g, x[k], x["expected"]) for x in rs),
                      "pred_counts": dict(Counter(x[k] for x in rs))}
               for g, name in GROUPS for rs in [[x for x in res if x["group"] == g]]}
        n_ok = sum(p["correct"] for p in per.values())
        d = [x for x in res if x[k] == "D"]
        prec = sum(x["group"] == "true" for x in d) / len(d) if d else None
        summ[arm] = {"per_group": per, "accuracy": round(n_ok / len(res), 3),
                     "precision_D": round(prec, 3) if prec is not None else None, "n_pred_D": len(d)}
        lines.append(f"| {arm} | " + " | ".join(f"{p['correct']}/{p['n']}" for p in per.values()) + f" | {n_ok/len(res):.2f} | "
                     + (f"{prec:.2f}" if prec is not None else "n/a") + f" | {len(d)} |")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2))
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
