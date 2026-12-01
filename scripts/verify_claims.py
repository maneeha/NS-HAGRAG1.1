import os
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SRC = ROOT / "results/drafts"
OUT = ROOT / "results/verified"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    from nshagrag.claims import Claim
    from nshagrag.llm import load_generator
    from nshagrag.query_engine import QueryEngine
    from nshagrag.regen import AuditLogger
    from nshagrag.source_index import SourceIndex
    from nshagrag.store import GraphStore
    from nshagrag.umls_db import UMLSDB
    from nshagrag.verifier import SoftTypeView, NSVerifier
    from nshagrag.verifier_nli import NLI, UMLSOntologyTyped, state_dhui
    from nshagrag.verifier_source import SharedConfirmer

    for arm in ("base", "nli", "nshagrag_novel"):
        OUT.mkdir(parents=True, exist_ok=True)
        if not (OUT / arm).exists():
            (OUT / arm).symlink_to((SRC / arm).resolve())
    od = OUT / "nshagrag" / a.dataset
    od.mkdir(parents=True, exist_ok=True)
    store = GraphStore()
    umls = UMLSOntologyTyped(umls_dir=os.environ.get("UMLS_DIR", "data/umls/"), load_mrhier=True,
                             mrhier_sabs=("MSH", "RXNORM", "SNOMEDCT_US"),
                             mrrel_max_rows=2_000_000, mrhier_max_rows=5_000_000)
    pipe = load_generator("fp16")
    ver = NSVerifier(store, SoftTypeView(umls), NLI(), SourceIndex(ROOT / "data/source_index"), UMLSDB(),
                                SharedConfirmer(pipe.model, pipe.tokenizer), src_rule="D", lifting="strict")
    qe, audit = QueryEngine(store, llm=None), AuditLogger()
    moved = Counter()
    with open(od / "eval_results.jsonl", "w") as f:
        for l in open(SRC / "nshagrag" / a.dataset / "eval_results.jsonl"):
            r = json.loads(l)
            if "error" in r:
                f.write(l)
                continue
            old = r["verification_details"]
            cl = [Claim(subject=x["subject"], relation=x["relation"], object=x["object"], polarity=x["polarity"] == "+")
                  for x in old]
            ev = qe.retrieve_hierarchical_info(r["question"], k=5)
            res = ver.verify(cl, ev) if cl else []
            det = audit.build(r["question"], ev, r["draft_answer"], res, r["draft_answer"]).get("verification_details", [])
            assert len(det) == len(res) == len(old)
            for d, vr, o in zip(det, res, old):
                d["polarity"] = "+" if getattr(vr.claim, "polarity", True) else "-"
                d["subject"], d["relation"], d["object"] = vr.claim.subject, vr.claim.relation, vr.claim.object
                d["state"] = state_dhui(vr)
                d["source_citations"] = getattr(vr, "source_citations", [])
                d["lift_witness"] = next((s.split(": ", 1)[1] for s in (vr.support_sources or [])
                                          if s.startswith("Lift witness: ")), None)
                d["check_record"] = vr.check_record
                d["state_before_final"] = o["state"]
                moved[(o["state"], d["state"])] += 1
            r["verification_details"] = det
            r["n_contradicted"] = sum(d["status"] == "contradicted" for d in det)
            r["final_answer"], r["regen_fired"] = r["draft_answer"], False
            r["verifier_version"] = "NS-HAGRAG verifier"
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["idx"], flush=True)
    s = {f"{a_}->{b}": n for (a_, b), n in sorted(moved.items())}
    (od / "final_transitions.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
