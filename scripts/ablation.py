import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SRC = ROOT / "results/answers/nshagrag"
VARIANTS = ("full", "no_symbolic", "no_lifting", "no_umls", "no_claims")


class NoUMLSView:

    def __init__(self, umls):
        self._u = umls

    def get_cui(self, *a, **k):
        return None

    def is_valid_relation(self, *a, **k):
        return True, "UMLS grounding removed (ablation)"

    def check_relation_in_umls(self, *a, **k):
        return False

    def __getattr__(self, n):
        return getattr(self._u, n)


def build(variant, pipe):
    from nshagrag.source_index import SourceIndex
    from nshagrag.store import GraphStore
    from nshagrag.umls_db import UMLSDB
    from nshagrag.verifier import SoftTypeView, NSVerifier
    from nshagrag.verifier_nli import NLI, UMLSOntologyTyped
    from nshagrag.verifier_source import SharedConfirmer
    store = GraphStore()
    umls = UMLSOntologyTyped(umls_dir=os.environ.get("UMLS_DIR", "data/umls/"), load_mrhier=True,
                             mrhier_sabs=("MSH", "RXNORM", "SNOMEDCT_US"),
                             mrrel_max_rows=2_000_000, mrhier_max_rows=5_000_000)
    view = SoftTypeView(umls) if variant in ("full", "no_lifting") else NoUMLSView(umls)

    class V(NSVerifier):
        def _variants(self, name):
            if variant in ("no_umls", "no_symbolic"):
                if name not in self._var:
                    self._var[name] = self.men.variants(name, None)
                return self._var[name]
            return super()._variants(name)

        def _neo4j_support(self, claim):
            return None if variant == "no_symbolic" else super()._neo4j_support(claim)

        def _layer_support_evidence(self, claim, evidence):
            return ([], False, False) if variant == "no_symbolic" else super()._layer_support_evidence(claim, evidence)

    ver = V(store, view, NLI(), SourceIndex(ROOT / "data/source_index"), UMLSDB(),
            SharedConfirmer(pipe.model, pipe.tokenizer), src_rule="D", lifting="strict")
    if variant in ("no_lifting", "no_umls", "no_symbolic"):
        ver.enable_mrhier_lifting = False
    return store, ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--dataset", default="bioasq")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cut", type=int, default=80)
    a = ap.parse_args()
    import torch
    import transformers
    from nshagrag.claims import Claim
    from nshagrag.llm import LCStyleLLM, load_generator
    from nshagrag.metrics import compute_all_metrics
    from nshagrag.query_engine import QueryEngine
    from nshagrag.regen import EvidenceWeighter
    from nshagrag.regen_constrained import ConstrainedGeneratorSrc, cut_words
    from nshagrag.verifier_nli import state_dhui

    od = ROOT / "results/ablation" / a.variant / a.dataset
    od.mkdir(parents=True, exist_ok=True)
    outp = od / "eval_results.jsonl"
    done = {json.loads(l)["idx"] for l in open(outp)} if outp.exists() else set()
    rows = [json.loads(l) for l in open(SRC / a.dataset / "eval_results.jsonl")]
    rows = [r for r in rows if "error" not in r and r["idx"] not in done][: a.limit or None]
    pipe = load_generator("fp16")
    store, ver = (None, None) if a.variant == "no_claims" else build(a.variant, pipe)
    if store is None:
        from nshagrag.store import GraphStore
        store = GraphStore()
    print("variant", a.variant, "lifting", getattr(ver, "enable_mrhier_lifting", None), flush=True)
    gen, wt, qe = ConstrainedGeneratorSrc(LCStyleLLM(pipe)), EvidenceWeighter(), QueryEngine(store, llm=None)
    act = {"supported", "contradicted", "novel"}
    with open(outp, "a") as f:
        for r in rows:
            ev0 = qe.retrieve_hierarchical_info(r["question"], k=5)
            if a.variant == "no_claims":
                res, fire = [], True
            else:
                cl = [Claim(subject=x["subject"], relation=x["relation"], object=x["object"],
                            polarity=x["polarity"] == "+") for x in r["verification_details"]]
                res = ver.verify(cl, ev0) if cl else []
                for v in res:
                    v.state = state_dhui(v)
                fire = any(v.status in act for v in res)
            draft, final, fired, t0 = r["draft_answer"], r["draft_answer"], False, time.time()
            if fire:
                ev = wt.reweight(ev0, res) if res else ev0
                torch.manual_seed(r["seed"]); transformers.set_seed(r["seed"])
                cand = gen.generate(r["question"], ev, res, draft=draft if res else "")
                if len(cand.split()) >= len(draft.split()) // 2:
                    final, fired = cand, True
            final = cut_words(final, a.cut) if a.cut else final
            m = compute_all_metrics(final, r["gold_answer"])
            out = {"idx": r["idx"], "question": r["question"], "variant": a.variant, "regen_fired": fired,
                   "final_answer": final, "rouge1": m["rouge1"], "rougeL": m["rougeL"], "f1": m["f1"],
                   "reported_ns_rougeL": r["ns_rougeL"], "hagrag_rougeL": r["hagrag_rougeL"],
                   "states": [v.state for v in res], "reported_states": [d["state"] for d in r["verification_details"]],
                   "seconds": round(time.time() - t0, 2)}
            f.write(json.dumps(out) + "\n"); f.flush()
            print(r["idx"], fired, f"{m['rougeL']:.3f} (reported {r['ns_rougeL']:.3f})", flush=True)
    rs = [json.loads(l) for l in open(outp)]
    st = Counter(s for x in rs for s in x["states"])
    summ = {"variant": a.variant, "dataset": a.dataset, "questions": len(rs),
            "rouge1": sum(x["rouge1"] for x in rs) / len(rs), "rougeL": sum(x["rougeL"] for x in rs) / len(rs),
            "f1": sum(x["f1"] for x in rs) / len(rs), "regen_rate": sum(x["regen_fired"] for x in rs) / len(rs),
            "states": dict(st),
            "same_rougeL_as_reported": sum(abs(x["rougeL"] - x["reported_ns_rougeL"]) < 1e-9 for x in rs),
            "same_states_as_reported": sum(x["states"] == x["reported_states"] for x in rs)}
    (od / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
