import argparse
import json
import statistics as S
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SRC = ROOT / "results/answers/nshagrag"
CUT = 80


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/baseline_nli_revise")
    a = ap.parse_args()
    import torch
    import transformers
    from nshagrag.claims import Claim
    from nshagrag.llm import LCStyleLLM, load_generator
    from nshagrag.metrics import compute_all_metrics
    from nshagrag.query_engine import QueryEngine
    from nshagrag.regen import EvidenceWeighter
    from nshagrag.regen_constrained import ConstrainedGeneratorSrc, cut_words
    from nshagrag.store import GraphStore
    from nshagrag.verifier_nli import NLI, TAU_ENTAIL, claim_sentence
    from nshagrag.verifier_nli import NLIVerifier

    def passages(ev):
        out = []
        for layer in sorted(ev, key=lambda x: int(x)):
            for it in ev[layer]:
                txt = NLIVerifier._passage(it.get("content", {}) or {})
                if txt.strip():
                    out.append(txt)
        return out

    od = ROOT / a.out / a.dataset
    od.mkdir(parents=True, exist_ok=True)
    outp = od / "eval_results.jsonl"
    done = {json.loads(l)["idx"] for l in open(outp)} if outp.exists() else set()
    rows = [json.loads(l) for l in open(SRC / a.dataset / "eval_results.jsonl")]
    rows = [r for r in rows if "error" not in r and r["idx"] not in done][: a.limit or None]
    pipe = load_generator("fp16")
    gen, wt, nli = ConstrainedGeneratorSrc(LCStyleLLM(pipe)), EvidenceWeighter(), NLI()
    qe = QueryEngine(GraphStore(), llm=None)
    with open(outp, "a") as f:
        for r in rows:
            t0 = time.time()
            ev = qe.retrieve_hierarchical_info(r["question"], k=5)
            ps = passages(ev)
            ver, states = [], []
            for d in r["verification_details"]:
                pos = d.get("polarity", "+") != "-"
                c = Claim(subject=d["subject"], relation=d["relation"], object=d["object"], polarity=pos)
                hyp = claim_sentence(c.subject, c.relation, c.object, not pos)
                pe = nli.entail([(p, hyp) for p in ps]) if ps else []
                hits = sorted([(p, x) for p, x in zip(ps, pe) if x >= TAU_ENTAIL], key=lambda z: -z[1])
                st = "D" if hits else "U"
                ver.append(SimpleNamespace(status="supported" if hits else "unsupported", state=st, claim=c,
                                           support_sources=["NLI passage"] if hits else [], hierarchical_proof={},
                                           source_citations=[{"id": f"passage:{i}", "text": p} for i, (p, _) in
                                                             enumerate(hits[:3])]))
                states.append({"subject": c.subject, "relation": c.relation, "object": c.object,
                               "polarity": "+" if pos else "-", "state": st,
                               "max_p_entail": max(pe) if pe else None})
            draft, final, fired = r["draft_answer"], r["draft_answer"], False
            if any(v.state == "D" for v in ver):
                torch.manual_seed(r["seed"]); transformers.set_seed(r["seed"])
                cand = gen.generate(r["question"], wt.reweight(ev, ver), ver, draft=draft)
                if len(cand.split()) >= len(draft.split()) // 2:
                    final, fired = cand, True
            cut = cut_words(final, CUT)
            mu, mc = compute_all_metrics(final, r["gold_answer"]), compute_all_metrics(cut, r["gold_answer"])
            f.write(json.dumps({"idx": r["idx"], "question": r["question"], "gold_answer": r["gold_answer"],
                                "seed": r["seed"], "draft_answer": draft, "final_answer_uncut": final,
                                "final_answer_cut80": cut, "regen_fired": fired, "n_passages": len(ps),
                                "claims": states, "hagrag_rouge1": r["hagrag_rouge1"],
                                "hagrag_rougeL": r["hagrag_rougeL"], "hagrag_f1": r["hagrag_f1"],
                                **{f"uncut_{k}": mu[k] for k in ("rouge1", "rougeL", "f1")},
                                **{f"cut80_{k}": mc[k] for k in ("rouge1", "rougeL", "f1")},
                                "seconds": time.time() - t0}) + "\n")
            f.flush()
            print(r["idx"], fired, f"{r['hagrag_rouge1']:.3f} -> {mu['rouge1']:.3f} / cut {mc['rouge1']:.3f}",
                  flush=True)
    res = [json.loads(l) for l in open(outp)]
    summ = {"dataset": a.dataset, "questions": len(res), "regen_rate": S.mean(x["regen_fired"] for x in res),
            "claims_D": sum(c["state"] == "D" for x in res for c in x["claims"]),
            "claims": sum(len(x["claims"]) for x in res),
            **{f"{p}_{k}": S.mean(x[f"{p}_{k}"] for x in res) for p in ("hagrag", "uncut", "cut80")
               for k in ("rouge1", "rougeL", "f1")}}
    json.dump(summ, open(od / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
