import argparse
import os
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def vr_from(d):
    hp = {L: [SimpleNamespace(node_id=e["node_id"]) for e in ev] for L, ev in (d.get("hierarchical_proof") or {}).items()}
    return SimpleNamespace(status=d["status"], state=d["state"], support_sources=d.get("support_sources") or [],
                           source_citations=d.get("source_citations") or [], hierarchical_proof=hp,
                           claim=SimpleNamespace(subject=d["subject"], relation=d["relation"], object=d["object"],
                                                 polarity=d.get("polarity", "+") != "-"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run", default="results/verified")
    ap.add_argument("--out", default="results/answers")
    ap.add_argument("--cut", type=int, default=80)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cut_all", action="store_true", help="truncate answers on every dataset")
    a = ap.parse_args()
    import torch
    import transformers
    from nshagrag.llm import LCStyleLLM, load_generator
    from nshagrag.metrics import compute_all_metrics
    from nshagrag.query_engine import QueryEngine
    from nshagrag.regen import EvidenceWeighter
    from nshagrag.regen_constrained import ConstrainedGeneratorSrc, cut_words
    from nshagrag.store import GraphStore

    src, out = ROOT / a.run, ROOT / a.out
    for arm in ("base", "nli", "nshagrag_novel"):
        if not (out / arm).exists():
            out.mkdir(parents=True, exist_ok=True)
            (out / arm).symlink_to(src / arm)
    od = out / "nshagrag" / a.dataset
    od.mkdir(parents=True, exist_ok=True)
    outp = od / "eval_results.jsonl"
    done = {json.loads(l)["idx"] for l in open(outp)} if outp.exists() else set()
    rows = [json.loads(l) for l in open(src / "nshagrag" / a.dataset / "eval_results.jsonl")]
    rows = [r for r in rows if "error" not in r and r["idx"] not in done][: a.limit or None]
    pipe = load_generator("fp16")
    gen, wt = ConstrainedGeneratorSrc(LCStyleLLM(pipe)), EvidenceWeighter()
    qe = QueryEngine(GraphStore(), llm=None)
    act = {"supported", "contradicted", "novel"}
    with open(outp, "a") as f:
        for r in rows:
            ver = [vr_from(d) for d in r["verification_details"]]
            draft, final, fired, t0 = r["draft_answer"], r["draft_answer"], False, time.time()
            if any(v.status in act for v in ver):
                ev = wt.reweight(qe.retrieve_hierarchical_info(r["question"], k=5), ver)
                t0 = time.time()
                torch.manual_seed(r["seed"]); transformers.set_seed(r["seed"])
                cand = gen.generate(r["question"], ev, ver, draft=draft)
                if len(cand.split()) >= len(draft.split()) // 2:
                    final, fired = cand, True
            uncut = final
            if a.cut and (a.dataset == "bioasq" or a.cut_all):
                final = cut_words(final, a.cut)
            nm = compute_all_metrics(final, r["gold_answer"])
            r.update(final_answer=final, final_answer_uncut=uncut, regen_fired=fired, ns_rouge1=nm["rouge1"],
                     ns_rougeL=nm["rougeL"], ns_f1=nm["f1"], ns_em=nm["exact_match"], regen_version=os.environ.get("REGEN_VERSION", "constrained regeneration"),
                     final_cut_words=a.cut if (a.dataset == "bioasq" or a.cut_all) else None)
            r["timings"]["regeneration"] = time.time() - t0 if fired or any(v.status in act for v in ver) else 0.0
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["idx"], fired, f"{r['hagrag_rouge1']:.3f} -> {nm['rouge1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
