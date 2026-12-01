import argparse
import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATASETS = {
    "pubmedqa_ai": os.path.join(os.environ.get("DATASET_DIR", "data/datasets"), "pubmedqa_ai.jsonl"),
    "pubmedqa_o": os.path.join(os.environ.get("DATASET_DIR", "data/datasets"), "pubmedqa_o.jsonl"),
    "bioasq": os.path.join(os.environ.get("DATASET_DIR", "data/datasets"), "bioasq.jsonl"),
}
UMLS_DIR = os.environ.get("UMLS_DIR", "data/umls/")


def git_hash():
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=str(ROOT)).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "src", "scripts"], text=True, cwd=str(ROOT)).strip()
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build_engine(args):
    import transformers
    from nshagrag.claims import ClaimTripletLLM
    from nshagrag.llm import LCStyleLLM, load_generator
    from nshagrag.query_engine import QueryEngine
    from nshagrag.runner import NeuroSymbolicHAGRAGRunner
    from nshagrag.store import GraphStore
    from nshagrag.verifier_base import SymbolicVerifier, UMLSOntology

    t0 = time.time()
    umls = UMLSOntology(umls_dir=UMLS_DIR, load_mrhier=True,
                        mrhier_sabs=("MSH", "RXNORM", "SNOMEDCT_US"),
                        mrrel_max_rows=args.mrrel_max_rows, mrhier_max_rows=5_000_000)
    logging.info(f"UMLS loaded in {time.time()-t0:.0f}s: {len(umls.cui_to_str)} concepts")
    store = GraphStore()
    logging.info(f"Neo4j entities: {store.get_neo4j_entity_count()}")
    pipe = load_generator(args.quant)
    llm = LCStyleLLM(pipe)
    qe = QueryEngine(store, llm, filter_mode="original")
    if args.verifier == "multi":
        from nshagrag.regen import AuditLogger, ConstrainedGenerator, EvidenceWeighter
        from nshagrag.runner import MultiVerifierRunner
        from nshagrag.umls_db import UMLSDB
        from nshagrag.verifier_text import (AuditLoggerV2, ClaimTripletLLMv2, ConstrainedGeneratorV2,
                                          EvidenceWeighterV2, NLIScorer, TripletClaimExtractorV2, TextVerifier)
        base_ver = SymbolicVerifier(store, umls, enable_mrhier_lifting=True)
        udb, nli = UMLSDB(), NLIScorer()
        packs = {
            "text": dict(verifier=TextVerifier(store, udb, nli, mode="text", lifting=args.lifting, base_verifier=base_ver),
                       weighter=EvidenceWeighterV2(), generator=ConstrainedGeneratorV2(llm), audit=AuditLoggerV2(),
                       actionable={"D", "H", "C", "I"}, seed_offset=0),
            "nli_baseline": dict(verifier=TextVerifier(store, udb, nli, mode="nli_baseline"),
                                 weighter=EvidenceWeighterV2(), generator=ConstrainedGeneratorV2(llm),
                                 audit=AuditLoggerV2(), actionable={"D", "C"}, seed_offset=0),
            "base": dict(verifier=base_ver, weighter=EvidenceWeighter(), generator=ConstrainedGenerator(llm),
                       audit=AuditLogger(), actionable={"supported", "contradicted", "novel"}, seed_offset=0),
        }
        runner = MultiVerifierRunner(qe, TripletClaimExtractorV2(ClaimTripletLLMv2(pipe)), packs)
        return runner, umls, store
    if args.verifier in ("nli", "nshagrag"):
        from nshagrag.regen import AuditLogger, ConstrainedGenerator, EvidenceWeighter
        from nshagrag.runner import MultiVerifierRunner
        from nshagrag.verifier_nli import (NLI, ClaimTripletLLMNeg, NLIVerifier,
                                             TripletClaimExtractorNeg, UMLSOntologyTyped, V1View)
        umls = UMLSOntologyTyped(umls_dir=UMLS_DIR, load_mrhier=True,
                                 mrhier_sabs=("MSH", "RXNORM", "SNOMEDCT_US"),
                                 mrrel_max_rows=args.mrrel_max_rows, mrhier_max_rows=5_000_000)
        act = {"supported", "contradicted", "novel"}
        nli = NLI()
        packs = {
            "nli": dict(verifier=NLIVerifier(store, umls, nli, lifting=args.lifting),
                          weighter=EvidenceWeighter(), generator=ConstrainedGenerator(llm), audit=AuditLogger(),
                          actionable=act, seed_offset=0),
            "nli_nomention": dict(verifier=NLIVerifier(store, umls, nli, lifting=args.lifting, require_mention=False),
                                    weighter=EvidenceWeighter(), generator=ConstrainedGenerator(llm), audit=AuditLogger(),
                                    actionable=act, seed_offset=0),
            "base": dict(verifier=SymbolicVerifier(store, V1View(umls), enable_mrhier_lifting=True),
                       weighter=EvidenceWeighter(), generator=ConstrainedGenerator(llm), audit=AuditLogger(),
                       actionable=act, seed_offset=0),
        }
        if args.verifier == "nshagrag":
            from nshagrag.source_index import SourceIndex
            from nshagrag.umls_db import UMLSDB
            from nshagrag.verifier_source import SharedConfirmer, SourceSentenceVerifier
            si, udb, conf = SourceIndex(ROOT / "data/source_index"), UMLSDB(), SharedConfirmer(pipe.model, pipe.tokenizer)
            src = {n: dict(verifier=SourceSentenceVerifier(store, umls, nli, si, udb, conf, src_rule=r, lifting=args.lifting),
                           weighter=EvidenceWeighter(), generator=ConstrainedGenerator(llm), audit=AuditLogger(),
                           actionable=act, seed_offset=0) for n, r in (("nshagrag", "D"), ("nshagrag_novel", "N"))}
            packs = {**src, "nli": packs["nli"], "base": packs["base"]}
        runner = MultiVerifierRunner(qe, TripletClaimExtractorNeg(ClaimTripletLLMNeg(pipe), max_paths_per_answer=8), packs)
        return runner, umls, store
    if args.verifier == "base":
        verifier = SymbolicVerifier(store, umls, enable_mrhier_lifting=True)
        runner = NeuroSymbolicHAGRAGRunner(qe, ClaimTripletLLM(pipe), verifier)
    else:
        from nshagrag.verifier_text import build_v2_runner
        runner = build_v2_runner(args, qe, ClaimTripletLLM(pipe), store, umls)
    return runner, umls, store


def summarise_details(report):
    return report.get("verification_details", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--verifier", default="base", choices=["base", "text", "nli_baseline", "multi", "nli", "nshagrag"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--quant", default="fp16", choices=["fp16", "nf4"])
    ap.add_argument("--seed_base", type=int, default=42)
    ap.add_argument("--mrrel_max_rows", type=int, default=2_000_000,
                    help="base_ver original cap = 2,000,000; 0 = no cap")
    ap.add_argument("--lifting", default="strict", choices=["strict", "relaxed"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mrrel_max_rows == 0:
        args.mrrel_max_rows = None

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "neo4j", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    out = Path(args.out)
    multi = args.verifier in ("multi", "nli", "nshagrag")
    names = {"multi": ["text", "nli_baseline", "base"], "nli": ["nli", "nli_nomention", "base"], "nshagrag": ["nshagrag", "nshagrag_novel", "nli", "base"]}.get(args.verifier, [args.verifier])
    outs = {n: (out.parent / n / out.name if multi else out) for n in names}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    out = outs[names[0]]
    results_file = out / "eval_results.jsonl"
    done = {r["idx"] for r in load_jsonl(results_file)} if results_file.exists() else set()

    import torch
    import transformers
    data = load_jsonl(DATASETS[args.dataset])
    end = len(data) if args.limit is None else min(len(data), args.start + args.limit)
    todo = [i for i in range(args.start, end) if i not in done]

    cfg = {
        "dataset": args.dataset, "dataset_path": DATASETS[args.dataset], "n_questions": len(data),
        "range": [args.start, end], "verifier": args.verifier, "lifting": args.lifting,
        "generator": "meta-llama/Meta-Llama-3.1-8B-Instruct", "quant": args.quant,
        "answer_generation": {"temperature": 0.1, "top_p": 0.95, "do_sample": True,
                              "max_new_tokens": 512, "repetition_penalty": 1.2},
        "claim_extraction": {"do_sample": False, "max_new_tokens": 800, "max_claims": 8},
        "draft_k_per_layer": 3, "verification_k_per_layer": args.k,
        "relevance_filter": "original",
        "embeddings": "all-MiniLM-L6-v2",
        "checkpoints": os.environ.get("HAGRAG_CHECKPOINTS", "data/hagrag"),
        "neo4j": "local copy seeded from neo4j_backup.json",
        "umls": {"release": "2025AB", "dir": UMLS_DIR, "mrrel_max_rows": args.mrrel_max_rows,
                 "mrhier_max_rows": 5_000_000, "mrhier_sabs": ["MSH", "RXNORM", "SNOMEDCT_US"]},
        "seeding": f"torch.manual_seed({args.seed_base}+idx); transformers.set_seed({args.seed_base}+idx) before each question",
        "git_commit": git_hash(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "started": datetime.now(timezone.utc).isoformat(),
    }
    for n, o in outs.items():
        (o / "config.json").write_text(json.dumps({**cfg, "verifier": n, "shared_draft_with": names}, indent=2))
    logging.info(f"{len(todo)} questions to run ({len(done)} already done) -> {out}")
    if not todo:
        for o in outs.values():
            write_report(o)
        return

    runner, umls, store = build_engine(args)
    from nshagrag.metrics import compute_all_metrics

    for i in todo:
        row = data[i]
        q = row.get("question") or row.get("query")
        gt = row.get("answer") or row.get("ground_truth") or ""
        if not q:
            continue
        torch.manual_seed(args.seed_base + i)
        transformers.set_seed(args.seed_base + i)
        q_start = time.time()
        try:
            if multi:
                allres = runner.answer_all(q, k=args.k, seed=args.seed_base + i)
            else:
                allres = {names[0]: runner.answer(q, k=args.k)}
        except Exception as e:
            logging.exception(f"Error on question {i}")
            for n, o in outs.items():
                with open(o / "eval_results.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"idx": i, "question": q, "error": str(e),
                                        "timestamp": datetime.now(timezone.utc).isoformat()}) + "\n")
            continue
        latency = time.time() - q_start
        for vname, res in allres.items():
          try:
              rep = res["conflict_report"]
              summary = rep.get("verification_summary", {})
              vdetails = rep.get("verification_details", [])
              if res.get("verification") is not None and len(res["verification"]) == len(vdetails):
                  from nshagrag.verifier_nli import state_dhui
                  for d, vr in zip(vdetails, res["verification"]):
                      d["polarity"] = "+" if getattr(vr.claim, "polarity", True) else "-"
                      d["subject"], d["relation"], d["object"] = vr.claim.subject, vr.claim.relation, vr.claim.object
                      d["state"] = state_dhui(vr)
                      d["source_citations"] = getattr(vr, "source_citations", [])
                      d["lift_witness"] = next((s.split(": ", 1)[1] for s in (vr.support_sources or [])
                                                if s.startswith("Lift witness: ")), None)
              claims = len(vdetails)
              supported = int(summary.get("supported", summary.get("D", 0)))
              vcs_vals = [float(d.get("proof_stats", {}).get("VCS", 0)) for d in vdetails
                          if isinstance(d.get("proof_stats", {}).get("VCS"), (int, float))]
              msl_vals = [d.get("proof_stats", {}).get("MSL") for d in vdetails
                          if isinstance(d.get("proof_stats", {}).get("MSL"), int)]
              hm = compute_all_metrics(res["draft"], gt)
              nm = compute_all_metrics(res["response"], gt)
              result = {
                  "idx": i, "question": q, "gold_answer": gt,
                  "draft_answer": res["draft"], "final_answer": res["response"],
                  "regen_fired": res["regen_fired"], "n_contradicted": res["n_contradicted"],
                  "hagrag_rouge1": hm["rouge1"], "hagrag_rougeL": hm["rougeL"],
                  "hagrag_f1": hm["f1"], "hagrag_em": hm["exact_match"],
                  "ns_rouge1": nm["rouge1"], "ns_rougeL": nm["rougeL"],
                  "ns_f1": nm["f1"], "ns_em": nm["exact_match"],
                  "claims_extracted": claims, "verification_summary": summary,
                  "validation_rate": (supported / claims * 100) if claims else 0,
                  "avg_VCS": sum(vcs_vals) / len(vcs_vals) if vcs_vals else 0,
                  "avg_MSL": sum(msl_vals) / len(msl_vals) if msl_vals else None,
                  "latency_seconds": latency,
                  "timestamp": datetime.now(timezone.utc).isoformat(),
                  "verifier": vname, "seed": args.seed_base + i,
                  "timings": res["timings"], "verification_details": vdetails,
                  "evidence_ids": {str(l): [it.get("id") for it in items] for l, items in res["evidence"].items()},
              }
          except Exception as e:
            logging.exception(f"Error on question {i} ({vname})")
            result = {"idx": i, "question": q, "error": str(e),
                      "timestamp": datetime.now(timezone.utc).isoformat()}
          with open(outs[vname] / "eval_results.jsonl", "a", encoding="utf-8") as f:
              f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
          logging.info(f"[{vname}] "+f"Q{i}: hag_R1={result.get('hagrag_rouge1', 0):.3f} ns_R1={result.get('ns_rouge1', 0):.3f} "
                     f"regen={result.get('regen_fired')} claims={result.get('claims_extracted')} "
                     f"summary={result.get('verification_summary')} {result.get('latency_seconds', 0):.1f}s")
    for o in outs.values():
        write_report(o)


def write_report(out: Path):
    rows = load_jsonl(out / "eval_results.jsonl")
    by_idx = {}
    for r in rows:
        by_idx[r["idx"]] = r
    rows = [by_idx[k] for k in sorted(by_idx)]
    valid = [r for r in rows if "error" not in r]
    errors = [r for r in rows if "error" in r]
    n = max(len(valid), 1)
    states = {}
    for r in valid:
        for k, v in r.get("verification_summary", {}).items():
            states[k] = states.get(k, 0) + int(v)

    def avg(key):
        return round(sum(r.get(key, 0) for r in valid) / n, 4)

    stats = {
        "total_questions": len(rows), "successful": len(valid), "failed": len(errors),
        "total_claims": sum(r.get("claims_extracted", 0) for r in valid),
        "state_counts": states,
        "avg_validation_rate": sum(r.get("validation_rate", 0) for r in valid) / n,
        "avg_VCS": sum(r.get("avg_VCS", 0) for r in valid) / n,
        "avg_latency": sum(r.get("latency_seconds", 0) for r in valid) / n,
        "n_regen_fired": sum(1 for r in valid if r.get("regen_fired")),
        "regen_rate_pct": sum(1 for r in valid if r.get("regen_fired")) / n * 100,
        "hagrag_avg_rouge1": avg("hagrag_rouge1"), "hagrag_avg_rougeL": avg("hagrag_rougeL"),
        "hagrag_avg_f1": avg("hagrag_f1"), "hagrag_avg_em": avg("hagrag_em"),
        "ns_avg_rouge1": avg("ns_rouge1"), "ns_avg_rougeL": avg("ns_rougeL"),
        "ns_avg_f1": avg("ns_f1"), "ns_avg_em": avg("ns_em"),
        "avg_timings": {k: round(sum(r.get("timings", {}).get(k, 0) for r in valid) / n, 3)
                        for k in (valid[0].get("timings", {}) if valid else {})},
    }
    stats.update({k: v for k, v in states.items()})
    (out / "final_report.json").write_text(json.dumps({"statistics": stats, "errors": errors}, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
