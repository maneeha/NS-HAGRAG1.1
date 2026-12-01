import logging
import time
from typing import Any, Dict

from .claims import TripletClaimExtractor
from .regen import AuditLogger, ConstrainedGenerator, EvidenceWeighter


class NeuroSymbolicHAGRAGRunner:
    def __init__(self, query_engine, claim_llm, verifier, generator=None, weighter=None,
                 actionable=("supported", "contradicted", "novel")):
        self.query_engine = query_engine
        self.claim_extractor = TripletClaimExtractor(claim_llm, max_paths_per_answer=8)
        self.verifier = verifier
        self.weighter = weighter or EvidenceWeighter()
        self.audit_logger = AuditLogger()
        self.constrained_g = generator or ConstrainedGenerator(query_engine.llm)
        self.actionable = set(actionable)

    def answer(self, query: str, k: int = 5) -> Dict[str, Any]:
        t = {}
        t0 = time.time()
        evidence = self.query_engine.retrieve_hierarchical_info(query, k=k)
        t["verification_retrieval"] = time.time() - t0

        t0 = time.time()
        result = self.query_engine.query(query)
        draft = result["response"]
        t["draft"] = time.time() - t0

        t0 = time.time()
        claims = self.claim_extractor.extract(draft)
        t["claim_extraction"] = time.time() - t0

        t0 = time.time()
        verification = self.verifier.verify(claims, evidence)
        t["verification"] = time.time() - t0

        t0 = time.time()
        evidence_reweighted = self.weighter.reweight(evidence, verification)
        t["reweighting"] = time.time() - t0

        t0 = time.time()
        regen_fired = False
        n_contradicted = sum(1 for v in verification if v.status in ("contradicted", "C"))
        final_answer = draft
        if any(v.status in self.actionable for v in verification):
            try:
                candidate = self.constrained_g.generate(query, evidence_reweighted, verification)
                if len(candidate.split()) >= len(draft.split()) // 2:
                    final_answer = candidate
                    regen_fired = True
                else:
                    logging.warning("Regenerated answer too short; keeping draft")
            except Exception as e:
                logging.warning(f"ConstrainedGenerator failed ({e}); keeping draft")
        t["regeneration"] = time.time() - t0

        t0 = time.time()
        audit = self.audit_logger.build(query=query, evidence=evidence, draft=draft,
                                        verification=verification, final_answer=final_answer)
        audit["regen_fired"] = regen_fired
        audit["n_contradicted"] = n_contradicted
        t["audit"] = time.time() - t0

        return {"response": final_answer, "draft": draft, "regen_fired": regen_fired,
                "n_contradicted": n_contradicted, "conflict_report": audit,
                "verification": verification, "evidence": evidence, "timings": t}


class MultiVerifierRunner:

    def __init__(self, query_engine, claim_extractor, packs):
        self.qe = query_engine
        self.claim_extractor = claim_extractor
        self.packs = packs

    def answer_all(self, query: str, k: int, seed: int):
        import torch
        import transformers
        shared = {}
        t0 = time.time()
        evidence = self.qe.retrieve_hierarchical_info(query, k=k)
        shared["verification_retrieval"] = time.time() - t0
        t0 = time.time()
        draft = self.qe.query(query)["response"]
        shared["draft"] = time.time() - t0
        t0 = time.time()
        claims = self.claim_extractor.extract(draft)
        shared["claim_extraction"] = time.time() - t0
        out = {}
        for name, p in self.packs.items():
            t = dict(shared)
            t0 = time.time()
            ver = p["verifier"].verify(claims, evidence)
            t["verification"] = time.time() - t0
            t0 = time.time()
            ev_rw = p["weighter"].reweight(evidence, ver)
            t["reweighting"] = time.time() - t0
            t0 = time.time()
            torch.manual_seed(seed + p["seed_offset"])
            transformers.set_seed(seed + p["seed_offset"])
            final, fired = draft, False
            if any(v.status in p["actionable"] for v in ver):
                try:
                    cand = p["generator"].generate(query, ev_rw, ver)
                    if len(cand.split()) >= len(draft.split()) // 2:
                        final, fired = cand, True
                except Exception as e:
                    logging.warning(f"[{name}] generator failed ({e}); keeping draft")
            t["regeneration"] = time.time() - t0
            t0 = time.time()
            audit = p["audit"].build(query=query, evidence=evidence, draft=draft, verification=ver, final_answer=final)
            t["audit"] = time.time() - t0
            out[name] = {"response": final, "draft": draft, "regen_fired": fired,
                         "n_contradicted": sum(1 for v in ver if v.status in ("contradicted", "C")),
                         "conflict_report": audit, "evidence": evidence, "timings": t, "verification": ver}
        return out
