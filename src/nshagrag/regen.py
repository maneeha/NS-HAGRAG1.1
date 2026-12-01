import logging
from typing import Dict, List, Any
from collections import defaultdict

class EvidenceWeighter:

    def reweight(self, evidence: Dict, verification: List["VerificationResult"]) -> Dict:
        node_boost = defaultdict(float)

        for vr in verification:
            if not vr.hierarchical_proof:
                continue

            if vr.status in ("supported", "novel"):
                delta = 0.6
            elif vr.status == "contradicted":
                delta = -0.6
            else:
                delta = 0.0

            if delta == 0.0:
                continue

            for layer, ev_list in vr.hierarchical_proof.items():
                for ev in ev_list:
                    node_boost[(int(layer), str(ev.node_id))] += delta

        reweighted = {}

        for layer_key, items in evidence.items():
            try:
                layer = int(layer_key)
            except Exception:
                layer = layer_key

            scored = []
            for it in items:
                node_id = str(it.get("id", it.get("node_id", "unknown")))
                base = 1.0
                base += node_boost.get((layer if isinstance(layer, int) else int(layer), node_id), 0.0)
                scored.append((base, it))

            scored.sort(key=lambda x: x[0], reverse=True)
            reweighted[layer_key] = [it for _, it in scored]

        logging.info(f"Reweighted evidence using proof nodes across {len(reweighted)} layers")
        return reweighted


import json
from typing import Dict, Any, List


class ConstrainedGenerator:

    def __init__(self, llm):
        self.llm = llm
    
    
    def generate(self, query: str, evidence: Dict,
                 verification: List["VerificationResult"]) -> str:
        prompt_text = self._build_prompt(query, evidence, verification)
        template = (
            "You answer using evidence and follow constraints."
            "\n\n{full_prompt}\n\nAnswer:"
        )
        return self.llm.text(template.format(full_prompt=prompt_text)).strip()


    
    def _build_prompt(self, query: str, evidence: Dict,
                      verification: List["VerificationResult"]) -> str:
        ev = self._format_evidence(evidence)

        direct_supported = []
        lifted_supported = []
        novel_claims     = []
        unsupported      = []
        contradicted     = []

        for v in verification:
            if v.status == "contradicted":
                contradicted.append(v.claim)
            elif v.status == "unsupported":
                unsupported.append(v.claim)
            elif v.status == "novel":
                novel_claims.append(v.claim)
            elif v.status == "supported":
                sources = v.support_sources or []
                is_lifted = any(
                    "mrhier" in s.lower() or "lifted" in s.lower()
                    for s in sources
                )
                if is_lifted:
                    lifted_supported.append(v.claim)
                else:
                    direct_supported.append(v.claim)

        lines = [f"Question: {query}", f"\nEvidence:\n{ev}"]

        if direct_supported:
            lines.append("\nDIRECTLY VERIFIED  state these confidently as facts:")
            for c in direct_supported[:4]:
                lines.append(f" - {c.subject} {c.relation} {c.object}")

        if lifted_supported:
            lines.append(
                "\nHIERARCHICALLY SUPPORTED  evidence exists for a broader "
                "related concept, NOT this specific claim. Use cautious phrases "
                "like 'evidence suggests', 'research in this area indicates', "
                "'in the broader context of'. Do NOT state as direct fact:"
            )
            for c in lifted_supported[:3]:
                lines.append(f" - {c.subject} {c.relation} {c.object}")

        if novel_claims:
            lines.append(
                "\nNOVEL  not found in knowledge base. "
                "State cautiously or omit:"
            )
            for c in novel_claims[:3]:
                lines.append(f" - {c.subject} {c.relation} {c.object}")

        if unsupported:
            lines.append("\nUNSUPPORTED  do not assert as fact:")
            for c in unsupported[:2]:
                lines.append(f" - {c.subject} {c.relation} {c.object}")

        if contradicted:
            lines.append(
                "\nCONTRADICTED  do NOT include these in your answer. "
                "They are explicitly falsified by the knowledge base:"
            )
            for c in contradicted[:3]:
                lines.append(f" - {c.subject} {c.relation} {c.object}")

        lines.append(
            "\nWrite a concise biomedical answer. "
            "Use confident language for DIRECTLY VERIFIED claims. "
            "Use hedging language for HIERARCHICALLY SUPPORTED claims. "
            "Exclude CONTRADICTED claims entirely."
        )
        return "\n".join(lines)

    def _format_evidence(self, evidence: Dict, max_items: int = 5) -> str:
        out = []
        for layer, items in evidence.items():
            out.append(f"\nLayer {layer}:")
            for it in items[:max_items]:
                content = it.get("content", "")
                out.append(" - " + str(content)[:200])
        return "\n".join(out)


class AuditLogger:

    def build(self, query: str, evidence: Dict, draft: str,
              verification: List["VerificationResult"], final_answer: str) -> Dict[str, Any]:

        def proof_stats(vr: "VerificationResult") -> Dict[str, Any]:
            layers = []
            if vr.hierarchical_proof:
                for k, v in vr.hierarchical_proof.items():
                    if v:
                        try:
                            layers.append(int(k))
                        except (ValueError, TypeError):
                            pass
            
            layers = sorted(layers)
            
            vcs = len(layers) / 4.0 if layers else 0.0
            
            msl = min(layers) if layers else None
            
            return {
                "layers_supported": layers, 
                "VCS": round(vcs, 3),
                "MSL": msl
            }

        summary = {"supported": 0, "novel": 0, "unsupported": 0, "contradicted": 0}
        details = []

        for vr in verification:
            status = vr.status if vr.status in summary else "unsupported"
            summary[status] = summary.get(status, 0) + 1
            
            stats = proof_stats(vr)

            detail_entry = {
                "claim": f"{vr.claim.subject} {vr.claim.relation} {vr.claim.object}",
                "status": vr.status,
                "reason": vr.reason,
                "support_score": round(vr.support_score, 3) if vr.support_score else 0.0,
                "support_sources": vr.support_sources or [],
                "proof_stats": stats,
                "hierarchical_proof": {}
            }
            
            if vr.hierarchical_proof:
                for layer, evs in vr.hierarchical_proof.items():
                    layer_key = str(layer)
                    detail_entry["hierarchical_proof"][layer_key] = []
                    
                    if evs:
                        for ev in evs:
                            detail_entry["hierarchical_proof"][layer_key].append({
                                "node_id": getattr(ev, 'node_id', 'unknown'),
                                "node_type": getattr(ev, 'node_type', 'unknown'),
                                "snippet": getattr(ev, 'snippet', '')[:200],
                                "score": round(getattr(ev, 'score', 0.0), 3),
                                "meta": getattr(ev, 'meta', {})
                            })

            details.append(detail_entry)

        return {
            "query": query,
            "retrieval": {
                "layers_used": list(evidence.keys()),
                "total_items": sum(len(v) for v in evidence.values()),
                "sample_evidence": {
                    k: [str(i)[:120] + "..." for i in v[:2]] 
                    for k, v in evidence.items()
                }
            },
            "draft_answer": draft,
            "claims_extracted": len(verification),
            "verification_summary": summary,
            "verification_details": details,
            "final_answer": final_answer,
        }


