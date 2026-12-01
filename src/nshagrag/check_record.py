from .verifier_nli import TAU_ENTAIL, claim_sentence
from .verifier_source import SourceSentenceVerifier, association_only

ORDER = ("source_sentence", "type", "graph_edge", "umls_relation", "community_text", "lifting")


class SourceSentenceVerifierTraced(SourceSentenceVerifier):
    def _scored(self, texts, subject, relation, obj, negated):
        rel = (relation or "").upper()
        both = [i for i, t in enumerate(texts) if self._both(t, subject, obj)]
        idx = [i for i in both if not association_only(texts[i], rel)]
        st = self._stat()
        if st is not None:
            st["passages"] = st.get("passages", 0) + len(texts)
            st["mention_both"] = st.get("mention_both", 0) + len(both)
            st["association_only"] = st.get("association_only", 0) + len(both) - len(idx)
        if not idx:
            return []
        hyp = claim_sentence(subject, relation, obj, negated)
        ps = self.nli.entail([(texts[i], hyp) for i in idx])
        if rel == "ASSOCIATED_WITH":
            rs = [0.0] * len(idx)
        else:
            rs = self.nli.entail([(texts[i], claim_sentence(obj, relation, subject, negated)) for i in idx])
        out = [(i, p) for i, p, r in zip(idx, ps, rs) if p >= TAU_ENTAIL and p > r]
        if st is not None:
            st["max_p_entail"] = round(max([st.get("max_p_entail", 0.0)] + list(ps)), 4)
            st["entailed"] = st.get("entailed", 0) + len(out)
            st["reverse_direction_stronger"] = st.get("reverse_direction_stronger", 0) + sum(
                p >= TAU_ENTAIL and p <= r for p, r in zip(ps, rs))
        return out

    def _stat(self):
        tr = getattr(self, "_tr", None)
        if tr is None or self._in_lift or self._stage is None:
            return None
        return tr.setdefault(self._stage, {})

    def _source_entailed(self, subject, relation, obj, negated):
        if self._in_lift:
            return super()._source_entailed(subject, relation, obj, negated)
        self._stage = "source_sentence"
        res = super()._source_entailed(subject, relation, obj, negated)
        st = self._tr.setdefault("source_sentence", {})
        st["windows"] = len(self._cur)
        st["confirmed"] = len(res)
        if st.get("entailed") and not res:
            st["rejected_by_llm_confirm"] = st["entailed"]
        return res

    def _neo4j_support(self, claim):
        r = super()._neo4j_support(claim)
        if not self._in_lift and getattr(self, "_tr", None) is not None:
            self._tr["graph_edge"] = {"found": bool(r), "negated_claim": not getattr(claim, "polarity", True)}
        return r

    def _layer_support_evidence(self, claim, evidence):
        if not self._in_lift:
            self._stage = "community_text"
        return super()._layer_support_evidence(claim, evidence)

    def _try_mrhier_lift(self, claim, evidence):
        self._tr["lifting"] = {"attempted": True}
        best = super()._try_mrhier_lift(claim, evidence)
        self._tr["lifting"].update(found=best is not None,
                                  witness=(best or {}).get("witness"), reason=(best or {}).get("reason"))
        return best

    def _verify_one(self, claim, evidence):
        self._tr, self._stage = {}, None
        umls = self.umls
        orig_valid, orig_rel = umls.is_valid_relation, umls.check_relation_in_umls
        neg = not getattr(claim, "polarity", True)

        def valid(*a, **k):
            ok, why = orig_valid(*a, **k)
            self._tr["type"] = {"passed": bool(ok), "detail": why}
            return ok, why

        def rel(*a, **k):
            ok = orig_rel(*a, **k)
            if not self._in_lift:
                self._tr["umls_relation"] = {"found": bool(ok)}
            return ok

        umls.is_valid_relation, umls.check_relation_in_umls = valid, rel
        try:
            vr = super()._verify_one(claim, evidence)
        finally:
            umls.is_valid_relation, umls.check_relation_in_umls = orig_valid, orig_rel
        if neg and "umls_relation" not in self._tr and "type" in self._tr and self._tr["type"]["passed"]:
            self._tr["umls_relation"] = {"found": False, "detail": "not applicable: negated claim"}
        vr.check_record = build_record(self._tr, vr, self.enable_mrhier_lifting)
        self._tr = None
        return vr


def build_record(tr, vr, lifting_enabled):
    from .verifier_nli import state_dhui
    state = state_dhui(vr)
    checks = []
    type_failed = "type" in tr and not tr["type"]["passed"]
    for c in ORDER:
        if c in tr:
            d = dict(tr[c])
            if c == "type":
                outcome = "passed" if d["passed"] else "failed"
            elif c == "lifting":
                outcome = "witness found" if d.get("found") else "no witness"
            elif c in ("source_sentence", "community_text"):
                outcome = "support found" if (d.get("confirmed") if c == "source_sentence" else d.get("entailed")) \
                    else "no support"
            else:
                outcome = "support found" if d.get("found") else "no support"
            if c == "source_sentence" and type_failed:
                d["used"] = False
                d["note"] = "evaluated before the type check; result not used because the type check failed"
            checks.append({"check": c, "evaluated": True, "outcome": outcome, **d})
        else:
            if type_failed and c != "type":
                why = "not evaluated: type check failed"
            elif c == "lifting":
                why = ("not evaluated: claim already supported" if state in "DHN" and lifting_enabled
                       else "not evaluated: source sentence found" if tr.get("source_sentence", {}).get("confirmed")
                       else "not evaluated")
            elif c == "source_sentence":
                why = "not evaluated: relation malformed or no corpus windows"
            else:
                why = "not evaluated"
            checks.append({"check": c, "evaluated": False, "outcome": why})
    srcs = [s.lower() for s in (vr.support_sources or [])]
    if state == "I":
        decisive = "type"
    elif state == "H":
        decisive = "lifting" if tr.get("lifting", {}).get("found") else "inserted_ontology_edge"
    elif state == "D":
        decisive = ("source_sentence" if "source sentence" in srcs else "graph_edge" if "neo4j kg" in srcs
                    else "umls_relation" if "umls mrrel" in srcs else "community_text")
    elif state == "N":
        decisive = "community_text"
    else:
        decisive = "none passed"
    rec = {"state": state, "checks": checks, "decisive": decisive}
    if state == "U":
        part = []
        for c in checks:
            if not c["evaluated"]:
                continue
            if c["check"] in ("source_sentence", "community_text") and c.get("mention_both"):
                p = c.get("max_p_entail")
                s = f"{c['check']}: {c['mention_both']} passage(s) name both entities"
                if c.get("association_only"):
                    s += f", {c['association_only']} state only an association"
                if c.get("reverse_direction_stronger"):
                    s += f", {c['reverse_direction_stronger']} entail the reverse direction more strongly"
                if c.get("rejected_by_llm_confirm"):
                    s += f", {c['rejected_by_llm_confirm']} entailed but rejected by the LLM confirmation"
                elif p is not None:
                    s += f", best entailment p={p} (< {TAU_ENTAIL} needed)" if p < TAU_ENTAIL else f", best entailment p={p}"
                part.append(s)
        rec["why_not_D_or_H"] = part or ["no passage names both entities; no graph edge; no UMLS relation; "
                                         "no lifting witness"]
    return rec
