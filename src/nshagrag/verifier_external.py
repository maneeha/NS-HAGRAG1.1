from .verifier import NSVerifier
from .verifier_nli import claim_sentence, state_dhui
from .verifier_source import malformed

PM_K = 20


class NSVerifierPubMed(NSVerifier):
    def __init__(self, *a, pubmed_index=None, **kw):
        super().__init__(*a, **kw)
        self.psi = pubmed_index

    def _pm_windows(self, claims):
        dense = self.psi.dense([claim_sentence(c.subject, c.relation, c.object, False) for c in claims], PM_K)
        res = []
        for c, dn in zip(claims, dense):
            ws = []
            for sid in dict.fromkeys(dn + self.psi.bm25(f"{c.subject} {c.object}", PM_K)):
                r = self.psi.sents[sid]
                ws.append((f"{r['paper']}:{sid}", r["text"]))
                nx = self.psi.next_in_paper.get(sid)
                if nx is not None:
                    ws.append((f"{r['paper']}:{sid}+{nx}", r["text"] + " " + self.psi.sents[nx]["text"]))
            res.append(ws)
        return res

    def verify(self, claims, evidence):
        self._pmw = {id(c): w for c, w in zip(claims, self._pm_windows(claims))} if claims else {}
        return super().verify(claims, evidence)

    def _verify_one(self, claim, evidence):
        vr = super()._verify_one(claim, evidence)
        st = state_dhui(vr)
        rec = {"check": "pubmed_sentence", "evaluated": st in ("U", "I"), "outcome": "not needed"}
        if st in ("U", "I") and not malformed(claim.relation):
            keep, keep_tr = self._cur, getattr(self, "_tr", None)
            self._cur, self._tr = self._pmw.get(id(claim), []), {}
            try:
                hits = self._source_entailed(claim.subject, claim.relation, claim.object,
                                             not getattr(claim, "polarity", True))
                rec["stats"] = self._tr.get("source_sentence", {})
            finally:
                self._cur, self._tr = keep, keep_tr
            rec.update(outcome="support" if hits else "no support", windows=len(self._pmw.get(id(claim), [])))
            if hits:
                for h in hits:
                    h["source"] = "pubmed"
                before = vr.reason
                vr.status = "supported"
                vr.support_sources = ["PubMed abstract"]
                vr.source_citations = hits
                vr.reason = f"Supported by PubMed abstract sentence {hits[0]['id']}" + (
                    f" [type rule failed but evidence supports the claim: {before}]" if st == "I" else "")
                if hasattr(vr, "check_record"):
                    vr.check_record["decisive"] = "pubmed_sentence"
                    vr.check_record["state"] = "D"
                    if st == "I":
                        vr.check_record["type_rule_failed"] = before
        if hasattr(vr, "check_record"):
            vr.check_record.setdefault("checks", []).append(rec)
        return vr


class NSVerifierOwnText(NSVerifier):

    def set_context(self, text):
        from .verifier_text import _sentences
        ss = _sentences(text or "")
        self._own = [(f"own:{i}", s) for i, s in enumerate(ss)] + \
                    [(f"own:{i}+{i + 1}", a + " " + b) for i, (a, b) in enumerate(zip(ss, ss[1:]))]

    def _verify_one(self, claim, evidence):
        vr = super()._verify_one(claim, evidence)
        st = state_dhui(vr)
        rec = {"check": "own_abstract", "evaluated": st in ("U", "I"), "outcome": "not needed"}
        if st in ("U", "I") and not malformed(claim.relation):
            keep, keep_tr = self._cur, getattr(self, "_tr", None)
            self._cur, self._tr = getattr(self, "_own", []), {}
            try:
                hits = self._source_entailed(claim.subject, claim.relation, claim.object,
                                             not getattr(claim, "polarity", True))
                rec["stats"] = self._tr.get("source_sentence", {})
            finally:
                self._cur, self._tr = keep, keep_tr
            rec.update(outcome="support" if hits else "no support", windows=len(getattr(self, "_own", [])))
            if hits:
                for h in hits:
                    h["source"] = "own_abstract"
                before = vr.reason
                vr.status, vr.support_sources, vr.source_citations = "supported", ["Own abstract"], hits
                vr.reason = f"Supported by the question's own source text, sentence {hits[0]['id']}"
                if hasattr(vr, "check_record"):
                    vr.check_record["decisive"], vr.check_record["state"] = "own_abstract", "D"
                    if st == "I":
                        vr.check_record["type_rule_failed"] = before
        if hasattr(vr, "check_record"):
            vr.check_record.setdefault("checks", []).append(rec)
        return vr


class NSVerifierAllEvidence(NSVerifierPubMed, NSVerifierOwnText):
    pass
