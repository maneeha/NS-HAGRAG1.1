import logging
from typing import Dict, List

from .claims import Claim, LayerEvidence
from .verifier_nli import TAU_ENTAIL, NLIVerifier, claim_sentence
from .verifier_text import CONFIRM_TOP, LLMConfirmer, Mentions, _sentences, association_only
from .umls_db import norm, stem_key

SRC_K = 20
MENU = ("CAUSES", "TREATS", "ASSOCIATED_WITH", "INCREASES", "DECREASES", "IS_A")


def malformed(rel: str) -> bool:
    key = (rel or "").upper()
    return sum(x in key for x in MENU) >= 2


class SharedConfirmer(LLMConfirmer):

    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        assert tok.padding_side == "left"
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]
        self.cache = {}


class SourceSentenceVerifier(NLIVerifier):
    def __init__(self, store, umls, nli, source_index, udb, confirmer, src_rule="D", src_k=SRC_K, **kw):
        super().__init__(store, umls, nli, **kw)
        assert src_rule in ("D", "N")
        self.si, self.udb, self.confirmer, self.src_rule, self.src_k = source_index, udb, confirmer, src_rule, src_k
        self.men = Mentions(udb)
        self._var, self._norm, self._wins, self._cur = {}, {}, {}, []
        self._in_lift = False

    def _variants(self, name):
        if name not in self._var:
            self._var[name] = self.men.variants(name, self.udb.ground(name)[0])
        return self._var[name]

    def _both(self, txt, subject, obj):
        if txt not in self._norm:
            n = norm(txt)
            self._norm[txt] = (n, stem_key(n))
        n, s = self._norm[txt]
        return Mentions.hit(n, s, self._variants(subject)) and Mentions.hit(n, s, self._variants(obj))

    def _scored(self, texts, subject, relation, obj, negated):
        rel = (relation or "").upper()
        idx = [i for i, t in enumerate(texts) if self._both(t, subject, obj) and not association_only(t, rel)]
        if not idx:
            return []
        hyp = claim_sentence(subject, relation, obj, negated)
        ps = self.nli.entail([(texts[i], hyp) for i in idx])
        if rel == "ASSOCIATED_WITH":
            rs = [0.0] * len(idx)
        else:
            rs = self.nli.entail([(texts[i], claim_sentence(obj, relation, subject, negated)) for i in idx])
        return [(i, p) for i, p, r in zip(idx, ps, rs) if p >= TAU_ENTAIL and p > r]

    def _entailed_items(self, subject, relation, obj, negated, evidence):
        hyp = claim_sentence(subject, relation, obj, negated)
        out = []
        if malformed(relation):
            return hyp, out
        for layer_key, its in evidence.items():
            try:
                layer = int(layer_key)
            except Exception:
                continue
            for it in its:
                txt = self._passage(it.get("content", {}) or {})
                ss = _sentences(txt)
                wins = ss + [a + " " + b for a, b in zip(ss, ss[1:])]
                hits = self._scored(wins, subject, relation, obj, negated)
                if hits:
                    i, p = max(hits, key=lambda x: x[1])
                    out.append((layer, it, wins[i], p))
        return hyp, out

    def _source_windows(self, claims: List[Claim]):
        dense = self.si.dense([claim_sentence(c.subject, c.relation, c.object, False) for c in claims], self.src_k)
        res = []
        for c, dn in zip(claims, dense):
            ws = []
            for sid in dict.fromkeys(dn + self.si.bm25(f"{c.subject} {c.object}", self.src_k)):
                r = self.si.sents[sid]
                ws.append((f"{r['paper']}:{sid}", r["text"]))
                nx = self.si.next_in_paper.get(sid)
                if nx is not None:
                    ws.append((f"{r['paper']}:{sid}+{nx}", r["text"] + " " + self.si.sents[nx]["text"]))
            res.append(ws)
        return res

    def _source_entailed(self, subject, relation, obj, negated):
        if malformed(relation) or not self._cur:
            return []
        hits = sorted(self._scored([t for _, t in self._cur], subject, relation, obj, negated), key=lambda x: -x[1])[:CONFIRM_TOP]
        if not hits:
            return []
        hyp = claim_sentence(subject, relation, obj, negated)
        ok = [True] * len(hits) if self.confirmer is None else \
            self.confirmer.ask("support", [(self._cur[i][1], hyp) for i, _ in hits])
        return [{"id": self._cur[i][0], "text": self._cur[i][1][:400], "p_entail": round(p, 4)}
                for (i, p), o in zip(hits, ok) if o]

    def verify(self, claims, evidence):
        self._wins = {id(c): w for c, w in zip(claims, self._source_windows(claims))} if claims else {}
        return super().verify(claims, evidence)

    def _verify_one(self, claim, evidence):
        self._cur = self._wins.get(id(claim), [])
        neg = not getattr(claim, "polarity", True)
        src = self._source_entailed(claim.subject, claim.relation, claim.object, neg)
        self._lift_src = []
        lifting, self.enable_mrhier_lifting = self.enable_mrhier_lifting, self.enable_mrhier_lifting and not src
        try:
            vr = super()._verify_one(claim, evidence)
        finally:
            self.enable_mrhier_lifting = lifting
        vr.source_citations = src or self._lift_src
        if src and vr.status != "contradicted":
            n = len({s["id"].split(":")[0] for s in src})
            hier = vr.status == "supported" and any("lifted" in s.lower() for s in vr.support_sources)
            if self.src_rule == "D" and (vr.status != "supported" or hier):
                vr.status = "supported"
                vr.support_sources = [s for s in vr.support_sources if "lifted" not in s.lower()] + ["Source sentence"]
                vr.reason = f"Supported by source sentence {src[0]['id']} ({n} paper(s))"
            elif self.src_rule == "N" and vr.status == "unsupported":
                vr.status = "novel"
                vr.support_sources = list(vr.support_sources) + ["Source sentence"]
                vr.reason = f"Text-supported but missing in KG/UMLS: source sentence {src[0]['id']}"
            else:
                vr.support_sources = list(vr.support_sources) + ["Source sentence"]
        return vr

    def _try_mrhier_lift(self, claim, evidence):
        self._in_lift = True
        self._lift_hits = {}
        try:
            best = super()._try_mrhier_lift(claim, evidence)
        finally:
            self._in_lift = False
        if best is not None:
            for (s, o), h in self._lift_hits.items():
                if f"to {s} (hop" in best["reason"] and f"to {o} (hop" in best["reason"]:
                    self._lift_src = h
        return best

    def _layer_support_evidence(self, claim, evidence):
        out, full, part = super()._layer_support_evidence(claim, evidence)
        if self._in_lift:
            h = self._source_entailed(claim.subject, claim.relation, claim.object, not getattr(claim, "polarity", True))
            if h:
                self._lift_hits[(claim.subject, claim.object)] = h
                full = True
        return out, full, part
