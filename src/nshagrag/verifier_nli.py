import json
import logging
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .claims import Claim, ClaimTripletLLM, LayerEvidence, TripletClaimExtractor, normalize_relation
from .verifier_base import SymbolicVerifier, UMLSOntology

NLI_MODEL = "pritamdeka/PubMedBERT-MNLI-MedNLI"
NLI_ID2LABEL = {0: "contradiction", 1: "entailment", 2: "neutral"}
TAU_ENTAIL = 0.5
PLACEHOLDERS = {"no description", "no summary"}


def mentions(text: str, name: str) -> bool:
    words = (name or "").lower().split()
    if not words:
        return False
    return re.search(r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)", text.lower()) is not None


class ClaimTripletLLMNeg(ClaimTripletLLM):

    def __init__(self, llm_pipeline):
        def patched(prompt, **kw):
            old = ('"relation":"CAUSES|TREATS|ASSOCIATED_WITH|INCREASES|DECREASES|IS_A",')
            assert old in prompt, "original extraction prompt changed"
            prompt = prompt.replace(old, old + ' "negated":false,')
            return llm_pipeline(prompt, **kw)
        super().__init__(patched)

    def parse_response(self, response_str: str):
        entities, rels = super().parse_response(response_str)
        flags = []
        try:
            clean = re.sub(r"<\|.*?\|>", "", response_str or "", flags=re.DOTALL)
            clean = re.sub(r"```(?:json)?", "", clean, flags=re.I).replace("```", "").strip()
            m = re.search(r"BEGIN_JSON(.*?)END_JSON", clean, flags=re.DOTALL)
            if m:
                js = m.group(1).strip()
            else:
                a, b = clean.find("{"), clean.rfind("}")
                js = clean[a:b + 1] if (a != -1 and b > a) else ""
            data = json.loads(js) if js else {}
            for r in data.get("relationships", []) if isinstance(data, dict) else []:
                if all(k in r for k in ["source_entity", "target_entity", "relation"]):
                    v = r.get("negated", False)
                    flags.append(v is True or str(v).strip().lower() == "true")
        except Exception:
            flags = []
        out = []
        for i, r in enumerate(rels):
            attrs = dict(r[4]) if len(r) == 5 and isinstance(r[4], dict) else {}
            attrs["negated"] = flags[i] if i < len(flags) else False
            out.append((r[0], r[1], r[2], r[3] if len(r) == 5 else "", attrs))
        return entities, out


class TripletClaimExtractorNeg(TripletClaimExtractor):

    def extract(self, text, meta=None):
        meta = meta or {}
        cleaned = self._clean_text(text)
        _, relationships = self.triplet_extractor.extract_claim_triplets(cleaned, max_claims=self.max_paths_per_answer)
        claims = []
        for (src, tgt, rel, rel_desc, rel_attrs) in relationships:
            subj, obj = str(src).strip(), str(tgt).strip()
            if self._bad_entity(subj) or self._bad_entity(obj):
                continue
            neg = bool(rel_attrs.get("negated")) if isinstance(rel_attrs, dict) else False
            claims.append(Claim(subject=subj, relation=normalize_relation(str(rel)), object=obj, polarity=not neg,
                                qualifier=(rel_attrs.get("context") if isinstance(rel_attrs, dict) else None),
                                source_text=(rel_desc or ""), doc_id=meta.get("doc_id"),
                                chunk_id=meta.get("chunk_id"), sentence_idx=None))
        logging.info(f"Extracted {len(claims)} claims ({sum(not c.polarity for c in claims)} negated)")
        return claims


class NLI:
    def __init__(self, model_id: str = NLI_MODEL, device: Optional[str] = None):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, id2label=NLI_ID2LABEL, label2id={v: k for k, v in NLI_ID2LABEL.items()})
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.ie = 1
        self.cache: Dict[Tuple[str, str], float] = {}
        self.n_calls = 0

    def visible(self, premise: str, hypothesis: str) -> str:
        enc = self.tok(premise, hypothesis, truncation="only_first", max_length=512, return_offsets_mapping=True)
        ends = [e for (s, e), q in zip(enc["offset_mapping"], enc.sequence_ids()) if q == 0]
        return premise[:max(ends)] if ends else ""

    @torch.no_grad()
    def entail(self, pairs: List[Tuple[str, str]], bs: int = 32) -> List[float]:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        for i in range(0, len(todo), bs):
            b = todo[i:i + bs]
            enc = self.tok([p for p, _ in b], [h for _, h in b], truncation="only_first", max_length=512,
                           padding=True, return_tensors="pt").to(self.device)
            pr = torch.softmax(self.model(**enc).logits.float(), -1)[:, self.ie].cpu().tolist()
            for k, v in zip(b, pr):
                self.cache[k] = v
            self.n_calls += len(b)
        return [self.cache[p] for p in pairs]


_VERB = {
    "CAUSES": ("causes", "does not cause"),
    "TREATS": ("treats", "does not treat"),
    "ASSOCIATED_WITH": ("is associated with", "is not associated with"),
    "INCREASES": ("increases", "does not increase"),
    "DECREASES": ("decreases", "does not decrease"),
    "IS_A": ("is a", "is not a"),
    "PREVENTS": ("prevents", "does not prevent"),
}


def _verb(relation: str, negated: bool) -> str:
    r = (relation or "").upper()
    if r in _VERB:
        return _VERB[r][1 if negated else 0]
    words = r.lower().replace("_", " ").split() or ["is related to"]
    if not negated:
        return " ".join(words)
    w0 = words[0]
    if w0 in ("is", "are", "was", "were", "can", "may", "will"):
        return " ".join([w0, "not"] + words[1:])
    if w0 in ("has", "have"):
        return " ".join(["does not have"] + words[1:])
    base = w0[:-1] if (w0.endswith("s") and not w0.endswith("ss")) else w0
    return " ".join(["does not", base] + words[1:])


def claim_sentence(subject: str, relation: str, obj: str, negated: bool = False) -> str:
    return f"{subject} {_verb(relation, negated)} {obj}."


class UMLSOntologyTyped(UMLSOntology):

    def _load_inherited_constraints(self):
        name2tui = {}
        with open(os.path.join(self.umls_dir, "MRSTY.RRF"), encoding="utf-8") as f:
            for line in f:
                p = line.split("|")
                name2tui[p[3]] = p[1]
        self.sty2tui = name2tui
        e1 = defaultdict(set)
        with open(os.path.join(self.umls_dir, "SRSTRE1")) as f:
            for line in f:
                a, r, b = line.strip().split("|")[:3]
                e1[r].add((a, b))
        defined = defaultdict(set)
        with open(os.path.join(self.umls_dir, "SRSTR")) as f:
            for line in f:
                a, r, b, ls = line.strip().split("|")[:4]
                if ls == "D" and r != "isa" and a in name2tui and b in name2tui:
                    defined[r.lower()].add((name2tui[a], name2tui[b]))
        self.inherited = {}
        for rel, pairs in defined.items():
            cands = sorted((len(s), ru) for ru, s in e1.items() if pairs <= s)
            if cands:
                self.inherited[rel] = e1[cands[0][1]]
        logging.info(f"SRSTRE1 constraints for relations: {sorted(self.inherited)}")

    def is_valid_relation(self, subject: str, relation: str, object_name: str) -> Tuple[bool, str]:
        if not hasattr(self, "inherited"):
            self._load_inherited_constraints()
        subject_types = self.get_semantic_type(subject)
        object_types = self.get_semantic_type(object_name)
        if "Unknown" in subject_types or "Unknown" in object_types:
            return True, "Entity not in UMLS (permissive)"
        rel = relation.strip().lower()
        allowed = self.inherited.get(rel)
        if allowed is None:
            return True, f"Relation '{rel}' has no defined constraint (permissive)"
        for st in subject_types:
            for ot in object_types:
                if (self.sty2tui.get(st), self.sty2tui.get(ot)) in allowed:
                    return True, f"Valid: {st} --[{rel}]--> {ot}"
        return False, f"Type violation: {subject_types} --[{rel}]--> {object_types}"


class NLIVerifier(SymbolicVerifier):
    def __init__(self, graph_store, umls: UMLSOntology, nli: NLI, lifting: str = "strict",
                 lifted_edges_hierarchical_only: bool = False, require_mention: bool = True, **kw):
        super().__init__(graph_store, umls, **kw)
        self.nli = nli
        self.lifting = lifting
        self.lifted_edges_hierarchical_only = lifted_edges_hierarchical_only
        self.n_lift_calls = 0
        self.require_mention = require_mention

    def _neo4j_support(self, claim):
        if not getattr(claim, "polarity", True):
            return None
        if not self.lifted_edges_hierarchical_only:
            return super()._neo4j_support(claim)
        try:
            with self.graph_store.session() as session:
                rec = session.run("""
                MATCH (s:Entity {name: $subject})-[r:RELATION]->(o:Entity {name: $object})
                WHERE r.type = $relation AND coalesce(r.provenance, 'corpus') <> 'ontology_lifted'
                RETURN r.description as desc, r.doc_id as doc_id LIMIT 1""",
                    subject=claim.subject, object=claim.object, relation=str(claim.relation).upper()).single()
                if rec:
                    return f"{rec.get('desc', '')} (doc_id={rec.get('doc_id', '')})"
        except Exception as e:
            logging.debug(f"Neo4j check failed: {e}")
        return None

    def _lifted_edge(self, claim) -> Optional[Dict[str, Any]]:
        if not self.lifted_edges_hierarchical_only or not getattr(claim, "polarity", True):
            return None
        with self.graph_store.session() as session:
            rec = session.run("""
            MATCH (s:Entity {name: $subject})-[r:RELATION]->(o:Entity {name: $object})
            WHERE r.type = $relation AND r.provenance = 'ontology_lifted'
            RETURN r.round AS round, r.witness_type AS wt LIMIT 1""",
                subject=claim.subject, object=claim.object, relation=str(claim.relation).upper()).single()
            return dict(rec) if rec else None

    def _verify_one(self, claim, evidence):
        neg = not getattr(claim, "polarity", True)
        if neg:
            orig = self.umls.check_relation_in_umls
            self.umls.check_relation_in_umls = lambda *a, **k: False
            try:
                vr = super()._verify_one(claim, evidence)
            finally:
                self.umls.check_relation_in_umls = orig
        else:
            vr = super()._verify_one(claim, evidence)
        if vr.status == "unsupported" and self.lifted_edges_hierarchical_only:
            le = self._lifted_edge(claim)
            if le is not None:
                vr.status = "supported"
                vr.support_sources = list(vr.support_sources) + ["Ontology-lifted KG edge (lifted)"]
                vr.reason = f"Supported only by an inserted ontology_lifted edge (round {le.get('round')})"
        return vr

    @staticmethod
    def _passage(content) -> str:
        if isinstance(content, dict):
            txt = content.get("description") or content.get("summary") or content.get("name") or ""
        else:
            txt = str(content or "")
        return "" if txt.strip().lower().rstrip(".") in PLACEHOLDERS else txt

    def _names_both(self, txt, hyp, subject, obj) -> bool:
        if not (mentions(txt, subject) and mentions(txt, obj)):
            return False
        vis = self.nli.visible(txt, hyp) if hasattr(self.nli, "visible") else txt
        return mentions(vis, subject) and mentions(vis, obj)

    def _entailed_items(self, subject, relation, obj, negated, evidence):
        hyp = claim_sentence(subject, relation, obj, negated)
        items = []
        for layer_key, its in evidence.items():
            try:
                layer = int(layer_key)
            except Exception:
                continue
            for it in its:
                txt = self._passage(it.get("content", {}) or {})
                if not txt.strip():
                    continue
                if self.require_mention and not self._names_both(txt, hyp, subject, obj):
                    continue
                items.append((layer, it, txt))
        if not items:
            return hyp, []
        ps = self.nli.entail([(txt, hyp) for _, _, txt in items])
        return hyp, [(layer, it, txt, p) for (layer, it, txt), p in zip(items, ps)]

    def _layer_support_evidence(self, claim, evidence):
        out: List[LayerEvidence] = []
        subj = (claim.subject or "").lower()
        obj = (claim.object or "").lower()
        if not subj or not obj:
            return out, False, False
        neg = not getattr(claim, "polarity", True)
        hyp, scored = self._entailed_items(claim.subject, claim.relation, claim.object, neg, evidence)
        has_full = False
        for layer, it, txt, p in scored:
            if p >= TAU_ENTAIL:
                has_full = True
                out.append(LayerEvidence(
                    layer=layer, node_id=str(it.get("id", it.get("node_id", "unknown"))),
                    node_type=str(it.get("type", "unknown")), snippet=self._make_snippet(txt, subj, obj),
                    score=self.w_text, meta={"match": "nli_entailed", "p_entail": round(p, 4), "hypothesis": hyp}))
        return out, has_full, False

    def _try_mrhier_lift(self, claim, evidence):
        self.n_lift_calls += 1
        neg = not getattr(claim, "polarity", True)
        relaxed = self.lifting == "relaxed"
        umls = self.umls
        orig_check, orig_text = umls.check_relation_in_umls, self._layer_support_evidence

        def check(s, rel, o):
            if neg:
                return False
            if not relaxed:
                return orig_check(s, rel, o)
            sc, oc = umls.get_cui(s), umls.get_cui(o)
            return bool(sc and oc and any(t == oc for _, t in umls.relations.get(sc, [])))

        def text(lc, ev):
            c = Claim(subject=lc.subject, relation="ASSOCIATED_WITH" if relaxed else lc.relation,
                      object=lc.object, polarity=not neg)
            return orig_text(c, ev)

        umls.check_relation_in_umls, self._layer_support_evidence = check, text
        try:
            best = super()._try_mrhier_lift(claim, evidence)
        finally:
            umls.check_relation_in_umls = orig_check
            del self._layer_support_evidence
        if best is not None:
            src = best["sources"]
            best["witness"] = ("umls" if "UMLS MRREL (lifted)" in src else "") + \
                              ("+text" if "Text evidence (lifted)" in src else "")
            best["witness"] = best["witness"].lstrip("+")
            best["sources"] = src + [f"Lift witness: {best['witness']}"]
        return best


def state_dhui(vr) -> str:
    st = vr.status if isinstance(vr.status, str) else str(vr.status)
    srcs = [s.lower() for s in (vr.support_sources or [])]
    if st == "supported":
        return "H" if any("mrhier" in s or "lifted" in s for s in srcs) else "D"
    return {"contradicted": "I", "unsupported": "U", "novel": "N"}.get(st, "U")


class V1View:

    def __init__(self, umls):
        self._u = umls

    def is_valid_relation(self, *a, **k):
        return UMLSOntology.is_valid_relation(self._u, *a, **k)

    def __getattr__(self, name):
        return getattr(self._u, name)
