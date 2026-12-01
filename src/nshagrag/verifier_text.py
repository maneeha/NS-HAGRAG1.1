import os
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .claims import Claim, ClaimTripletLLM, LayerEvidence, VerificationResult, normalize_relation
from .umls_db import UMLSDB, norm, stem_key

CONFIG = Path(__file__).resolve().parents[2] / "config" / "relation_compatibility.json"
NLI_MODEL = "pritamdeka/PubMedBERT-MNLI-MedNLI"
TAU_E = 0.5
TAU_C = 0.5
STATES = ("D", "H", "U", "C", "I")

_VERB = {
    "TREATS": ("treats", "does not treat"),
    "CAUSES": ("causes", "does not cause"),
    "ASSOCIATED_WITH": ("is associated with", "is not associated with"),
    "INCREASES": ("increases", "does not increase"),
    "DECREASES": ("decreases", "does not decrease"),
    "IS_A": ("is a", "is not a"),
}


def claim_sentence(s: str, rel: str, o: str, positive: bool = True) -> str:
    if rel == "UNSPECIFIED":
        v = "is related to" if positive else "is not related to"
    elif rel in _VERB:
        v = _VERB[rel][0 if positive else 1]
    else:
        words = rel.lower().replace("_", " ").strip()
        v = words if positive else f"does not {words}"
    return f"{s} {v} {o}."


NEG_CUES = [r"\bno\b", r"\bnot\b", r"\bdoes not\b", r"\bdid not\b", r"\bdo not\b", r"\bwithout\b",
            r"\bfails? to\b", r"\bfailed to\b", r"\babsence of\b", r"\black of\b", r"\bneither\b",
            r"\bnor\b", r"\bcannot\b", r"\bcan ?not\b", r"\bnever\b", r"n't\b", r"\bunrelated\b"]
_NEG_RE = re.compile("|".join(NEG_CUES), re.I)


def negex_polarity(sentence: str, subj: str, obj: str) -> Tuple[bool, Optional[str]]:
    if not sentence:
        return False, None
    t = sentence.lower()
    i, j = t.find(subj.lower()), t.find(obj.lower())
    if i < 0 or j < 0:
        return False, None
    lo, hi = sorted((i, j))
    m = _NEG_RE.search(t, lo, hi)
    if m:
        return True, m.group(0)
    m = re.search(r"\b(no|lack of|absence of)\b[^.;]{0,40}\b(between|of|with)\b", t[:lo])
    if m:
        return True, m.group(1)
    return False, None


def find_source_sentence(text: str, subj: str, obj: str) -> str:
    for sent in re.split(r"(?<=[.!?])\s+", text or ""):
        if subj.lower() in sent.lower() and obj.lower() in sent.lower():
            return sent.strip()
    return ""


_CANON = None


def _is_passive(label: str) -> bool:
    t = (label or "").strip()
    return bool(re.search(r"(^|[\s_])BY($|[\s_])", t, re.I)
                or re.search(r"(^|[\s_])(TREATED|MANAGED)[\s_]+WITH($|[\s_])", t, re.I))


def _verbal(label: str) -> str:
    return re.sub(r"[_\s]+", " ", (label or "")).strip().lower()


def canonical_relation(raw: str) -> Tuple[str, bool]:
    global _CANON
    if _CANON is None:
        rels = json.loads(CONFIG.read_text())["relations"]
        _CANON = {}
        for r, spec in rels.items():
            for t in spec["kg_forward"]:
                _CANON.setdefault(t, (r, False))
            for t in spec["kg_inverse"]:
                _CANON.setdefault(t, (r, True))
    key = re.sub(r"_+", "_", re.sub(r"[^A-Z0-9]+", "_", (raw or "").upper())).strip("_")
    opts = ("CAUSES", "TREATS", "ASSOCIATED_WITH", "INCREASES", "DECREASES", "IS_A")
    if sum(x in key for x in opts) >= 2 and key not in ("IS_ASSOCIATED_WITH",):
        return "UNSPECIFIED", False
    if key in _CANON:
        return _CANON[key]
    return key or "UNSPECIFIED", False


class ClaimTripletLLMv2(ClaimTripletLLM):

    def extract_claim_triplets_v2(self, text: str, max_claims: int = 8) -> List[Dict[str, Any]]:
        text = (text or "")[:3500]
        prompt = (
            "You are an expert biomedical information extractor.\n"
            f"Extract up to {max_claims} factual relationship triples.\n"
            "Set \"negated\" to true only when the text states that the relation does NOT hold, otherwise false.\n"
            "Return ONLY valid JSON between markers. No prose. No markdown.\n\n"
            "BEGIN_JSON\n"
            "{\n"
            '  "relationships": [\n'
            '    {"source_entity":"...", "target_entity":"...", "relation":"CAUSES|TREATS|ASSOCIATED_WITH|INCREASES|DECREASES|IS_A",'
            ' "negated": false, "relationship_description":"", "relationship_attributes":{}}\n'
            "  ]\n"
            "}\n"
            "END_JSON\n\n"
            "Text:\n"
            f"{text}\n"
        )
        out = []
        for attempt in range(2):
            p = prompt if attempt == 0 else prompt + "\nREMINDER: ONLY JSON between BEGIN_JSON and END_JSON."
            try:
                resp = self.llm_pipeline(p, max_new_tokens=800, do_sample=False, top_p=1.0,
                                         repetition_penalty=1.0, return_full_text=False)
                resp_text = resp[0].get("generated_text", "") if isinstance(resp, list) else str(resp)
            except Exception as e:
                logging.error(f"claim extraction failed: {e}")
                return []
            out = self._parse_v2(resp_text)
            if out:
                break
        return out

    def _parse_v2(self, resp_text: str) -> List[Dict[str, Any]]:
        clean = re.sub(r"<\|.*?\|>", "", resp_text or "", flags=re.DOTALL)
        clean = re.sub(r"```(?:json)?", "", clean, flags=re.I).replace("```", "").strip()
        m = re.search(r"BEGIN_JSON(.*?)END_JSON", clean, flags=re.DOTALL)
        if m:
            js = m.group(1).strip()
        else:
            a, b = clean.find("{"), clean.rfind("}")
            js = clean[a:b + 1] if (a != -1 and b > a) else ""
        try:
            data = json.loads(js)
            rels = data.get("relationships", []) if isinstance(data, dict) else []
        except Exception:
            _, tuples = self.parse_response(resp_text)
            return [{"source_entity": t[0], "target_entity": t[1], "relation": t[2]} for t in tuples]
        return [r for r in rels if isinstance(r, dict) and all(k in r for k in ("source_entity", "target_entity", "relation"))]


class TripletClaimExtractorV2:

    def __init__(self, llm: ClaimTripletLLMv2, max_claims: int = 8):
        self.llm = llm
        self.max_claims = max_claims

    @staticmethod
    def _clean_text(text):
        text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        text = re.sub(r"\|", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _bad_entity(s):
        if not s:
            return True
        s = s.strip()
        return (len(s) < 3 or len(s.split()) > 12 or not re.search(r"[A-Za-z]", s)
                or s.lower() in {"this", "that", "it", "they", "we", "you", "i"})

    def extract(self, text: str) -> List[Claim]:
        cleaned = self._clean_text(text)
        claims = []
        for r in self.llm.extract_claim_triplets_v2(cleaned, self.max_claims):
            subj, obj = str(r["source_entity"]).strip(), str(r["target_entity"]).strip()
            if self._bad_entity(subj) or self._bad_entity(obj):
                continue
            raw_rel = normalize_relation(str(r["relation"]).strip().upper().replace(" ", "_"))
            rel, swap = canonical_relation(raw_rel)
            if swap:
                subj, obj = obj, subj
            sent = str(r.get("source_sentence") or "").strip() or find_source_sentence(cleaned, subj, obj)
            llm_neg = bool(r.get("negated")) if not isinstance(r.get("negated"), str) else r["negated"].lower() == "true"
            rule_neg, cue = negex_polarity(sent, subj, obj)
            c = Claim(subject=subj, relation=rel, object=obj, polarity=not (llm_neg or rule_neg),
                      source_text=sent)
            c.raw_relation = raw_rel
            c.polarity_source = "llm" if llm_neg else ("negex:" + cue if rule_neg else "none")
            claims.append(c)
        return claims


class NLIScorer:
    def __init__(self, model_id: str = NLI_MODEL, device: Optional[str] = None):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ie, self.ic, self.in_ = lab["entailment"], lab["contradiction"], lab["neutral"]
        self.cache: Dict[Tuple[str, str], Tuple[float, float, float]] = {}

    @torch.no_grad()
    def score(self, pairs: List[Tuple[str, str]], bs: int = 32) -> List[Tuple[float, float, float]]:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            enc = self.tok([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt").to(self.device)
            probs = torch.softmax(self.model(**enc).logits.float(), -1).cpu().tolist()
            for pr, row in zip(batch, probs):
                self.cache[pr] = (row[self.ie], row[self.ic], row[self.in_])
        return [self.cache[p] for p in pairs]


class LLMConfirmer:
    SYSTEM = "You are a careful biomedical fact checker. Answer only Yes or No."
    SUPPORT = ("Evidence:\n{p}\n\nStatement:\n{h}\n\nDoes the evidence state or directly imply the statement, "
               "including the direction of the relation? Answer only Yes or No.")
    CONTRA = ("Evidence:\n{p}\n\nStatement:\n{h}\n\nDoes the evidence state that the statement is false? "
              "Answer only Yes or No.")
    MODEL = "meta-llama/Llama-3.1-8B-Instruct"

    def __init__(self, model_id: str = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        mid = model_id or self.MODEL
        self.tok = AutoTokenizer.from_pretrained(mid, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16, device_map="cuda").eval()
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tok.encode("No", add_special_tokens=False)[0]
        self.cache: Dict[Tuple[str, str, str], bool] = {}

    def ask(self, kind: str, pairs: List[Tuple[str, str]], bs: int = 8) -> List[bool]:
        tpl = self.SUPPORT if kind == "support" else self.CONTRA
        todo = [p for p in dict.fromkeys(pairs) if (kind,) + p not in self.cache]
        for i in range(0, len(todo), bs):
            chunk = todo[i:i + bs]
            texts = [self.tok.apply_chat_template([{"role": "system", "content": self.SYSTEM},
                                                   {"role": "user", "content": tpl.format(p=p[:3000], h=h)}],
                                                  tokenize=False, add_generation_prompt=True) for p, h in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                lg = self.model(**enc).logits[:, -1, :].float()
            for pr, y, n in zip(chunk, lg[:, self.yes].tolist(), lg[:, self.no].tolist()):
                self.cache[(kind,) + pr] = bool(y > n)
        return [self.cache[(kind,) + p] for p in pairs]


CONFIRM_TOP = 3

ASSOC_CUES = re.compile(r"\b(associat\w*|correlat\w*|linked|link between|links? with|relationship between|"
                        r"relation between|related to|risk factors?|odds ratio|hazard ratio|relative risk|"
                        r"prevalen\w*|more common|more frequent\w*|co-?occur\w*|coexist\w*|comorbid\w*)\b", re.I)
REL_CUES = {
    "CAUSES": re.compile(r"\b(caus\w*|lead(s|ing)? to|led to|result(s|ed|ing)? in|induc\w*|due to|responsible for|"
                         r"trigger\w*|contribut\w* to|give(s)? rise to|gave rise to|produc(e|es|ed|ing)|"
                         r"aetiolog\w*|etiolog\w*|pathogen\w*)\b", re.I),
    "TREATS": re.compile(r"\b(treat\w*|therap\w*|efficac\w*|effective|improv\w*|remission|cur(e|es|ed|ing)|"
                         r"management of|manag(e|ed|es|ing)|administ\w*|indicated|first-line|second-line|"
                         r"respon(se|ded|ds|ders?) to|alleviat\w*|relie(f|ve|ved|ves))\b", re.I),
    "INCREASES": re.compile(r"\b(increas\w*|elevat\w*|rais(e|es|ed|ing)|upregulat\w*|up-regulat\w*|enhanc\w*|"
                            r"augment\w*|promot\w*|stimulat\w*|induc\w*|potentiat\w*|boost\w*)\b", re.I),
    "DECREASES": re.compile(r"\b(decreas\w*|reduc\w*|lower(s|ed|ing)|downregulat\w*|down-regulat\w*|inhibit\w*|"
                            r"suppress\w*|attenuat\w*|diminish\w*|declin\w*|prevent\w*|block\w*|impair\w*)\b", re.I),
}


def association_only(text: str, rel: str) -> bool:
    cue = REL_CUES.get(rel)
    return cue is not None and bool(ASSOC_CUES.search(text)) and not cue.search(text)


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if len(s.strip()) > 3]


@dataclass
class Window:
    layer: int
    node_id: str
    node_type: str
    text: str
    source: str


def evidence_windows(evidence: Dict, entity_doc: Dict[str, str], entity_edges: Dict[str, List[Dict]] = None) -> List[Window]:
    out = []
    entity_edges = entity_edges or {}
    for layer_key, items in evidence.items():
        layer = int(layer_key)
        for it in items:
            c = it.get("content") or {}
            nid, ntype = str(it.get("id")), it.get("type")
            if ntype == "community":
                sents = _sentences(c.get("summary") or "")
                for i, s in enumerate(sents):
                    out.append(Window(layer, nid, ntype, s, f"community:{nid}"))
                    if i + 1 < len(sents):
                        out.append(Window(layer, nid, ntype, s + " " + sents[i + 1], f"community:{nid}"))
            else:
                d = c.get("description") or ""
                if d not in ("", "No description"):
                    for s in _sentences(d):
                        out.append(Window(layer, nid, ntype, s, f"docblock:{entity_doc.get(nid) or 'unknown'}"))
                for e in entity_edges.get(nid, []):
                    rel = re.sub(r"[_\s]+", " ", (e["t"] or "")).strip().lower()
                    out.append(Window(layer, nid, "kg_edge_text", f"{e['a']} {rel} {e['b']}.",
                                      f"docblock:{e.get('doc') or 'unknown'}"))
    return out


class Mentions:

    def __init__(self, udb: UMLSDB):
        self.udb = udb

    def variants(self, name: str, cui: Optional[str]) -> Tuple[List[str], List[str]]:
        vs = {norm(name)}
        if cui:
            vs.update(self.udb.synonyms(cui))
        vs = [v for v in vs if len(v) >= 3]
        return vs, [stem_key(v) for v in vs]

    @staticmethod
    def hit(text_norm: str, text_stem: str, variants) -> bool:
        vs, ss = variants
        t, ts = f" {text_norm} ", f" {text_stem} "
        return any(f" {v} " in t for v in vs) or any(f" {s} " in ts for s in ss if s)


@dataclass
class ProofRecord:
    claim: Dict[str, Any]
    state: str
    route: str
    reasons: List[str] = field(default_factory=list)
    grounding: Dict[str, Any] = field(default_factory=dict)
    type_check: Dict[str, Any] = field(default_factory=dict)
    kg_edges: List[Dict[str, Any]] = field(default_factory=list)
    umls_relas: List[List[str]] = field(default_factory=list)
    nli: Dict[str, Any] = field(default_factory=dict)
    lift: Optional[Dict[str, Any]] = None
    vcs: float = 0.0
    msl: Optional[int] = None
    layers: List[int] = field(default_factory=list)
    n_distinct_sources: int = 0
    distinct_sources: List[str] = field(default_factory=list)
    base_status: Optional[str] = None
    base_reason: Optional[str] = None
    citations: List[Dict[str, Any]] = field(default_factory=list)
    n_papers: int = 0


class TextVerifier:
    def __init__(self, store, udb: UMLSDB, nli: NLIScorer, mode: str = "text", lifting: str = "strict",
                 base_verifier=None, max_layers: int = 4, provenance_aware: bool = True,
                 source_index=None, src_k: int = 20, confirmer=None):
        assert mode in ("text", "nli_baseline") and lifting in ("strict", "relaxed")
        self.provenance_aware = provenance_aware
        self.store, self.udb, self.nli, self.mode, self.lifting = store, udb, nli, mode, lifting
        self.base_ver = base_verifier
        self.max_layers = max_layers
        self.cfg = json.loads(CONFIG.read_text())
        self.rel = self.cfg["relations"]
        self.mentions = Mentions(udb)
        self._sn = None
        self._kg_cui: Optional[Dict[str, List[str]]] = None
        self._entity_doc: Dict[str, str] = {}
        self.source_index, self.src_k = source_index, src_k
        self.confirmer = confirmer

    @staticmethod
    def kg_norm(t: str) -> str:
        return re.sub(r"_+", "_", re.sub(r"[^A-Z0-9]+", "_", (t or "").upper())).strip("_")

    def _sn_rules(self):
        if self._sn is None:
            umls = Path(os.environ.get("UMLS_DIR", "data/umls/"))
            name2tui = {}
            for line in open(umls / "MRSTY.RRF", encoding="utf-8"):
                f = line.split("|")
                name2tui[f[3]] = f[1]
            self._sn = set(tuple(l.strip().split("|")[:3]) for l in open(umls / "SRSTRE1"))
        return self._sn

    def type_check(self, rel: str, s_cui, o_cui) -> Dict[str, Any]:
        tc = self.cfg["type_constraints"].get(rel)
        if not tc:
            return {"admissible": True, "reason": "no_constraint_for_relation"}
        if not (s_cui and o_cui):
            return {"admissible": True, "reason": "ungrounded_entity"}
        rl = tc["sn_relation_ui"]
        st, ot = self.udb.semtypes(s_cui), self.udb.semtypes(o_cui)
        if not st or not ot:
            return {"admissible": True, "reason": "no_semantic_type"}
        rules = self._sn_rules()
        valid = [(a[1], b[1]) for a in st for b in ot if (a[0], rl, b[0]) in rules]
        return {"admissible": bool(valid), "reason": "valid_pair" if valid else "type_violation",
                "subject_types": [x[1] for x in st], "object_types": [x[1] for x in ot],
                "valid_pairs": valid[:5], "sn_relation": tc["sn_relation"]}

    def _kg_names_for(self, name: str, cui: Optional[str]) -> List[str]:
        if self._kg_cui is None:
            self._kg_cui, self._kg_lower = {}, {}
            with self.store.session() as s:
                for rec in s.run("MATCH (e:Entity) RETURN e.name AS n, e.doc_id AS d"):
                    n = rec["n"]
                    self._entity_doc[n] = rec["d"]
                    self._kg_lower.setdefault(n.lower(), []).append(n)
                    c, tier, _ = self.udb.ground(n)
                    if c:
                        self._kg_cui.setdefault(c, []).append(n)
        names = set(self._kg_lower.get(name.lower(), []))
        if cui:
            names.update(self._kg_cui.get(cui, []))
        return sorted(names)

    def _corpus_edges_of(self, names: List[str]) -> Dict[str, List[Dict]]:
        if not names:
            return {}
        with self.store.session() as sess:
            recs = sess.run(
                """MATCH (a:Entity)-[r:RELATION]->(b:Entity)
                   WHERE (a.name IN $N OR b.name IN $N) AND coalesce(r.provenance,'corpus') = 'corpus'
                   RETURN a.name AS a, b.name AS b, r.type AS t, r.doc_id AS doc""", N=names).data()
        out: Dict[str, List[Dict]] = {}
        for r in recs:
            for n in (r["a"], r["b"]):
                if n in names:
                    out.setdefault(n, []).append(r)
        return out

    def kg_edges(self, s_names, o_names) -> List[Dict[str, Any]]:
        if not s_names or not o_names:
            return []
        with self.store.session() as sess:
            recs = sess.run(
                """MATCH (a:Entity)-[r:RELATION]->(b:Entity)
                   WHERE (a.name IN $S AND b.name IN $O) OR (a.name IN $O AND b.name IN $S)
                   RETURN a.name AS a, b.name AS b, r.type AS t, coalesce(r.provenance,'corpus') AS prov,
                          r.doc_id AS doc, r.witness AS witness, r.round AS round""",
                S=s_names, O=o_names).data()
        S = set(s_names)
        for r in recs:
            r["forward"] = r["a"] in S
            r["norm_type"] = self.kg_norm(r["t"])
        return recs

    def kg_compatible(self, rel: str, edge: Dict[str, Any]) -> bool:
        spec = self.rel.get(rel)
        if not spec:
            return False
        t = edge["norm_type"]
        if spec.get("symmetric"):
            if t in spec["kg_forward"]:
                return True
            for strong in spec.get("entailed_by", []):
                sp = self.rel[strong]
                if t in sp["kg_forward"] or t in sp["kg_inverse"]:
                    return True
            return False
        return (edge["forward"] and t in spec["kg_forward"]) or ((not edge["forward"]) and t in spec["kg_inverse"])

    def umls_compatible(self, rel: str, s_cui, o_cui, relaxed=False) -> List[List[str]]:
        if not (s_cui and o_cui):
            return []
        found = list(self.udb.relas(s_cui, o_cui))
        spec = self.rel.get(rel)
        if relaxed:
            return [list(x) for x in found]
        if not spec:
            return []
        ok = set(spec["umls_rela"])
        if spec.get("symmetric"):
            found += list(self.udb.relas(o_cui, s_cui))
            for strong in spec.get("entailed_by", []):
                ok |= set(self.rel[strong]["umls_rela"])
        return [list(x) for x in sorted(set(found)) if x[0] in ok]

    def _nli_over(self, windows: List[Window], s_var, o_var, hyp: str, rev_hyp: Optional[str]):
        both = []
        for w in windows:
            tn, ts = norm(w.text), stem_key(norm(w.text))
            if Mentions.hit(tn, ts, s_var) and Mentions.hit(tn, ts, o_var):
                both.append(w)
        if not both:
            return {"n_windows_both": 0, "entailed": [], "contextual": [], "max_entail": 0.0,
                    "max_contra": 0.0, "reverse_entailed": False}
        sc = self.nli.score([(w.text, hyp) for w in both])
        rsc = self.nli.score([(w.text, rev_hyp) for w in both]) if rev_hyp else [(0, 0, 0)] * len(both)
        ent, ctx, n_dir = [], [], 0
        for w, (pe, pc, pn), (rpe, _, _) in zip(both, sc, rsc):
            rec = {"layer": w.layer, "node_id": w.node_id, "node_type": w.node_type, "source": w.source,
                   "premise": w.text[:300], "p_entail": round(pe, 4), "p_contra": round(pc, 4),
                   "p_neutral": round(pn, 4), "p_entail_reversed": round(rpe, 4)}
            if pe >= TAU_E and (rev_hyp is None or pe > rpe):
                ent.append(rec)
            else:
                if pe >= TAU_E:
                    rec["direction_ambiguous"] = True
                    n_dir += 1
                ctx.append(rec)
        max_contra = max(x[1] for x in sc)
        n_llm_rej = 0
        if self.confirmer is not None:
            src_ent = sorted([e for e in ent if e["node_type"] == "source_sentence"], key=lambda e: -e["p_entail"])
            if src_ent:
                top = src_ent[:CONFIRM_TOP]
                ok = self.confirmer.ask("support", [(self._full_text(e), hyp) for e in top])
                keep = {id(e) for e, o in zip(top, ok) if o}
                for e in src_ent:
                    if id(e) not in keep:
                        e["llm_rejected"] = id(e) in {id(t) for t in top}
                        ent.remove(e)
                        ctx.append(e)
                        n_llm_rej += 1
                for e in ent:
                    if e["node_type"] == "source_sentence":
                        e["llm_confirmed"] = True
            other_c = [pc for w, (pe, pc, pn) in zip(both, sc) if w.node_type != "source_sentence"]
            src_c = sorted([(pc, w) for w, (pe, pc, pn) in zip(both, sc)
                            if w.node_type == "source_sentence" and pc >= TAU_C], key=lambda t: -t[0])[:CONFIRM_TOP]
            conf_c = self.confirmer.ask("contra", [(w.text, hyp) for _, w in src_c]) if src_c else []
            max_contra = max(other_c + [pc for (pc, _), o in zip(src_c, conf_c) if o] + [0.0])
        return {"n_windows_both": len(both), "entailed": ent, "contextual": ctx[:10],
                "n_contextual": len(ctx), "n_direction_ambiguous": n_dir, "n_llm_rejected": n_llm_rej,
                "max_entail": max(x[0] for x in sc), "max_contra": max_contra,
                "reverse_entailed": (not ent) and any(r[0] >= TAU_E for r in rsc)}

    def _full_text(self, rec):
        if rec["node_type"] == "source_sentence" and self.source_index is not None:
            ids = rec["node_id"].split(":")[1].split("+")
            return " ".join(self.source_index.sents[int(x)]["text"] for x in ids)
        return rec["premise"]

    def verify(self, claims: List[Claim], evidence: Dict) -> List[VerificationResult]:
        self._kg_names_for("", None)
        ent_ids = [str(it.get("id")) for items in evidence.values() for it in items if it.get("type") == "entity"]
        windows = evidence_windows(evidence, self._entity_doc, self._corpus_edges_of(ent_ids))
        src = self.source_windows(claims) if self.source_index is not None else [[] for _ in claims]
        base_results = self.base_ver.verify(claims, evidence) if self.base_ver is not None else [None] * len(claims)
        out = []
        for c, v1r, sw in zip(claims, base_results, src):
            pr = self._verify_one(c, evidence, windows + sw)
            if v1r is not None:
                pr.base_status, pr.base_reason = v1r.status, v1r.reason
            out.append(self._to_result(c, pr))
        return out

    def _verify_one(self, c: Claim, evidence: Dict, windows: List[Window]) -> ProofRecord:
        rel = c.relation
        pos = bool(c.polarity)
        s_cui, s_tier, s_str = self.udb.ground(c.subject)
        o_cui, o_tier, o_str = self.udb.ground(c.object)
        pr = ProofRecord(
            claim={"subject": c.subject, "relation": rel, "object": c.object, "polarity": "+" if pos else "-",
                   "polarity_source": getattr(c, "polarity_source", "none"), "source_sentence": c.source_text,
                   "sentence": claim_sentence(c.subject, rel, c.object, pos)},
            state="U", route="none",
            grounding={"subject": {"cui": s_cui, "tier": s_tier, "matched": s_str},
                       "object": {"cui": o_cui, "tier": o_tier, "matched": o_str}})
        s_var = self.mentions.variants(c.subject, s_cui)
        o_var = self.mentions.variants(c.object, o_cui)
        hyp = claim_sentence(c.subject, rel, c.object, pos)
        asym = not (self.rel.get(rel, {}).get("symmetric", False))
        rev = claim_sentence(c.object, rel, c.subject, pos) if asym else None

        if self.mode == "nli_baseline":
            nli = self._nli_over(windows, s_var, o_var, hyp, None)
            pr.nli = nli
            if nli["entailed"]:
                pr.state, pr.route = "D", "text_entailment"
            elif nli["n_windows_both"] and nli["max_contra"] >= TAU_C:
                pr.state, pr.route = "C", "text_contradiction"
            self._finish(pr, nli["entailed"], [])
            return pr

        pr.type_check = self.type_check(rel, s_cui, o_cui)
        if not pr.type_check["admissible"]:
            pr.state, pr.route = "I", "type_violation"
            pr.reasons.append("semantic_type_violation")
            return pr

        edges = self.kg_edges(self._kg_names_for(c.subject, s_cui), self._kg_names_for(c.object, o_cui))
        comp = [e for e in edges if self.kg_compatible(rel, e)]
        pr.kg_edges = [{k: e[k] for k in ("a", "t", "b", "prov", "doc", "witness", "round")} for e in comp][:10]
        direct_ok = (lambda e: e["prov"] == "corpus") if self.provenance_aware else (lambda e: True)
        corpus_edges = [e for e in comp if direct_ok(e)]
        other = [e for e in edges if direct_ok(e) and e not in comp]
        kg_nli = self._kg_edge_nli(other, hyp, rev)
        pr.nli["kg_edge_windows"] = kg_nli
        lifted_edges = [e for e in comp if not direct_ok(e)]
        umls = self.umls_compatible(rel, s_cui, o_cui)
        pr.umls_relas = umls[:10]

        nli = self._nli_over(windows, s_var, o_var, hyp, rev)
        nli["kg_edge_windows"] = pr.nli.get("kg_edge_windows", [])
        assoc = []
        if rel in REL_CUES:
            for e in list(nli["entailed"]):
                if association_only(self._full_text(e), rel):
                    e["association_only"] = True
                    nli["entailed"].remove(e)
                    assoc.append(e)
        nli["association_only"] = assoc
        pr.nli = nli
        if nli.get("reverse_entailed"):
            pr.reasons.append("reverse_entailed")
        if nli["n_windows_both"] and not nli["entailed"]:
            pr.reasons.append("contextual_only")

        kg_ent = [w for w in kg_nli if w["entailed"]]
        if not pos and (corpus_edges or umls or kg_ent):
            pr.state = "C"
            pr.route = "polarity_conflict_kg" if corpus_edges else "polarity_conflict_umls"
            pr.reasons.append("negated_claim_but_positive_structured_evidence")
            self._finish(pr, [], corpus_edges)
            return pr

        if pos and corpus_edges:
            pr.state, pr.route = "D", "kg_edge"
            self._finish(pr, nli["entailed"], corpus_edges)
            return pr
        if pos and kg_ent:
            pr.state, pr.route = "D", "kg_edge_entailed"
            self._finish(pr, nli["entailed"], [w["edge"] for w in kg_ent])
            return pr
        if nli["entailed"]:
            pr.state, pr.route = "D", ("umls_rel+text" if umls else "text_entailment")
            self._finish(pr, nli["entailed"], [])
            return pr

        if nli["n_windows_both"] and nli["max_contra"] >= TAU_C:
            pr.state, pr.route = "C", "text_contradiction"
            self._finish(pr, [], [])
            return pr

        if assoc:
            pr.state, pr.route = "H", "text_association_only"
            pr.reasons.append("association_only_evidence")
            pr.lift = {"witness_type": "association_only", "relation_claimed": rel, "relation_supported": "ASSOCIATED_WITH"}
            self._finish(pr, assoc, [])
            return pr

        if lifted_edges and pos:
            pr.state, pr.route = "H", "kg_ontology_lifted"
            pr.reasons.append("H_cached")
            pr.lift = {"witness_type": "kg_ontology_lifted_edge", "edges": pr.kg_edges}
            self._finish(pr, [], [])
            return pr
        if pos and rel != "IS_A":
            lift = self._lift(c, rel, s_cui, o_cui, windows, umls)
            if lift:
                pr.state, pr.route, pr.lift = "H", lift["route"], lift
                self._finish(pr, lift.get("text_evidence", []), [])
                return pr
        if umls and not pos:
            pr.reasons.append("umls_only")
        self._finish(pr, [], [])
        return pr

    def _kg_edge_nli(self, edges, hyp, rev):
        if not edges:
            return []
        pos_hyp = hyp.replace(" does not treat ", " treats ").replace(" does not cause ", " causes ") \
                     .replace(" is not associated with ", " is associated with ").replace(" does not increase ", " increases ") \
                     .replace(" does not decrease ", " decreases ").replace(" is not a ", " is a ").replace(" is not related to ", " is related to ")
        pos_rev = None
        if rev:
            pos_rev = rev.replace(" does not treat ", " treats ").replace(" does not cause ", " causes ") \
                         .replace(" does not increase ", " increases ").replace(" does not decrease ", " decreases ").replace(" is not a ", " is a ")
        prem = [e["a"] + " " + _verbal(e["t"]) + " " + e["b"] + "." for e in edges]
        sc = self.nli.score([(p, pos_hyp) for p in prem])
        rs = self.nli.score([(p, pos_rev) for p in prem]) if pos_rev else [(0, 0, 0)] * len(prem)
        out = []
        for e, p, (pe, pc, pn), (rpe, _, _) in zip(edges, prem, sc, rs):
            aligned = True
            if pos_rev is not None:
                aligned = bool(e.get("forward")) != _is_passive(e.get("t", ""))
            out.append({"premise": p, "p_entail": round(pe, 4), "p_contra": round(pc, 4), "p_entail_reversed": round(rpe, 4),
                        "direction_aligned": aligned,
                        "entailed": aligned and pe >= TAU_E and (pos_rev is None or pe > rpe), "doc": e.get("doc"),
                        "edge": {k: e.get(k) for k in ("a", "t", "b", "prov", "doc")}})
        return out

    def _lift(self, c, rel, s_cui, o_cui, windows, umls_exact):
        relaxed = self.lifting == "relaxed"
        if not (s_cui or o_cui):
            return None
        s_c = [(s_cui, 0, None)] + (list(self.udb.ancestors(s_cui)) if s_cui else [])
        o_c = [(o_cui, 0, None)] + (list(self.udb.ancestors(o_cui)) if o_cui else [])
        pairs = sorted(((a, b) for a in s_c for b in o_c), key=lambda p: (p[0][1] + p[1][1], p[0][1], p[1][1]))
        for (a_s, hs, sab_s), (a_o, ho, sab_o) in pairs:
            if not a_s or not a_o:
                continue
            path = {"subject_ancestor": {"cui": a_s, "name": self.udb.preferred_name(a_s), "hop": hs, "sab": sab_s},
                    "object_ancestor": {"cui": a_o, "name": self.udb.preferred_name(a_o), "hop": ho, "sab": sab_o},
                    "depth": hs + ho, "mode": self.lifting}
            rel_w = self.umls_compatible(rel, a_s, a_o, relaxed=relaxed)
            if rel_w:
                return {**path, "witness_type": "umls_relation", "witness": rel_w[:5],
                        "route": "umls_exact" if hs + ho == 0 else "lift_umls"}
            if hs + ho == 0:
                continue
            sn, on = path["subject_ancestor"]["name"] or "", path["object_ancestor"]["name"] or ""
            if not sn or not on:
                continue
            sv, ov = self.mentions.variants(sn, a_s), self.mentions.variants(on, a_o)
            rels = list(_VERB) if relaxed else [rel]
            for r_ in rels:
                h = claim_sentence(sn, r_, on)
                asym_ = not (self.rel.get(r_, {}).get("symmetric", False))
                res = self._nli_over(windows, sv, ov, h, claim_sentence(on, r_, sn) if asym_ else None)
                if res["entailed"]:
                    return {**path, "witness_type": "ancestor_text_entailment", "hypothesis": h,
                            "witness": res["entailed"][:3], "text_evidence": res["entailed"], "route": "lift_text"}
        return None

    def source_windows(self, claims: List[Claim]) -> List[List[Window]]:
        si = self.source_index
        dense = si.dense([claim_sentence(c.subject, c.relation, c.object, True) for c in claims], self.src_k)
        out = []
        for c, dn in zip(claims, dense):
            sids = list(dict.fromkeys(dn + si.bm25(f"{c.subject} {c.object}", self.src_k)))
            ws = []
            for sid in sids:
                r = si.sents[sid]
                ws.append(Window(-1, f"{r['paper']}:{sid}", "source_sentence", r["text"], f"paper:{r['paper']}"))
                nxt = si.next_in_paper.get(sid)
                if nxt is not None:
                    ws.append(Window(-1, f"{r['paper']}:{sid}+{nxt}", "source_sentence",
                                     r["text"] + " " + si.sents[nxt]["text"], f"paper:{r['paper']}"))
            out.append(ws)
        return out

    def _finish(self, pr: ProofRecord, entailed: List[Dict], corpus_edges: List[Dict]):
        layers = {e["layer"] for e in entailed if e["layer"] >= 0}
        srcs = {e["source"] for e in entailed}
        cits = [e for e in entailed if e.get("node_type") == "source_sentence"]
        pr.citations = sorted(cits, key=lambda e: -e["p_entail"])[:5]
        pr.n_papers = len({e["source"] for e in cits})
        if corpus_edges:
            layers.add(0)
            srcs |= {f"docblock:{e.get('doc')}" for e in corpus_edges}
        pr.layers = sorted(layers)
        pr.vcs = round(len(layers) / float(self.max_layers), 3)
        pr.msl = min(layers) if layers else None
        pr.distinct_sources = sorted(srcs)
        pr.n_distinct_sources = len(srcs)

    @staticmethod
    def _to_result(c: Claim, pr: ProofRecord) -> VerificationResult:
        proof: Dict[int, List[LayerEvidence]] = {}
        for e in pr.nli.get("entailed", []) if pr.state == "D" else []:
            proof.setdefault(e["layer"], []).append(LayerEvidence(layer=e["layer"], node_id=e["node_id"],
                                                                  node_type=e["node_type"], snippet=e["premise"][:200],
                                                                  score=e["p_entail"], meta={"match": "entailed"}))
        if pr.lift and pr.lift.get("text_evidence"):
            for e in pr.lift["text_evidence"]:
                proof.setdefault(e["layer"], []).append(LayerEvidence(layer=e["layer"], node_id=e["node_id"],
                                                                      node_type=e["node_type"], snippet=e["premise"][:200],
                                                                      score=e["p_entail"], meta={"match": "lift_entailed"}))
        vr = VerificationResult(claim=c, status=pr.state, reason=pr.route,
                                support_score=0.0, support_sources=[pr.route], hierarchical_proof=proof)
        vr.proof_record = asdict(pr)
        return vr


class EvidenceWeighterV2:

    def reweight(self, evidence, verification):
        from collections import defaultdict
        boost = defaultdict(float)
        for vr in verification:
            d = 0.6 if vr.status in ("D", "H") else (-0.6 if vr.status in ("C", "I") else 0.0)
            if not d:
                continue
            for layer, evs in (vr.hierarchical_proof or {}).items():
                for ev in evs:
                    boost[(int(layer), str(ev.node_id))] += d
        out = {}
        for lk, items in evidence.items():
            sc = [(1.0 + boost.get((int(lk), str(it.get("id"))), 0.0), it) for it in items]
            sc.sort(key=lambda x: x[0], reverse=True)
            out[lk] = [it for _, it in sc]
        return out


class ConstrainedGeneratorV2:

    def __init__(self, llm):
        self.llm = llm

    def generate(self, query, evidence, verification):
        from .regen import ConstrainedGenerator
        ev = ConstrainedGenerator._format_evidence(None, evidence)
        b = {s: [v.claim for v in verification if v.status == s] for s in STATES}
        fmt = lambda c: f" - {c.subject} {c.relation} {c.object}" if c.polarity else f" - NOT ({c.subject} {c.relation} {c.object})"
        lines = [f"Question: {query}", f"\nEvidence:\n{ev}"]
        if b["D"]:
            lines.append("\nDIRECTLY VERIFIED  state these confidently as facts:")
            lines += [fmt(c) for c in b["D"][:4]]
        if b["H"]:
            lines.append("\nHIERARCHICALLY SUPPORTED  evidence exists for a broader related concept, NOT this specific "
                         "claim. Use cautious phrases like 'evidence suggests', 'research in this area indicates', "
                         "'in the broader context of'. Do NOT state as direct fact:")
            lines += [fmt(c) for c in b["H"][:3]]
        if b["U"]:
            lines.append("\nUNSUPPORTED  do not assert as fact:")
            lines += [fmt(c) for c in b["U"][:2]]
        if b["C"] or b["I"]:
            lines.append("\nCONTRADICTED OR INADMISSIBLE  do NOT include these in your answer. "
                         "They conflict with the evidence or violate ontological constraints:")
            lines += [fmt(c) for c in (b["C"] + b["I"])[:3]]
        lines.append("\nWrite a concise biomedical answer. Use confident language for DIRECTLY VERIFIED claims. "
                     "Use hedging language for HIERARCHICALLY SUPPORTED claims. Exclude CONTRADICTED claims entirely.")
        template = "You answer using evidence and follow constraints.\n\n{full_prompt}\n\nAnswer:"
        return self.llm.text(template.format(full_prompt="\n".join(lines))).strip()


class AuditLoggerV2:
    def build(self, query, evidence, draft, verification, final_answer):
        summary = {s: 0 for s in STATES}
        details = []
        for vr in verification:
            summary[vr.status] = summary.get(vr.status, 0) + 1
            pr = getattr(vr, "proof_record", {}) or {}
            details.append({
                "claim": f"{vr.claim.subject} {vr.claim.relation} {vr.claim.object}",
                "status": vr.status, "reason": vr.reason,
                "proof_stats": {"layers_supported": pr.get("layers", []), "VCS": pr.get("vcs", 0.0), "MSL": pr.get("msl")},
                "proof_record": pr,
            })
        return {"query": query, "retrieval": {"layers_used": list(evidence.keys()),
                                              "total_items": sum(len(v) for v in evidence.values())},
                "draft_answer": draft, "claims_extracted": len(verification),
                "verification_summary": summary, "verification_details": details, "final_answer": final_answer}


def build_v2_runner(args, qe, claim_llm_v1, store, umls_v1):
    from .runner import NeuroSymbolicHAGRAGRunner
    from .verifier_base import SymbolicVerifier
    udb = UMLSDB()
    nli = NLIScorer()
    base_ver = SymbolicVerifier(store, umls_v1, enable_mrhier_lifting=True)
    mode = "nli_baseline" if args.verifier == "nli_baseline" else "text"
    ver = TextVerifier(store, udb, nli, mode=mode, lifting=args.lifting, base_verifier=base_ver)
    claim_llm = ClaimTripletLLMv2(claim_llm_v1.llm_pipeline)
    actionable = ("D", "H", "C", "I") if mode == "text" else ("D", "C")
    runner = NeuroSymbolicHAGRAGRunner(qe, claim_llm, ver, generator=ConstrainedGeneratorV2(qe.llm),
                                       weighter=EvidenceWeighterV2(), actionable=actionable)
    runner.claim_extractor = TripletClaimExtractorV2(claim_llm)
    runner.audit_logger = AuditLoggerV2()
    return runner
