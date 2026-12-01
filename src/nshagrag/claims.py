import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Literal

VerificationStatus = Literal["supported", "contradicted", "unsupported", "novel"]

@dataclass
class Claim:
    subject: str
    relation: str
    object: str
    polarity: bool = True
    qualifier: Optional[str] = None
    source_text: str = ""

    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None
    sentence_idx: Optional[int] = None

    subject_cui: Optional[str] = None
    object_cui: Optional[str] = None

    abstraction_level: int = 0
    lifted_from: Optional[str] = None


@dataclass
class LayerEvidence:
    layer: int
    node_id: str
    node_type: str
    snippet: str
    score: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationResult:
    claim: Claim
    status: VerificationStatus
    reason: str

    support_score: float = 0.0
    support_sources: List[str] = field(default_factory=list)

    hierarchical_proof: Dict[int, List[LayerEvidence]] = field(default_factory=dict)

    conflicting_facts: List[str] = field(default_factory=list)


class ClaimTripletLLM:

    def __init__(self, llm_pipeline):
        self.llm_pipeline = llm_pipeline

    def extract_claim_triplets(self, text: str, max_claims: int = 8) -> Tuple[List[tuple], List[tuple]]:
        text = (text or "")[:3500]

        prompt = (
            "You are an expert biomedical information extractor.\n"
            f"Extract up to {max_claims} factual relationship triples.\n"
            "Return ONLY valid JSON between markers. No prose. No markdown.\n\n"
            "BEGIN_JSON\n"
            "{\n"
            '  "relationships": [\n'
            '    {"source_entity":"...", "target_entity":"...", "relation":"CAUSES|TREATS|ASSOCIATED_WITH|INCREASES|DECREASES|IS_A",'
            ' "relationship_description":"", "relationship_attributes":{}}\n'
            "  ]\n"
            "}\n"
            "END_JSON\n\n"
            "Text:\n"
            f"{text}\n"
        )

        try:
            resp = self.llm_pipeline(
                prompt,
                max_new_tokens=800,
                do_sample=False,
                top_p=1.0,
                repetition_penalty=1.0,
                return_full_text=False
            )

            resp_text = resp[0].get("generated_text", "") if isinstance(resp, list) else str(resp)
            entities, rels = self.parse_response(resp_text)

            logging.info(f"Claim extraction parsed relationships: {len(rels)}")

            fixed = []
            for r in rels:
                if len(r) == 5:
                    fixed.append(r)
                elif len(r) == 3:
                    fixed.append((r[0], r[1], r[2], "", {}))

            if not fixed:
                logging.warning("Retrying claim extraction (strict reminder)...")
                resp = self.llm_pipeline(
                    prompt + "\nREMINDER: ONLY JSON between BEGIN_JSON and END_JSON.",
                    max_new_tokens=800,
                    do_sample=False,
                    top_p=1.0,
                    repetition_penalty=1.0,
                    return_full_text=False
                )
                resp_text = resp[0].get("generated_text", "") if isinstance(resp, list) else str(resp)
                entities, rels = self.parse_response(resp_text)

                fixed = []
                for r in rels:
                    if len(r) == 5:
                        fixed.append(r)
                    elif len(r) == 3:
                        fixed.append((r[0], r[1], r[2], "", {}))

                logging.info(f"Claim extraction retry relationships: {len(fixed)}")

            return [], fixed

        except Exception as e:
            logging.error(f"Error extracting claim triplets: {e}")
            return [], []

    
    def parse_response(self, response_str: str) -> Tuple[List[tuple], List[tuple]]:
        entities, relationships = [], []
        if not response_str:
            return entities, relationships

        response_clean = re.sub(r"<\|.*?\|>", "", response_str, flags=re.DOTALL)
        response_clean = re.sub(r"```(?:json)?", "", response_clean, flags=re.I).replace("```", "")
        response_clean = response_clean.strip()

        m = re.search(r"BEGIN_JSON(.*?)END_JSON", response_clean, flags=re.DOTALL)
        if m:
            json_str = m.group(1).strip()
        else:
            start = response_clean.find("{")
            end = response_clean.rfind("}")
            json_str = response_clean[start:end+1].strip() if (start != -1 and end != -1 and end > start) else ""

        if json_str:
            try:
                data = json.loads(json_str)

                if isinstance(data, dict) and "relationships" in data and isinstance(data["relationships"], list):
                    for rel in data["relationships"]:
                        if all(k in rel for k in ["source_entity", "target_entity", "relation"]):
                            relationships.append((
                                rel["source_entity"],
                                rel["target_entity"],
                                str(rel["relation"]).strip().upper().replace(" ", "_"),
                                rel.get("relationship_description", ""),
                                rel.get("relationship_attributes", {})
                            ))
                    return [], relationships

                if isinstance(data, dict):
                    entity_list = data.get("entities", [])
                    rel_list = data.get("relationships", [])
                elif isinstance(data, list):
                    entity_list = data
                    rel_list = []
                else:
                    return entities, relationships

                for entity in entity_list:
                    if not isinstance(entity, dict):
                        continue
                        
                    name = (entity.get("entity_name") or entity.get("name") or 
                           entity.get("entity") or "").strip()
                    etype = (entity.get("entity_type") or entity.get("type") or 
                            "Entity").strip()
                    desc = (entity.get("entity_description") or entity.get("description") or 
                           "").strip()
                    attrs = entity.get("entity_attributes") or entity.get("attributes") or {}
                    
                    if name and len(name) > 2:
                        entities.append((name, etype, desc, attrs))

                for relation in rel_list:
                    if not isinstance(relation, dict):
                        continue
                        
                    source = (relation.get("source_entity") or relation.get("source") or 
                             relation.get("from") or "").strip()
                    target = (relation.get("target_entity") or relation.get("target") or 
                             relation.get("to") or "").strip()
                    rel_type = (relation.get("relation") or relation.get("relationship") or 
                               relation.get("type") or "RELATED_TO").strip()
                    rel_desc = (relation.get("relationship_description") or 
                               relation.get("description") or "").strip()
                    rel_attrs = relation.get("relationship_attributes") or relation.get("attributes") or {}
                    
                    if source and target:
                        relationships.append((source, target, rel_type, rel_desc, rel_attrs))

                return entities, relationships

            except json.JSONDecodeError:
                pass

        array_match = re.search(r'\[(.*?)\]', response_clean, re.DOTALL)
        if array_match:
            try:
                entity_list = json.loads(f'[{array_match.group(1)}]')
                for entity in entity_list:
                    if isinstance(entity, dict):
                        name = (entity.get("entity_name") or entity.get("name") or "").strip()
                        etype = (entity.get("entity_type") or entity.get("type") or "Entity").strip()
                        desc = (entity.get("entity_description") or entity.get("description") or "").strip()
                        attrs = entity.get("entity_attributes") or entity.get("attributes") or {}
                        if name and len(name) > 2:
                            entities.append((name, etype, desc, attrs))
            except:
                pass

        return entities, relationships


import re
import logging
from typing import List, Optional, Dict, Any, Tuple

_REL_MAP = {
    "treat": "TREATS",
    "treats": "TREATS",
    "cause": "CAUSES",
    "causes": "CAUSES",
    "associated_with": "ASSOCIATED_WITH",
    "associated": "ASSOCIATED_WITH",
    "linked": "ASSOCIATED_WITH",
    "related": "ASSOCIATED_WITH",
    "correlated": "ASSOCIATED_WITH",
    "increase": "INCREASES",
    "increases": "INCREASES",
    "elevate": "INCREASES",
    "elevates": "INCREASES",
    "decrease": "DECREASES",
    "decreases": "DECREASES",
    "lower": "DECREASES",
    "lowers": "DECREASES",
    "reduce": "DECREASES",
    "reduces": "DECREASES",
}

def normalize_relation(r: str) -> str:
    r = (r or "").strip()
    if not r:
        return ""

    key = r.lower().replace(" ", "_").replace("-", "_")
    key = re.sub(r"[^a-z0-9_]", "", key)

    if key in ("is", "are", "was", "were"):
        return key.upper()

    mapped = _REL_MAP.get(key)
    if mapped:
        return mapped

    return key.upper()


class BaseClaimExtractor:
    def extract(self, text: str, meta: Optional[Dict[str, Any]] = None) -> List[Claim]:
        raise NotImplementedError


class RegexClaimExtractor(BaseClaimExtractor):

    def extract(self, text: str, meta: Optional[Dict[str, Any]] = None) -> List[Claim]:
        meta = meta or {}
        claims: List[Claim] = []
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

        for idx, sentence in enumerate(sentences):
            if len(sentence) < 10:
                continue
            claims.extend(self._all_matches(sentence, idx, meta))

        logging.info(f"Extracted {len(claims)} claims (regex baseline)")
        return claims

    def _all_matches(self, sentence: str, sentence_idx: int, meta: Dict[str, Any]) -> List[Claim]:
        out: List[Claim] = []

        patterns = [
            ("IS_A", r'(\w+(?:\s+\w+)?)\s+(?:is|are|was|were)\s+(?:a|an|the)?\s*(\w+(?:\s+\w+)*?)$'),
            ("ASSOCIATED_WITH", r'(\w+(?:\s+\w+)*)\s+(?:is|are|was|were)\s+(?:associated with|linked to|related to|correlated with)\s+(\w+(?:\s+\w+)*)'),
            ("CAUSES", r'(\w+(?:\s+\w+)*)\s+(?:causes?|leads? to|results? in|triggers?)\s+(\w+(?:\s+\w+)*)'),
            ("TREATS", r'(\w+(?:\s+\w+)*)\s+(?:treats?|prevents?|reduces?|alleviates?)\s+(\w+(?:\s+\w+)*)'),
            ("INCDEC", r'(\w+(?:\s+\w+)*)\s+(increases?|decreases?|elevates?|lowers?|reduces?)\s+(\w+(?:\s+\w+)*)'),
        ]

        neg = re.search(r"(\w+(?:\s+\w+)*)\s+(?:does not|do not|doesn't|don't|is not|are not)\s+(\w+)\s+(\w+(?:\s+\w+)*)", sentence, re.I)
        if neg:
            out.append(Claim(
                subject=neg.group(1).strip(),
                relation=normalize_relation(neg.group(2).strip()),
                object=neg.group(3).strip(),
                polarity=False,
                source_text=sentence,
                doc_id=meta.get("doc_id"),
                chunk_id=meta.get("chunk_id"),
                sentence_idx=sentence_idx
            ))

        for tag, pat in patterns:
            for m in re.finditer(pat, sentence, flags=re.I):
                if tag == "INCDEC":
                    verb = m.group(2).lower()
                    rel = "INCREASES" if ("increas" in verb or "elevat" in verb) else "DECREASES"
                    subj, obj = m.group(1).strip(), m.group(3).strip()
                else:
                    rel = tag
                    subj, obj = m.group(1).strip(), m.group(2).strip()

                out.append(Claim(
                    subject=subj,
                    relation=normalize_relation(rel),
                    object=obj,
                    source_text=sentence,
                    doc_id=meta.get("doc_id"),
                    chunk_id=meta.get("chunk_id"),
                    sentence_idx=sentence_idx
                ))

        return out


class TripletClaimExtractor(BaseClaimExtractor):

    def __init__(self, triplet_extractor, max_paths_per_answer: int = 8):
        self.triplet_extractor = triplet_extractor
        self.max_paths_per_answer = max_paths_per_answer

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        text = re.sub(r"\|", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _bad_entity(self, s: str) -> bool:
        if not s:
            return True
        s = s.strip()
        if len(s) < 3:
            return True
        if len(s.split()) > 12:
            return True
        if not re.search(r"[A-Za-z]", s):
            return True
        junk = {"this", "that", "it", "they", "we", "you", "i"}
        if s.lower() in junk:
            return True
        return False

    def extract(self, text: str, meta: Optional[Dict[str, Any]] = None) -> List[Claim]:
        meta = meta or {}
        cleaned = self._clean_text(text)

        entities, relationships = self.triplet_extractor.extract_claim_triplets(cleaned, max_claims=self.max_paths_per_answer)


        claims: List[Claim] = []
        for (src, tgt, rel, rel_desc, rel_attrs) in relationships:
            subj = str(src).strip()
            obj = str(tgt).strip()
            if self._bad_entity(subj) or self._bad_entity(obj):
                continue

            claims.append(Claim(
                subject=subj,
                relation=normalize_relation(str(rel)),
                object=obj,
                polarity=True,
                qualifier=(rel_attrs.get("context") if isinstance(rel_attrs, dict) else None),
                source_text=(rel_desc or ""),
                doc_id=meta.get("doc_id"),
                chunk_id=meta.get("chunk_id"),
                sentence_idx=None
            ))

        logging.info(f"Extracted {len(claims)} claims (TripletExtractor-based)")
        return claims


