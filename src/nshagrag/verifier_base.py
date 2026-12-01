from .claims import Claim, LayerEvidence, VerificationResult

import os
import re
import logging
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any, Iterable

try:
    from nltk.stem import PorterStemmer
    _stemmer = PorterStemmer()
    def _stem(word: str) -> str:
        return _stemmer.stem(word)
except ImportError:
    def _stem(word: str) -> str:
        for suffix in ("ing", "tion", "ity", "ies", "ed", "er", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)]
        return word


def _biomed_match(query: str, candidate: str) -> Tuple[bool, float]:
    q = re.sub(r"[^a-z0-9 ]", " ", query.lower()).strip()
    c = re.sub(r"[^a-z0-9 ]", " ", candidate.lower()).strip()

    if q == c:
        return True, 1.0

    q_stem = " ".join(_stem(w) for w in q.split())
    c_stem = " ".join(_stem(w) for w in c.split())
    if q_stem == c_stem:
        return True, 0.85

    q0 = q.split()[0] if q.split() else ""
    c0 = c.split()[0] if c.split() else ""
    if len(q0) >= 5 and len(c0) >= 5:
        prefix_len = 0
        for a, b in zip(q0, c0):
            if a == b:
                prefix_len += 1
            else:
                break
        if prefix_len >= 5:
            return True, 0.70

    return False, 0.0


_SHALLOW_SEMTYPES = {
    "Entity", "Event", "Conceptual Entity",
    "Physical Object", "Organism", "Anatomical Structure",
    "Biologic Function", "Pathologic Function",
    "Chemical", "Intellectual Product", "Activity",
    "Pharmacologic Substance", "Chemical Viewed Functionally",
    "Chemical Viewed Structurally", "Organic Chemical",
    "Disease or Syndrome", "Finding", "Sign or Symptom",
    "Natural Phenomenon or Process", "Phenomenon or Process",
}


def _ancestor_specific_enough(
    ancestor_name: str, semtypes: list
) -> bool:
    if not semtypes or semtypes == ["Unknown"]:
        return True
    return any(st not in _SHALLOW_SEMTYPES for st in semtypes)


def _ic_based_confidence(cui: str, umls, hop: int) -> float:
    total = max(len(umls.cui_to_str), 1)
    n_rels = len(umls.relations.get(cui or "", []))
    if n_rels == 0:
        return round(1.0 / (1.0 + hop), 4)
    return round(max(0.05, 1.0 - n_rels / total), 4)


class UMLSOntology:

    def __init__(
        self,
        umls_dir: str,
        load_mrhier: bool = False,
        mrhier_sabs: Optional[Iterable[str]] = (
            "MSH", "RXNORM", "SNOMEDCT_US"
        ),
        mrrel_max_rows: int = 200000,
        mrhier_max_rows: Optional[int] = 5000000,
    ):
        self.umls_dir = umls_dir

        self.cui_to_str: Dict[str, str] = {}
        self.str_to_cui: Dict[str, str] = {}
        self.str_to_aui: Dict[str, str] = {}
        self.aui_to_str: Dict[str, str] = {}
        self.aui_to_cui: Dict[str, str] = {}
        self.cui_to_auis: Dict[str, List[str]] = defaultdict(list)

        self.stem_to_cui: Dict[str, str] = {}
        self.stem_to_aui: Dict[str, str] = {}
        self.prefix_to_cui_entries: Dict[str, List[Tuple[str, str]]] = (
            defaultdict(list)
        )
        self.prefix_to_aui_entries: Dict[str, List[Tuple[str, str]]] = (
            defaultdict(list)
        )

        self.cui_to_semtype: Dict[str, List[str]] = {}

        self.relations = defaultdict(list)

        self.mrhier_loaded = False
        self.aui_to_ptr: Dict[str, str] = {}
        self.aui_to_paui: Dict[str, str] = {}
        self.aui_to_sab: Dict[str, str] = {}
        self.mrhier_sabs = set(mrhier_sabs) if mrhier_sabs else None

        self.semtype_hierarchy: Dict[str, List[str]] = {}

        logging.info("Loading UMLS...")
        self._load_mrconso()
        self._load_mrsty()
        self._load_mrrel(max_rows=mrrel_max_rows)
        self._build_semantic_network()
        self._load_semantic_relations()

        if load_mrhier:
            self._load_mrhier(max_rows=mrhier_max_rows)

        logging.info(f"UMLS loaded: {len(self.cui_to_str)} concepts")

    def _load_mrconso(self, max_rows: Optional[int] = None):
        filepath = os.path.join(self.umls_dir, "MRCONSO.RRF")
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"MRCONSO.RRF not found at {filepath}"
            )

        count = 0
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if max_rows and count >= max_rows:
                    break
                fields = line.rstrip("\n").split("|")
                if len(fields) < 15:
                    continue

                cui      = fields[0]
                lat      = fields[1]
                ispref   = fields[6]
                aui      = fields[7]
                sab      = fields[11]
                str_name = fields[14]

                valid_sabs = ["MSH", "SNOMEDCT_US", "NCI", "RXNORM"]
                if lat == "ENG" and ispref == "Y" and sab in valid_sabs:
                    name_l = str_name.lower()
                    self.cui_to_str[cui] = str_name
                    self.str_to_cui[name_l] = cui

                    if aui:
                        self.str_to_aui[name_l] = aui
                        self.aui_to_str[aui] = str_name
                        self.aui_to_cui[aui] = cui
                        self.cui_to_auis[cui].append(aui)

                    count += 1

        logging.info(
            f"Loaded {count} preferred EN concepts from MRCONSO"
        )

        logging.info("Building stem and prefix indexes...")

        for name_l, cui in self.str_to_cui.items():
            stemmed = " ".join(_stem(w) for w in name_l.split())
            if stemmed not in self.stem_to_cui:
                self.stem_to_cui[stemmed] = cui

            first = name_l.split()[0] if name_l.split() else ""
            if len(first) >= 5:
                self.prefix_to_cui_entries[first[:5]].append(
                    (name_l, cui)
                )

        for name_l, aui in self.str_to_aui.items():
            stemmed = " ".join(_stem(w) for w in name_l.split())
            if stemmed not in self.stem_to_aui:
                self.stem_to_aui[stemmed] = aui

            first = name_l.split()[0] if name_l.split() else ""
            if len(first) >= 5:
                self.prefix_to_aui_entries[first[:5]].append(
                    (name_l, aui)
                )

        n_stem = len(self.stem_to_cui)
        n_pfx  = len(self.prefix_to_cui_entries)
        logging.info(
            f"Indexes built: {n_stem} stem entries, "
            f"{n_pfx} prefix buckets"
        )

    def _load_mrsty(self):
        filepath = os.path.join(self.umls_dir, "MRSTY.RRF")
        if not os.path.exists(filepath):
            logging.warning(
                "MRSTY.RRF not found - semantic types unavailable"
            )
            return

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                fields = line.rstrip("\n").split("|")
                if len(fields) >= 4:
                    cui = fields[0]
                    sty = fields[3]
                    self.cui_to_semtype.setdefault(cui, []).append(sty)

        logging.info(
            f"Loaded semantic types for {len(self.cui_to_semtype)} CUIs"
        )

    def _load_mrrel(self, max_rows: int = 200000):
        filepath = os.path.join(self.umls_dir, "MRREL.RRF")
        if not os.path.exists(filepath):
            logging.warning(
                "MRREL.RRF not found - relationships unavailable"
            )
            return

        count = 0
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if max_rows and count >= max_rows:
                    break
                fields = line.rstrip("\n").split("|")
                if len(fields) >= 8:
                    cui1 = fields[0]
                    cui2 = fields[4]
                    rela = fields[7]

                    if rela:
                        self.relations[cui1].append((rela.lower(), cui2))
                        count += 1

        logging.info(f"Loaded {count} MRREL relations (capped)")

    def _load_mrhier(self, max_rows: Optional[int] = 5000000):
        filepath = os.path.join(self.umls_dir, "MRHIER.RRF")
        if not os.path.exists(filepath):
            logging.warning(
                "MRHIER.RRF not found - lifting unavailable"
            )
            return

        count = 0
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if max_rows and count >= max_rows:
                    break
                fields = line.rstrip("\n").split("|")
                if len(fields) < 7:
                    continue

                cui  = fields[0]
                aui  = fields[1]
                paui = fields[3]
                sab  = fields[4]
                ptr  = fields[6]

                if not aui:
                    continue
                if self.mrhier_sabs and sab not in self.mrhier_sabs:
                    continue

                if aui not in self.aui_to_ptr and ptr:
                    self.aui_to_ptr[aui] = ptr
                if aui not in self.aui_to_paui and paui:
                    self.aui_to_paui[aui] = paui
                if aui not in self.aui_to_sab and sab:
                    self.aui_to_sab[aui] = sab

                if cui and aui not in self.cui_to_auis.get(cui, []):
                    self.cui_to_auis[cui].append(aui)

                count += 1

        self.mrhier_loaded = True
        logging.info(f"Loaded {count} MRHIER rows (filtered)")

    def _build_semantic_network(self):
        self.semtype_hierarchy = {}

    def get_cui(self, entity_name: str) -> Optional[str]:
        if not entity_name:
            return None
        name_l = re.sub(
            r"[^a-z0-9 ]", " ", entity_name.lower()
        ).strip()

        if name_l in self.str_to_cui:
            return self.str_to_cui[name_l]

        q_stem = " ".join(_stem(w) for w in name_l.split())
        if q_stem in self.stem_to_cui:
            return self.stem_to_cui[q_stem]

        q0 = name_l.split()[0] if name_l.split() else ""
        if len(q0) >= 5:
            for umls_name, cui in self.prefix_to_cui_entries.get(
                q0[:5], []
            ):
                c0 = umls_name.split()[0] if umls_name.split() else ""
                if len(c0) >= 5:
                    prefix_len = 0
                    for a, b in zip(q0, c0):
                        if a == b:
                            prefix_len += 1
                        else:
                            break
                    if prefix_len >= 5:
                        return cui

        return None

    def get_aui(self, entity_name: str) -> Optional[str]:
        if not entity_name:
            return None
        name_l = re.sub(
            r"[^a-z0-9 ]", " ", entity_name.lower()
        ).strip()

        if name_l in self.str_to_aui:
            return self.str_to_aui[name_l]

        q_stem = " ".join(_stem(w) for w in name_l.split())
        if q_stem in self.stem_to_aui:
            return self.stem_to_aui[q_stem]

        q0 = name_l.split()[0] if name_l.split() else ""
        if len(q0) >= 5:
            for umls_name, aui in self.prefix_to_aui_entries.get(
                q0[:5], []
            ):
                c0 = umls_name.split()[0] if umls_name.split() else ""
                if len(c0) >= 5:
                    prefix_len = 0
                    for a, b in zip(q0, c0):
                        if a == b:
                            prefix_len += 1
                        else:
                            break
                    if prefix_len >= 5:
                        return aui

        return None

    def get_semantic_type(
        self, entity_name: str, cui: Optional[str] = None
    ) -> List[str]:
        cui = cui or self.get_cui(entity_name)
        if not cui:
            return ["Unknown"]
        return self.cui_to_semtype.get(cui, ["Unknown"])

    def _load_semantic_relations(self):
        filepath = os.path.join(self.umls_dir, "SRSTR")
        self.valid_semtype_pairs = defaultdict(list)

        if not os.path.exists(filepath):
            logging.warning("SRSTR not found - using permissive mode")
            self.valid_semtype_pairs = None
            return

        with open(filepath, "r") as f:
            for line in f:
                fields = line.strip().split("|")
                if len(fields) >= 3:
                    sty1, rel, sty2 = fields[0], fields[1], fields[2]
                    if rel and rel != "isa":
                        self.valid_semtype_pairs[rel.lower()].append(
                            (sty1, sty2)
                        )

        n = len(self.valid_semtype_pairs)
        logging.info(f"Loaded {n} semantic relations from SRSTR")

    def is_valid_relation(
        self, subject: str, relation: str, object_name: str
    ) -> Tuple[bool, str]:
        subject_types = self.get_semantic_type(subject)
        object_types  = self.get_semantic_type(object_name)

        if "Unknown" in subject_types or "Unknown" in object_types:
            return True, "Entity not in UMLS (permissive)"

        if (
            not hasattr(self, "valid_semtype_pairs")
            or self.valid_semtype_pairs is None
        ):
            return True, "SRSTR not loaded (permissive)"

        rel = relation.strip().lower()

        if rel not in self.valid_semtype_pairs:
            return True, f"Relation '{rel}' not in SRSTR (permissive)"

        valid_pairs = self.valid_semtype_pairs[rel]

        for st in subject_types:
            for ot in object_types:
                if (st, ot) in valid_pairs:
                    return True, f"Valid: {st} --[{rel}]--> {ot}"
                for vst, vot in valid_pairs:
                    if (vst in st or st in vst) and (vot in ot or ot in vot):
                        return (
                            True,
                            f"Valid (partial): {st} --[{rel}]--> {ot}"
                        )

        msg = (
            f"Permissive pass: {subject_types[0]}"
            f" --[{rel}]--> {object_types[0]}"
        )
        return True, msg

    def check_relation_in_umls(
        self, subject: str, relation: str, object_name: str
    ) -> bool:
        if not subject or not relation or not object_name:
            return False

        subject_cui = self.get_cui(subject)
        object_cui  = self.get_cui(object_name)

        if not subject_cui or not object_cui:
            return False

        rel = (
            relation.strip().lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        for rela, target_cui in self.relations.get(subject_cui, []):
            if rela == rel and target_cui == object_cui:
                return True

        for rela, target_cui in self.relations.get(subject_cui, []):
            if target_cui == object_cui:
                if rela.startswith(rel) or rel.startswith(rela):
                    return True

        return False

    def get_mrhier_ancestors(
        self, entity_name: str, max_depth: int = 3
    ) -> List[str]:
        if not self.mrhier_loaded:
            return []

        cui = self.get_cui(entity_name)
        if not cui:
            return []

        candidate_auis = self.cui_to_auis.get(cui, [])

        for aui in candidate_auis:
            if aui in self.aui_to_ptr:
                ancestors = self._get_ancestors_from_ptr(aui, max_depth)
                if ancestors:
                    return ancestors
            if aui in self.aui_to_paui:
                ancestors = self._get_ancestors_from_paui(aui, max_depth)
                if ancestors:
                    return ancestors

        aui = self.get_aui(entity_name)
        if aui:
            if aui in self.aui_to_ptr:
                return self._get_ancestors_from_ptr(aui, max_depth)
            if aui in self.aui_to_paui:
                return self._get_ancestors_from_paui(aui, max_depth)

        return []

    def _get_ancestors_from_ptr(
        self, aui: str, max_depth: int
    ) -> List[str]:
        ptr = self.aui_to_ptr.get(aui)
        if not ptr:
            return []

        path = [p for p in ptr.split(".") if p]
        ancestors_aui = list(reversed(path))[:max_depth]

        ancestors = []
        for a in ancestors_aui:
            name = self.aui_to_str.get(a)
            if name:
                ancestors.append(name)

        return ancestors

    def _get_ancestors_from_paui(
        self, aui: str, max_depth: int
    ) -> List[str]:
        ancestors = []
        current = self.aui_to_paui.get(aui)

        while current and len(ancestors) < max_depth:
            ancestor_name = self.aui_to_str.get(current)
            if ancestor_name and ancestor_name != current:
                ancestors.append(ancestor_name)
            current = self.aui_to_paui.get(current)

        return ancestors


class SymbolicVerifier:

    def __init__(
        self,
        graph_store,
        umls: UMLSOntology,
        max_layers: int = 4,
        enable_mrhier_lifting: bool = True
    ):
        self.graph_store = graph_store
        self.umls        = umls
        self.max_layers  = max_layers
        self.enable_mrhier_lifting = (
            enable_mrhier_lifting and umls.mrhier_loaded
        )

        self.w_neo4j        = 1.0
        self.w_umls         = 0.8
        self.w_text         = 0.5
        self.w_text_partial = 0.25

        self._community_index = {}
        try:
            communities = self.graph_store.hierarchical_communities or {}
            for layer, comms in communities.items():
                for c in comms:
                    cid = c.get("id")
                    if cid:
                        self._community_index[cid] = c
        except Exception:
            pass

        self._entity_to_l0 = defaultdict(set)
        try:
            hc = self.graph_store.hierarchical_communities
            l0_comms = hc.get(0, []) if hc else []
            for c in l0_comms:
                cid = c.get("id")
                for m in c.get("members", []):
                    if cid and m and not str(m).startswith("L"):
                        self._entity_to_l0[str(m).lower()].add(cid)
        except Exception:
            pass

    def verify(
        self, claims: List["Claim"], evidence: Dict
    ) -> List["VerificationResult"]:
        return [self._verify_one(c, evidence) for c in claims]

    def _verify_one(
        self, claim: "Claim", evidence: Dict
    ) -> "VerificationResult":
        rel_l = (claim.relation or "").lower()

        is_valid, why = self.umls.is_valid_relation(
            claim.subject, rel_l, claim.object
        )
        if not is_valid:
            return VerificationResult(
                claim=claim,
                status="contradicted",
                reason=f"Ontology violation: {why}",
                support_score=0.0,
                support_sources=["UMLS Semantic"],
                hierarchical_proof={}
            )

        proof: Dict[int, List[LayerEvidence]] = defaultdict(list)
        sources: List[str] = []
        score = 0.0

        neo4j_ev = self._neo4j_support(claim)
        if neo4j_ev:
            score += self.w_neo4j
            sources.append("Neo4j KG")
            proof[0].append(LayerEvidence(
                layer=0,
                node_id=(
                    f"neo4j:{claim.subject}"
                    f"->{claim.relation}->{claim.object}"
                ),
                node_type="neo4j_edge",
                snippet=neo4j_ev[:220],
                score=self.w_neo4j,
                meta={"kind": "edge"}
            ))

        umls_ok = self.umls.check_relation_in_umls(
            claim.subject, claim.relation, claim.object
        )
        if umls_ok:
            score += self.w_umls
            sources.append("UMLS MRREL")

        layer_evs, has_full_match, has_partial_match = (
            self._layer_support_evidence(claim, evidence)
        )
        if layer_evs:
            if has_full_match:
                score += self.w_text
                sources.append("Text evidence (full)")
            elif has_partial_match:
                score += self.w_text_partial
                sources.append("Text evidence (partial)")
            for ev in layer_evs:
                proof[ev.layer].append(ev)

        self._drill_down_attach_L0(claim, evidence, proof)

        layers_supported = sorted([k for k, v in proof.items() if v])
        vcs = (
            len(layers_supported) / float(self.max_layers)
            if self.max_layers else 0.0
        )
        msl = min(layers_supported) if layers_supported else None

        status, reason = self._decide_open_world(
            sources=sources,
            has_full_text=has_full_match,
            has_partial_text=has_partial_match,
            has_umls=umls_ok,
            has_neo4j=bool(neo4j_ev),
            vcs=vcs,
            msl=msl
        )

        if status == "unsupported" and self.enable_mrhier_lifting:
            lifted = self._try_mrhier_lift(claim, evidence)
            if lifted is not None:
                status = "supported"
                reason = lifted["reason"]
                sources = list(set(sources + lifted["sources"]))
                score = max(score, lifted["score"])
                for ev in lifted["evidence"]:
                    proof[ev.layer].append(ev)

        proof = {int(k): v for k, v in proof.items()}

        return VerificationResult(
            claim=claim,
            status=status,
            reason=reason,
            support_score=score,
            support_sources=sources,
            hierarchical_proof=proof
        )

    def _decide_open_world(
        self,
        sources: List[str],
        has_full_text: bool,
        has_partial_text: bool,
        has_umls: bool,
        has_neo4j: bool,
        vcs: float,
        msl: Optional[int]
    ) -> Tuple[str, str]:

        src_str = ", ".join(sources)
        vcs_str = f"VCS={vcs:.2f}, MSL={msl}"

        if (
            has_neo4j
            or (has_umls and has_full_text)
            or (has_full_text and vcs >= 0.5)
        ):
            return "supported", f"Supported by: {src_str} ({vcs_str})"

        if has_umls or (has_partial_text and has_umls):
            return "supported", f"Supported by: {src_str} ({vcs_str})"

        if (
            (has_full_text or has_partial_text)
            and not has_umls
            and not has_neo4j
        ):
            return (
                "novel",
                f"Text-supported but missing in KG/UMLS ({vcs_str})"
            )

        return (
            "unsupported",
            "No supporting evidence found "
            "(open-world: not treated as false)"
        )

    def _neo4j_support(self, claim: "Claim") -> Optional[str]:
        try:
            with self.graph_store.session() as session:
                q = """
                MATCH (s:Entity {name: $subject})
                -[r:RELATION]->
                (o:Entity {name: $object})
                WHERE r.type = $relation
                RETURN r.description as desc, r.doc_id as doc_id
                LIMIT 1
                """
                rec = session.run(
                    q,
                    subject=claim.subject,
                    object=claim.object,
                    relation=str(claim.relation).upper()
                ).single()
                if rec:
                    desc   = rec.get("desc", "")
                    doc_id = rec.get("doc_id", "")
                    return f"{desc} (doc_id={doc_id})"
        except Exception as e:
            logging.debug(f"Neo4j check failed: {e}")
        return None

    def _layer_support_evidence(
        self,
        claim: "Claim",
        evidence: Dict
    ) -> Tuple[List["LayerEvidence"], bool, bool]:
        out: List[LayerEvidence] = []
        has_full_match    = False
        has_partial_match = False

        subj = (claim.subject or "").lower()
        obj  = (claim.object  or "").lower()
        if not subj or not obj:
            return out, False, False

        for layer_key, items in evidence.items():
            try:
                layer = int(layer_key)
            except Exception:
                continue

            for it in items:
                node_id   = it.get("id", it.get("node_id", "unknown"))
                node_type = it.get("type", "unknown")
                content   = it.get("content", {}) or {}

                is_dict = isinstance(content, dict)
                members = content.get("members", []) if is_dict else []

                if isinstance(members, list) and members:
                    mem_l = {str(m).lower() for m in members}

                    subj_in_mem = subj in mem_l
                    obj_in_mem  = obj  in mem_l

                    if subj_in_mem or obj_in_mem:
                        if subj_in_mem and obj_in_mem:
                            match_type  = "members_both"
                            match_score = self.w_text
                            has_full_match = True
                        else:
                            match_type  = "members_partial"
                            match_score = self.w_text_partial
                            has_partial_match = True

                        snippet = (
                            "members match: "
                            + ", ".join(list(members)[:12])
                        )
                        out.append(LayerEvidence(
                            layer=layer,
                            node_id=str(node_id),
                            node_type=str(node_type),
                            snippet=snippet[:240],
                            score=match_score,
                            meta={"match": match_type}
                        ))
                        continue

                    subj_l0 = self._entity_to_l0.get(subj, set())
                    obj_l0  = self._entity_to_l0.get(obj,  set())

                    subj_comm = any(c.lower() in mem_l for c in subj_l0)
                    obj_comm  = any(c.lower() in mem_l for c in obj_l0)

                    if subj_comm or obj_comm:
                        if subj_comm and obj_comm:
                            match_type  = "members_comm_both"
                            match_score = self.w_text
                            has_full_match = True
                        else:
                            match_type  = "members_comm_partial"
                            match_score = self.w_text_partial
                            has_partial_match = True

                        s_list = list(subj_l0)[:3]
                        o_list = list(obj_l0)[:3]
                        snippet = (
                            f"L0 community match: "
                            f"subj={s_list}, obj={o_list}"
                        )
                        out.append(LayerEvidence(
                            layer=layer,
                            node_id=str(node_id),
                            node_type=str(node_type),
                            snippet=snippet[:240],
                            score=match_score,
                            meta={"match": match_type}
                        ))
                        continue

                txt = ""
                if isinstance(content, dict):
                    txt = (
                        content.get("description")
                        or content.get("summary")
                        or content.get("name")
                        or ""
                    )
                else:
                    txt = str(content)

                tl           = txt.lower()
                subj_in_text = subj in tl
                obj_in_text  = obj  in tl

                if subj_in_text or obj_in_text:
                    if subj_in_text and obj_in_text:
                        match_type  = "text_both"
                        match_score = self.w_text
                        has_full_match = True
                    else:
                        match_type  = "text_partial"
                        match_score = self.w_text_partial
                        has_partial_match = True

                    out.append(LayerEvidence(
                        layer=layer,
                        node_id=str(node_id),
                        node_type=str(node_type),
                        snippet=self._make_snippet(txt, subj, obj),
                        score=match_score,
                        meta={
                            "match": match_type,
                            "subj_found": subj_in_text,
                            "obj_found":  obj_in_text
                        }
                    ))

        return out, has_full_match, has_partial_match

    def _make_snippet(
        self,
        text: str,
        subj_l: str,
        obj_l: str,
        window: int = 120
    ) -> str:
        tl = text.lower()
        i  = tl.find(subj_l)
        j  = tl.find(obj_l)
        positions = [x for x in [i, j] if x != -1]
        k  = min(positions) if positions else 0
        start = max(0, k - window)
        end   = min(len(text), k + window)
        s     = text[start:end].replace("\n", " ")
        return (s[:240] + "...") if len(s) > 240 else s

    def _get_comm(self, node_id: str) -> Optional[Dict[str, Any]]:
        if not node_id:
            return None
        return self._community_index.get(node_id)

    def _drill_down_attach_L0(
        self,
        claim: "Claim",
        evidence: Dict,
        proof: Dict[int, List[LayerEvidence]],
        max_entities: int = 10
    ):
        start = None
        for layer in (3, 2, 1):
            if layer in proof and proof[layer]:
                start = proof[layer][0].node_id
                break
        if not start:
            return

        subj = claim.subject.lower()
        obj  = claim.object.lower()

        queue   = [start]
        visited = set()
        l0_hits = 0

        while queue and l0_hits < 3:
            nid = queue.pop(0)
            if nid in visited:
                continue
            visited.add(nid)

            comm = self._get_comm(nid)
            if not comm:
                continue

            members = comm.get("members", [])
            if not isinstance(members, list):
                continue

            is_l0 = (
                str(comm.get("layer")) == "0"
                or comm.get("id", "").startswith("L0_")
            )

            if is_l0:
                mem_l = {str(m).lower() for m in members}
                if (subj in mem_l) or (obj in mem_l):
                    snippet = (
                        f"Drill-down: {nid} members "
                        f"include claim entity(ies)"
                    )
                    proof[0].append(LayerEvidence(
                        layer=0,
                        node_id=nid,
                        node_type="community",
                        snippet=snippet,
                        score=0.2,
                        meta={"match": "drill_down_L0", "from": start}
                    ))
                    l0_hits += 1

                for e in members[:max_entities]:
                    proof[0].append(LayerEvidence(
                        layer=0,
                        node_id=str(e),
                        node_type="entity",
                        snippet=f"Entity from {nid}: {e}",
                        score=0.1,
                        meta={
                            "match": "drill_down_entity",
                            "from": nid
                        }
                    ))
                continue

            for m in members:
                m = str(m)
                if m.startswith("L"):
                    queue.append(m)

    def _try_mrhier_lift(
        self, claim: "Claim", evidence: Dict
    ) -> Optional[Dict[str, Any]]:
        umls = self.umls

        subj_anc = umls.get_mrhier_ancestors(claim.subject, max_depth=2)
        obj_anc  = umls.get_mrhier_ancestors(claim.object,  max_depth=2)

        if not subj_anc and not obj_anc:
            return None

        if not subj_anc:
            subj_anc = [claim.subject]
        if not obj_anc:
            obj_anc = [claim.object]

        subj_cands = (
            [(claim.subject, 0)]
            + [(a, i + 1) for i, a in enumerate(subj_anc)]
        )
        obj_cands = (
            [(claim.object, 0)]
            + [(a, i + 1) for i, a in enumerate(obj_anc)]
        )

        best = None

        for s_name, s_hop in subj_cands:
            if s_hop > 0:
                s_stys = umls.get_semantic_type(
                    s_name, umls.get_cui(s_name)
                )
                if not _ancestor_specific_enough(s_name, s_stys):
                    logging.debug(
                        f"  Skip generic subj ancestor: "
                        f"{s_name} {s_stys}"
                    )
                    continue

            for o_name, o_hop in obj_cands:
                if s_hop == 0 and o_hop == 0:
                    continue

                if o_hop > 0:
                    o_stys = umls.get_semantic_type(
                        o_name, umls.get_cui(o_name)
                    )
                    if not _ancestor_specific_enough(o_name, o_stys):
                        logging.debug(
                            f"  Skip generic obj ancestor: "
                            f"{o_name} {o_stys}"
                        )
                        continue

                class _LiftedClaim:
                    def __init__(self, s, r, o):
                        self.subject  = s
                        self.relation = r
                        self.object   = o

                lifted_claim = _LiftedClaim(
                    s_name, claim.relation, o_name
                )

                umls_ok = umls.check_relation_in_umls(
                    s_name, claim.relation, o_name
                )
                text_evs, has_full, _ = (
                    self._layer_support_evidence(lifted_claim, evidence)
                )

                if not umls_ok and not has_full:
                    logging.debug(
                        f"  Lift ({s_name}, {o_name}): "
                        f"no evidence - skipped"
                    )
                    continue

                s_cui = umls.get_cui(s_name)
                o_cui = umls.get_cui(o_name)
                ic = (
                    _ic_based_confidence(s_cui or "", umls, s_hop)
                    + _ic_based_confidence(o_cui or "", umls, o_hop)
                ) / 2.0

                raw_score = 0.0
                sources   = []
                if umls_ok:
                    raw_score += self.w_umls
                    sources.append("UMLS MRREL (lifted)")
                if has_full:
                    raw_score += self.w_text
                    sources.append("Text evidence (lifted)")

                final_score = round(raw_score * ic, 4)

                logging.info(
                    f"  Lift accepted: ({s_name}, {o_name}) "
                    f"hops=({s_hop},{o_hop}) "
                    f"raw={raw_score:.2f} "
                    f"IC={ic:.3f} score={final_score:.4f}"
                )

                candidate = {
                    "score":   final_score,
                    "sources": sources + ["MRHIER Lifting (IC-weighted)"],
                    "evidence": text_evs,
                    "reason": (
                        f"IC-weighted MRHIER lift: "
                        f"{claim.subject} to {s_name} (hop {s_hop}), "
                        f"{claim.object} to {o_name} (hop {o_hop}). "
                        f"IC={ic:.3f}. "
                        f"Sources: {', '.join(sources)}"
                    )
                }

                if best is None or final_score > best["score"]:
                    best = candidate

        return best


