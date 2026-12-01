import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nshagrag.claims import Claim
from nshagrag.verifier_base import UMLSOntology
from nshagrag.verifier_nli import (ClaimTripletLLMNeg, NLIVerifier, UMLSOntologyTyped,
                                     V1View, claim_sentence, state_dhui)


class FakeNLI:
    def __init__(self, table):
        self.table = table
        self.seen = []

    def entail(self, pairs):
        self.seen += pairs
        return [self.table.get(h, 0.01) for _, h in pairs]


class FakeSession:
    def __init__(self, edges):
        self.edges = edges

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, q, subject, object, relation):
        class R:
            def __init__(s, rec):
                s.rec = rec

            def single(s):
                return s.rec
        hit = (subject, relation, object) in self.edges
        return R({"desc": "edge", "doc_id": "d"} if hit else None)


class FakeStore:
    hierarchical_communities = {}

    def __init__(self, edges=()):
        self.edges = set(edges)

    def session(self):
        return FakeSession(self.edges)


class FakeUMLS:
    mrhier_loaded = True
    relations = {}
    cui_to_str = {"C1": "a"}

    def __init__(self, umls_rel=False, anc=None):
        self.umls_rel = umls_rel
        self.anc = anc or {}

    def is_valid_relation(self, s, r, o):
        return True, "ok"

    def check_relation_in_umls(self, s, r, o):
        return self.umls_rel

    def get_mrhier_ancestors(self, name, max_depth=2):
        return self.anc.get(name, [])

    def get_semantic_type(self, name, cui=None):
        return ["Unknown"]

    def get_cui(self, name):
        return None


EV = {1: [{"id": "c1", "type": "community", "content": {"summary": "Metformin is first-line therapy for type 2 diabetes."}}],
      0: [{"id": "e1", "type": "entity", "content": {"description": "metformin and diabetes"}}]}

EVM = {1: [{"id": "c1", "type": "community", "content": {"summary": "Metformin, a Biguanide, is first-line for type 2 diabetes (T2D)."}}],
       0: EV[0]}


def mk(nli, store=None, umls=None, **kw):
    return NLIVerifier(store or FakeStore(), umls or FakeUMLS(), nli, **kw)


def test_claim_sentences():
    assert claim_sentence("Metformin", "TREATS", "T2D") == "Metformin treats T2D."
    assert claim_sentence("Metformin", "TREATS", "T2D", True) == "Metformin does not treat T2D."
    assert claim_sentence("A", "ASSOCIATED_WITH", "B", True) == "A is not associated with B."
    assert claim_sentence("A", "MAY_TREAT", "B", True) == "A may not treat B."


def test_parse_negated():
    x = ClaimTripletLLMNeg(lambda *a, **k: None)
    resp = ('BEGIN_JSON {"relationships": [{"source_entity":"A","target_entity":"B","relation":"CAUSES","negated":true},'
            '{"source_entity":"C","target_entity":"D","relation":"TREATS"}]} END_JSON')
    _, rels = x.parse_response(resp)
    assert [r[4]["negated"] for r in rels] == [True, False]


def test_prompt_patch_keeps_original_prompt():
    got = {}
    x = ClaimTripletLLMNeg(lambda p, **k: got.setdefault("p", p) and [{"generated_text": ""}])
    x.extract_claim_triplets("Metformin does not cause hypoglycemia.")
    assert got["p"].count('"negated":false') == 1 and "Set \"negated\"" not in got["p"]


def test_mention_alone_is_not_support():
    v = mk(FakeNLI({}))
    vr = v._verify_one(Claim("metformin", "TREATS", "diabetes"), EV)
    assert vr.status == "unsupported"


def test_entailment_supports_and_direction():
    nli = FakeNLI({"Metformin treats type 2 diabetes.": 0.9})
    v = mk(nli)
    vr = v._verify_one(Claim("Metformin", "TREATS", "type 2 diabetes"), EV)
    assert vr.status in ("supported", "novel") and state_dhui(vr) in ("D", "N")
    assert all(h == "Metformin treats type 2 diabetes." for _, h in nli.seen)


def test_negated_claim_not_supported_by_positive_edge_or_umls():
    store = FakeStore({("Metformin", "TREATS", "T2D")})
    v = mk(FakeNLI({}), store=store, umls=FakeUMLS(umls_rel=True))
    pos = v._verify_one(Claim("Metformin", "TREATS", "T2D"), {})
    neg = v._verify_one(Claim("Metformin", "TREATS", "T2D", polarity=False), {})
    assert pos.status == "supported" and neg.status == "unsupported"


def test_negated_uses_negated_hypothesis():
    nli = FakeNLI({"Metformin does not treat T2D.": 0.95})
    v = mk(nli)
    vr = v._verify_one(Claim("Metformin", "TREATS", "T2D", polarity=False), EVM)
    assert vr.status in ("supported", "novel")


def test_lift_text_witness_uses_own_relation_and_entailment():
    anc = {"metformin": ["Biguanide"]}
    nli = FakeNLI({"Biguanide treats diabetes.": 0.9})
    v = mk(nli, umls=FakeUMLS(anc=anc))
    vr = v._verify_one(Claim("metformin", "TREATS", "diabetes"), EVM)
    assert state_dhui(vr) == "H" and any("witness: text" in s for s in vr.support_sources)
    nli2 = FakeNLI({"Biguanide causes diabetes.": 0.9})
    vr2 = mk(nli2, umls=FakeUMLS(anc=anc))._verify_one(Claim("metformin", "TREATS", "diabetes"), EVM)
    assert vr2.status == "unsupported"


def test_relaxed_lift_any_relation():
    anc = {"metformin": ["Biguanide"]}
    nli = FakeNLI({"Biguanide is associated with diabetes.": 0.9})
    vr = mk(nli, umls=FakeUMLS(anc=anc), lifting="relaxed")._verify_one(Claim("metformin", "TREATS", "diabetes"), EVM)
    assert state_dhui(vr) == "H"


def test_type_check_returns_false_on_violation():
    u = UMLSOntologyTyped.__new__(UMLSOntologyTyped)
    u.sty2tui = {"Disease or Syndrome": "T047", "Pharmacologic Substance": "T121"}
    u.inherited = {"treats": {("T121", "T047")}}
    types = {"metformin": ["Pharmacologic Substance"], "diabetes": ["Disease or Syndrome"], "x": ["Unknown"]}
    u.get_semantic_type = lambda n, cui=None: types[n]
    assert u.is_valid_relation("metformin", "treats", "diabetes")[0]
    assert not u.is_valid_relation("diabetes", "treats", "metformin")[0]
    assert u.is_valid_relation("x", "treats", "metformin")[0]
    assert u.is_valid_relation("diabetes", "increases", "metformin")[0]
    u.valid_semtype_pairs = {"treats": [("Pharmacologic Substance", "Pathologic Function")]}
    assert UMLSOntology.is_valid_relation(u, "diabetes", "treats", "metformin")[0]
    assert V1View(u).is_valid_relation("diabetes", "treats", "metformin")[0]


def test_fix5_placeholder_is_not_a_passage():
    assert NLIVerifier._passage({"description": "No description"}) == ""
    assert NLIVerifier._passage({"summary": "No summary"}) == ""
    assert NLIVerifier._passage({"description": "Real text."}) == "Real text."


def test_fix6_mention_both_names_whole_phrase():
    from nshagrag.verifier_nli import mentions
    assert mentions("The patient has Type 2\n diabetes.", "type 2 diabetes")
    assert not mentions("The patient is well.", "ENT")
    ev = {1: [{"id": "c1", "type": "community", "content": {"summary": "Diabetes care summary."}}]}
    nli = FakeNLI({"Norepinephrine causes mydriasis.": 0.99})
    assert mk(nli)._layer_support_evidence(Claim(subject="Norepinephrine", relation="CAUSES", object="mydriasis"), ev)[0] == []
    assert mk(nli, require_mention=False)._layer_support_evidence(
        Claim(subject="Norepinephrine", relation="CAUSES", object="mydriasis"), ev)[1]


def test_fix6_uses_only_text_the_nli_model_reads():
    class Trunc(FakeNLI):
        def visible(self, p, h):
            return p[:10]
    ev = {1: [{"id": "c1", "type": "community", "content": {"summary": "Metformin and much later diabetes"}}]}
    n = Trunc({"Metformin treats diabetes.": 0.99})
    assert mk(n)._layer_support_evidence(Claim(subject="Metformin", relation="TREATS", object="diabetes"), ev)[0] == []
