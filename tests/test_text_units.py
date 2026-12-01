import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nshagrag.verifier_text import (TextVerifier, claim_sentence, find_source_sentence, negex_polarity,
                                  Mentions, ClaimTripletLLMv2)
from nshagrag.umls_db import DB, norm, stem_key


def test_claim_sentence_polarity_and_direction():
    assert claim_sentence("metformin", "DECREASES", "HbA1c") == "metformin decreases HbA1c."
    assert claim_sentence("metformin", "DECREASES", "HbA1c", positive=False) == "metformin does not decrease HbA1c."
    assert claim_sentence("HbA1c", "DECREASES", "metformin") == "HbA1c decreases metformin."
    assert claim_sentence("a", "MAY_TREAT", "b", False) == "a does not may treat b."


@pytest.mark.parametrize("sent,s,o,neg", [
    ("Metformin does not reduce cardiovascular mortality.", "Metformin", "cardiovascular mortality", True),
    ("Metformin reduces HbA1c.", "Metformin", "HbA1c", False),
    ("There was no association between coffee and diabetes.", "coffee", "diabetes", True),
    ("Insulin failed to prevent ketoacidosis.", "Insulin", "ketoacidosis", True),
    ("Exercise without diet improves glycaemia.", "Exercise", "glycaemia", True),
    ("Obesity causes insulin resistance.", "Obesity", "insulin resistance", False),
])
def test_negex(sent, s, o, neg):
    assert negex_polarity(sent, s, o)[0] is neg


def test_source_sentence():
    t = "Metformin is first line. It lowers HbA1c in type 2 diabetes. Statins lower LDL."
    assert find_source_sentence(t, "statins", "LDL") == "Statins lower LDL."


def test_kg_norm_and_compat():
    v = TextVerifier.__new__(TextVerifier)
    v.rel = json.loads((Path(__file__).resolve().parents[1] / "config/relation_compatibility.json").read_text())["relations"]
    assert TextVerifier.kg_norm("is associated with") == "IS_ASSOCIATED_WITH"
    e = lambda t, fwd: {"norm_type": TextVerifier.kg_norm(t), "forward": fwd}
    assert v.kg_compatible("TREATS", e("treats", True))
    assert not v.kg_compatible("TREATS", e("treats", False))
    assert v.kg_compatible("TREATS", e("TREATED BY", False))
    assert not v.kg_compatible("TREATS", e("is associated with", True))
    assert v.kg_compatible("ASSOCIATED_WITH", e("CAUSES", False))
    assert not v.kg_compatible("CAUSES", e("CAN LEAD TO", True))
    assert not v.kg_compatible("DECREASES", e("INCREASES", True))


def test_mentions():
    var = (["type 2 diabetes", "niddm"], [stem_key("type 2 diabetes"), "niddm"])
    t = "Patients with Type-2 diabetes were studied."
    assert Mentions.hit(norm(t), stem_key(norm(t)), var)
    assert not Mentions.hit(norm("type 1 diabetes"), stem_key("type 1 diabetes"), var)


def test_parse_v2_polarity():
    p = ClaimTripletLLMv2(None)
    out = p._parse_v2('BEGIN_JSON {"relationships":[{"source_entity":"A","target_entity":"B","relation":"TREATS","negated":true,"source_sentence":"A does not treat B."}]} END_JSON')
    assert out[0]["negated"] is True and out[0]["source_sentence"] == "A does not treat B."


needs_db = pytest.mark.skipif(not DB.exists(), reason="UMLS sqlite not built yet")


@needs_db
def test_umls_direction_and_grounding():
    from nshagrag.umls_db import UMLSDB
    u = UMLSDB()
    met, _, _ = u.ground("metformin")
    t2, _, _ = u.ground("type 2 diabetes mellitus")
    assert met == "C0025598" and t2 == "C0011860"
    assert ("may_treat", "MED-RT") in u.relas(met, t2)
    assert ("may_treat", "MED-RT") not in u.relas(t2, met)
    assert u.ground("diabeticxyz")[0] is None


@needs_db
def test_type_check_treats():
    from nshagrag.umls_db import UMLSDB
    v = TextVerifier.__new__(TextVerifier)
    v.udb = UMLSDB(); v._sn = None
    v.cfg = json.loads((Path(__file__).resolve().parents[1] / "config/relation_compatibility.json").read_text())
    assert v.type_check("TREATS", "C0025598", "C0011860")["admissible"]
    assert not v.type_check("TREATS", "C0011860", "C0025598")["admissible"]
    assert v.type_check("CAUSES", "C0028754", "C0011860")["admissible"]


def test_canonical_relation():
    from nshagrag.verifier_text import canonical_relation
    assert canonical_relation("TREATED_WITH") == ("TREATS", True)
    assert canonical_relation("IS_RELATED_TO") == ("ASSOCIATED_WITH", False)
    assert canonical_relation("CAUSESTREATSASSOCIATED_WITHINCREASESDECREASESIS_A") == ("UNSPECIFIED", False)
    assert canonical_relation("TARGETS") == ("TARGETS", False)
    assert canonical_relation("REDUCES") == ("DECREASES", False)


def test_passive_edge_labels():
    from nshagrag.verifier_text import _is_passive
    for t in ("IS CAUSED BY", "is_caused_by", "reduced by", "TREATED WITH", "managed_with"):
        assert _is_passive(t), t
    for t in ("LEADS TO", "CAUSES", "INCREASES", "IS A TYPE OF", "associated with", "BYPASSES"):
        assert not _is_passive(t), t


def test_kg_edge_nli_requires_alignment():
    from nshagrag.verifier_text import TextVerifier

    class FakeNLI:
        def score(self, pairs):
            return [((0.99 if h.startswith("ESRD") else 0.98), 0.0, 0.01) for _, h in pairs]
    v = TextVerifier.__new__(TextVerifier)
    v.nli = FakeNLI()
    hyp, rev = "ESRD causes kidney disease.", "kidney disease causes ESRD."
    fwd = {"a": "Kidney Disease", "t": "LEADS TO", "b": "ESRD", "forward": False, "doc": "d"}
    out = v._kg_edge_nli([fwd], hyp, rev)
    assert out[0]["entailed"] is False and out[0]["direction_aligned"] is False
    passive = {"a": "ESRD", "t": "IS CAUSED BY", "b": "Kidney Disease", "forward": True, "doc": "d"}
    assert v._kg_edge_nli([passive], hyp, rev)[0]["entailed"] is False
    ok = {"a": "ESRD", "t": "LEADS TO", "b": "Kidney Disease", "forward": True, "doc": "d"}
    assert v._kg_edge_nli([ok], hyp, rev)[0]["entailed"] is True
    assert v._kg_edge_nli([fwd], "ESRD is associated with kidney disease.", None)[0]["entailed"] is True
