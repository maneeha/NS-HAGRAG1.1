import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_verifier_nli import *
from test_verifier_nli import FakeStore, FakeUMLS
from nshagrag.verifier_source import SourceSentenceVerifier, malformed


class SI:
    def __init__(self, texts):
        self.sents = [{"sid": i, "paper": f"p{i}", "text": t} for i, t in enumerate(texts)]
        self.next_in_paper = {}
    def dense(self, q, k): return [list(range(len(self.sents)))[:k] for _ in q]
    def bm25(self, q, k): return []


class UDB:
    syn = {"C9": ["t2dm", "type 2 diabetes"]}
    def ground(self, n): return ("C9" if n.lower() in ("t2dm", "type 2 diabetes") else None, None, None)
    def synonyms(self, c): return self.syn.get(c, [])


class Conf:
    def __init__(self, yes=True): self.yes = yes
    def ask(self, kind, pairs): return [self.yes] * len(pairs)


class N:
    def __init__(self, t): self.t = t
    def entail(self, pairs): return [self.t.get(h, 0.01) for _, h in pairs]


H = "metformin treats type 2 diabetes."
R = "type 2 diabetes treats metformin."
C0 = lambda: Claim(subject="metformin", relation="TREATS", object="type 2 diabetes", polarity=True)


def mk(texts, t, rule="D", conf=True):
    return SourceSentenceVerifier(FakeStore(), FakeUMLS(), N(t), SI(texts), UDB(), Conf(conf), src_rule=rule)


def run(v, c=None): return state_dhui(v.verify([c or C0()], {})[0])


def test_synonym_sentence_gives_D():
    assert run(mk(["Metformin is a therapy for T2DM in adults."], {H: .9})) == "D"
def test_rule_N(): assert run(mk(["Metformin is a therapy for T2DM in adults."], {H: .9}, rule="N")) == "N"
def test_missing_mention_is_U(): assert run(mk(["Metformin is a common therapy."], {H: .9})) == "U"
def test_direction(): assert run(mk(["Metformin is a therapy for T2DM."], {H: .9, R: .95})) == "U"
def test_confirmer_rejects(): assert run(mk(["Metformin is a therapy for T2DM."], {H: .9}, conf=False)) == "U"
def test_association_only(): assert run(mk(["Metformin was associated with T2DM."], {H: .9})) == "U"
def test_malformed():
    assert malformed("CAUSESTREATSASSOCIATED_WITH") and not malformed("ASSOCIATED_WITH") and not malformed("IS_A")
    c = C0(); c.relation = "CAUSESTREATS"
    assert run(mk(["Metformin is a therapy for T2DM."], {"metformin causestreats type 2 diabetes.": .9}), c) == "U"
def test_negated_needs_negated_hypothesis():
    c = C0(); c.polarity = False
    assert run(mk(["Metformin is a therapy for T2DM."], {H: .9}), c) == "U"
