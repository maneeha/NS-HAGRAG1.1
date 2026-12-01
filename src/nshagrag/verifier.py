import re

from .check_record import SourceSentenceVerifierTraced
from .verifier_base import _stem
from .verifier_nli import state_dhui


class ExactTypeView:

    def __init__(self, umls):
        self._u = umls

    def exact(self, name):
        n = re.sub(r"[^a-z0-9 ]", " ", (name or "").lower()).strip()
        return bool(n) and (n in self._u.str_to_cui or " ".join(_stem(w) for w in n.split()) in self._u.stem_to_cui)

    def is_valid_relation(self, subject, relation, object_name):
        miss = [x for x in (subject, object_name) if not self.exact(x)]
        if miss:
            return True, f"Type check skipped: no exact UMLS match for {miss}"
        return self._u.is_valid_relation(subject, relation, object_name)

    def __getattr__(self, name):
        return getattr(self._u, name)


class SymbolicVerifierTypeRule(SourceSentenceVerifierTraced):
    def _verify_one(self, claim, evidence):
        vr = super()._verify_one(claim, evidence)
        if state_dhui(vr) != "I":
            return vr
        failed = vr.reason
        u = self.umls
        had = "is_valid_relation" in vars(u)
        orig = u.is_valid_relation
        u.is_valid_relation = lambda *a, **k: (True, "type rule bypassed to check evidence")
        try:
            vr2 = super()._verify_one(claim, evidence)
        finally:
            if had:
                u.is_valid_relation = orig
            else:
                del u.is_valid_relation
        if state_dhui(vr2) in ("D", "H"):
            vr2.reason = f"{vr2.reason} [type rule failed but evidence supports the claim: {failed}]"
            vr2.check_record["type_rule_failed"] = failed
            return vr2
        return vr


HARD_TYPE_RELATIONS = ("treats", "prevents", "diagnoses")


class SoftTypeView(ExactTypeView):
    def is_valid_relation(self, subject, relation, object_name):
        ok, why = super().is_valid_relation(subject, relation, object_name)
        rel = (relation or "").strip().lower()
        if not ok and rel not in HARD_TYPE_RELATIONS:
            return True, f"Type rule warning (not applied to '{rel}'): {why}"
        return ok, why


class TypeRuleMixin:

    def _verify_one(self, claim, evidence):
        vr = super()._verify_one(claim, evidence)
        if state_dhui(vr) != "I":
            return vr
        failed = vr.reason
        u = self.umls
        had = "is_valid_relation" in vars(u)
        orig = u.is_valid_relation
        u.is_valid_relation = lambda *a, **k: (True, "type rule bypassed to check evidence")
        try:
            vr2 = super()._verify_one(claim, evidence)
        finally:
            if had:
                u.is_valid_relation = orig
            else:
                del u.is_valid_relation
        if state_dhui(vr2) in ("D", "H"):
            vr2.reason = f"{vr2.reason} [type rule failed but evidence supports the claim: {failed}]"
            if hasattr(vr2, "check_record"):
                vr2.check_record["type_rule_failed"] = failed
            return vr2
        return vr


class NSVerifier(TypeRuleMixin, SourceSentenceVerifierTraced):
    pass


def graph_only_final(store, umls_view, nli, **kw):
    from .verifier_nli import NLIVerifier

    class _G(TypeRuleMixin, NLIVerifier):
        pass
    return _G(store, umls_view, nli, **kw)
