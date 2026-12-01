import os
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from nshagrag.claims import Claim
from nshagrag.query_engine import QueryEngine
from nshagrag.store import GraphStore
from nshagrag.verifier_base import SymbolicVerifier
from nshagrag.verifier_nli import (NLI, TAU_ENTAIL, NLIVerifier, UMLSOntologyTyped, V1View,
                                     claim_sentence, state_dhui)
from nshagrag.verifier_text import claim_sentence as text_query_sentence

ARMS = ["base", "nli_only", "llm_only", "nli_src", "nli_relaxed", "nli_nomention", "nli", "nshagrag_novel", "nshagrag_relaxed", "nshagrag"]
GROUPS = [("true", "corpus"), ("negated", "negated"), ("swapped", "reversed"), ("type_violation", "type-violating")]


def passages(ev):
    out = []
    for layer in sorted(ev, key=lambda x: int(x)):
        for it in ev[layer]:
            txt = NLIVerifier._passage(it.get("content", {}) or {})
            if txt.strip():
                out.append(txt)
    return out


class LLMJudge:
    MODEL = "meta-llama/Llama-3.1-8B-Instruct"
    SYSTEM = "You are a careful biomedical fact checker. Answer only Yes or No."
    USER = ("Passages:\n{p}\n\nStatement:\n{h}\n\nDo the passages support the statement, including the direction "
            "of the relation and whether it is negated? Answer only Yes or No.")

    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(self.MODEL, torch_dtype=torch.float16, device_map="cuda").eval()
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tok.encode("No", add_special_tokens=False)[0]

    @torch.no_grad()
    def judge(self, ps, hyp):
        p = "\n".join(f"[{i+1}] {x[:1200]}" for i, x in enumerate(ps))[:12000]
        text = self.tok.apply_chat_template([{"role": "system", "content": self.SYSTEM},
                                             {"role": "user", "content": self.USER.format(p=p, h=hyp)}],
                                            tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        lg = self.model(**enc).logits[0, -1].float()
        return float(lg[self.yes]), float(lg[self.no])


def correct(group, pred, expected):
    if group == "true":
        return pred == "D"
    if group in ("negated", "swapped"):
        return pred not in ("D", "H")
    return pred == "I"


def main():
    out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/stress")
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(ROOT / "data" / "stress_set_clean.jsonl") if l.strip()]
    umls = UMLSOntologyTyped(umls_dir=os.environ.get("UMLS_DIR", "data/umls/"), load_mrhier=True,
                             mrhier_sabs=("MSH", "RXNORM", "SNOMEDCT_US"),
                             mrrel_max_rows=2_000_000, mrhier_max_rows=5_000_000)
    store = GraphStore()
    qe = QueryEngine(store, llm=None)
    nli = NLI()
    base_ver = SymbolicVerifier(store, V1View(umls), enable_mrhier_lifting=True)
    strict = NLIVerifier(store, umls, nli, lifting="strict")
    relaxed = NLIVerifier(store, umls, nli, lifting="relaxed")
    nomen = NLIVerifier(store, umls, nli, lifting="strict", require_mention=False)
    judge = LLMJudge()
    from nshagrag.source_index import SourceIndex
    from nshagrag.umls_db import UMLSDB
    from nshagrag.verifier_source import SharedConfirmer, SourceSentenceVerifier
    judge.tok.padding_side = "left"
    if judge.tok.pad_token is None:
        judge.tok.pad_token = judge.tok.eos_token
    si, udb, conf = SourceIndex(ROOT / "data/source_index"), UMLSDB(), SharedConfirmer(judge.model, judge.tok)
    sv = {n: SourceSentenceVerifier(store, umls, nli, si, udb, conf, src_rule=r, lifting=lf)
          for n, r, lf in (("nshagrag", "D", "strict"), ("nshagrag_novel", "N", "strict"), ("nshagrag_relaxed", "D", "relaxed"))}
    res = []
    for r in rows:
        ev = qe.retrieve_hierarchical_info(text_query_sentence(r["subject"], r["relation"], r["object"], True), k=5)
        neg = r["polarity"] == "-"
        mk = lambda: Claim(subject=r["subject"], relation=r["relation"], object=r["object"], polarity=not neg)
        hyp = claim_sentence(r["subject"], r["relation"], r["object"], neg)
        ps = passages(ev)
        pe = nli.entail([(p, hyp) for p in ps]) if ps else []
        y, n = judge.judge(ps, hyp) if ps else (0.0, 1.0)
        a, s, x = base_ver.verify([mk()], ev)[0], strict.verify([mk()], ev)[0], relaxed.verify([mk()], ev)[0]
        nm = nomen.verify([mk()], ev)[0]
        svr = {n: v.verify([mk()], ev)[0] for n, v in sv.items()}
        sv["nshagrag"]._cur = sv["nshagrag"]._source_windows([mk()])[0]
        sp = nli.entail([(t, hyp) for _, t in sv["nshagrag"]._cur] + [(p, hyp) for p in ps])
        pred = {"nli_src": "D" if sp and max(sp) >= TAU_ENTAIL else "U", **{n: state_dhui(v) for n, v in svr.items()}, "nli_nomention": state_dhui(nm), "base": state_dhui(a), "nli_only": "D" if pe and max(pe) >= TAU_ENTAIL else "U",
                "llm_only": "D" if y > n else "U", "nli_relaxed": state_dhui(x), "nli": state_dhui(s)}
        res.append({**r, **{f"pred_{k}": v for k, v in pred.items()}, "hypothesis": hyp, "n_passages": len(ps),
                    "max_p_entail": max(pe) if pe else None, "llm_logit_yes_minus_no": y - n,
                    "base_reason": a.reason, "nshagrag_reason": svr["nshagrag"].reason, "nshagrag_citations": svr["nshagrag"].source_citations, "nli_reason": s.reason, "nli_sources": s.support_sources,
                    "nli_relaxed_reason": x.reason, "nli_relaxed_sources": x.support_sources})
        print(r["id"], r["expected"], pred, flush=True)
    with open(out / "predictions.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")

    summ = {"n": len(res), "set": "data/stress_set_clean.jsonl", "scoring": "see README"}
    lines = ["| Verifier | " + " | ".join(g for _, g in GROUPS) + " | Overall acc. | Precision of D | D predicted |",
             "|---" * (len(GROUPS) + 4) + "|"]
    for arm in ARMS:
        k = f"pred_{arm}"
        per = {}
        for g, name in GROUPS:
            rs = [x for x in res if x["group"] == g]
            per[name] = {"n": len(rs), "correct": sum(correct(g, x[k], x["expected"]) for x in rs),
                         "exact_label": sum(x[k] == x["expected"] for x in rs),
                         "not_D_or_H": sum(x[k] not in ("D", "H") for x in rs),
                         "pred_counts": dict(Counter(x[k] for x in rs))}
        n_ok = sum(v["correct"] for v in per.values())
        d = [x for x in res if x[k] == "D"]
        prec = sum(x["group"] == "true" for x in d) / len(d) if d else None
        summ[arm] = {"per_group": per, "accuracy": round(n_ok / len(res), 3),
                     "precision_D": round(prec, 3) if prec is not None else None, "n_pred_D": len(d)}
        cells = [f"{v['correct']}/{v['n']}" for v in per.values()]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {n_ok/len(res):.2f} | "
                     + (f"{prec:.2f}" if prec is not None else "n/a") + f" | {len(d)} |")
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
