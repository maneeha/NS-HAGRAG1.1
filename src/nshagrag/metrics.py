import re
import string
from typing import Dict

from rouge_score import rouge_scorer as _rouge_lib

_ROUGE = _rouge_lib.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
ROUGE_OK = True

def _norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(
        ch for ch in text if ch not in string.punctuation
    )
    return " ".join(text.split())


def _f1_score(pred: str, gold: str) -> float:
    pt = _norm(pred).split()
    gt = _norm(gold).split()
    common = set(pt) & set(gt)
    if not common:
        return 0.0
    prec = sum(
        min(pt.count(t), gt.count(t)) for t in common
    ) / len(pt)
    rec  = sum(
        min(pt.count(t), gt.count(t)) for t in common
    ) / len(gt)
    if prec + rec == 0:
        return 0.0
    return round(2 * prec * rec / (prec + rec), 4)


def compute_all_metrics(pred: str, gold: str) -> Dict[str, float]:
    if not pred or not gold:
        return {
            "rouge1": 0.0, "rougeL": 0.0,
            "f1": 0.0, "exact_match": 0.0
        }
    if ROUGE_OK:
        sc = _ROUGE.score(gold, pred)
        r1 = round(sc["rouge1"].fmeasure, 4)
        rl = round(sc["rougeL"].fmeasure, 4)
    else:
        r1, rl = 0.0, 0.0
    em = float(_norm(pred) == _norm(gold))
    f1 = _f1_score(pred, gold)
    return {
        "rouge1": r1,
        "rougeL": rl,
        "f1": f1,
        "exact_match": round(em, 4)
    }


