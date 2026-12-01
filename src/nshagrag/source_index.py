import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

TEXTS = str(Path(__file__).resolve().parents[2] / "data/source_texts.jsonl")
DENSE_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
_STOP = set("""a an the of and or in on for to with by from at as is are was were be been being this that these those
it its into than then there their which who whom whose what when where how not no nor but if so such can may might
will would should could do does did have has had also more most less least other than our we they he she you i""".split())
_REF_HEAD = re.compile(r"\n\s*(References|REFERENCES|Bibliography|BIBLIOGRAPHY|Literature Cited)\s*\n")


def clean(text: str) -> str:
    m = list(_REF_HEAD.finditer(text))
    if m and m[-1].start() > 0.5 * len(text):
        text = text[:m[-1].start()]
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def keep_sentence(s: str) -> bool:
    if not (40 <= len(s) <= 600):
        return False
    if any(len(w) >= 20 for w in re.findall(r"[A-Za-z]+", s)):
        return False
    words = re.findall(r"[A-Za-z]{2,}", s)
    if len(words) < 6:
        return False
    alpha = sum(ch.isalpha() or ch.isspace() for ch in s) / len(s)
    return alpha >= 0.75


def tokens(s: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP and len(t) > 1]


def build(out_dir: Path, device: str = "cuda", batch: int = 256):
    import nltk
    from sentence_transformers import SentenceTransformer
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = [json.loads(l) for l in open(TEXTS)]
    sents, seen = [], {}
    for rec in texts:
        pid, t = rec["paper"], rec["text"]
        for j, s in enumerate(nltk.sent_tokenize(clean(t))):
            s = s.strip()
            if not keep_sentence(s):
                continue
            key = s.lower()
            if key in seen:
                sents[seen[key]]["also_in"].append(pid)
                continue
            seen[key] = len(sents)
            sents.append({"sid": len(sents), "paper": pid, "pos": j, "text": s, "also_in": []})
    with open(out_dir / "sentences.jsonl", "w") as f:
        for r in sents:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    model = SentenceTransformer(DENSE_MODEL, device=device)
    emb = model.encode([r["text"] for r in sents], batch_size=batch, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True).astype(np.float16)
    np.save(out_dir / "dense.npy", emb)
    meta = {"texts": TEXTS, "n_papers": len(texts), "n_sentences": len(sents), "dense_model": DENSE_MODEL,
            "filters": "40-600 chars, >=6 words, >=75% alphabetic, no letter run >=20, reference list after last References heading dropped, exact duplicates merged"}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class SourceIndex:
    def __init__(self, index_dir: Path, device: str = "cuda", k1: float = 1.5, b: float = 0.75):
        import torch
        from sentence_transformers import SentenceTransformer
        index_dir = Path(index_dir)
        self.sents = [json.loads(l) for l in open(index_dir / "sentences.jsonl")]
        self.meta = json.loads((index_dir / "meta.json").read_text())
        self.device = device
        self.emb = torch.from_numpy(np.load(index_dir / "dense.npy")).to(device)
        self.model = SentenceTransformer(self.meta["dense_model"], device=device)
        self.k1, self.b = k1, b
        self.inv: Dict[str, List[tuple]] = {}
        self.dl = np.zeros(len(self.sents), dtype=np.float32)
        for r in self.sents:
            tf = Counter(tokens(r["text"]))
            self.dl[r["sid"]] = sum(tf.values())
            for t, n in tf.items():
                self.inv.setdefault(t, []).append((r["sid"], n))
        self.avgdl = float(self.dl.mean())
        N = len(self.sents)
        self.idf = {t: math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.inv.items()}
        self.next_in_paper = {}
        for a, b_ in zip(self.sents, self.sents[1:]):
            if a["paper"] == b_["paper"]:
                self.next_in_paper[a["sid"]] = b_["sid"]

    def dense(self, queries: List[str], k: int) -> List[List[int]]:
        import torch
        if not queries:
            return []
        q = self.model.encode(queries, normalize_embeddings=True, convert_to_tensor=True).to(self.device).half()
        sc = q @ self.emb.T
        return torch.topk(sc, min(k, sc.shape[1]), dim=1).indices.cpu().tolist()

    def bm25(self, query: str, k: int) -> List[int]:
        sc = Counter()
        for t in set(tokens(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for sid, tf in self.inv[t]:
                sc[sid] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[sid] / self.avgdl))
        return [sid for sid, _ in sc.most_common(k)]
