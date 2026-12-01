import re

from .regen import ConstrainedGenerator

META = re.compile(r"verif|hedg|knowledge base|knowledge graph|database|\blayers?\b|\bclaims?\b|instruction|constraint"
                  r"|stated? (?:as|with) (?:fact|confiden)|directly verified|hierarchically supported|inadmissible|semantic.type", re.I)
BUCKET = re.compile(r"DIRECTLY|HIERARCHICALLY|UNSUPPORTED|CONTRADICTED|NOVEL")
JUNK = re.compile(r"[{}\[\]]|\"\w+\":|connected_entity")
SPECIAL = re.compile(r"<\|[^|>]*\|>")
SPLIT = re.compile(r"(?<=[.!?])\s+")
MAX_SRC = 6


def sentences(text):
    return [s.strip() for s in SPLIT.split(text.replace("\n", " ")) if s.strip()]


def _norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def keep_sentences(draft, verification):
    direct = [v.claim for v in verification if getattr(v, "state", None) == "D"]
    out = []
    for s in sentences(strip_fmt(draft)):
        s = re.sub(r"^\s*answer\s*:\s*", "", s, flags=re.I)
        n = _norm(s)
        if bad(s):
            continue
        if any(_norm(c.subject) in n and _norm(c.object) in n for c in direct) and s not in out:
            out.append(s)
    return out


def bad(s):
    return bool(META.search(s) or BUCKET.search(s) or JUNK.search(s) or re.match(r"\s*question\s*:", s, re.I))


def strip_fmt(text):
    text = SPECIAL.sub("", text)
    return re.sub(r"\*\*|^#+\s*|\\(?=\.)", "", text.strip(), flags=re.M)


def clean(text):
    text = strip_fmt(text)
    text = re.sub(r"^\s*(?:the\s+)?final answer is:?\s*", "", text, flags=re.I)
    text = re.sub(r"^\s*answer\s*:\s*", "", text, flags=re.I)
    out = [re.sub(r"^\s*answer\s*:\s*", "", s, flags=re.I) for s in sentences(text)]
    return [s for s in out if s and not bad(s)]


def _say(c):
    from .verifier_nli import claim_sentence
    return claim_sentence(c.subject, c.relation, c.object, not getattr(c, "polarity", True)).rstrip(".")


class ConstrainedGeneratorSrc(ConstrainedGenerator):
    def _build_prompt(self, query, evidence, verification):
        b = {k: [] for k in "DHNUI"}
        for v in verification:
            st = getattr(v, "state", None) or {"contradicted": "I", "unsupported": "U", "novel": "N"}.get(v.status, "D")
            b.setdefault(st, []).append(v.claim)
        lines = [f"Question: {query}", f"\nEvidence:\n{self._format_evidence(evidence)}"]
        spec = (("D", 4, "\nDIRECTLY VERIFIED  state these confidently as facts:"),
                ("H", 3, "\nHIERARCHICALLY SUPPORTED  evidence exists for a broader related concept, NOT this specific "
                         "claim. Use cautious phrases like 'evidence suggests', 'research in this area indicates', "
                         "'in the broader context of'. Do NOT state as direct fact:"),
                ("N", 3, "\nNOVEL  not found in knowledge base. State cautiously or omit:"),
                ("U", 2, "\nUNSUPPORTED  do not assert as fact:"),
                ("I", 3, "\nINADMISSIBLE  the relation is not allowed between these concept types "
                         "(UMLS semantic-type constraint). Do NOT include these in your answer:"))
        for k, n, head in spec:
            if b[k]:
                lines.append(head)
                lines += [f" - {_say(c)}" for c in b[k][:n]]
        lines.append("\nWrite a concise biomedical answer.")
        return "\n".join(lines)

    def generate(self, query, evidence, verification, draft=""):
        keep = keep_sentences(draft, verification)
        src = []
        for v in verification:
            for c in getattr(v, "source_citations", None) or []:
                if getattr(v, "state", None) == "D" and c["text"] not in src:
                    src.append(c["text"])
        prompt = self._build_prompt(query, evidence, verification)
        prompt = prompt.rsplit("\nWrite a concise biomedical answer.", 1)[0]
        extra = []
        if src:
            extra.append("\nSentences from the literature that support the answer:")
            extra += [f" - {s[:400]}" for s in src[:MAX_SRC]]
        if keep:
            extra.append("\nKeep these sentences word for word:")
            extra += [f" - {s}" for s in keep]
        extra.append("\nWrite a concise biomedical answer to the question in plain prose. "
                     + ("Start with the sentences to keep, word for word. " if keep else "")
                     + "Use hedging language for broader, indirectly supported statements. "
                       "Exclude inadmissible statements. Do not mention verification, evidence layers, claims, "
                       "a knowledge base or these instructions. Output only the answer.")
        template = "You answer biomedical questions using evidence.\n\n{full_prompt}\n\nAnswer:"
        out = clean(self.llm.text(template.format(full_prompt=prompt + "\n".join(extra))))
        have = {_norm(s) for s in out}
        missing = [s for s in keep if _norm(s) not in have and _norm(s) not in _norm(" ".join(out))]
        return " ".join(missing + out).strip()


def cut_words(text, n):
    w = text.split()
    return " ".join(w[:n])
