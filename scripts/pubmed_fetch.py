import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data/pubmed_cache"
C.mkdir(parents=True, exist_ok=True)
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
KEY = os.environ.get("NCBI_API_KEY") or next((l.split("=", 1)[1].strip() for l in open(ROOT / ".env")
                                              if l.startswith("NCBI_API_KEY=")), None)
GAP = 0.11 if KEY else 0.35
RETMAX = 20
_last = [0.0]


def get(ep, **p):
    p.update(tool="nshagrag_verifier")
    if KEY:
        p["api_key"] = KEY
    url = EU + ep + "?" + urllib.parse.urlencode(p)
    for attempt in range(6):
        wait = GAP - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:
            time.sleep(2 ** attempt)
            err = e
    raise RuntimeError(f"{ep} failed: {err}")


def pairs():
    ps = set()
    for ds in ("pubmedqa_ai", "pubmedqa_o", "bioasq"):
        for l in open(ROOT / f"results/answers/nshagrag/{ds}/eval_results.jsonl"):
            for d in json.loads(l)["verification_details"]:
                if d["state"] in ("U", "I"):
                    ps.add((d["subject"].strip(), d["object"].strip()))
    for l in open(ROOT / "data/stress_set_clean.jsonl"):
        if l.strip():
            r = json.loads(l)
            ps.add((r["subject"].strip(), r["object"].strip()))
    return sorted({(s, o) for s, o in ps if s and o}, key=lambda x: (x[0].lower(), x[1].lower()))


def q(s):
    return s.replace('"', " ").strip()


def main():
    es_f = C / "esearch.jsonl"
    done = {(r["subject"], r["object"]) for r in map(json.loads, open(es_f))} if es_f.exists() else set()
    todo = [p for p in pairs() if p not in done]
    print(len(todo), "pairs to search", flush=True)
    with open(es_f, "a") as f:
        for n, (s, o) in enumerate(todo):
            rec = {"subject": s, "object": o, "date": str(date.today())}
            for mode, term in (("tiab", f'"{q(s)}"[tiab] AND "{q(o)}"[tiab]'), ("atm", f"{q(s)} AND {q(o)}")):
                js = json.loads(get("esearch.fcgi", db="pubmed", term=term, retmax=RETMAX, sort="relevance",
                                    retmode="json"))["esearchresult"]
                rec.update(query=term, mode=mode, count=int(js.get("count", 0)), pmids=js.get("idlist", []))
                if rec["pmids"]:
                    break
            f.write(json.dumps(rec) + "\n"); f.flush()
            if n % 100 == 0:
                print(n, s, "|", o, rec["mode"], rec["count"], flush=True)
    ab_f = C / "abstracts.jsonl"
    have = {r["pmid"] for r in map(json.loads, open(ab_f))} if ab_f.exists() else set()
    need = sorted({p for r in map(json.loads, open(es_f)) for p in r["pmids"]} - have)
    print(len(need), "abstracts to fetch", flush=True)
    with open(ab_f, "a") as f:
        for i in range(0, len(need), 200):
            root = ET.fromstring(get("efetch.fcgi", db="pubmed", id=",".join(need[i:i + 200]), retmode="xml"))
            for art in root.iter("PubmedArticle"):
                pmid = art.findtext(".//MedlineCitation/PMID")
                title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
                parts = []
                for t in art.findall(".//Abstract/AbstractText"):
                    lab = t.get("Label")
                    txt = "".join(t.itertext()).strip()
                    parts.append(f"{lab}: {txt}" if lab else txt)
                year = art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or ""
                f.write(json.dumps({"pmid": pmid, "title": title, "abstract": " ".join(parts), "year": year,
                                    "date_fetched": str(date.today())}) + "\n")
            f.flush()
            print("fetched", min(i + 200, len(need)), "/", len(need), flush=True)


if __name__ == "__main__":
    main()
