import argparse
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nshagrag.claims import Claim
from nshagrag.query_engine import QueryEngine
from nshagrag.store import GraphStore, assert_local_uri
from nshagrag.verifier_nli import NLI, NLIVerifier, UMLSOntologyTyped, state_dhui


def load(run_dir):
    by_idx = {}
    for l in open(run_dir / "eval_results.jsonl"):
        r = json.loads(l)
        if "error" not in r:
            by_idx[r["idx"]] = r
    return by_idx


def via_inserted(vr):
    return any("ontology-lifted kg edge" in s.lower() for s in (vr.support_sources or []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run", default="results/drafts/nshagrag")
    ap.add_argument("--out", default="results/rq3")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--src", action="store_true", help="corpus-sentence evidence (verifier_source)")
    ap.add_argument("--final", action="store_true", help="with --src: NS-HAGRAG verifier with the semantic-type rule")
    a = ap.parse_args()
    out = ROOT / a.out / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    assert_local_uri(os.environ["NEO4J_URI"])
    store = GraphStore(read_only=False)
    with store.session() as s:
        n_corpus = s.run("MATCH ()-[r:RELATION]->() WHERE r.provenance IS NULL SET r.provenance='corpus' "
                         "RETURN count(r) AS n").single()["n"]
    rows = load(ROOT / a.run / a.dataset)
    qids = sorted(rows)
    random.Random(42).shuffle(qids)
    half = len(qids) // 2
    build, test = sorted(qids[:half]), sorted(qids[half:])
    (out / "split.json").write_text(json.dumps({"seed": 42, "build": build, "test": test}))

    umls = UMLSOntologyTyped(umls_dir=os.environ.get("UMLS_DIR", "data/umls/"), load_mrhier=True,
                             mrhier_sabs=("MSH", "RXNORM", "SNOMEDCT_US"),
                             mrrel_max_rows=2_000_000, mrhier_max_rows=5_000_000)
    ver = NLIVerifier(store, umls, NLI(), lifting="strict", lifted_edges_hierarchical_only=True)
    if a.src:
        from nshagrag.source_index import SourceIndex
        from nshagrag.umls_db import UMLSDB
        from nshagrag.verifier_source import SharedConfirmer, SourceSentenceVerifier
        from nshagrag.llm import load_generator
        pipe = load_generator("fp16")
        ver = SourceSentenceVerifier(store, umls, ver.nli, SourceIndex(ROOT / "data/source_index"), UMLSDB(),
                                     SharedConfirmer(pipe.model, pipe.tokenizer), lifting="strict", lifted_edges_hierarchical_only=True)
        if a.final:
            from nshagrag.verifier import SoftTypeView, NSVerifier
            ver = NSVerifier(store, SoftTypeView(umls), ver.nli, ver.si, ver.udb, ver.confirmer,
                                        lifting="strict", lifted_edges_hierarchical_only=True)
    qe = QueryEngine(store, llm=None)
    ev_cache = {i: qe.retrieve_hierarchical_info(rows[i]["question"], k=5) for i in qids}

    def claims(i):
        return [Claim(subject=d["subject"], relation=d["relation"], object=d["object"], polarity=d["polarity"] == "+")
                for d in rows[i]["verification_details"]]

    def verify(ids):
        res = []
        for i in ids:
            cl = claims(i)
            for j, (c, vr) in enumerate(zip(cl, ver.verify(cl, ev_cache[i]))):
                res.append((f"{i}:{j}", c, vr))
        return res

    t0_state, table, inserted_keys = {}, [], set()
    for t in range(a.rounds + 1):
        calls0 = ver.n_lift_calls
        res = verify(test)
        calls = ver.n_lift_calls - calls0
        st = {cid: state_dhui(vr) for cid, _, vr in res}
        if t == 0:
            t0_state = dict(st)
        cnt = Counter(st.values())
        with open(out / "test_states.jsonl", "a" if t else "w") as f:
            for cid, c, vr in res:
                f.write(json.dumps({"round": t, "cid": cid, "state": st[cid], "via_inserted": via_inserted(vr),
                                    "reason": vr.reason}) + "\n")
        new = []
        if t < a.rounds:
            with store.session() as s:
                for cid, c, vr in verify(build):
                    if state_dhui(vr) != "H" or via_inserted(vr) or not c.polarity:
                        continue
                    key = (c.subject, c.relation.upper(), c.object)
                    if key in inserted_keys:
                        continue
                    inserted_keys.add(key)
                    wt = next((x.split(": ", 1)[1] for x in vr.support_sources if x.startswith("Lift witness: ")), None)
                    s.run("""MERGE (a:Entity {name:$s}) ON CREATE SET a.provenance='ontology_lifted', a.round=$t
                             MERGE (b:Entity {name:$o}) ON CREATE SET b.provenance='ontology_lifted', b.round=$t
                             CREATE (a)-[:RELATION {type:$rel, provenance:'ontology_lifted', round:$t,
                                                    witness_type:$wt, description:$why}]->(b)""",
                          s=c.subject, o=c.object, rel=c.relation.upper(), t=t + 1, wt=wt, why=vr.reason[:2000]).consume()
                    new.append({"round": t + 1, "build_claim": cid, "subject": c.subject, "relation": c.relation.upper(),
                                "object": c.object, "witness_type": wt, "reason": vr.reason})
            with open(out / f"inserted_edges_round{t+1}.jsonl", "w") as f:
                for e in new:
                    f.write(json.dumps(e) + "\n")
        row = {"round": t, "graph": f"G{t}", "test_claims": len(res), "corpus_direct_D": cnt.get("D", 0),
               "supported_via_inserted_edges": sum(1 for _, _, vr in res if via_inserted(vr)),
               "H_by_lifting": sum(1 for _, _, vr in res if state_dhui(vr) == "H" and not via_inserted(vr)),
               "novel_N": cnt.get("N", 0), "unsupported_U": cnt.get("U", 0), "inadmissible_I": cnt.get("I", 0),
               "promoted_to_D": sum(1 for k, v in st.items() if v == "D" and t0_state.get(k) != "D"),
               "lifting_calls_test": calls, "edges_in_graph_ontology_lifted": len(inserted_keys) - len(new),
               "edges_inserted_after_round": len(new)}
        table.append(row)
        print(json.dumps(row), flush=True)
    with open(out / "rounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (out / "summary.json").write_text(json.dumps({"dataset": a.dataset, "run": a.run, "corpus_edges_marked": n_corpus,
                                                  "n_build_q": len(build), "n_test_q": len(test), "rounds": table},
                                                 indent=2))


if __name__ == "__main__":
    main()
