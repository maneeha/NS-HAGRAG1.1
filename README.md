# NS-HAGRAG

Code for *Proof-Conditioned Neurosymbolic Graph Retrieval-Augmented Generation for Verifiable Biomedical Question Answering*.

NS-HAGRAG generates an answer with hierarchical graph retrieval (HAGRAG), extracts subject–relation–object claims from it, assigns each claim an evidential state (directly supported, hierarchically supported, unsupported, semantically inadmissible) using the knowledge graph, UMLS, source sentences and hierarchical lifting, and regenerates the answer conditioned on these states.

## Layout

```
src/nshagrag/      package
  store.py, chnsw.py, query_engine.py   hierarchical graph store and C-HNSW retrieval
  llm.py                                generator loading and prompting
  claims.py                             claim extraction
  verifier_base.py                      UMLS ontology, graph and lifting checks
  verifier_nli.py                       entailment-based evidence checks, claim states
  verifier_source.py                    source-sentence evidence
  verifier.py                           NS-HAGRAG verifier (semantic-type rule, check records)
  verifier_external.py                  question source text and PubMed evidence (claim-state analysis)
  regen.py, regen_constrained.py        evidence reweighting and proof-conditioned regeneration
  source_index.py, umls_db.py           sentence index (dense + BM25) and UMLS lookup
  metrics.py                            ROUGE / F1
scripts/           pipeline and experiments
config/            relation compatibility and semantic-type constraints
tests/             unit tests
```

## Requirements

- Python 3.11, a CUDA GPU (Llama-3.1-8B-Instruct in fp16, PubMedBERT-MNLI-MedNLI)
- `pip install -r requirements.txt`
- Neo4j 5.26 (a local instance; `scripts/neo4j_local.sh` starts one with Apptainer)
- Hugging Face access to `meta-llama/Meta-Llama-3.1-8B-Instruct`

## Data (not included)

| Item | Location (default) | Environment variable |
|---|---|---|
| UMLS 2025AB RRF files (MRCONSO, MRSTY, MRREL, MRHIER, SRSTRE1); requires a UMLS licence | `data/umls/` | `UMLS_DIR` |
| HAGRAG checkpoints: `entity_embeddings.pkl`, `hierarchical_communities.pkl`, `chnsw_index.pkl`, `neo4j_backup.json` | `data/hagrag/` | `HAGRAG_CHECKPOINTS` |
| Question sets `pubmedqa_ai.jsonl`, `pubmedqa_o.jsonl`, `bioasq.jsonl` (one JSON object per line with `question`, `answer`, `context`) | `data/datasets/` | `DATASET_DIR` |
| Article PDFs for the source-sentence index | `data/pdfs/` | `CORPUS_PDF_DIR` |
| Neo4j credentials | — | `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` |
| NCBI E-utilities API key (optional) | `.env` | `NCBI_API_KEY` |

## Pipeline

Run from the repository root. Each step reads the previous step's output under `results/`.

```bash
# 1. Resources
python scripts/build_umls_db.py                 # data/umls_2025AB.sqlite
python scripts/extract_pdfs.py                  # data/source_texts.jsonl
python scripts/build_source_index.py            # data/source_index/
source scripts/neo4j_local.sh && neo4j_start /tmp/neo4j 7687
python scripts/seed_neo4j.py                    # load the graph into the local Neo4j

# 2. Draft answers, claims and claim states (per dataset: pubmedqa_ai, pubmedqa_o, bioasq)
python scripts/generate_and_verify.py --dataset bioasq --verifier nshagrag --out results/drafts/bioasq
python scripts/verify_claims.py --dataset bioasq                  # results/verified/
python scripts/regenerate.py --dataset bioasq --cut 80 --cut_all   # results/answers/ (final answers)

# 3. Claim states with question source text and PubMed abstracts
python scripts/pubmed_fetch.py && python scripts/pubmed_index.py
python scripts/verify_all_evidence.py --dataset bioasq            # results/verified_all_evidence/

# 4. Experiments
python scripts/build_stress_set.py && python scripts/build_stress_set_clean.py
python scripts/stress_test.py results/stress
python scripts/stress_test_all_evidence.py
python scripts/baseline_nli_revise.py --dataset bioasq            # HAGRAG + NLI-Revise
python scripts/ablation.py --variant no_symbolic                  # see --help for variants
python scripts/rq1_graph_evidence.py && python scripts/rq1_profile.py
python scripts/rq3_expansion.py --dataset bioasq --rounds 3 --src --final --run results/drafts/nshagrag
```

Graph-expansion experiments (RQ3) write to the Neo4j instance; use a separate copy of the database for each run.

## Tests

```bash
PYTHONPATH=src pytest tests
```
