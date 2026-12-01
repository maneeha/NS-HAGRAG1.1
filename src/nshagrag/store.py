import os
import pickle
import sys
from pathlib import Path
from urllib.parse import urlparse

import neo4j
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from .chnsw import ArchRAGCHNSW

CHECKPOINT_DIR = os.environ.get("HAGRAG_CHECKPOINTS", "data/hagrag")


def _register_main_class():
    main = sys.modules["__main__"]
    if not hasattr(main, "ArchRAGCHNSW"):
        setattr(main, "ArchRAGCHNSW", ArchRAGCHNSW)


def assert_local_uri(uri: str):
    host = urlparse(uri).hostname
    if host not in ("127.0.0.1", "localhost"):
        raise RuntimeError(f"Refusing non-local Neo4j URI: {uri}")


class GraphStore:
    def __init__(self, checkpoint_dir: str = CHECKPOINT_DIR, neo4j_uri: str = None,
                 neo4j_user: str = None, neo4j_password: str = None, read_only: bool = True):
        uri = neo4j_uri or os.environ["NEO4J_URI"]
        assert_local_uri(uri)
        self.read_only = read_only
        self.driver = GraphDatabase.driver(
            uri, auth=(neo4j_user or os.environ["NEO4J_USER"],
                       neo4j_password or os.environ["NEO4J_PASSWORD"]),
            notifications_min_severity="OFF")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.entity_embeddings = {}
        self.hierarchical_communities = {}
        self.chnsw_index = None
        self._load_checkpoints()

    def session(self):
        mode = neo4j.READ_ACCESS if self.read_only else neo4j.WRITE_ACCESS
        return self.driver.session(default_access_mode=mode)

    def _load_checkpoints(self):
        files = {n: self.checkpoint_dir / n for n in
                 ("entity_embeddings.pkl", "hierarchical_communities.pkl", "chnsw_index.pkl")}
        missing = [str(p) for p in files.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Checkpoint files missing (will not rebuild): {missing}")
        _register_main_class()
        with open(files["entity_embeddings.pkl"], "rb") as f:
            self.entity_embeddings = pickle.load(f)
        with open(files["hierarchical_communities.pkl"], "rb") as f:
            self.hierarchical_communities = pickle.load(f)
        with open(files["chnsw_index.pkl"], "rb") as f:
            self.chnsw_index = pickle.load(f)

    def get_neo4j_entity_count(self) -> int:
        with self.session() as s:
            return s.run("MATCH (e:Entity) RETURN count(e) as count").single()["count"]

    def close(self):
        self.driver.close()
