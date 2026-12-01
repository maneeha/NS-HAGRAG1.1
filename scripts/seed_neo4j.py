import json
import os
import sys
from urllib.parse import urlparse

from neo4j import GraphDatabase

BACKUP = os.path.join(os.environ.get("HAGRAG_CHECKPOINTS", "data/hagrag"), "neo4j_backup.json")


def main():
    uri = os.environ["NEO4J_URI"]
    host = urlparse(uri).hostname
    if host not in ("127.0.0.1", "localhost"):
        sys.exit(f"Refusing to write to non-local Neo4j: {uri}")

    backup = json.load(open(BACKUP, encoding="utf-8"))
    ents, rels = backup["entities"], backup["relationships"]

    drv = GraphDatabase.driver(uri, auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    with drv.session() as s:
        n = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        if n:
            sys.exit(f"Target database is not empty ({n} nodes); refusing to seed.")
        s.run("CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)").consume()
        s.run("CALL db.awaitIndexes(300)").consume()
        B = 1000
        for i in range(0, len(ents), B):
            s.run(
                """UNWIND $rows AS e
                   CREATE (:Entity {name: e.name, type: e.type, description: e.description,
                                    doc_id: e.doc_id, attributes: e.attributes})""",
                rows=ents[i:i + B],
            ).consume()
        for i in range(0, len(rels), B):
            s.run(
                """UNWIND $rows AS r
                   MATCH (source:Entity {name: r.source})
                   MATCH (target:Entity {name: r.target})
                   CREATE (source)-[:RELATION {type: r.type, description: r.description,
                                               doc_id: r.doc_id, attributes: r.attributes}]->(target)""",
                rows=rels[i:i + B],
            ).consume()
        ne = s.run("MATCH (e:Entity) RETURN count(e) AS c").single()["c"]
        nr = s.run("MATCH ()-[r:RELATION]->() RETURN count(r) AS c").single()["c"]
    drv.close()
    print(f"Seeded: {ne} entities (backup {len(ents)}), {nr} relations (backup {len(rels)})")
    if ne != len(ents) or nr != len(rels):
        sys.exit("COUNT MISMATCH")


if __name__ == "__main__":
    main()
