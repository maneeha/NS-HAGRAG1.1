import os
import re
import sqlite3
import sys
import time
from pathlib import Path

from nltk.stem import PorterStemmer

UMLS = Path(os.environ.get("UMLS_DIR", "data/umls/"))
OUT = Path(__file__).resolve().parents[1] / "data" / "umls_2025AB.sqlite"
CONSO_SABS = {"MSH", "SNOMEDCT_US", "NCI", "RXNORM"}
HIER_SABS = {"MSH", "SNOMEDCT_US", "RXNORM"}
_ps = PorterStemmer()


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


def stem_key(n):
    return " ".join(_ps.stem(w) for w in n.split())


def batched_insert(con, sql, rows_iter, label, B=200_000):
    t = time.time(); n = 0; buf = []
    for r in rows_iter:
        buf.append(r)
        if len(buf) >= B:
            con.executemany(sql, buf); n += len(buf); buf = []
            print(f"  {label}: {n:,} rows ({time.time()-t:.0f}s)", flush=True)
    if buf:
        con.executemany(sql, buf); n += len(buf)
    con.commit()
    print(f"{label}: {n:,} rows in {time.time()-t:.0f}s", flush=True)
    return n


def conso_rows():
    with open(UMLS / "MRCONSO.RRF", encoding="utf-8") as f:
        for line in f:
            x = line.rstrip("\n").split("|")
            if x[1] != "ENG" or x[11] not in CONSO_SABS:
                continue
            n = norm(x[14])
            yield (x[0], x[7], x[11], x[12], x[6], x[14], n, stem_key(n))


def hier_rows():
    with open(UMLS / "MRHIER.RRF", encoding="utf-8") as f:
        for line in f:
            x = line.rstrip("\n").split("|")
            if x[4] in HIER_SABS and x[6]:
                yield (x[0], x[1], x[4], x[6])


def rel_rows():
    with open(UMLS / "MRREL.RRF", encoding="utf-8") as f:
        for line in f:
            x = line.rstrip("\n").split("|")
            if x[7]:
                yield (x[0], x[4], x[7], x[10])


def sty_rows():
    with open(UMLS / "MRSTY.RRF", encoding="utf-8") as f:
        for line in f:
            x = line.rstrip("\n").split("|")
            yield (x[0], x[1], x[3])


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    con.executescript("""
        PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=MEMORY; PRAGMA cache_size=-2000000;
        CREATE TABLE conso(cui TEXT, aui TEXT, sab TEXT, tty TEXT, ispref TEXT, str TEXT, norm TEXT, stem TEXT);
        CREATE TABLE hier(cui TEXT, aui TEXT, sab TEXT, ptr TEXT);
        CREATE TABLE rel(cui1 TEXT, cui2 TEXT, rela TEXT, sab TEXT);
        CREATE TABLE sty(cui TEXT, tui TEXT, sty TEXT);
    """)
    batched_insert(con, "INSERT INTO sty VALUES (?,?,?)", sty_rows(), "sty")
    batched_insert(con, "INSERT INTO conso VALUES (?,?,?,?,?,?,?,?)", conso_rows(), "conso")
    batched_insert(con, "INSERT INTO hier VALUES (?,?,?,?)", hier_rows(), "hier")
    batched_insert(con, "INSERT INTO rel VALUES (?,?,?,?)", rel_rows(), "rel", B=500_000)
    t = time.time()
    con.executescript("""
        CREATE INDEX conso_norm ON conso(norm);
        CREATE INDEX conso_stem ON conso(stem);
        CREATE INDEX conso_cui ON conso(cui);
        CREATE INDEX conso_aui ON conso(aui);
        CREATE INDEX hier_cui ON hier(cui);
        CREATE INDEX rel_pair ON rel(cui2, cui1);
        CREATE INDEX sty_cui ON sty(cui);
    """)
    con.commit(); con.close()
    tmp.rename(OUT)
    print(f"indexes in {time.time()-t:.0f}s; wrote {OUT}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
