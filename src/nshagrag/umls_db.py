import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from nltk.stem import PorterStemmer

DB = Path(__file__).resolve().parents[2] / "data" / "umls_2025AB.sqlite"
_ps = PorterStemmer()
SAB_RANK = {"MSH": 0, "SNOMEDCT_US": 1, "RXNORM": 2, "NCI": 3}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


def stem_key(n: str) -> str:
    return " ".join(_ps.stem(w) for w in n.split())


class UMLSDB:
    def __init__(self, path: Path = DB):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} missing: run scripts/build_umls_db.py")
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)

    def _q(self, sql, args=()):
        return self.con.execute(sql, args).fetchall()

    @lru_cache(maxsize=200_000)
    def ground(self, name: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        n = norm(name)
        if not n:
            return None, None, None
        for tier, col, key in (("exact", "norm", n), ("stem", "stem", stem_key(n))):
            rows = self._q(f"SELECT cui, sab, ispref, str FROM conso WHERE {col}=?", (key,))
            if rows:
                rows.sort(key=lambda r: (r[2] != "Y", SAB_RANK.get(r[1], 9), r[0]))
                return rows[0][0], tier, rows[0][3]
        return None, None, None

    @lru_cache(maxsize=200_000)
    def preferred_name(self, cui: str) -> Optional[str]:
        rows = self._q("SELECT str, sab, ispref, tty FROM conso WHERE cui=?", (cui,))
        if not rows:
            return None
        rows.sort(key=lambda r: (r[2] != "Y", r[3] not in ("PT", "MH", "PN"), SAB_RANK.get(r[1], 9), len(r[0])))
        return rows[0][0]

    @lru_cache(maxsize=200_000)
    def synonyms(self, cui: str, limit: int = 40) -> Tuple[str, ...]:
        rows = self._q("SELECT DISTINCT norm FROM conso WHERE cui=?", (cui,))
        vals = sorted({r[0] for r in rows if r[0] and len(r[0]) >= 3}, key=lambda s: (len(s), s))
        return tuple(vals[:limit])

    @lru_cache(maxsize=200_000)
    def semtypes(self, cui: str) -> Tuple[Tuple[str, str], ...]:
        return tuple(sorted(set(self._q("SELECT tui, sty FROM sty WHERE cui=?", (cui,)))))

    @lru_cache(maxsize=500_000)
    def relas(self, s_cui: str, o_cui: str) -> Tuple[Tuple[str, str], ...]:
        return tuple(sorted(set(self._q("SELECT rela, sab FROM rel WHERE cui2=? AND cui1=?", (s_cui, o_cui)))))

    @lru_cache(maxsize=200_000)
    def aui_to_cui(self, aui: str) -> Optional[str]:
        r = self._q("SELECT cui FROM conso WHERE aui=? LIMIT 1", (aui,))
        return r[0][0] if r else None

    @lru_cache(maxsize=100_000)
    def ancestors(self, cui: str, k: int = 4, skip_top: int = 2) -> Tuple[Tuple[str, int, str], ...]:
        best: Dict[str, Tuple[int, str]] = {}
        for _aui, sab, ptr in self._q("SELECT aui, sab, ptr FROM hier WHERE cui=?", (cui,)):
            path = [p for p in ptr.split(".") if p]
            usable = path[skip_top:]
            for hop, a in enumerate(reversed(usable), start=1):
                acui = self.aui_to_cui(a)
                if not acui or acui == cui:
                    continue
                if acui not in best or hop < best[acui][0]:
                    best[acui] = (hop, sab)
        out = sorted(((c, h, s) for c, (h, s) in best.items()), key=lambda x: (x[1], x[0]))
        return tuple(out[:k])
