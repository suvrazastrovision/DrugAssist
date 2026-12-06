"""Disk-backed keyword search over the bulk passage database with SQLite FTS5.

Replaces in-memory BM25 for the full corpus: the index lives in keyword.sqlite3 and only
the top results are loaded. Ranking is SQLite's built-in BM25 over identity, section and
passage text (the same fields the in-memory retriever scores).
"""

import json
import sqlite3

from src.preprocessing.chunking import Chunk
from src.retrieval.base import SearchResult, tokenize

FTS_TABLE = "passages_fts"
# Question words only; negations and clinical terms are kept.
STOPWORDS = frozenset("""
a about an and any are as at be by can could do does for from how i if in is it its listed
me my of on or should tell that the there this to was what when which who why will with you
""".split())


def ensure_fts(db):
    """Create and (re)build the FTS5 index if it does not cover every passage.

    db is a writable sqlite3 connection to keyword.sqlite3. Returns True if it rebuilt.
    """
    db.execute(f"""CREATE VIRTUAL TABLE IF NOT EXISTS {FTS_TABLE} USING fts5(
        identity, section, text, content='passages', content_rowid='rowid',
        tokenize='unicode61 remove_diacritics 2')""")
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    passages = db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    indexed = db.execute("SELECT value FROM meta WHERE key='fts_passages'").fetchone()
    if indexed and int(indexed[0]) == passages:
        return False
    with db:
        db.execute(f"INSERT INTO {FTS_TABLE}({FTS_TABLE}) VALUES('rebuild')")
        db.execute("INSERT OR REPLACE INTO meta VALUES ('fts_passages', ?)", (str(passages),))
    return True


def match_expression(query):
    """Turn a question into an FTS5 OR-query of quoted terms, or None if nothing is left."""
    terms = []
    for term in tokenize(query):
        if term not in STOPWORDS and term not in terms:
            terms.append(term)
    return " OR ".join(f'"{term}"' for term in terms) or None


class FTSRetriever:
    """Keyword retriever with the shared search(query, k, filters) contract."""

    FILTERS = {"set_id", "section"}

    def __init__(self, db):
        """Use an open connection to a keyword.sqlite3 that already has its FTS index."""
        self.db = db
        indexed = db.execute("SELECT value FROM meta WHERE key='fts_passages'").fetchone()
        passages = db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        if not indexed or int(indexed[0]) != passages:
            raise ValueError("Keyword index is missing or stale; run build_bulk_index.py --fts-only")

    def search(self, query, k=10, filters=None):
        """Return up to k passages ranked by FTS5 BM25 (higher score is better)."""
        if k < 1:
            raise ValueError("k must be positive")
        expression = match_expression(query)
        if expression is None:
            return []
        filters = filters or {}
        if set(filters) - self.FILTERS:
            raise ValueError("Unsupported keyword filter")
        # With a label-set filter, drive the join from the passages index (CROSS JOIN fixes
        # the order) so only that label's rows are matched; otherwise start from FTS matches.
        if "set_id" in filters:
            source = f"passages p CROSS JOIN {FTS_TABLE} ON {FTS_TABLE}.rowid = p.rowid"
        else:
            source = f"{FTS_TABLE} JOIN passages p ON p.rowid = {FTS_TABLE}.rowid"
        sql = [f"SELECT p.chunk, bm25({FTS_TABLE}) AS rank FROM {source} WHERE {FTS_TABLE} MATCH ?"]
        params = [expression]
        for field in sorted(filters):
            values = filters[field]
            values = list(values) if isinstance(values, (list, tuple, set)) else [values]
            if not values:
                return []
            sql.append(f"AND p.{field} IN ({','.join('?' * len(values))})")
            params.extend(values)
        sql.append("ORDER BY rank, p.chunk_id LIMIT ?")
        params.append(k)
        try:
            rows = self.db.execute(" ".join(sql), params).fetchall()
        except sqlite3.OperationalError as exc:
            raise ValueError(f"Keyword search failed: {exc}") from None
        return [SearchResult(Chunk(**json.loads(payload)), -float(rank)) for payload, rank in rows]
