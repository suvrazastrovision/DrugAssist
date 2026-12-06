"""Read side of the full-corpus index: Chroma vectors joined to SQLite passages."""

import json
import os
import sqlite3
from pathlib import Path

from src.preprocessing.chunking import Chunk

FILTER_FIELDS = {"set_id", "section", "effective_time"}


class BulkVectorStore:
    """Vector search over a bulk build, with the same query() contract as ChromaStore."""

    def __init__(self, paths, embedder):
        """Open the passage database read-only and the single bulk Chroma collection."""
        self.embedder = embedder
        keyword_db = Path(paths["keyword_db"])
        if not keyword_db.is_file():
            raise FileNotFoundError(f"Bulk passage database is missing: {keyword_db}")
        self.db = sqlite3.connect(keyword_db.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.identity = self.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0]
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            str(paths["chroma_dir"]), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = client.get_collection("fda_bulk_" + self.identity[:24], embedding_function=None)
        if (self.collection.metadata or {}).get("identity") != self.identity:
            raise ValueError("Chroma collection does not belong to this passage database")
        if embedder is not None and self.collection.count() != self.passage_count():
            raise ValueError("Bulk index is incomplete: vector and passage counts differ")

    def passage_count(self):
        """Return the number of stored passages."""
        return self.db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]

    def chunks_by_id(self, ids):
        """Return Chunk objects for the given ids, in the given order (missing ids skipped)."""
        found = {}
        for start in range(0, len(ids), 500):
            part = ids[start : start + 500]
            marks = ",".join("?" * len(part))
            for chunk_id, payload in self.db.execute(
                f"SELECT chunk_id, chunk FROM passages WHERE chunk_id IN ({marks})", part
            ):
                found[chunk_id] = Chunk(**json.loads(payload))
        return [found[i] for i in ids if i in found]

    def iter_chunks(self):
        """Yield every stored passage as a Chunk, in chunk_id order."""
        for (payload,) in self.db.execute("SELECT chunk FROM passages ORDER BY chunk_id"):
            yield Chunk(**json.loads(payload))

    def query(self, query, k, filters=None):
        """Return (Chunk, cosine similarity) pairs for the nearest passages."""
        if k < 1:
            raise ValueError("k must be positive")
        where = None
        if filters:
            if set(filters) - FILTER_FIELDS:
                raise ValueError("Unsupported bulk metadata filter")
            clauses = [{key: {"$in": list(value)} if isinstance(value, (list, tuple)) else value}
                       for key, value in filters.items()]
            where = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        total = self.collection.count()
        if not total:
            return []
        result = self.collection.query(
            query_embeddings=[list(map(float, self.embedder.encode([query])[0]))],
            n_results=min(k, total), where=where, include=["distances"],
        )
        ids, distances = result["ids"][0], result["distances"][0]
        chunks = {c.chunk_id: c for c in self.chunks_by_id(ids)}
        return [(chunks[i], 1 - float(d)) for i, d in zip(ids, distances, strict=True) if i in chunks]

    def close(self):
        """Close the passage database."""
        self.db.close()
