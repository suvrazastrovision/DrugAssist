"""Read side of the full-corpus index: Chroma vectors joined to SQLite passages."""

import json
import os
import sqlite3
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from threading import RLock

import numpy as np

from src.preprocessing.chunking import Chunk

FILTER_FIELDS = {"set_id", "section", "effective_time"}


class BulkVectorStore:
    """Vector search over a bulk build, with the same query() contract as ChromaStore."""

    def __init__(self, paths, embedder, exact_max=5000):
        """Open the passage database read-only and the single bulk Chroma collection.

        Filters that leave at most exact_max passages are searched exactly instead of via HNSW.
        """
        self.embedder, self.exact_max = embedder, exact_max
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
        vector = np.asarray(self.embedder.encode([query])[0], dtype=np.float32)
        candidates = self.filtered_ids(filters) if filters and "set_id" in filters else None
        if candidates is not None:
            # Small label-set filters: exact cosine over just those vectors. Filtered HNSW
            # search gets slow and loses recall when few nodes pass the filter.
            return self.exact(vector, candidates, k)
        result = self.collection.query(
            query_embeddings=[vector.tolist()], n_results=min(k, total), where=where, include=["distances"],
        )
        ids, distances = result["ids"][0], result["distances"][0]
        chunks = {c.chunk_id: c for c in self.chunks_by_id(ids)}
        return [(chunks[i], 1 - float(d)) for i, d in zip(ids, distances, strict=True) if i in chunks]

    def filtered_ids(self, filters):
        """Return chunk ids passing the filters, or None if there are too many for exact search."""
        sql, params = ["SELECT chunk_id FROM passages WHERE 1"], []
        for field in ("set_id", "section"):
            if field in filters:
                values = filters[field]
                values = list(values) if isinstance(values, (list, tuple, set)) else [values]
                sql.append(f"AND {field} IN ({','.join('?' * len(values))})")
                params.extend(values)
        sql.append("LIMIT ?")
        params.append(self.exact_max + 1)
        ids = [row[0] for row in self.db.execute(" ".join(sql), params)]
        if "effective_time" in filters or len(ids) > self.exact_max:
            return None
        return ids

    def exact(self, vector, ids, k):
        """Rank the given passages by exact cosine similarity to the query vector."""
        if not ids:
            return []
        rows = self.collection.get(ids=ids, include=["embeddings"])
        matrix = np.asarray(rows["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1) * max(float(np.linalg.norm(vector)), 1e-12)
        scores = matrix @ vector / np.maximum(norms, 1e-12)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], rows["ids"][i]))[:k]
        chunks = {c.chunk_id: c for c in self.chunks_by_id([rows["ids"][i] for i in order])}
        return [(chunks[rows["ids"][i]], float(scores[i])) for i in order if rows["ids"][i] in chunks]

    def close(self):
        """Close the passage database."""
        self.db.close()


class LazyDocuments(Mapping):
    """Read-only {document_id: normalized document} backed by the bulk passage database.

    The answer writer needs full section text, but 41k labels don't belong in memory, so
    documents load on demand with a small LRU cache. Uses its own thread-safe connection.
    """

    def __init__(self, keyword_db, cache_size=256):
        """Open a separate read-only connection to keyword.sqlite3."""
        self.db = sqlite3.connect(Path(keyword_db).as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.cache, self.cache_size, self.lock = OrderedDict(), cache_size, RLock()

    def __getitem__(self, document_id):
        """Return one normalized document or raise KeyError."""
        with self.lock:
            if document_id in self.cache:
                self.cache.move_to_end(document_id)
                return self.cache[document_id]
            row = self.db.execute(
                "SELECT document FROM documents WHERE document_id=?", (document_id,)
            ).fetchone()
            if row is None:
                raise KeyError(document_id)
            document = json.loads(row[0])
            self.cache[document_id] = document
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            return document

    def __contains__(self, document_id):
        """Check existence without loading the document."""
        with self.lock:
            return self.db.execute(
                "SELECT 1 FROM documents WHERE document_id=?", (document_id,)
            ).fetchone() is not None

    def __iter__(self):
        """Iterate document ids (loads ids only)."""
        with self.lock:
            ids = [row[0] for row in self.db.execute("SELECT document_id FROM documents")]
        return iter(ids)

    def __len__(self):
        """Return the number of stored documents."""
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    def close(self):
        """Close the connection."""
        self.db.close()
