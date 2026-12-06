"""Full-corpus search service: the existing SearchService logic over the bulk index.

Enabled with DRUGASSIST_CORPUS=bulk. Hybrid search is the default; callers can request
cross-encoder reranking per question (slower, more precise).
"""

import math
import os
from threading import RLock

from src.embeddings.embedder import OpenAIEmbedder
from src.indexing.bulk_store import LazyDocuments
from src.retrieval.bulk_session import BulkSearchSession
from src.services.search_service import SearchService, ServiceUnavailable
from src.utils.config import bulk_paths, load_production_config


class BulkSessionAdapter:
    """Gives BulkSearchSession the SearchSession interface that SearchService relies on."""

    def __init__(self, session, snapshot_id):
        """Wrap a session; method names follow SearchService's score kinds."""
        self.session, self.snapshot_id = session, snapshot_id
        self.embedder, self.store = session.embedder, session.store
        fusion = session.config["retrieval"]["fusion"]
        names = {"hybrid": f"hybrid_{fusion}", "keyword": "bm25"}
        self.base_method = names.get(session.method, session.method)
        self.rerank = False

    @property
    def method(self):
        """Return the scoring method of the current request."""
        return "hybrid_rerank" if self.rerank else self.base_method

    def search(self, question, k, filters):
        """Run the session's retriever with SearchService's parsed filters."""
        method = "hybrid_rerank" if self.rerank else self.session.method
        rows = self.session.retrieve(question, k, filters, method)
        return {"results": [{"rank": i, "score": row.score, **row.chunk.to_dict()}
                            for i, row in enumerate(rows, 1)]}


class BulkSearchService(SearchService):
    """SearchService over the full corpus, with optional per-request reranking."""

    def __init__(self, session, documents, snapshot_id, *, min_score, threshold_method, rerank_min_score):
        """Validate both score cutoffs and reuse the session's label-set query parser."""
        self.session = BulkSessionAdapter(session, snapshot_id)
        if threshold_method != self.session.method:
            raise ValueError("The threshold must name the active scoring method")
        for value in (min_score, rerank_min_score):
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError("The experimental threshold must be finite")
        self.default_min_score, self.rerank_min_score = min_score, rerank_min_score
        self.min_score = min_score
        self.documents, self.parser, self.lock = documents, session.parser, RLock()

    def health(self):
        """Verify vector and passage counts match and report label and passage totals."""
        try:
            with self.lock:
                store = self.session.store
                chunks = store.passage_count()
                if store.collection.count() != chunks:
                    raise ValueError("The index is incomplete")
                labels = store.db.execute("SELECT COUNT(*) FROM labels_done").fetchone()[0]
            return {"status": "ready", "chromadb": "connected", "indexed_chunks": chunks,
                    "indexed_documents": labels}
        except Exception:  # noqa: BLE001 -- Public service boundary; redact database details.
            raise ServiceUnavailable() from None

    def search(self, query, k=5, rerank=False):
        """Search with hybrid ranking, or with cross-encoder reranking when requested."""
        with self.lock:
            self.session.rerank = bool(rerank)
            self.min_score = self.rerank_min_score if rerank else self.default_min_score
            try:
                return super().search(query, k)
            finally:
                self.session.rerank, self.min_score = False, self.default_min_score

    def close(self):
        """Close the embedder, passage database and document reader."""
        try:
            super().close()
        finally:
            self.session.store.close()
            close = getattr(self.documents, "close", None)
            if close is not None:
                close()


def build_bulk_search_service():
    """Load the production configuration and open the full-corpus index.

    DRUGASSIST_BULK_INDEX_DIR selects an index folder inside the workspace (for example a
    benchmark sample); otherwise the configured production index is used.
    """
    config = load_production_config()
    paths = bulk_paths(config, os.getenv("DRUGASSIST_BULK_INDEX_DIR") or None)
    embedding = {key: value for key, value in config["embedding"].items() if key != "provider"}
    embedder = OpenAIEmbedder(**embedding, cache=paths["embedding_cache"])
    session = BulkSearchSession(paths, config, embedder)
    documents = LazyDocuments(paths["keyword_db"])
    if not len(documents):
        raise ValueError("Bulk index has no stored documents; run build_bulk_index.py --documents-only")
    snapshot_id = (session.store.collection.metadata or {}).get("snapshot_id", "unknown")
    api = dict(config["api"])
    return BulkSearchService(
        session, documents, snapshot_id, min_score=api["min_score"],
        threshold_method=api["threshold_method"], rerank_min_score=api["rerank_min_score"],
    )
