"""Search session for the full-corpus index: hybrid by default, reranking on request."""

import time

from src.indexing.bulk_store import BulkVectorStore
from src.query_parser import QueryParser
from src.retrieval.base import tokenize
from src.retrieval.fts import FTSRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.semantic import SemanticRetriever

METHODS = ("dense", "keyword", "hybrid", "hybrid_rerank")


def label_aliases(store):
    """Return pseudo-documents {set_id, names} built from each label's identity line."""
    documents = []
    for set_id, identity in store.db.execute("SELECT set_id, MIN(identity) FROM passages GROUP BY set_id"):
        names = [part.strip() for part in identity.split(" | ") if part.strip()]
        documents.append({"kind": "fda_full", "document_id": set_id, "metadata": {"brand_name": names},
                          "sections": {}})
    return documents


class BulkQueryParser(QueryParser):
    """The existing literal parser, filtering by label set instead of document id.

    With ~41k labels there are far too many aliases to regex-scan per question, so only
    aliases whose first word appears in the question are checked.
    """

    def __init__(self, documents, known_names=()):
        """Build the alias map, then index aliases by their first word."""
        super().__init__(documents, known_names)
        self.by_first_word = {}
        for alias in self.drug_documents:
            words = tokenize(alias)
            if words:
                self.by_first_word.setdefault(words[0], []).append(alias)

    def drug_terms(self, query):
        """Return only aliases that could occur literally in the query."""
        return {alias for word in set(tokenize(query)) for alias in self.by_first_word.get(word, ())}

    def filters(self, parsed):
        """Return set_id and section filters for an unambiguous drug and topic."""
        filters = super().filters(parsed)
        if "document_id" in filters:
            filters["set_id"] = filters.pop("document_id")
        return filters


class BulkSearchSession:
    """Dense + FTS5 hybrid search; the cross-encoder loads only when first requested."""

    def __init__(self, paths, config, embedder, method=None, parse=True):
        """Open the index, keyword search and query parser from the production config."""
        api = config.get("api", {})
        self.method = method or api.get("method", "hybrid")
        if self.method not in METHODS:
            raise ValueError("Unknown bulk retrieval method")
        self.config, self.embedder = config, embedder
        self.store = BulkVectorStore(
            paths, embedder, exact_max=config.get("bulk", {}).get("exact_search_max_passages", 5000)
        )
        retrieval = config["retrieval"]
        self.retrievers = {"dense": SemanticRetriever(self.store), "keyword": FTSRetriever(self.store.db)}
        self.retrievers["hybrid"] = HybridRetriever(
            self.retrievers["keyword"], self.retrievers["dense"], candidates=retrieval["candidates"],
            **{key: retrieval[key] for key in ("fusion", "rrf_k", "alpha")},
        )
        self.parser = BulkQueryParser(label_aliases(self.store)) if parse else None
        if self.method == "hybrid_rerank":
            self.reranker()

    def reranker(self):
        """Load the pinned cross-encoder on first use and return it."""
        if "hybrid_rerank" not in self.retrievers:
            import torch

            from src.retrieval.reranker import CrossEncoderReranker

            torch.set_num_threads(4)
            settings = self.config["reranker"]
            candidates = self.config["api"].get("rerank_candidates", self.config["retrieval"]["candidates"])
            self.retrievers["hybrid_rerank"] = CrossEncoderReranker(
                self.retrievers["hybrid"], candidates=candidates, **settings
            )
        return self.retrievers["hybrid_rerank"]

    def search(self, question, k=5, rerank=False, method=None):
        """Return ranked passages plus the parsed filters and timing for one question."""
        if not question or not question.strip():
            raise ValueError("Enter a nonempty question")
        if not 1 <= k <= 100:
            raise ValueError("Choose k between 1 and 100")
        method = method or ("hybrid_rerank" if rerank else self.method)
        begin = time.perf_counter()
        filters = self.parser.filters(self.parser.parse(question)) if self.parser else {}
        rows = self.retrieve(question, k, filters, method)
        return {"method": method, "filters": filters, "results": rows,
                "latency_ms": (time.perf_counter() - begin) * 1000}

    def retrieve(self, question, k, filters, method):
        """Run one retrieval method with already-parsed filters.

        Like SearchSession, filters are never relaxed when nothing matches.
        """
        if method not in METHODS:
            raise ValueError("Unknown bulk retrieval method")
        retriever = self.reranker() if method == "hybrid_rerank" else self.retrievers[method]
        return retriever.search(question, k, filters)

    def close(self):
        """Close the passage database."""
        self.store.close()
