"""Bulk index read side and benchmark maths, offline."""

from pathlib import Path

import pytest

from src.evaluation.bulk_benchmark import extrapolate, fixed_queries, label_name, linear_fit, percentile
from src.indexing.bulk_store import BulkVectorStore
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.semantic import SemanticRetriever
from tests.test_bulk_build import CountingEmbedder, make_records, make_workspace, run


class QueryEmbedder(CountingEmbedder):
    """Same fake vector space as the build, so stored and query vectors are comparable."""


@pytest.fixture
def built(tmp_path, record):
    records = make_records(record)
    workspace = make_workspace(tmp_path, records, selected={1, 2, 3})
    result, paths = run(workspace, CountingEmbedder())
    assert result["status"] == "complete"
    store = BulkVectorStore(paths, QueryEmbedder())
    yield store, records, result
    store.close()


def test_query_returns_stored_chunks_and_respects_filters(built):
    store, records, result = built
    assert store.passage_count() == result["passages"]
    rows = store.query("warnings for test compound", 5)
    assert 0 < len(rows) <= 5
    assert all(-1.0 <= score <= 1.0001 for _, score in rows)
    target = records[1]["set_id"]
    filtered = store.query("warnings", 50, {"set_id": target})
    assert filtered and {chunk.set_id for chunk, _ in filtered} == {target}
    sections = store.query("warnings", 50, {"section": ["warnings"]})
    assert {chunk.section for chunk, _ in sections} == {"warnings"}
    with pytest.raises(ValueError, match="Unsupported"):
        store.query("x", 5, {"document_id": "y"})


def test_existing_retrievers_work_on_bulk_store(built):
    store, _, result = built
    chunks = list(store.iter_chunks())
    assert len(chunks) == result["passages"]
    assert store.chunks_by_id([chunks[1].chunk_id, "missing", chunks[0].chunk_id]) == [chunks[1], chunks[0]]
    hybrid = HybridRetriever(BM25Retriever(chunks), SemanticRetriever(store), candidates=10)
    rows = hybrid.search("warnings test compound", 5)
    assert 0 < len(rows) <= 5


def test_incomplete_index_is_rejected(built):
    store, _, _ = built
    store.collection.delete(ids=[store.collection.get(include=[], limit=1)["ids"][0]])
    keyword_db = Path(store.db.execute("PRAGMA database_list").fetchone()[2])
    with pytest.raises(ValueError, match="incomplete"):
        paths = {"keyword_db": keyword_db, "chroma_dir": keyword_db.parent / "chroma"}
        BulkVectorStore(paths, QueryEmbedder())


def test_fixed_queries_are_deterministic_and_answerable():
    labels = {
        "b": {"identity": "Brand B | GENERIC B", "sections": {"warnings", "adverse_reactions"}},
        "a": {"identity": "Brand A | GENERIC A", "sections": {"dosage_and_administration"}},
        "c": {"identity": "Brand C", "sections": {"description"}},
    }
    first, second = fixed_queries(labels, 6), fixed_queries(labels, 6)
    assert first == second and len(first) == 6
    assert {q["set_id"] for q in first} == {"a", "b"}
    for query in first:
        assert set(query["sections"]) <= labels[query["set_id"]]["sections"]
        assert label_name(labels[query["set_id"]]["identity"]) in query["question"]
    assert fixed_queries({"c": labels["c"]}) == []


def test_percentile_and_extrapolation():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert linear_fit([(0, 1), (10, 21)]) == (1, 2)
    result = extrapolate([(2000, 100), (10000, 500)], 2_000_000)
    assert result["per_passage"] == pytest.approx(0.05)
    assert result["projected"] == pytest.approx(100_000)
    with pytest.raises(ValueError):
        linear_fit([(1, 1)])
    with pytest.raises(ValueError):
        linear_fit([(1, 1), (1, 2)])


def test_exact_filtered_search_matches_hnsw_filtered_search(built):
    store, records, _ = built
    filters = {"set_id": [records[0]["set_id"], records[2]["set_id"]]}
    exact = store.query("warnings test compound", 4, filters)
    store.exact_max = 0
    approximate = store.query("warnings test compound", 4, filters)
    assert {c.set_id for c, _ in exact} <= set(filters["set_id"])
    assert sorted(round(s, 4) for _, s in exact) == sorted(round(s, 4) for _, s in approximate)
    assert [s for _, s in exact] == sorted((s for _, s in exact), reverse=True)
    assert store.query("warnings", 3, {"set_id": ["no-such-label"]}) == []
