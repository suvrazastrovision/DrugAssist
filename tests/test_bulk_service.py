"""Full-corpus search and answer services over an offline fixture index."""

import sqlite3
from unittest.mock import Mock

import pytest

from src.api.main import default_search_factory
from src.indexing.bulk_build import backfill_documents, select_labels
from src.indexing.bulk_store import LazyDocuments
from src.retrieval.base import SearchResult
from src.retrieval.bulk_session import BulkSearchSession
from src.services.answer_service import AnswerService
from src.services.bulk_search_service import BulkSearchService, build_bulk_search_service
from src.services.search_service import build_search_service
from tests.test_bulk_build import CountingEmbedder, make_records, make_workspace, run
from tests.test_bulk_fts import session_config


@pytest.fixture
def bulk(tmp_path, record):
    records = make_records(record)
    workspace = make_workspace(tmp_path, records, selected={1, 2, 3})
    result, paths = run(workspace, CountingEmbedder())
    assert result["status"] == "complete", result["error"]
    session = BulkSearchSession(paths, session_config(), CountingEmbedder())
    documents = LazyDocuments(paths["keyword_db"])
    service = BulkSearchService(session, documents, "fixture-snapshot", min_score=0.0,
                                threshold_method="hybrid_normalized", rerank_min_score=0.5)
    yield service, records, paths
    service.close()


def test_documents_are_stored_and_loaded_lazily(bulk):
    service, records, _ = bulk
    documents = service.documents
    assert len(documents) == 3
    document_id = next(iter(documents))
    assert document_id in documents and "missing" not in documents
    document = documents[document_id]
    assert document["set_id"] in {r["set_id"] for r in records} and document["sections"]
    assert documents[document_id] is document
    with pytest.raises(KeyError):
        documents["missing"]


def test_backfill_restores_documents_matching_passages(bulk):
    service, _, paths = bulk
    before = sorted(service.documents)
    db = sqlite3.connect(paths["keyword_db"])
    db.execute("DELETE FROM documents")
    db.commit()
    db.close()
    snapshot_id, grouped = select_labels(paths["workspace"])
    assert backfill_documents(paths, grouped, snapshot_id, emit=lambda *a: None) == 3
    assert sorted(LazyDocuments(paths["keyword_db"])) == before
    assert backfill_documents(paths, grouped, snapshot_id, emit=lambda *a: None) == 0


def test_search_filters_to_named_drug_with_provenance(bulk):
    service, records, _ = bulk
    assert service.health() == {"status": "ready", "chromadb": "connected",
                                "indexed_chunks": service.session.store.passage_count(),
                                "indexed_documents": 3}
    response = service.search("What warnings are listed for test compound 1?", 3)
    assert not response["no_match"] and response["method"] == "hybrid_normalized"
    assert response["applied_filters"]["set_id"] == [records[1]["set_id"]]
    assert response["threshold"]["min_score"] == 0.0
    assert {hit["set_id"] for hit in response["results"]} == {records[1]["set_id"]}
    assert all(hit["label_id"] == records[1]["id"] for hit in response["results"])
    outside = service.search("What is the weather today?", 3)
    assert outside["no_match"] and outside["no_match_reason"] == "outside_supported_label_scope"


def test_rerank_is_per_request(bulk):
    service, records, _ = bulk
    hybrid = service.session.session.retrievers["hybrid"]

    class FakeReranker:
        def search(self, query, k, filters):
            return [SearchResult(r.chunk, 2.0) for r in hybrid.search(query, k, filters)]

    service.session.session.retrievers["hybrid_rerank"] = FakeReranker()
    reranked = service.search("warnings for test compound 2", 2, rerank=True)
    assert reranked["method"] == "hybrid_rerank" and reranked["threshold"]["min_score"] == 0.5
    assert all(hit["score"] == 2.0 for hit in reranked["results"])
    plain = service.search("warnings for test compound 2", 2)
    assert plain["method"] == "hybrid_normalized" and plain["threshold"]["min_score"] == 0.0


def test_answer_service_builds_sources_from_lazy_documents(bulk):
    service, records, _ = bulk
    writer = Mock()
    writer.write.return_value = {"insufficient_evidence": False, "evidence_note": None, "statements": [
        {"section": "answer", "text": "Engineering summary.", "source_ids": ["S1"]},
    ]}
    result = AnswerService(service, writer=writer).answer("warnings for test compound 0", 2)
    assert result["answer_status"] == "generated", result["answer_note"]
    assert result["citations"][0]["set_id"] == records[0]["set_id"]


def test_threshold_must_match_method(bulk):
    service, _, _ = bulk
    with pytest.raises(ValueError, match="threshold"):
        BulkSearchService(service.session.session, service.documents, "x", min_score=0.0,
                          threshold_method="hybrid_rerank", rerank_min_score=0.5)


def test_corpus_environment_selects_factory(monkeypatch):
    monkeypatch.delenv("DRUGASSIST_CORPUS", raising=False)
    assert default_search_factory() is build_search_service
    monkeypatch.setenv("DRUGASSIST_CORPUS", "bulk")
    assert default_search_factory() is build_bulk_search_service
