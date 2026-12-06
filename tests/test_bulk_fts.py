"""FTS5 keyword search and the bulk search session, offline."""

import sqlite3

import pytest

from src.indexing.bulk_build import build_fts
from src.retrieval.bulk_session import BulkQueryParser, BulkSearchSession, label_aliases
from src.retrieval.fts import FTSRetriever, match_expression
from src.utils.config import load_production_config
from tests.test_bulk_build import CountingEmbedder, make_records, make_workspace, run


@pytest.fixture
def built(tmp_path, record):
    records = make_records(record)
    records[2]["warnings"] = ["Zebrafish hepatotoxicity is reported. " * 10]
    workspace = make_workspace(tmp_path, records, selected={1, 2, 3})
    result, paths = run(workspace, CountingEmbedder())
    assert result["status"] == "complete", result["error"]
    return records, paths


def test_match_expression_drops_question_words_keeps_negation():
    assert match_expression("What warnings are listed for Warfarin?") == '"warnings" OR "warfarin"'
    assert match_expression("do not exceed 2.5 mg") == '"not" OR "exceed" OR "2.5" OR "mg"'
    assert match_expression("what is it?") is None


def test_build_creates_fts_and_rebuild_is_idempotent(built):
    _, paths = built
    assert build_fts(paths) is False
    db = sqlite3.connect(paths["keyword_db"])
    db.execute("UPDATE meta SET value='0' WHERE key='fts_passages'")
    db.commit()
    db.close()
    assert build_fts(paths) is True


def test_fts_search_ranks_and_filters(built):
    records, paths = built
    db = sqlite3.connect(paths["keyword_db"])
    fts = FTSRetriever(db)
    rows = fts.search("zebrafish hepatotoxicity", 5)
    assert rows and rows[0].chunk.set_id == records[2]["set_id"]
    assert all(rows[i].score >= rows[i + 1].score for i in range(len(rows) - 1))
    target = records[0]["set_id"]
    only = fts.search("warnings", 50, {"set_id": [target]})
    assert only and {r.chunk.set_id for r in only} == {target}
    assert {r.chunk.section for r in fts.search("warnings", 50, {"section": "warnings"})} == {"warnings"}
    assert fts.search("what is it", 5) == []
    assert fts.search("warnings", 5, {"set_id": []}) == []
    with pytest.raises(ValueError, match="Unsupported"):
        fts.search("warnings", 5, {"effective_time": "x"})
    db.execute("UPDATE meta SET value='1' WHERE key='fts_passages'")
    with pytest.raises(ValueError, match="stale"):
        FTSRetriever(db)
    db.close()


def test_parser_maps_drug_names_to_label_sets(built):
    records, paths = built
    session = BulkSearchSession(paths, session_config(), CountingEmbedder())
    try:
        documents = label_aliases(session.store)
        assert {d["document_id"] for d in documents} == {r["set_id"] for r in records}
        parser = BulkQueryParser(documents)
        assert parser.drug_terms("nothing relevant here") == set()
        response = session.search("What warnings are listed for test compound 1?", 5)
        assert response["method"] == "hybrid"
        assert response["filters"]["set_id"] == [records[1]["set_id"]]
        assert {r.chunk.set_id for r in response["results"]} == {records[1]["set_id"]}
        for method in ("dense", "keyword"):
            assert session.search("warnings test compound 2", 3, method=method)["results"]
        with pytest.raises(ValueError):
            session.search("  ", 5)
        with pytest.raises(ValueError):
            session.search("warnings", 5, method="bm25")
    finally:
        session.close()


def session_config():
    config = load_production_config()
    config["chunking"] = {**config["chunking"], "size": 32, "overlap": 4}
    return config
