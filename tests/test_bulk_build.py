"""Full-corpus build: resumable, cap-guarded and offline with fake embeddings."""

from copy import deepcopy
import json
import sqlite3
import zipfile

import pytest

from src.indexing import bulk_build
from src.ingestion import bulk_analysis as bulk
from src.utils.config import digest, load_production_config, write_json

SNAPSHOT = "test-bulk-snapshot"


def make_records(record, count=3):
    records = []
    for number in range(count):
        item = deepcopy(record)
        item["set_id"] = f"{number:08d}-1111-4111-8111-111111111111"
        item["openfda"]["generic_name"] = [f"TEST COMPOUND {number}"]
        records.append(item)
    return records


def make_workspace(tmp_path, records, selected):
    """Write a minimal verified bulk workspace: one ZIP, sizing DB, report and benchmark plan."""
    workspace = tmp_path / "bulk"
    (workspace / "downloads").mkdir(parents=True)
    with zipfile.ZipFile(workspace / "downloads/label-0001.zip", "w") as archive:
        archive.writestr("label.json", json.dumps({"results": records}))
    write_json(workspace / "download_state.json", {"label-0001.zip": {"sha256": "zip-sha"}})
    analysis = workspace / "analysis"
    analysis.mkdir()
    db = bulk.open_database(analysis / "analysis.sqlite3", "fixture")
    for ordinal, record in enumerate(records, 1):
        if ordinal in selected:
            db.execute("INSERT INTO selected VALUES (?, ?, ?, ?, 1, '20240101')",
                       (record["set_id"], "label-0001.zip", ordinal, digest(record)))
            db.execute("INSERT INTO sized VALUES (?, 5, 0, 0, 0, 0, 0, 0, 0)", (record["set_id"],))
    db.commit()
    db.close()
    write_json(analysis / "sizing_report.json", {"status": "complete", "snapshot_id": SNAPSHOT})
    write_json(analysis / "benchmark_plan.json", {"samples": [
        {"target_passages": 2000, "records": [{"set_id": records[0]["set_id"]}]},
    ]})
    return workspace


def settings(workspace, **bulk_overrides):
    config = load_production_config()
    config["chunking"] = {**config["chunking"], "size": 32, "overlap": 4}
    config["bulk"].update({"build_batch_passages": 1, "min_free_gib": 0, **bulk_overrides})
    index = workspace / "index"
    paths = {"workspace": workspace, "chroma_dir": index / "chroma", "keyword_db": index / "keyword.sqlite3",
             "embedding_cache": index / "embeddings.sqlite3", "build_state": index / "build_state.json"}
    return config, paths


class CountingEmbedder:
    """Fake 4-dimension vectors that count texts and bill one token per text."""

    fingerprint, dimensions = "offline-bulk-test-space", 4

    def __init__(self, fail_after=None):
        self.texts, self.calls, self.usage_tokens, self.fail_after = 0, 0, 0, fail_after

    def encode(self, texts):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("provider down")
        self.texts += len(texts)
        self.usage_tokens += len(texts)
        return [[float(len(text) % 7), 1.0, 0.5, float(i % 3)] for i, text in enumerate(texts)]


def run(workspace, embedder, **bulk_overrides):
    config, paths = settings(workspace, **bulk_overrides)
    snapshot_id, grouped = bulk_build.select_labels(workspace)
    return bulk_build.build(paths, config, embedder, snapshot_id, grouped, emit=lambda *a, **k: None), paths


def test_builds_only_selected_labels_with_matching_counts(tmp_path, record):
    records = make_records(record, 4)
    workspace = make_workspace(tmp_path, records, selected={1, 2, 4})
    result, paths = run(workspace, CountingEmbedder())
    assert result["status"] == "complete", result["error"]
    assert result["labels"] == result["selected_labels"] == 3
    assert result["passages"] == result["stored_passages"] == result["vectors"] > 3
    db = sqlite3.connect(paths["keyword_db"])
    stored = {row[0] for row in db.execute("SELECT DISTINCT set_id FROM passages")}
    db.close()
    assert stored == {records[0]["set_id"], records[1]["set_id"], records[3]["set_id"]}
    assert json.loads(paths["build_state"].read_text())["status"] == "complete"


def test_resume_after_failure_skips_finished_labels(tmp_path, record):
    workspace = make_workspace(tmp_path, make_records(record), selected={1, 2, 3})
    first, _ = run(workspace, CountingEmbedder(fail_after=1))
    assert first["status"] == "failed" and first["labels"] == 1
    second_embedder = CountingEmbedder()
    second, _ = run(workspace, second_embedder)
    assert second["status"] == "complete" and second["labels"] == 3
    assert second["vectors"] == second["passages"]
    assert second_embedder.texts == second["passages"] - first["passages"]
    assert second["api_tokens_total"] == second["passages"]


def test_token_cap_pauses_before_spending(tmp_path, record):
    workspace = make_workspace(tmp_path, make_records(record), selected={1, 2, 3})
    embedder = CountingEmbedder()
    result, _ = run(workspace, embedder, max_embedding_tokens=1)
    assert result["status"] == "paused" and "cap" in result["error"]
    assert embedder.calls == 0 and result["labels"] == 0


def test_changed_settings_are_rejected(tmp_path, record):
    workspace = make_workspace(tmp_path, make_records(record, 1), selected={1})
    config, paths = settings(workspace)
    bulk_build.BulkIndex(paths, config, CountingEmbedder(), SNAPSHOT).close()
    config["chunking"]["size"] = 64
    with pytest.raises(ValueError, match="settings changed"):
        bulk_build.BulkIndex(paths, config, CountingEmbedder(), SNAPSHOT)


def test_changed_source_record_fails(tmp_path, record):
    records = make_records(record, 2)
    workspace = make_workspace(tmp_path, records, selected={1, 2})
    db = sqlite3.connect(workspace / "analysis/analysis.sqlite3")
    db.execute("UPDATE selected SET source_hash='other' WHERE ordinal=2")
    db.commit()
    db.close()
    result, _ = run(workspace, CountingEmbedder())
    assert result["status"] == "failed" and "identity changed" in result["error"]


def test_sample_and_limit_selection(tmp_path, record):
    records = make_records(record)
    workspace = make_workspace(tmp_path, records, selected={1, 2, 3})
    _, sample = bulk_build.select_labels(workspace, sample=2000)
    assert [row["set_id"] for row in sample["label-0001.zip"]] == [records[0]["set_id"]]
    _, limited = bulk_build.select_labels(workspace, limit=2)
    assert len(limited["label-0001.zip"]) == 2
    with pytest.raises(ValueError, match="No benchmark sample"):
        bulk_build.select_labels(workspace, sample=10000)
