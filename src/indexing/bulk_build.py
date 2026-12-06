"""Resumable full-corpus index build from the verified bulk workspace.

Passage text and lineage live in SQLite (one row per chunk); Chroma holds only vectors
and small filter metadata, so the 2M-passage corpus is never loaded into memory at once.
A label set is marked done only after its vectors and passages are both committed, so an
interrupted run resumes without paying again (vectors come from the embedding cache).
"""

import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

from src.ingestion.bulk_analysis import Paused, iter_results, peak_rss_bytes
from src.preprocessing.chunking import chunk_documents, token_count
from src.preprocessing.normalization import normalize_record
from src.retrieval.fts import ensure_fts
from src.utils.config import digest, read_json, utcnow, write_json

GIB = 1024**3
SCHEMA_VERSION = 1


def select_labels(workspace, sample=None, limit=None):
    """Return selected label sets grouped by source partition, in deterministic order.

    sample is a benchmark target (e.g. 2000) from analysis/benchmark_plan.json; limit keeps
    only the first N label sets for a trial run.
    """
    analysis = Path(workspace) / "analysis"
    report = read_json(analysis / "sizing_report.json")
    if report.get("status") != "complete":
        raise ValueError("Bulk sizing must be complete before building the index")
    db = sqlite3.connect((analysis / "analysis.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        rows = db.execute("""SELECT s.set_id, s.source, s.ordinal, s.source_hash, z.passages
            FROM selected s JOIN sized z ON s.set_id=z.set_id WHERE z.passages > 0
            ORDER BY s.source, s.ordinal""").fetchall()
    finally:
        db.close()
    if sample is not None:
        plan = read_json(analysis / "benchmark_plan.json")
        matches = [s for s in plan["samples"] if s["target_passages"] == sample]
        if not matches:
            raise ValueError(f"No benchmark sample with target {sample}")
        wanted = {record["set_id"] for record in matches[0]["records"]}
        rows = [row for row in rows if row[0] in wanted]
    if limit is not None:
        rows = rows[:limit]
    grouped = {}
    for set_id, source, ordinal, source_hash, passages in rows:
        grouped.setdefault(source, []).append(
            {"set_id": set_id, "ordinal": ordinal, "source_hash": source_hash, "passages": passages}
        )
    return report["snapshot_id"], grouped


class BulkIndex:
    """SQLite passage store plus a Chroma vector collection for the full corpus."""

    def __init__(self, paths, config, embedder, snapshot_id):
        """Open or create both stores and reject resumes with different settings."""
        self.paths, self.config, self.embedder = paths, config, embedder
        self.identity = digest({
            "schema": SCHEMA_VERSION, "snapshot_id": snapshot_id, "chunking": config["chunking"],
            "embedding": embedder.fingerprint, "chroma": config["chroma"],
        })
        Path(paths["keyword_db"]).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(paths["keyword_db"])
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS passages (
                chunk_id TEXT PRIMARY KEY, set_id TEXT NOT NULL, section TEXT NOT NULL,
                identity TEXT NOT NULL, text TEXT NOT NULL, chunk TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS passages_set ON passages(set_id);
            CREATE TABLE IF NOT EXISTS labels_done (
                set_id TEXT PRIMARY KEY, passages INTEGER NOT NULL, finished_at TEXT NOT NULL
            ) WITHOUT ROWID;
        """)
        previous = self.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
        if previous and previous[0] != self.identity:
            self.db.close()
            raise ValueError("Index settings changed since the last run; use a new index folder")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('identity', ?)", (self.identity,))
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('api_tokens', '0')")
        self.db.commit()
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
        import chromadb
        from chromadb.config import Settings

        self.client = chromadb.PersistentClient(
            str(paths["chroma_dir"]), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            "fda_bulk_" + self.identity[:24], embedding_function=None,
            configuration={"hnsw": config["chroma"]},
            metadata={"identity": self.identity, "snapshot_id": snapshot_id},
        )

    def done(self):
        """Return the set of label sets already committed to both stores."""
        return {row[0] for row in self.db.execute("SELECT set_id FROM labels_done")}

    def api_tokens(self):
        """Return embedding tokens billed across all runs of this index."""
        return int(self.db.execute("SELECT value FROM meta WHERE key='api_tokens'").fetchone()[0])

    def add(self, labels):
        """Embed and store complete label sets: list of (set_id, chunks)."""
        chunks = [chunk for _, items in labels for chunk in items]
        before = getattr(self.embedder, "usage_tokens", 0)
        vectors = self.embedder.encode([c.embedding_text for c in chunks]) if chunks else []
        billed = getattr(self.embedder, "usage_tokens", 0) - before
        for start in range(0, len(chunks), 4096):
            part = chunks[start : start + 4096]
            self.collection.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=[list(map(float, v)) for v in vectors[start : start + 4096]],
                metadatas=[{"set_id": c.set_id, "section": c.section, "effective_time": c.effective_time}
                           for c in part],
            )
        now = utcnow()
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO passages VALUES (?, ?, ?, ?, ?, ?)", [
                (c.chunk_id, c.set_id, c.section, c.identity, c.text, json.dumps(c.to_dict()))
                for c in chunks
            ])
            self.db.executemany("INSERT OR REPLACE INTO labels_done VALUES (?, ?, ?)",
                                [(set_id, len(items), now) for set_id, items in labels])
            self.db.execute(
                "UPDATE meta SET value=CAST(value AS INTEGER)+? WHERE key='api_tokens'", (billed,)
            )

    def counts(self):
        """Return label, passage and vector counts for verification."""
        labels, passages = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(passages),0) FROM labels_done").fetchone()
        stored = self.db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        return {"labels": labels, "passages": passages, "stored_passages": stored,
                "vectors": self.collection.count()}

    def close(self):
        """Close the SQLite connection."""
        self.db.close()


def build(paths, config, embedder, snapshot_id, grouped, emit=print, max_seconds=None):
    """Build or resume the index for the selected label sets and write a progress report.

    Stops with Paused before a batch could exceed the embedding-token cap or the free-disk
    reserve. Returns the final report dictionary.
    """
    settings = config["bulk"]
    chunking = config["chunking"]
    index = BulkIndex(paths, config, embedder, snapshot_id)
    state = read_json(Path(paths["workspace"]) / "download_state.json")
    started, status, error = time.perf_counter(), "in_progress", None
    done = index.done()
    total = sum(len(rows) for rows in grouped.values())
    pending_labels, pending_passages, batch_tokens = [], 0, 0

    def report():
        result = {
            "updated_at": utcnow(), "status": status, "error": error, "snapshot_id": snapshot_id,
            "selected_labels": total, **index.counts(), "api_tokens_total": index.api_tokens(),
            "max_embedding_tokens": settings["max_embedding_tokens"],
            "elapsed_seconds_this_run": round(time.perf_counter() - started, 2),
            "peak_rss_bytes": peak_rss_bytes(), "identity": index.identity,
        }
        write_json(paths["build_state"], result)
        return result

    def flush():
        nonlocal pending_labels, pending_passages, batch_tokens
        if not pending_labels:
            return
        if index.api_tokens() + batch_tokens > settings["max_embedding_tokens"]:
            raise Paused("Embedding-token cap would be exceeded; raise max_embedding_tokens to continue")
        free = shutil.disk_usage(Path(paths["workspace"])).free
        if free < settings["min_free_gib"] * GIB:
            raise Paused("Free disk space fell below the configured reserve")
        index.add(pending_labels)
        done.update(set_id for set_id, _ in pending_labels)
        emit(f"Indexed {len(done):,}/{total:,} label sets; "
             f"{index.api_tokens():,} embedding tokens billed so far", flush=True)
        pending_labels, pending_passages, batch_tokens = [], 0, 0
        report()
        if max_seconds is not None and time.perf_counter() - started >= max_seconds:
            raise Paused("Requested time limit reached; rerun to resume")

    try:
        for source, rows in grouped.items():
            wanted = {row["ordinal"]: row for row in rows if row["set_id"] not in done}
            if not wanted:
                continue
            body_sha256 = state[source]["sha256"]
            emit(f"Reading {source}: {len(wanted):,} label sets to index", flush=True)
            source_path = Path(paths["workspace"]) / "downloads" / source
            for ordinal, record in enumerate(iter_results(source_path), 1):
                row = wanted.pop(ordinal, None)
                if row is None:
                    continue
                if digest(record) != row["source_hash"] or record.get("set_id") != row["set_id"]:
                    raise ValueError(f"Selected record identity changed: {row['set_id']}")
                document = normalize_record(
                    {"record": record, "kind": "fda_full", "provenance": {"body_sha256": body_sha256}},
                    snapshot_id,
                )
                chunks = chunk_documents([document], **chunking)
                pending_labels.append((row["set_id"], chunks))
                pending_passages += len(chunks)
                batch_tokens += sum(token_count(c.embedding_text, chunking["encoding"]) for c in chunks)
                if pending_passages >= settings["build_batch_passages"]:
                    flush()
                if not wanted:
                    break
            if wanted:
                raise ValueError(f"{len(wanted)} selected records were not found in {source}")
        flush()
        counts = index.counts()
        if counts["labels"] < total:
            raise RuntimeError("Some selected label sets were not indexed")
        if not (counts["passages"] == counts["stored_passages"] == counts["vectors"]):
            raise RuntimeError(f"Passage/vector count mismatch: {counts}")
        emit("Building keyword (FTS5) index", flush=True)
        ensure_fts(index.db)
        status = "complete"
    except (KeyboardInterrupt, Paused) as exc:
        status, error = "paused", str(exc) or "Interrupted by user"
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
    finally:
        result = report()
        index.close()
    return result


def build_fts(paths):
    """Create or refresh only the keyword index of an existing build (no embeddings)."""
    db = sqlite3.connect(paths["keyword_db"])
    try:
        return ensure_fts(db)
    finally:
        db.close()
