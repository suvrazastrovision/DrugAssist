"""Benchmark search on a built bulk index (cold start, RAM, latency, top-k hit rate).

Run in a fresh process after build_bulk_index.py, for example:
  python scripts/benchmark_bulk_index.py --index-dir bench-2k
Uses the production session: query parsing and filters, FTS5 keyword search, hybrid default
and optional reranking. Query embeddings are cached; repeat runs make no API requests.
"""

import argparse
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.build_bulk_index import index_paths  # noqa: E402
from src.embeddings.embedder import OpenAIEmbedder  # noqa: E402
from src.evaluation.bulk_benchmark import fixed_queries, folder_bytes, percentile  # noqa: E402
from src.ingestion.bulk_analysis import peak_rss_bytes  # noqa: E402
from src.retrieval.bulk_session import METHODS, BulkSearchSession  # noqa: E402
from src.utils.config import bulk_paths, load_production_config, read_json, utcnow, write_json  # noqa: E402

MIB = 1024**2


def main():
    """Open the session, run fixed queries for each method and save benchmark_report.json."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index-dir", required=True, help="Index folder inside the bulk workspace")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true", help="Skip loading the cross-encoder")
    parser.add_argument("--no-parse", action="store_true", help="Search without drug/section filters")
    args = parser.parse_args()
    config = load_production_config()
    paths = index_paths(bulk_paths(config), args.index_dir)
    state = read_json(paths["build_state"])
    if state["status"] != "complete":
        parser.error("Build this index completely before benchmarking it")
    timings, ram = {}, {"start": peak_rss_bytes()}
    start = time.perf_counter()

    embedding = {k: v for k, v in config["embedding"].items() if k != "provider"}
    embedder = OpenAIEmbedder(**embedding, cache=paths["embedding_cache"])
    session = BulkSearchSession(paths, config, embedder, parse=not args.no_parse)
    timings["open_session"] = time.perf_counter() - start

    labels = {}
    for set_id, identity, section in session.store.db.execute(
        "SELECT set_id, identity, section FROM passages"
    ):
        labels.setdefault(set_id, {"identity": identity, "sections": set()})["sections"].add(section)
    queries = fixed_queries(labels, args.queries)
    phase = time.perf_counter()
    embedder.encode([q["question"] for q in queries])
    timings["embed_queries"] = time.perf_counter() - phase
    session.search(queries[0]["question"], args.k, method="dense")
    session.search(queries[0]["question"], args.k, method="keyword")
    ram["after_vector_and_keyword_index"] = peak_rss_bytes()
    methods = [m for m in METHODS if not (args.no_rerank and m == "hybrid_rerank")]
    if "hybrid_rerank" in methods:
        phase = time.perf_counter()
        session.reranker()
        timings["load_reranker"] = time.perf_counter() - phase
        ram["after_reranker"] = peak_rss_bytes()
    timings["cold_start_total"] = time.perf_counter() - start

    results, filtered = {}, 0
    for method in methods:
        session.search(queries[0]["question"], args.k, method=method)
        latencies, label_hits, section_hits = [], 0, 0
        for query in queries:
            response = session.search(query["question"], args.k, method=method)
            rows = response["results"]
            latencies.append(response["latency_ms"])
            filtered += bool(response["filters"].get("set_id")) and method == "dense"
            label_hits += any(r.chunk.set_id == query["set_id"] for r in rows)
            section_hits += any(r.chunk.set_id == query["set_id"] and r.chunk.section in query["sections"]
                                for r in rows)
        results[method] = {
            "p50_ms": round(percentile(latencies, 50), 1), "p95_ms": round(percentile(latencies, 95), 1),
            "max_ms": round(max(latencies), 1),
            f"label_hit_at_{args.k}": round(label_hits / len(queries), 3),
            f"label_and_section_hit_at_{args.k}": round(section_hits / len(queries), 3),
        }
        stats = results[method]
        print(f"{method:14s} p50 {stats['p50_ms']:8.1f} ms  p95 {stats['p95_ms']:8.1f} ms  "
              f"label hit@{args.k} {label_hits / len(queries):.2f}  "
              f"label+section hit@{args.k} {section_hits / len(queries):.2f}")
    ram["peak"] = peak_rss_bytes()
    report = {
        "created_at": utcnow(), "index_dir": args.index_dir, "passages": session.store.passage_count(),
        "labels": len(labels), "queries": len(queries), "k": args.k, "parsed_filters": not args.no_parse,
        "queries_with_drug_filter": filtered,
        "timings_seconds": {k: round(v, 3) for k, v in timings.items()},
        "peak_rss_mib": {k: round(v / MIB, 1) for k, v in ram.items()},
        "disk_mib": {name: round(folder_bytes(paths[name]) / MIB, 2)
                     for name in ("chroma_dir", "keyword_db", "embedding_cache")},
        "methods": results, "build": state, "query_examples": [q["question"] for q in queries[:5]],
        "note": "Peak RSS is monotonic; stage values show cumulative peak after each step.",
    }
    session.close()
    embedder.close()
    write_json(paths["build_state"].parent / "benchmark_report.json", report)
    print(f"Cold start {timings['cold_start_total']:.1f} s; peak RAM {ram['peak'] / MIB:,.0f} MiB; "
          f"disk {sum(report['disk_mib'].values()):,.1f} MiB; "
          f"drug filter applied to {filtered}/{len(queries)} queries")


if __name__ == "__main__":
    main()
