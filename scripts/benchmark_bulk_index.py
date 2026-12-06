"""Benchmark search on a built bulk index (cold start, RAM, latency, top-5 hit rate).

Run in a fresh process after build_bulk_index.py, for example:
  python scripts/benchmark_bulk_index.py --index-dir bench-2k
Query embeddings are cached in the index's embedding cache; they cost a fraction of a cent.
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
from src.indexing.bulk_store import BulkVectorStore  # noqa: E402
from src.ingestion.bulk_analysis import peak_rss_bytes  # noqa: E402
from src.retrieval.bm25 import BM25Retriever  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402
from src.retrieval.semantic import SemanticRetriever  # noqa: E402
from src.utils.config import bulk_paths, load_production_config, read_json, utcnow, write_json  # noqa: E402

MIB = 1024**2


def main():
    """Open the index, run fixed queries for each method and save benchmark_report.json."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index-dir", required=True, help="Index folder inside the bulk workspace")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true", help="Skip loading the cross-encoder")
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
    store = BulkVectorStore(paths, embedder)
    timings["open_index"] = time.perf_counter() - start

    labels = {}
    for set_id, identity, section in store.db.execute("SELECT set_id, identity, section FROM passages"):
        labels.setdefault(set_id, {"identity": identity, "sections": set()})["sections"].add(section)
    queries = fixed_queries(labels, args.queries)
    phase = time.perf_counter()
    embedder.encode([q["question"] for q in queries])
    timings["embed_queries_first_time"] = time.perf_counter() - phase

    dense = SemanticRetriever(store)
    phase = time.perf_counter()
    dense.search(queries[0]["question"], args.k)
    timings["first_vector_query"] = time.perf_counter() - phase
    ram["after_vector_index"] = peak_rss_bytes()

    phase = time.perf_counter()
    chunks = list(store.iter_chunks())
    retrieval = config["retrieval"]
    bm25 = BM25Retriever(chunks, k1=retrieval["k1"], b=retrieval["b"])
    timings["load_passages_and_bm25"] = time.perf_counter() - phase
    ram["after_bm25"] = peak_rss_bytes()

    hybrid = HybridRetriever(bm25, dense, candidates=retrieval["candidates"],
                             **{k: retrieval[k] for k in ("fusion", "rrf_k", "alpha")})
    methods = {"dense": dense, "bm25": bm25, "hybrid": hybrid}
    if not args.no_rerank:
        import torch

        from src.retrieval.reranker import CrossEncoderReranker

        torch.set_num_threads(4)
        phase = time.perf_counter()
        methods["hybrid_rerank"] = CrossEncoderReranker(
            hybrid, candidates=retrieval["candidates"], **config["reranker"]
        )
        timings["load_reranker"] = time.perf_counter() - phase
        ram["after_reranker"] = peak_rss_bytes()
    timings["cold_start_total"] = time.perf_counter() - start

    results = {}
    for name, retriever in methods.items():
        retriever.search(queries[0]["question"], args.k)
        latencies, label_hits, section_hits = [], 0, 0
        for query in queries:
            begin = time.perf_counter()
            rows = retriever.search(query["question"], args.k)
            latencies.append((time.perf_counter() - begin) * 1000)
            label_hits += any(r.chunk.set_id == query["set_id"] for r in rows)
            section_hits += any(r.chunk.set_id == query["set_id"] and r.chunk.section in query["sections"]
                                for r in rows)
        results[name] = {
            "p50_ms": round(percentile(latencies, 50), 1), "p95_ms": round(percentile(latencies, 95), 1),
            "max_ms": round(max(latencies), 1),
            f"label_hit_at_{args.k}": round(label_hits / len(queries), 3),
            f"label_and_section_hit_at_{args.k}": round(section_hits / len(queries), 3),
        }
        print(f"{name:14s} p50 {results[name]['p50_ms']:8.1f} ms  p95 {results[name]['p95_ms']:8.1f} ms  "
              f"label hit@{args.k} {label_hits / len(queries):.2f}  "
              f"label+section hit@{args.k} {section_hits / len(queries):.2f}")
    ram["peak"] = peak_rss_bytes()
    report = {
        "created_at": utcnow(), "index_dir": args.index_dir, "passages": store.passage_count(),
        "labels": len(labels), "queries": len(queries), "k": args.k,
        "timings_seconds": {k: round(v, 3) for k, v in timings.items()},
        "peak_rss_mib": {k: round(v / MIB, 1) for k, v in ram.items()},
        "disk_mib": {name: round(folder_bytes(paths[name]) / MIB, 2)
                     for name in ("chroma_dir", "keyword_db", "embedding_cache")},
        "methods": results, "build": state, "query_examples": [q["question"] for q in queries[:5]],
        "note": "Peak RSS is monotonic; stage values show cumulative peak after each step.",
    }
    store.close()
    embedder.close()
    write_json(paths["build_state"].parent / "benchmark_report.json", report)
    print(f"Cold start {timings['cold_start_total']:.1f} s; peak RAM {ram['peak'] / MIB:,.0f} MiB; "
          f"disk {sum(report['disk_mib'].values()):,.1f} MiB")


if __name__ == "__main__":
    main()
