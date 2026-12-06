"""Project sample benchmark results to the full approved corpus (no API calls).

Example: python scripts/extrapolate_bulk_benchmark.py --index-dir bench-2k --index-dir bench-10k
"""

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.build_bulk_index import index_paths  # noqa: E402
from src.evaluation.bulk_benchmark import extrapolate  # noqa: E402
from src.utils.config import bulk_paths, load_production_config, read_json, utcnow, write_json  # noqa: E402

GIB_PER_MIB = 1 / 1024


def main():
    """Fit each metric linearly in passage count and write benchmark_extrapolation.json."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index-dir", action="append", required=True)
    parser.add_argument("--usd-per-million", type=float, default=0.02, help="Embedding price to apply")
    args = parser.parse_args()
    if len(args.index_dir) < 2:
        parser.error("Give at least two benchmarked index folders")
    config = load_production_config()
    base = bulk_paths(config)
    sizing = read_json(base["workspace"] / "analysis/sizing_report.json")["sizing"]
    target = sizing["passages"]
    reports = [read_json(index_paths(base, d)["build_state"].parent / "benchmark_report.json")
               for d in args.index_dir]

    def project(metric):
        return extrapolate([(r["passages"], metric(r)) for r in reports], target)["projected"]

    # Wall-clock build time is sensitive to sleep, throttling and retries, so a fit through
    # samples can be nonsense; use the fastest observed per-passage rate instead.
    rates = [r["build"]["elapsed_seconds_this_run"] / r["passages"] for r in reports]
    projected = {
        "passages": target,
        "build_seconds_per_passage_observed": rates,
        "build_hours": min(rates) * target / 3600,
        "embedding_tokens_billed": project(lambda r: r["build"]["api_tokens_total"]),
        "disk_gib": {k: project(lambda r, k=k: r["disk_mib"][k]) * GIB_PER_MIB
                     for k in ("chroma_dir", "keyword_db", "embedding_cache")},
        "ram_gib": {
            "vector_index": project(lambda r: r["peak_rss_mib"]["after_vector_index"]) * GIB_PER_MIB,
            "bm25_in_memory_extra": project(
                lambda r: r["peak_rss_mib"]["after_bm25"] - r["peak_rss_mib"]["after_vector_index"]
            ) * GIB_PER_MIB,
            "peak_with_everything": project(lambda r: r["peak_rss_mib"]["peak"]) * GIB_PER_MIB,
        },
        "raw_vectors_gib_from_sizing": sizing["raw_float32_vector_bytes"] / 1024**3,
        "unique_embedding_tokens_from_sizing": sizing["unique_embedding_input_tokens"],
    }
    # Samples barely share text, but the full corpus repeats a lot (generic labels), so the
    # sizing report's unique-token count is the better cost estimate; the linear one is an upper bound.
    unit = args.usd_per_million / 1e6
    projected["embedding_cost_usd"] = sizing["unique_embedding_input_tokens"] * unit
    projected["embedding_cost_usd_linear_upper_bound"] = projected["embedding_tokens_billed"] * unit
    projected["disk_gib"]["total"] = sum(projected["disk_gib"].values())
    serving = projected["ram_gib"]["vector_index"]
    result = {
        "created_at": utcnow(), "inputs": args.index_dir, "usd_per_million": args.usd_per_million,
        "samples": [{"index_dir": d, "passages": r["passages"], "methods": r["methods"],
                     "peak_rss_mib": r["peak_rss_mib"], "disk_mib": r["disk_mib"]}
                    for d, r in zip(args.index_dir, reports, strict=True)],
        "projected_full_corpus": projected,
        "server_24gb_verdict": "go" if serving <= 18 else "no-go: reduce RAM (see M4 fallbacks)",
        "caveats": [
            "Linear fit from small samples; HNSW and process overhead may not scale linearly.",
            "Latency is per-sample; search latency at 2M passages must be re-measured on the server.",
            "BM25 in memory is replaced by SQLite FTS5 in M4 and excluded from the serving estimate.",
        ],
    }
    write_json(base["workspace"] / "analysis/benchmark_extrapolation.json", result)
    ram, disk = projected["ram_gib"], projected["disk_gib"]
    print(f"Projected for {target:,} passages:")
    print(f"  build time      {projected['build_hours']:.1f} h (single process, this machine)")
    print(f"  embedding cost  ${projected['embedding_cost_usd']:.2f} using sizing unique tokens "
          f"(linear upper bound ${projected['embedding_cost_usd_linear_upper_bound']:.2f})")
    print(f"  disk            {disk['total']:.1f} GiB (chroma {disk['chroma_dir']:.1f}, "
          f"passages {disk['keyword_db']:.1f}, cache {disk['embedding_cache']:.1f})")
    print(f"  RAM vectors     {ram['vector_index']:.1f} GiB; "
          f"BM25 extra {ram['bm25_in_memory_extra']:.1f} GiB")
    print(f"  24 GB server    {result['server_24gb_verdict']}")


if __name__ == "__main__":
    main()
