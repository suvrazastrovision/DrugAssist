"""Build or resume the full-corpus index from the bulk workspace (paid embedding requests).

Examples:
  python scripts/build_bulk_index.py --sample 2000          # first benchmark sample
  python scripts/build_bulk_index.py --limit 3 --index-dir index-trial
  python scripts/build_bulk_index.py                        # all approved label sets
"""

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.embeddings.embedder import OpenAIEmbedder  # noqa: E402
from src.indexing.bulk_build import backfill_documents, build, build_fts, select_labels  # noqa: E402
from src.utils.config import bulk_paths, load_production_config  # noqa: E402


def main():
    """Parse options, then build with the production configuration."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, help="Production overlay (default config/production.json)")
    parser.add_argument("--sample", type=int, help="Benchmark sample target from benchmark_plan.json")
    parser.add_argument("--limit", type=int, help="Trial: index only the first N label sets")
    parser.add_argument("--index-dir", help="Index folder inside the workspace (default: index)")
    parser.add_argument("--max-minutes", type=float, help="Pause cleanly after this many minutes")
    parser.add_argument("--fts-only", action="store_true",
                        help="Offline: only (re)build the keyword index of an existing build")
    parser.add_argument("--documents-only", action="store_true",
                        help="Offline: store full label documents for an existing build (for answers)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config = load_production_config(args.config)
    paths = bulk_paths(config, args.index_dir)
    if args.fts_only:
        if not paths["keyword_db"].is_file():
            parser.error(f"No passage database at {paths['keyword_db']}")
        rebuilt = build_fts(paths)
        print("Keyword index rebuilt" if rebuilt else "Keyword index already up to date")
        return
    if args.documents_only:
        if not paths["keyword_db"].is_file():
            parser.error(f"No passage database at {paths['keyword_db']}")
        snapshot_id, grouped = select_labels(paths["workspace"])
        backfill_documents(paths, grouped, snapshot_id)
        return
    snapshot_id, grouped = select_labels(paths["workspace"], sample=args.sample, limit=args.limit)
    labels = sum(len(rows) for rows in grouped.values())
    passages = sum(row["passages"] for rows in grouped.values() for row in rows)
    print(f"Selected {labels:,} label sets ({passages:,} passages); index at {paths['chroma_dir'].parent}")
    embedding = {k: v for k, v in config["embedding"].items() if k != "provider"}
    embedder = OpenAIEmbedder(**embedding, cache=paths["embedding_cache"])
    try:
        result = build(paths, config, embedder, snapshot_id, grouped,
                       max_seconds=args.max_minutes * 60 if args.max_minutes else None)
    finally:
        embedder.close()
    print(f"Status: {result['status']}" + (f" ({result['error']})" if result["error"] else ""))
    print(f"Labels {result['labels']:,}/{result['selected_labels']:,}; passages {result['passages']:,}; "
          f"vectors {result['vectors']:,}; tokens billed {result['api_tokens_total']:,}; "
          f"peak RAM {result['peak_rss_bytes'] / 1024**2:,.0f} MiB")
    if result["status"] != "complete":
        raise SystemExit(2 if result["status"] == "paused" else 1)


if __name__ == "__main__":
    main()
