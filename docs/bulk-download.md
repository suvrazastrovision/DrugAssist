# FDA bulk download and sizing

## Status

Downloads and sizing completed on **2026-11-25**; sample benchmarks on **2026-12-06**. The 60-drug app and retrieval
settings remain unchanged. Only benchmark-sample indexes exist; the full index is not built yet.

| Result | Total |
|---|---:|
| Source label records scanned | 265,009 |
| Approval-matched label sets | 41,240 |
| Passages counted | 2,016,926 |
| Embedding-input tokens, including repeats | 474,191,969 |
| Downloaded ZIPs | 1.76 GiB |
| Analysis artifacts, including backup and sample plan | Approximately 285 MiB |

These are snapshot figures; consult generated reports after future runs.

## Location and outputs

Workspace: `%LOCALAPPDATA%\DrugAssist\bulk`, outside the repository and OneDrive.
Keep the entire workspace for verification and resume.

| Path relative to workspace | Purpose |
|---|---|
| `downloads/` | Label and Drugs@FDA source ZIPs; no extraction |
| `fda_manifest.json`, `download_state.json` | Pinned release and download checkpoints |
| `download_report.json` | Download completion, source counts and sizes |
| `analysis/sizing_report.txt`, `analysis/sizing_report.json` | Readable and detailed sizing results |
| `analysis/analysis.sqlite3` | Matching audit and resumable sizing checkpoints |
| `analysis/progress.json` | Latest progress during analysis |
| `baseline_verification.json`, `analysis/baseline_verification.json` | Baseline preservation checks for each stage |
| `analysis/baseline_comparison.json` | Original labels compared with the approval rule |
| `analysis/benchmark_plan.json` | Prepared sample records, token counts and optional cost estimates |

## Commands

Run in PowerShell from the repository root, using the existing virtual environment.
Steps 1, 2 and 4 are already complete for this workspace.

```powershell
$bulkWorkspace = Join-Path $env:LOCALAPPDATA 'DrugAssist\bulk'

# 1. Download sources; reuse verified files.
.venv/Scripts/python.exe scripts/download_fda_bulk.py --workspace $bulkWorkspace

# 2. Match approvals and count all passages/tokens.
.venv/Scripts/python.exe scripts/analyze_fda_bulk.py --workspace $bulkWorkspace

# 3. Read the latest saved sizing report.
.venv/Scripts/python.exe scripts/analyze_fda_bulk.py --workspace $bulkWorkspace --stage status

# 4. Prepare samples without indexing or embeddings.
.venv/Scripts/python.exe scripts/prepare_bulk_benchmark.py --workspace $bulkWorkspace
```

Sample preparation replaces `benchmark_plan.json`. To include cost estimates,
supply `--usd-per-million` and `--pricing-source` with a reviewed rate and URL.

## Matching and sizing rules

Labels require an explicit NDA/ANDA/BLA application-number match to an approved
(`AP`) Drugs@FDA submission. Tentative-only applications are excluded. This is
application-level approval evidence, not current marketing status or approval
of each label's text.

Partitions are processed sequentially, selecting the newest matched version per
label set. Existing normalization and recursive **256-token chunks with
32-token overlap** use `cl100k_base`. Token counts include identity and section
text; distinct-input totals support cache sizing.

Analysis runs offline and calculates passage-file and vector sizes without
creating those files.

## Resume and limits

Press Ctrl+C, then rerun the same command. Analysis rereads the interrupted
partition and skips committed work. Resume with unchanged pinned sources, code
and configuration. Use a separate workspace for a newer FDA release.

| Guard | Limit |
|---|---:|
| Free disk reserve for download and analysis | 80 GiB |
| Total download-workspace allowance | 40 GiB |
| Additional analysis storage, including checkpoint backups | 2 GiB |
| Analysis process peak-RAM stop threshold | 4 GiB |

Avoid baseline indexing, maintenance or embedding-cache updates during these
stages; preservation checks compare those files.

## Building and benchmarking the index

These commands are on the `fullcorpusfda` branch. Building makes paid embedding requests;
set an OpenAI spending limit first.

```powershell
# Build a benchmark sample, or the full corpus without --sample. Resumable; rerun to continue.
uv run python scripts/build_bulk_index.py --sample 2000 --index-dir bench-2k
# Search benchmark in a fresh process (query embeddings cost < $0.01).
uv run python scripts/benchmark_bulk_index.py --index-dir bench-2k
# Project two or more benchmarked samples to the full corpus (offline).
uv run python scripts/extrapolate_bulk_benchmark.py --index-dir bench-2k --index-dir bench-10k
```

## Benchmark results (2026-12-06, laptop)

The laptop is an Intel i5-1335U with 16 GB RAM and no GPU. Embeddings use
`text-embedding-3-small` at 1536 dimensions. Each sample was queried with 100 fixed
questions such as *"What warnings are listed for pazopanib?"*, with k = 5.

| Sample | Passages | Tokens billed | Dense p50 / p95 | BM25 p50 / p95 | Hybrid p50 / p95 | Hybrid + rerank p50 |
|---|---:|---:|---:|---:|---:|---:|
| 2k | 2,076 | 494,318 | 7 / 10 ms | 17 / 27 ms | 27 / 43 ms | 5.1 s |
| 10k | 10,070 | 2,353,707 | 11 / 13 ms | 98 / 325 ms | 114 / 346 ms | 5.1 s |

The quality proxy is how often the target label appears in the top 5. It was 100% for
dense, hybrid and rerank, and 94–98% for BM25. Counting only hits that also come from the
right section, the figures were 99–100% for dense, hybrid and rerank, and 41–73% for BM25.
Each question names its drug, so this proxy is easy; the full-quality evaluation comes
after the full build.

Peak RAM of the search process at 10k passages: 202 MiB after the vector index, 297 MiB
after BM25, 755 MiB after the reranker and 1,030 MiB overall.

### Projection to 2,016,926 passages

| Item | Projection |
|---|---|
| Vector index RAM | **≈ 13.4 GiB** (raw vectors 11.5 GiB) |
| In-memory BM25 RAM | ≈ 19.7 GiB extra, so BM25 must not stay in memory |
| Disk | ≈ 36 GiB: Chroma 13, passages 7.3, embedding cache ≤ 15.4 |
| Embedding cost | **≈ $4.32**, from the 216M unique tokens in sizing; at most $9.38 by straight-line projection |
| Build time | ≈ 40 h single-process at the 10k sample's rate |

The 2k build's wall-clock time (5.1 h) was an outlier, probably a sleep or a stall, and
is excluded. The cache estimate is an upper bound, since sizing found only 922k distinct
embedding inputs.

### Verdict: go for a 24 GB server, if four changes come first (M4)

1. Replace in-memory BM25 with SQLite FTS5. BM25 latency and RAM grow linearly and would
   reach seconds per query and about 20 GiB at full size.
2. Make reranking cheaper. It takes about 5 s per query on CPU with 30 candidates, and that
   cost doesn't depend on corpus size. Either lower the candidate count or make dense/hybrid
   the default and reranking optional.
3. Raise the embedding request batch size from 32. Build speed is limited by sequential API
   requests, about 14 passages per second.
4. Treat these figures as projections from small samples. Re-measure on the server after
   the full build.

## Scale changes and re-benchmark (M4, 2026-12-06)

| Change | Where |
|---|---|
| Keyword search uses SQLite FTS5 on disk instead of in-memory BM25. The index is built at the end of every build, or with `--fts-only` (offline, no cost). | `src/retrieval/fts.py` |
| Search session: hybrid (dense + FTS5) is the default, and the cross-encoder loads only when reranking is requested (`rerank=True`). | `src/retrieval/bulk_session.py`, `config/production.json` (`api`) |
| Drug names map to label sets for all ~41k labels. The existing `QueryParser` is reused, with aliases checked only when their first word is in the question. | `BulkQueryParser` |
| Filtering by drug no longer gets slower as the corpus grows. Dense search scores the label's vectors exactly when 5,000 passages or fewer remain, and FTS5 starts from the label's rows. | `src/indexing/bulk_store.py`, `src/retrieval/fts.py` |
| Embedding requests carry 256 inputs instead of 32. Batch size isn't part of the embedding fingerprint, so caches stay valid. | `config/production.json` (`embedding`) |

These were re-run on the same 100 questions, with drug and section filters on as in
production. Embeddings came from the cache, so no API cost.

| Sample | Dense p50 / p95 | FTS5 p50 / p95 | **Hybrid (default)** p50 / p95 | Hybrid + rerank p50 / p95 | Label + section hit@5 |
|---|---:|---:|---:|---:|---:|
| 2k | 7 / 16 ms | 3 / 8 ms | **8 / 21 ms** | 0.7 / 4.8 s | 100% for all methods |
| 10k | 9 / 16 ms | 5 / 15 ms | **13 / 30 ms** | 1.1 / 5.6 s | 99–100% |

At 10k, the search process peaks at 163 MiB without the reranker and 905 MiB with it.
Opening the index takes 3.5 s; loading the reranker takes 11 s more, on first use only.

**Updated projection for 2.02M passages:**
- **RAM:** about 13.4 GiB for search, or 14.1 GiB with the reranker loaded. **This fits a
  24 GB server.**
- **Disk:** about 37 GiB.
- **Embedding cost:** about $4.32.

The 40 h build estimate assumed batches of 32; batches of 256 should be much faster but
haven't been measured. Keyword search filtered to one drug costs about 0.35 ms per passage
in that drug's labels. Re-measure all latencies on the server after the full build.

Projections are saved in `analysis/benchmark_extrapolation.json`, and each sample's report
is in `bench-*/benchmark_report.json`.

## Serving the full corpus

The API and app use the full corpus when `DRUGASSIST_CORPUS=bulk` is set. Without it, they
run the 60-drug index as before. Hybrid search is the default, and the app's
**Rerank results** checkbox (`"rerank": true` in `/search` and `/answer`) turns on the
cross-encoder for that question. The answer writer reads full label text from the
`documents` table, which is filled during the build; for older builds, run `--documents-only`.

```powershell
uv run python scripts/build_bulk_index.py --documents-only --index-dir bench-10k   # older builds only
$env:DRUGASSIST_CORPUS = 'bulk'; $env:DRUGASSIST_BULK_INDEX_DIR = 'bench-10k'      # omit to use the full index
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Server setup is in [oracle-setup.md](oracle-setup.md).
