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

Projections are saved in `analysis/benchmark_extrapolation.json`, and each sample's report
is in `bench-*/benchmark_report.json`.
