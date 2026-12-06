# Oracle Cloud server setup for the full corpus (M5)

This guide prepares an Oracle Cloud **Always Free** Arm VM to build and serve the full FDA corpus
from the `fullcorpusfda` branch. The VM has 4 cores, 24 GB RAM and 200 GB of disk. Benchmarks
project about 14 GiB of RAM and 37 GiB of disk for the full index
(see [bulk-download.md](bulk-download.md)).

You copy the FDA files you already downloaded instead of downloading them again. That keeps
the same pinned FDA release, so the server matches the sizing numbers.

## 1. Create the VM

1. Sign up at <https://www.oracle.com/cloud/free/>. A card is needed for verification;
   Always Free resources aren't charged. Always Free Arm capacity exists only in the
   **home region** you choose at sign-up.
2. On your laptop, create an SSH key in PowerShell:
   ```powershell
   ssh-keygen -t ed25519 -f $HOME\.ssh\oracle_drugassist
   ```
3. In the Oracle console, go to **Compute → Instances → Create instance** and choose:
   - **Image:** Canonical Ubuntu 24.04 (aarch64)
   - **Shape:** Ampere `VM.Standard.A1.Flex`, **4 OCPUs, 24 GB memory**
   - **Boot volume:** 200 GB
   - **SSH key:** upload `oracle_drugassist.pub`
   - **Networking:** a public IPv4 address. Keep only port **22** open for now. Ports 80 and
     443 are opened in M7. Never expose 8000 or 8501.

   If you see "Out of capacity", try another availability domain or try again later.
4. Connect:
   ```powershell
   ssh -i $HOME\.ssh\oracle_drugassist ubuntu@<PUBLIC_IP>
   ```

## 2. Prepare the server

```bash
sudo apt update && sudo apt -y upgrade
sudo apt -y install git tmux sqlite3
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
git clone -b fullcorpusfda https://github.com/suvrazastrovision/DrugAssist.git ~/DrugAssist
cd ~/DrugAssist
uv sync --locked --python 3.11
cp .env.example .env && chmod 600 .env
nano .env        # set OPENAI_API_KEY; leave the other values as they are
```

The `fullcorpusfda` branch must be pushed to GitHub first.

## 3. Copy the bulk workspace from the laptop

On the **laptop** (PowerShell), pack the workspace. This leaves out the trial and 2k
indexes and the lock file, and keeps `bench-10k` for a free smoke test:

```powershell
$src = Join-Path $env:LOCALAPPDATA 'DrugAssist'
tar -cf "$HOME\bulk.tar" -C $src --exclude=bulk/download.lock --exclude=bulk/index-trial --exclude=bulk/bench-2k bulk
scp -i $HOME\.ssh\oracle_drugassist "$HOME\bulk.tar" ubuntu@<PUBLIC_IP>:~/
```

On the **server**, unpack it into the default Linux workspace (`~/.local/share/DrugAssist/bulk`):

```bash
mkdir -p ~/.local/share/DrugAssist
tar -xf ~/bulk.tar -C ~/.local/share/DrugAssist && rm ~/bulk.tar
```

## 4. Verify the copy (offline, no downloads)

```bash
cd ~/DrugAssist
W=~/.local/share/DrugAssist/bulk
# Checksums every source ZIP against download_state.json (about 10 s):
uv run --locked --no-sync python -c "from pathlib import Path; from scripts.analyze_fda_bulk import verify_sources; _, _, p = verify_sources(Path('$W')); print('verified', sum(len(v) for v in p.values()), 'files')"
# Prints the saved sizing report:
uv run --locked --no-sync python scripts/analyze_fda_bulk.py --workspace $W --stage status | head -20
```

The check passes if all 15 source files verify and the report shows **41,240** label sets and
**2,016,926** passages.

Don't run `download_fda_bulk.py` or a full `analyze_fda_bulk.py` here. Their baseline checks
compare against 60-drug app files that a fresh clone doesn't have.

## 5. Smoke test with the 10k sample (no API cost)

```bash
# Search benchmark. Query embeddings come from the sample's cache.
uv run --locked --no-sync python scripts/benchmark_bulk_index.py --index-dir bench-10k --no-rerank

# API against the sample index. In a second SSH session, run: curl -s 127.0.0.1:8000/health
DRUGASSIST_CORPUS=bulk DRUGASSIST_BULK_INDEX_DIR=bench-10k \
  uv run --locked --no-sync uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

`/health` should report `"indexed_chunks": 10070` and `"indexed_documents": 208`.
Compare the benchmark latencies with the laptop's in [bulk-download.md](bulk-download.md).

## M5 is done when

- The source checksums verify, and the status shows 41,240 label sets and 2,016,926 passages.
- The 10k benchmark and `/health` work on the server.

## Next: the full build (M6)

Set an OpenAI monthly spending limit first. The estimated cost is about $4.32. Run the build
inside `tmux` so it survives a disconnect. It resumes from where it stopped if it's interrupted.

```bash
tmux new -s build
uv run --locked --no-sync python scripts/build_bulk_index.py --max-minutes 240
# Detach with Ctrl+B then D; reattach with: tmux attach -t build. Rerun the same command to resume.
```
