# Unattended A100 session ("session_home")

Colab asks the owner to authorize Google Drive once per runtime (a popup only the owner can click). Everything
after that click runs unattended from one cell: round 9 on the GPU and, in parallel on the CPU, the private
magia-ai knowledge dataset (`CONHECIMENTO_HF`).

## Before (once)

Colab Secrets (key icon in the left bar, "Notebook access" ON for this notebook):

| Secret | Required | What |
|---|---|---|
| `HF_TOKEN` | yes | Hugging Face **write** token with access to the `arcana-foundation` org |
| `GH_TOKEN` | no | GitHub fine-grained token, "Contents: write" on this repo only (round 9 publishing) |
| `CONHECIMENTO_HF` | no | dataset repo id; default `arcana-foundation/magia-dataset-conhecimento` |

Secrets travel only through the process environment (`scripts/launch_round.py`): never printed, logged or written.

## Steps

1. Open `notebooks/03_pipeline_v2.ipynb` in Colab.
2. Runtime > Change runtime type > **A100 GPU**.
3. Run **cell 1** and accept the Google Drive popup (the only manual step). It clones/updates the repo.
4. Add a new cell below it and run:

```python
%run /content/arcana/scripts/launch_round.py scripts/session_home.sh
```

It prints `started scripts/session_home.sh pid=... log=/content/session_home.log secrets=[...]` and returns at once;
the work continues in the background (closing the browser tab is fine while the runtime stays connected).
Cell 2 (pip installs) is optional: `session_home.sh` installs the same packages when `unsloth`/`vllm` are missing.

## What the session does

1. Preflight: Drive mounted, `ASTARON_NEXUS` present, `HF_TOKEN` set, `12_RAG/chunks.jsonl` and
   `02_INVENTORY/catalog.jsonl` on Drive, at least 20 GB free on local disk. Prints `PREFLIGHT_OK` or
   `PREFLIGHT_FAIL <reason>` and stops.
2. Copies the RAG chunks to `/content/rag_chunks` once (round 9 then reuses them).
3. CPU job: `python -m arcana.conhecimento` builds the dataset in `/content/conhecimento` (local disk, never Drive,
   so no Drive quota is used) and uploads it to the PRIVATE dataset repo. Log `/content/conhecimento.log`.
   Marker `CONHECIMENTO_OK <n_blocos>`; if the repo already holds blocks it does not overwrite them:
   `CONHECIMENTO_SKIP_EXISTS` (rerun by hand with `--nova-versao` for a new version). Failure: `CONHECIMENTO_FAILED`.
4. GPU job: installs round 9 deps if needed, then runs `scripts/round9.sh` unchanged (its own preflight, teacher,
   CPT v4, closed-book bench, report, publish). Log `/content/round9.log`. Marker `ROUND9_DONE` or `ROUND9_FAILED rc=N`.
5. Waits for both and prints `SESSION_HOME_DONE`.

## Watching

```python
!tail -n 20 /content/session_home.log
!tail -n 5 /content/round9.log; tail -n 5 /content/conhecimento.log
```

## Stop billing when done

Nothing stops the runtime automatically. After `SESSION_HOME_DONE`: Runtime > Disconnect and delete runtime.
Optional, opt-in cell that waits and then releases the A100 by itself (results are already on Drive/HF by then):

```python
import time
from google.colab import runtime
while "SESSION_HOME_DONE" not in open("/content/session_home.log").read():
    time.sleep(300)
runtime.unassign()
```
