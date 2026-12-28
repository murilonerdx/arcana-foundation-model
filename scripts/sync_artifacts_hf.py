"""Mirror the research artifacts that only live on Google Drive into a PRIVATE Hugging Face dataset, so later
Colab jobs never need the Drive consent click (each new runtime asks for it; the owner cannot click at night).

    python scripts/sync_artifacts_hf.py push <drive_root> [subdir ...]   # Drive -> HF (needs Drive mounted once)
    python scripts/sync_artifacts_hf.py pull <local_root> [subdir ...]   # HF -> VM disk (no Drive)
    python scripts/sync_artifacts_hf.py put <local_dir> <repo_subdir>    # job outputs / logs -> HF

Repo: arcana-foundation/arcana-eval-artifacts (dataset, private - asserted before every upload). Additive only:
uploads never delete remote files, pulls never touch Drive.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "arcana-foundation/arcana-eval-artifacts"
DEFAULT = ["07_DATASETS/probe_eno_v1", "11_EVALUATION/v10", "11_EVALUATION/audit_r10",
           "08_TRAINING/arcana-qwen3_8b-cpt-probeeno-lora128-s42", "17_LOGS/live"]


def api_private() -> HfApi:
    api = HfApi()
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    assert api.repo_info(REPO, repo_type="dataset").private, f"{REPO} must be private"
    return api


def push(root: str, subdirs: list[str]) -> None:
    api = api_private()
    for sd in subdirs:
        src = Path(root, sd)
        if not src.is_dir():
            print(f"SYNC_SKIP missing {src}")
            continue
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(src), path_in_repo=sd,
                          commit_message=f"mirror {sd} from Drive")
        n = sum(1 for p in src.rglob("*") if p.is_file())
        print(f"SYNC_PUSH_OK {sd} files={n}")


def pull(root: str, subdirs: list[str]) -> None:
    assert HfApi().repo_info(REPO, repo_type="dataset").private
    snapshot_download(REPO, repo_type="dataset", local_dir=root, allow_patterns=[f"{s}/*" for s in subdirs] or None)
    for sd in subdirs:
        n = sum(1 for p in Path(root, sd).rglob("*") if p.is_file())
        print(f"SYNC_PULL_OK {sd} files={n}")
        if n == 0:
            raise SystemExit(f"SYNC_PULL_EMPTY {sd}")


def put(local: str, sub: str) -> None:
    api = api_private()
    api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=local, path_in_repo=sub,
                      commit_message=f"job output {sub}")
    print(f"SYNC_PUT_OK {sub}")


if __name__ == "__main__":
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN missing (Colab Secrets)")
    cmd, path, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    if cmd == "push":
        push(path, rest or DEFAULT)
    elif cmd == "pull":
        pull(path, rest or DEFAULT)
    elif cmd == "put":
        put(path, rest[0])
    else:
        raise SystemExit(f"unknown command {cmd}")
