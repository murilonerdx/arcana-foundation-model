"""Free Google Drive space by moving folders to PRIVATE Hugging Face repos, verified byte for byte.

    python scripts/drive_offload.py            # upload + verify, delete nothing
    python scripts/drive_offload.py --delete   # also delete each Drive folder whose every file verified

A folder is deleted only when every file in it exists in the HF repo with the same size and, for LFS files,
the same sha256. Repos are created private and checked private before upload. Token: HF_TOKEN env.
"""
import argparse
import hashlib
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi

N = Path("/content/drive/MyDrive/ASTARON_NEXUS")
ORG = "arcana-foundation"
# (Drive folder, repo id, repo type, path inside the repo)
JOBS = [
    (N / "10_MODELS/arcana-8b-v2-cpt-lora-r64/lora", f"{ORG}/arcana-8b-v2-cpt-lora", "model", ""),
    (N / "10_MODELS/arcana-8b-v3-cpt-lora-r64/lora", f"{ORG}/arcana-8b-v3-cpt-lora", "model", ""),
    (N / "10_MODELS/arcana-8b-v4-sft-lora-r64/lora", f"{ORG}/arcana-8b-v4-sft-lora", "model", ""),
    (N / "10_MODELS/arcana-8b-v2-sft-lora-r64/lora", f"{ORG}/arcana-8b-v2-sft-lora", "model", ""),
    (N / "12_RAG", f"{ORG}/arcana-rag-index", "dataset", "12_RAG"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(api: HfApi, src: Path, repo: str, rtype: str, prefix: str) -> list[str]:
    remote = {}
    for e in api.list_repo_tree(repo, repo_type=rtype, recursive=True, expand=True):
        if hasattr(e, "size"):
            remote[e.path] = e
    bad = []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src).as_posix()
        key = f"{prefix}/{rel}" if prefix else rel
        e = remote.get(key)
        if e is None or e.size != f.stat().st_size:
            bad.append(f"{key}: missing or size differs")
        elif getattr(e, "lfs", None) and e.lfs.sha256 != sha256(f):
            bad.append(f"{key}: sha256 differs")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    for src, repo, rtype, prefix in JOBS:
        if not src.exists():
            print("absent (skip):", src)
            continue
        size = sum(p.stat().st_size for p in src.rglob("*") if p.is_file()) // 2**20
        api.create_repo(repo, repo_type=rtype, private=True, exist_ok=True)
        info = api.dataset_info(repo) if rtype == "dataset" else api.model_info(repo)
        if not info.private:
            raise SystemExit(f"{repo} is not private - aborting")
        api.upload_folder(folder_path=str(src), repo_id=repo, repo_type=rtype, path_in_repo=prefix or None,
                          commit_message=f"Drive offload backup: {src.name}")
        bad = verify(api, src, repo, rtype, prefix)
        if bad:
            print(f"VERIFY_FAILED {repo}: {bad[:5]}")
            continue
        print(f"VERIFIED {src} ({size} MB) -> {rtype}:{repo}")
        if a.delete:
            shutil.rmtree(src)
            print(f"DELETED {src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
