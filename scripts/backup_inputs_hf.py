"""Copy the training inputs that still live only on Drive to a PRIVATE Hugging Face dataset, so later rounds can run
without mounting Drive (the mount needs the owner's click on every new runtime).

Nothing is deleted from Drive. Privacy is asserted before the upload; sizes are verified after it.

    python scripts/backup_inputs_hf.py            (Colab, HF_TOKEN in the environment, Drive mounted)
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

N = Path("/content/drive/MyDrive/ASTARON_NEXUS")
R = Path("/content/drive/MyDrive/ASTARON_RAW")
REPO = "arcana-foundation/arcana-train-inputs"
FILES = [  # (local path, path in the repo)
    (N / "02_INVENTORY/catalog.jsonl", "02_INVENTORY/catalog.jsonl"),
    (R / "02_WEB_HARVEST/catalog.jsonl", "02_WEB_HARVEST/catalog.jsonl"),
    (N / "07_DATASETS/cpt_v3/train.jsonl", "07_DATASETS/cpt_v3/train.jsonl"),
    (N / "07_DATASETS/cpt_v3/val.jsonl", "07_DATASETS/cpt_v3/val.jsonl"),
]


def main() -> int:
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(REPO).private:
        raise SystemExit(f"{REPO} is not private - aborting")
    for src, dst in FILES:
        if not src.exists():
            print("SKIP missing", src)
            continue
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=REPO, repo_type="dataset",
                        commit_message=f"backup {dst}")
        print("UPLOADED", dst, src.stat().st_size)
    sizes = {e.path: e.size for e in api.list_repo_tree(REPO, repo_type="dataset", recursive=True)
             if hasattr(e, "size")}
    bad = [d for s, d in FILES if s.exists() and sizes.get(d) != s.stat().st_size]
    print("BACKUP_INPUTS_OK" if not bad else f"BACKUP_INPUTS_SIZE_MISMATCH {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
