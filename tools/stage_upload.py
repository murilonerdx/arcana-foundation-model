"""Build an upload folder for Google Drive with ONE copy of each unique, non-private, readable document.

Uses NTFS hardlinks (same volume) -> no extra disk space; falls back to copy if linking fails.
Source files are never modified. Writes upload_manifest.jsonl (rel_path, sha256) next to the files.

    python tools/stage_upload.py --root D:/Espiritualidade --catalog data/inventory/catalog.jsonl --dest D:/ASTARON_UPLOAD
"""
import argparse
import json
import os
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--catalog", default="data/inventory/catalog.jsonl")
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    root, dest = Path(a.root), Path(a.dest) / "01_RAW_DOCUMENTS"
    dest.mkdir(parents=True, exist_ok=True)
    seen, n, linked, copied, size = set(), 0, 0, 0, 0
    with (Path(a.dest) / "upload_manifest.jsonl").open("w", encoding="utf-8") as man:
        for line in open(a.catalog, encoding="utf-8"):
            e = json.loads(line)
            if e["private"] or e["kind"] not in ("document", "image") or e["errors"] or not e["sha256"]:
                continue
            if e["sha256"] in seen:
                continue
            seen.add(e["sha256"])
            src, dst = root / e["rel_path"], dest / e["rel_path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                try:
                    os.link(src, dst)
                    linked += 1
                except OSError:
                    shutil.copy2(src, dst)
                    copied += 1
            n += 1
            size += e["size_bytes"]
            man.write(json.dumps({"rel_path": e["rel_path"], "sha256": e["sha256"]}, ensure_ascii=False) + "\n")
    print(f"{n} files staged ({size / 1e9:.2f} GB) linked={linked} copied={copied} -> {dest}")


if __name__ == "__main__":
    main()
