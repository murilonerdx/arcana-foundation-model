"""Open handwritten-text-recognition (HTR) ground truth: line image + human transcription.

Streams a Hugging Face dataset and keeps a stratified sample (by language x period x script), so the
manuscript signal is balanced and the full dataset (tens of GB) is never copied. Nothing here trains.

Layout (lines are stored in parquet shards: 50k loose files would choke the Drive FUSE mount):
    pairs/htr_<name>/shard_<nnnn>.parquet   columns: pair_id, image (bytes), image_ext, text, meta (json)
    pairs/htr_<name>/index.jsonl            one row per line: pair_id, shard, text, licenses, era, script, ...
    pairs_catalog.jsonl                     one row per shard (source, counts by era/script/language, license)
    pairs/htr_<name>/SAMPLE_LOG.json        sampling parameters, strata counts, rows scanned
"""
from __future__ import annotations

import io
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .pairs import era_of


@dataclass
class HTRSpec:
    name: str                  # source = htr_<name>
    repo: str
    license: str               # dataset-level license class
    license_basis: str
    flags: tuple = ()
    split: str = "train"       # never sample validation/test: keeps their manuscript-level split clean


SPECS = {
    "catmus_medieval": HTRSpec(
        "catmus_medieval", "CATMuS/medieval", "cc_by",
        "CATMuS Medieval v1.6.0, CC BY 4.0 (HF card); cite clerice:hal-04453952"),
    "catmus_modern": HTRSpec(
        "catmus_modern", "CATMuS/modern", "cc_by",
        "CATMuS Modern & Contemporary v1.0.0, CC BY 4.0 (HF card)",
        flags=("reused_source_datasets_licenses_not_stated_on_card",)),
}


def _row_facets(name: str, r: dict) -> tuple[int | None, str, str]:
    """(year, script, language) from the dataset's own columns."""
    if name == "catmus_medieval":
        c = r.get("century")
        year = (int(c) - 1) * 100 + 50 if c else None          # mid-century
        return year, "handwritten", str(r.get("language") or "")
    nb, na = r.get("not_before"), r.get("not_after")
    year = int((int(nb) + int(na)) / 2) if nb and na else (int(nb) if nb else None)
    wt = str(r.get("writing_type") or "")
    script = "handwritten" if wt == "handwritten" else "print" if wt == "printed" else wt or "unknown"
    return year, script, str(r.get("language") or "")


def _stratum(name: str, r: dict, year, script, lang) -> tuple:
    if name == "catmus_medieval":
        return (lang, r.get("century"), r.get("script_type"))
    return (lang, script, (year // 50 * 50) if year else None)


def ingest_htr(root: Path, name: str, max_lines: int, per_stratum: int | None = None,
               max_scan: int = 400_000, shard_size: int = 1000, handwritten_share: float = 0.8,
               log=print) -> dict:
    from datasets import Image as HFImage
    from datasets import load_dataset
    import pyarrow as pa
    import pyarrow.parquet as pq

    spec = SPECS[name]
    src = f"htr_{name}"
    out = root / "pairs" / src
    out.mkdir(parents=True, exist_ok=True)
    index = out / "index.jsonl"
    have = set()
    if index.exists():
        for line in index.open(encoding="utf-8"):
            try:
                have.add(json.loads(line)["pair_id"])
            except (ValueError, KeyError):
                pass
    shard_no = len(list(out.glob("shard_*.parquet")))
    ds = load_dataset(spec.repo, split=spec.split, streaming=True).cast_column("im", HFImage(decode=False))
    ds = ds.shuffle(seed=1234, buffer_size=5000)   # spread across manuscripts before the quotas bite
    per_stratum = per_stratum or max(50, max_lines // 60)
    hw_cap = int(max_lines * handwritten_share) if name == "catmus_modern" else max_lines
    strata, kept, scanned, buf = Counter(), Counter(), 0, []
    total = len(have)
    t0 = time.time()

    def flush():
        nonlocal shard_no, buf
        if not buf:
            return
        shard = f"shard_{shard_no:04d}.parquet"
        tbl = pa.table({"pair_id": [b["pair_id"] for b in buf], "image": [b["image"] for b in buf],
                        "image_ext": [b["ext"] for b in buf], "text": [b["text"] for b in buf],
                        "meta": [json.dumps(b["meta"], ensure_ascii=False) for b in buf]})
        tmp = out / (shard + ".tmp")
        pq.write_table(tbl, tmp, compression="zstd")
        tmp.replace(out / shard)
        c_era = Counter(b["meta"]["era"] for b in buf)
        c_script = Counter(b["meta"]["script"] for b in buf)
        c_lang = Counter(b["meta"]["language"] for b in buf)
        with index.open("a", encoding="utf-8") as f:
            for b in buf:
                f.write(json.dumps({"pair_id": b["pair_id"], "shard": shard, "text": b["text"],
                                    **{k: b["meta"][k] for k in ("era", "script", "language", "year",
                                                                  "shelfmark", "image_license", "text_license")}},
                                   ensure_ascii=False) + "\n")
        with (root / "pairs_catalog.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"pair_id": f"{src}/{shard}", "source": src, "kind": "shard", "lines": len(buf),
                                "granularity": "line", "text_kind": "human_ground_truth",
                                "image_license": spec.license, "text_license": spec.license,
                                "license_basis": spec.license_basis, "flags": list(spec.flags),
                                "era": dict(c_era), "script": dict(c_script), "language": dict(c_lang),
                                "source_url": f"https://huggingface.co/datasets/{spec.repo}",
                                "image_path": f"pairs/{src}/{shard}",
                                "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "synthetic": False}, ensure_ascii=False) + "\n")
        shard_no += 1
        buf = []

    for i, r in enumerate(ds):
        scanned += 1
        if total >= max_lines or scanned > max_scan:
            break
        pid = f"{src}_{spec.split}_{r.get('shelfmark', 'x')}_{i:07d}".replace("/", "_").replace(" ", "_")[:120]
        if pid in have:
            continue
        text = (r.get("text") or "").strip()
        img = r.get("im") or {}
        if not text or not img.get("bytes"):
            continue
        year, script, lang = _row_facets(name, r)
        st = _stratum(name, r, year, script, lang)
        strata[st] += 1
        if kept[st] >= per_stratum:
            continue
        non_hw = total - len(have) - kept.get(("__hw__",), 0)
        if name == "catmus_modern" and script != "handwritten" and non_hw >= max_lines - hw_cap:
            continue  # printed/typewritten capped so handwriting dominates
        path = str(img.get("path") or "")
        ext = path.rsplit(".", 1)[-1].lower() if "." in path else "png"
        meta = {"dataset": spec.repo, "split": spec.split, "row": i, "year": year, "era": era_of(year),
                "script": script, "language": lang, "shelfmark": r.get("shelfmark"),
                "image_license": spec.license, "text_license": spec.license,
                "license_basis": spec.license_basis, "flags": list(spec.flags),
                **{k: r.get(k) for k in ("century", "not_before", "not_after", "script_type", "writing_type",
                                         "genre", "project", "line_type", "region", "region_type", "gen_split")
                   if k in r}}
        buf.append({"pair_id": pid, "image": img["bytes"], "ext": ext, "text": text, "meta": meta})
        kept[st] += 1
        if script == "handwritten":
            kept[("__hw__",)] += 1
        total += 1
        if len(buf) >= shard_size:
            flush()
            log(f"{src}: {total} lines kept, {scanned} scanned, {len(strata)} strata, {time.time() - t0:.0f}s")
    flush()
    logd = {"source": src, "repo": spec.repo, "split": spec.split, "max_lines": max_lines,
            "per_stratum": per_stratum, "scanned": scanned, "kept_total": total,
            "handwritten_kept": kept.get(("__hw__",), 0), "strata_seen": len(strata),
            "strata_kept": {str(k): v for k, v in kept.items() if k != ("__hw__",)},
            "license": spec.license, "license_basis": spec.license_basis, "flags": list(spec.flags),
            "seconds": round(time.time() - t0)}
    (out / "SAMPLE_LOG.json").write_text(json.dumps(logd, ensure_ascii=False, indent=1), encoding="utf-8")
    return {k: logd[k] for k in ("source", "kept_total", "handwritten_kept", "scanned", "strata_seen", "seconds")}
