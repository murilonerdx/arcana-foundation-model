"""Build a CPT mix with general-text replay, against catastrophic forgetting.

    python -m arcana.replay --cpt $DS/cpt_v3 --out $DS/cpt_mix_v1 --share 0.2

Replay text: Portuguese and English Wikipedia (CC BY-SA 4.0, `wikimedia/wikipedia` on Hugging Face, 20231101 dump), articles whose
title or lead matches broad esoteric / religion / philosophy / history terms. That is general knowledge the base model
already had and the corpus-only CPT overwrote (Hermeticism, modern occultism, Hekate, tarot dropped in round 7).
The replay share is measured in characters. The val set is copied unchanged, so eval_loss stays comparable.
"""
import argparse
import json
import random
import re
import shutil
from pathlib import Path

TERMS = re.compile(
    r"herm[eé]t|alqu[ií]m|alchem|ocult|esot[eé]r|cabal|kabbal|qabal|gn[oó]st|neoplat|plat[oô]n|magi[ac]|"
    r"astrolog|tar[oô]t?\b|ma[cç]on|freemason|rosa-?cruz|rosicruc|teosof|theosoph|mitolog|mytholog|religi|"
    r"filosof|philosoph|h[eé]cat|hekate|golden dawn|crowley|thelema|renascen|renaissance|grim[oó]i?r|"
    r"anjo|angel|dem[oô]n|daemon|teurg|theurg|cristian|christian|judaism|juda[ií]sm|isl[aã]|gr[eé]cia antiga|"
    r"ancient greece|egito antigo|ancient egypt|m[ií]stic|mystic|or[aá]culo|oracle|enoch|dee\b|kelley|paracels|"
    r"ficino|bruno|agrippa|trismegist|cabbal|sefir|sephir|kabal|druid|pag[aã]n|wicca|xaman|shaman",
    re.I,
)


def chars(p: Path) -> int:
    return sum(len(json.loads(l)["text"]) for l in open(p, encoding="utf-8") if l.strip())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", type=float, default=0.2, help="replay share of the final mix, in characters")
    ap.add_argument("--seed", type=int, default=8)
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    src, out = Path(a.cpt), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus_chars = chars(src / "train.jsonl")
    target = int(corpus_chars * a.share / (1 - a.share))
    print(f"corpus {corpus_chars:,} chars; replay target {target:,} chars", flush=True)
    # direct shard download (streaming the dataset hangs on Colab); kept on local disk, never on Drive
    shards = [("20231101.pt", "train-00000-of-00006.parquet", target // 2),
              ("20231101.pt", "train-00001-of-00006.parquet", target // 2),
              ("20231101.en", "train-00000-of-00041.parquet", target)]
    rows, got, scanned, per = [], 0, 0, {}
    for cfg, fname, quota in shards:
        if got >= target or per.get(cfg, 0) >= quota:
            continue
        path = hf_hub_download("wikimedia/wikipedia", f"{cfg}/{fname}", repo_type="dataset", cache_dir="/content/hf_wiki")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["title", "text"]):
            for title, t in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
                scanned += 1
                if got >= target or per.get(cfg, 0) >= quota:
                    break
                if len(t) < 2000 or not TERMS.search(title + " " + t[:1500]):
                    continue
                t = t[:12000]
                rows.append({"text": f"{title}\n\n{t}", "source": f"wikipedia:{cfg}", "license": "cc_by_sa_4.0",
                             "replay": True})
                per[cfg] = per.get(cfg, 0) + len(t)
                got += len(t)
        print(f"{cfg}/{fname}: {per.get(cfg, 0):,} chars, scanned {scanned:,}", flush=True)
    corpus = [json.loads(l) for l in open(src / "train.jsonl", encoding="utf-8") if l.strip()]
    mix = corpus + rows
    random.Random(a.seed).shuffle(mix)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(src / "val.jsonl", out / "val.jsonl")
    meta = {"corpus_records": len(corpus), "replay_records": len(rows), "corpus_chars": corpus_chars,
            "replay_chars": got, "replay_share": round(got / (got + corpus_chars), 3), "source": str(src)}
    (out / "replay_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("REPLAY_MIX", meta, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
