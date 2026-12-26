"""Build a CPT mix with general-text replay, against catastrophic forgetting.

    python -m arcana.replay --cpt $DS/cpt_v3 --out $DS/cpt_mix_v1 --share 0.2

Replay text: Portuguese and English Wikipedia (CC BY-SA 4.0, `wikimedia/wikipedia` on Hugging Face), articles whose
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
    from datasets import load_dataset

    src, out = Path(a.cpt), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus_chars = chars(src / "train.jsonl")
    target = int(corpus_chars * a.share / (1 - a.share))
    print(f"corpus {corpus_chars:,} chars; replay target {target:,} chars", flush=True)
    rows, got, scanned = [], 0, 0
    for cfg, quota in (("20231101.pt", target // 2), ("20231101.en", target)):
        ds = load_dataset("wikimedia/wikipedia", cfg, split="train", streaming=True)
        part = 0
        for r in ds:
            scanned += 1
            if part >= quota or got >= target:
                break
            t = r["text"]
            if len(t) < 2000 or not TERMS.search(r["title"] + " " + t[:1500]):
                continue
            t = t[:12000]
            rows.append({"text": f"{r['title']}\n\n{t}", "source": f"wikipedia:{cfg}", "license": "cc_by_sa_4.0",
                         "replay": True})
            part += len(t)
            got += len(t)
        print(f"{cfg}: {part:,} chars, total scanned {scanned:,}", flush=True)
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
