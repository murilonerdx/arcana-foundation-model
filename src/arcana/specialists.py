"""Specialist adapters (PREPARED, not yet trained): data slices per tradition and a question router.

    # build the data slice for one specialist (Colab; reads the round-6 datasets, writes 07_DATASETS/spec_<name>)
    python -m arcana.specialists data --config configs/specialists/enochian.json --root $ROOT
    # route a question (which specialist adapter + mode)
    python -m arcana.specialists route "Quais são as 19 Chamadas enoquianas?"

Slice = CPT records whose document has one of the categories (knowledge) + SFT records whose source chunk has
one of the categories (behaviour) + a fixed share of general / false-premise records (regression guard).
Each specialist is evaluated on the bench-v2 items of its categories AND on the full bench (no regression).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .taxonomy import classify


def _cats_match(cats: list[str] | None, wanted: list[str]) -> bool:
    return any(c == w or c.startswith(w + "/") for c in (cats or []) for w in wanted)


def build_slice(cfg: dict, root: str, guard_share: float = 0.15, seed: int = 5) -> dict:
    ds = Path(root, "07_DATASETS")
    out = Path(cfg["dataset"].replace("$ROOT", root))
    out.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(seed)
    wanted = cfg["categories"]
    # knowledge: CPT text of the tradition, turned into plain continuation records (SFT trainer accepts "text")
    cpt = [json.loads(l) for l in (ds / "cpt_v3" / "train.jsonl").open(encoding="utf-8")]
    know = [{"text": r["text"], "kind": "cpt_text"} for r in cpt if _cats_match(r.get("categories"), wanted)]
    # behaviour: grounded SFT items of the tradition (sftgen keeps no category on records -> match on the passage)
    sft = [json.loads(l) for l in (ds / "sft_v4" / "train.jsonl").open(encoding="utf-8")]
    beh, guard = [], []
    for r in sft:
        if r.get("kind") in ("general", "false_premise_closed", "false_premise_rag"):
            guard.append(r)
            continue
        text = " ".join(m["content"] for m in r["messages"] if m["role"] == "user")
        if _cats_match(classify("", text), wanted):
            beh.append(r)
    n_guard = int((len(know) + len(beh)) * guard_share)
    recs = know + beh + rnd.sample(guard, min(len(guard), n_guard))
    rnd.shuffle(recs)
    with (out / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    val_src = ds / "sft_v4" / "val.jsonl"
    if val_src.exists():
        (out / "val.jsonl").write_bytes(val_src.read_bytes())
    stats = {"cpt_text": len(know), "sft_domain": len(beh), "guard": min(len(guard), n_guard), "total": len(recs)}
    (out / "manifest.json").write_text(json.dumps({"config": cfg["run"], "categories": wanted, "stats": stats,
                                                   "sources": ["cpt_v3", "sft_v4"]}, indent=1), encoding="utf-8")
    return stats


def route(question: str, spec_dir: str = "configs/specialists") -> dict:
    """Pick the specialist whose categories best match the question (rule-based taxonomy); fall back to general."""
    cats = classify("", question)
    best, score = None, 0
    for p in sorted(Path(spec_dir).glob("*.json")):
        cfg = json.loads(p.read_text(encoding="utf-8"))
        s = sum(_cats_match([c], cfg["categories"]) for c in cats)
        if s > score:
            best, score = cfg, s
    return {"question": question, "categories": cats,
            "specialist": best["run"] if best else None, "fallback": "arcana general (v3 SFT / CPT by mode)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--config", required=True)
    d.add_argument("--root", required=True)
    r = sub.add_parser("route")
    r.add_argument("question")
    a = ap.parse_args(argv)
    if a.cmd == "data":
        print(json.dumps(build_slice(json.loads(Path(a.config).read_text(encoding="utf-8")), a.root), indent=1))
    else:
        print(json.dumps(route(a.question), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
