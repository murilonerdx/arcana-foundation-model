"""Compute budget before any launch (CLAUDE.md rule 2): GPU-hours and Colab compute units from measured inputs.

Training time = real dataset tokens x epochs / measured throughput. Tokens come from an exact tokenizer count
(`--tokenizer`, run it on Colab) or from the real character count divided by a measured chars/token ratio
(default 2.9; measured 2.84-3.08 on our packed CPT runs, docs/training/06-infra.md §2.6). Throughput is never
guessed: pass `--tokens-per-sec` from a smoke test, or `--from-leaderboard <key>` to derive it from a finished
run in results/leaderboard.json (steps x tokens/step / runtime_s; runtime includes in-loop eval, so it is
slightly conservative). The compute-unit rate must be read from the Colab UI in the launch session.

    python -m arcana.budget --run configs/runs/<run_id>.yaml --dataset $ROOT/07_DATASETS/cpt_k2 \\
        --from-leaderboard cpt_v4 --units-per-hour <rate from Colab UI> [--bench-hours 0.5] [--write budget.json]
    python -m arcana.budget --dataset data.jsonl --epochs 2 --tokens-per-sec <measured> --units-per-hour <rate>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_CHARS_PER_TOKEN = 2.9  # measured 2.84-3.08 (06 §2.6)
DEFAULT_TOKENS_PER_STEP = 4 * 4 * 4096  # batch x grad_acc x max_seq of every packed run in rounds 2-9
RANGE = 0.20  # reported band: +-20 %


def train_file(dataset: str) -> Path:
    p = Path(dataset)
    return p / "train.jsonl" if p.is_dir() else p


def record_text(r: dict) -> str:
    """The text a record contributes: `text` (CPT) or the message contents (SFT; chat-template tokens excluded)."""
    if isinstance(r.get("text"), str):
        return r["text"]
    msgs = r.get("messages")
    if isinstance(msgs, list):
        return "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict))
    return ""


def iter_texts(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield record_text(json.loads(line))


def count_chars(dataset: str) -> tuple[int, int]:
    """(records, characters) of the training file, streamed."""
    n = chars = 0
    for t in iter_texts(train_file(dataset)):
        n += 1
        chars += len(t)
    return n, chars


def count_tokens(dataset: str, tokenizer: str) -> int:
    """Exact token count with the base tokenizer (Colab; lazy import; +1 per record for EOS like arcana.train)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer)
    total = 0
    for t in iter_texts(train_file(dataset)):
        total += len(tok(t, add_special_tokens=False)["input_ids"]) + 1
    return total


def throughput_from_leaderboard(key: str, leaderboard: str = "results/leaderboard.json",
                                tokens_per_step: int = DEFAULT_TOKENS_PER_STEP,
                                epochs: float | None = None) -> dict:
    """Measured tokens/s of a finished packed run: steps x tokens_per_step / runtime_s.
    With `epochs`, also returns the implied chars/token (train_chars x epochs / trained tokens) as a cross-check."""
    d = json.loads(Path(leaderboard).read_text(encoding="utf-8"))
    runs = d.get("train") or d.get("training") or {}
    if key not in runs:
        raise KeyError(f"{key!r} not in the leaderboard training section (have: {sorted(runs)})")
    r = runs[key]
    for f in ("steps", "runtime_s"):
        if not r.get(f):
            raise ValueError(f"leaderboard run {key!r} has no {f}")
    tokens = r["steps"] * tokens_per_step
    out = {"source": f"{leaderboard}:train.{key}", "run": r.get("run"), "steps": r["steps"],
           "runtime_s": r["runtime_s"], "tokens_per_step": tokens_per_step, "trained_tokens": tokens,
           "tokens_per_s": round(tokens / r["runtime_s"], 1),
           "note": "packed run assumed (every step full); runtime includes in-loop eval"}
    if epochs and r.get("train_chars"):
        out["implied_chars_per_token"] = round(r["train_chars"] * epochs / tokens, 3)
    return out


def estimate(train_tokens: float, epochs: float, tokens_per_s: float, units_per_hour: float | None = None, *,
             tokens_per_step: int | None = None, extra_hours: dict | None = None) -> dict:
    if tokens_per_s <= 0:
        raise ValueError("tokens_per_s must be > 0 (measured)")
    total = train_tokens * epochs
    train_h = total / tokens_per_s / 3600
    extra = {k: float(v) for k, v in (extra_hours or {}).items() if v}
    gpu_h = train_h + sum(extra.values())
    res = {"train_tokens": int(train_tokens), "epochs": epochs, "tokens_total": int(total),
           "tokens_per_s": tokens_per_s, "train_hours": round(train_h, 3), "extra_hours": extra,
           "gpu_hours": round(gpu_h, 3), "gpu_hours_range": [round(gpu_h * (1 - RANGE), 3),
                                                            round(gpu_h * (1 + RANGE), 3)]}
    if tokens_per_step:
        res["steps"] = math.ceil(total / tokens_per_step)
        res["tokens_per_step"] = tokens_per_step
    if units_per_hour:
        u = gpu_h * units_per_hour
        res.update(units_per_hour=units_per_hour, units=round(u, 1),
                   units_range=[round(u * (1 - RANGE), 1), round(u * (1 + RANGE), 1)])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GPU-hours and compute units for a run, from measured inputs")
    ap.add_argument("--run", help="run YAML (epochs, tokens/step, dataset path, chars/token)")
    ap.add_argument("--root", default=None, help="expand $ROOT in the run YAML")
    ap.add_argument("--allow-unpinned", action="store_true")
    ap.add_argument("--dataset", help="dataset dir (train.jsonl) or a .jsonl file; default: data.path of --run")
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--tokens-per-sec", type=float, help="measured training throughput")
    ap.add_argument("--from-leaderboard", metavar="KEY", help="derive tokens/s from leaderboard train.<KEY>")
    ap.add_argument("--leaderboard", default="results/leaderboard.json")
    ap.add_argument("--leaderboard-epochs", type=float, help="epochs of that run (prints implied chars/token)")
    ap.add_argument("--tokens-per-step", type=int, help=f"default: from --run, else {DEFAULT_TOKENS_PER_STEP}")
    ap.add_argument("--chars-per-token", type=float, help=f"default: from --run, else {DEFAULT_CHARS_PER_TOKEN}")
    ap.add_argument("--tokenizer", help="exact token count with this tokenizer (Colab only)")
    ap.add_argument("--units-per-hour", type=float, help="compute-unit rate read from the Colab UI this session")
    for k in ("eval", "bench", "teacher", "setup"):
        ap.add_argument(f"--{k}-hours", type=float, default=None, help=f"{k} GPU time to add (measured/estimated)")
    ap.add_argument("--write", help="write the estimate as JSON to this path")
    a = ap.parse_args(argv)

    run = None
    if a.run:
        from arcana import runcfg

        run = runcfg.load(a.run, allow_unpinned=a.allow_unpinned, root=a.root)
    o = run["optim"] if run else {}
    b = run["budget"] if run else {}
    dataset = a.dataset or (run["data"]["path"] if run else None)
    epochs = a.epochs or o.get("epochs")
    if not dataset or not epochs:
        ap.error("--dataset and --epochs are required (or --run)")
    tps_step = a.tokens_per_step or (o["per_device_batch"] * o["grad_acc"] * run["model"]["max_seq"] if run
                                     else DEFAULT_TOKENS_PER_STEP)

    measured = None
    if a.from_leaderboard:
        measured = throughput_from_leaderboard(a.from_leaderboard, a.leaderboard,
                                               a.tokens_per_step or DEFAULT_TOKENS_PER_STEP, a.leaderboard_epochs)
        print("THROUGHPUT", json.dumps(measured))
    tps = a.tokens_per_sec or (measured or {}).get("tokens_per_s") or b.get("throughput_tokens_per_s")
    if not tps:
        print("BUDGET_REFUSED: no measured throughput (pass --tokens-per-sec or --from-leaderboard)")
        return 2

    if a.tokenizer:
        tokens = count_tokens(dataset, a.tokenizer)
        records, chars = count_chars(dataset)
        token_src = f"exact ({a.tokenizer})"
    else:
        records, chars = count_chars(dataset)
        cpt = a.chars_per_token or b.get("chars_per_token") or DEFAULT_CHARS_PER_TOKEN
        tokens = chars / cpt
        token_src = f"chars / {cpt} (measured ratio)"

    extra = {k: getattr(a, f"{k}_hours") if getattr(a, f"{k}_hours") is not None else b.get(f"{k}_hours")
             for k in ("eval", "bench", "teacher", "setup")}
    upr = a.units_per_hour or b.get("units_per_hour")
    res = estimate(tokens, epochs, tps, upr, tokens_per_step=tps_step, extra_hours=extra)
    res.update(run_id=run["run_id"] if run else None, dataset=str(train_file(dataset)), records=records,
               chars=chars, token_count=token_src, throughput_source=(measured or {}).get("source")
               or ("--tokens-per-sec" if a.tokens_per_sec else "run yaml budget.throughput_tokens_per_s"))
    if run and b.get("max_gpu_hours") is not None:
        res["max_gpu_hours"] = b["max_gpu_hours"]
        res["within_cap"] = res["gpu_hours_range"][1] <= b["max_gpu_hours"]
    print(json.dumps(res, indent=1))
    if a.write:
        Path(a.write).write_text(json.dumps(res, indent=1), encoding="utf-8")
    if not upr:
        print(f"BUDGET_INCOMPLETE est_h={res['gpu_hours']} units=? (pass --units-per-hour from the Colab UI)")
        return 3
    print(f"BUDGET_OK est_h={res['gpu_hours']} range_h={res['gpu_hours_range']} units={res['units']} "
          f"range_units={res['units_range']}")
    if res.get("within_cap") is False:
        print(f"BUDGET_OVER_CAP upper {res['gpu_hours_range'][1]} h > max_gpu_hours {res['max_gpu_hours']}")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
