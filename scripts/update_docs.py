"""Regenerate the auto-generated result sections from results/leaderboard.json (measured numbers only).

    python scripts/update_docs.py            # rewrites the blocks between AUTO markers, prints changed files

Blocks (<!-- AUTO:<NAME>:START --> ... <!-- AUTO:<NAME>:END -->):
    LEADERBOARD  README.md, docs/EVALUATION_REPORT.md, hf/org-card/README.md
    SERVING      docs/MODEL_REGISTRY.md, docs/PROJECT_STATUS.md
A file without the markers gets the block appended at its end (docs/) or is skipped (README, HF card).
Hand-written text outside the markers is never touched.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LB = json.loads((ROOT / "results/leaderboard.json").read_text(encoding="utf-8"))
M = LB["models"]
CAT = {"alquimia": "Alchemy", "astrologia_magia_natural": "Astrology / natural magic", "cabala": "Qabalah",
       "enochiano": "Enochian", "geral": "General", "golden_dawn": "Golden Dawn", "grimorios": "Grimoires",
       "hekate": "Hekate", "hermetismo": "Hermeticism", "liber_loagaeth": "Liber Loagaeth", "metodo": "Method",
       "ocultismo_moderno": "Modern occultism", "taro": "Tarot", "teurgia": "Theurgy"}


def rows(sec):
    return {k: v for k, v in LB.get(sec, {}).items() if not k.startswith("_") and isinstance(v, dict)}


def name(k):
    return M.get(k, {}).get("label", k)


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def pct(x):
    return "–" if x is None else f"{x * 100:.1f}%"


def leaderboard() -> str:
    out = []
    b2 = rows("bench_v2")
    if b2:
        order = sorted(b2, key=lambda k: -b2[k]["mean"])
        best = order[0]
        out += ["### Closed-book bench v2 (149 items, no retrieval)", "",
                "| Model | Mean | Violations |", "|---|---|---|"]
        out += [f"| {'**' + name(k) + '**' if k == best else name(k)} | {f3(b2[k]['mean'])} | "
                f"{pct(b2[k].get('violations'))} |" for k in order]
        cats = sorted({c for v in b2.values() for c in v.get("by_category", {})})
        if cats:
            out += ["", "By tradition (keyword score, 0–1):", "",
                    "| Tradition | " + " | ".join(name(k) for k in order) + " |",
                    "|---|" + "---|" * len(order)]
            for c in cats:
                vals = [b2[k].get("by_category", {}).get(c) for k in order]
                top = max(v for v in vals if v is not None)
                cells = ["–" if v is None else (f"**{v:.2f}**" if v == top else f"{v:.2f}") for v in vals]
                out.append(f"| {CAT.get(c, c)} | " + " | ".join(cells) + " |")
    g = [(k, False, v) for k, v in rows("grounded").items()] + [(k, True, v) for k, v in rows("grounded_verified").items()]
    if g:
        g.sort(key=lambda s: (M.get(s[0], {}).get("round", 99), s[1]))
        out += ["", "### Research mode, with sources (594 held-out questions, judged by Qwen3-14B)", "",
                "| Model | Correctness (0–5) | Faithfulness (0–5) | Hallucination | Abstain |", "|---|---|---|---|---|"]
        out += [f"| {name(k)}{' + verifier' if ver else ''} | {f3(v.get('correctness'))} | {f3(v.get('faithfulness'))} | "
                f"{pct(v.get('hallucination_rate'))} | {pct(v.get('abstain_rate'))} |" for k, ver, v in g]
    b1 = rows("bench_v1")
    if b1:
        out += ["", "### Closed-book bench v1 (32 items, historical)", "", "| Model | Mean |", "|---|---|"]
        out += [f"| {name(k)} | {f3(v['mean'])} |" for k, v in sorted(b1.items(), key=lambda kv: -kv[1]["mean"])]
    last = max((h.get("round") or 0 for h in LB.get("history", [])), default=None)
    out += ["", "_Generated from `results/leaderboard.json` by `scripts/update_docs.py`"
            + (f" (last merged round: {last})" if last else "") + ". Keyword scores are a coarse proxy; differences "
            "under ~0.05 are noise. Judge scores come from an LLM, not human review._"]
    return "\n".join(out)


def serving() -> str:
    s = LB.get("serving", {})
    lines = ["### Serving decision (by the numbers)", "",
             "| Mode | Model | Rule |", "|---|---|---|",
             f"| Research (with sources) | {name(s.get('research', '').replace('+verify', ''))}"
             f"{' + answer verifier' if s.get('research', '').endswith('+verify') else ''} | lowest hallucination "
             "with correctness ≥ 3.5 |",
             f"| Closed-book | {name(s.get('closed_book', ''))} | best bench v2 mean, violations ≤ base |", ""]
    tr = rows("train")
    if tr:
        lines += ["| Run | Records | Train loss | Eval loss | Steps | Hours |", "|---|---|---|---|---|---|"]
        for k, v in tr.items():
            h = (v.get("runtime_s") or 0) / 3600
            lines.append(f"| {v.get('run', k)} | {v.get('train_records', '–')} | {f3(v.get('train_loss'))} | "
                         f"{f3(v.get('eval_loss'))} | {v.get('steps', '–')} | {h:.1f} |")
    return "\n".join(lines)


def inject(path: Path, block: str, body: str, append: bool) -> bool:
    if not path.exists():
        return False
    s = path.read_text(encoding="utf-8")
    start, end = f"<!-- AUTO:{block}:START -->", f"<!-- AUTO:{block}:END -->"
    new = f"{start}\n{body}\n{end}"
    if start in s and end in s:
        t = re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: new, s, flags=re.S)
    elif append:
        t = s.rstrip() + f"\n\n## Latest results (auto-generated)\n\n{new}\n"
    else:
        return False
    if t != s:
        path.write_text(t, encoding="utf-8")
        return True
    return False


def main():
    lb, sv = leaderboard(), serving()
    jobs = [("README.md", "LEADERBOARD", lb, False), ("docs/EVALUATION_REPORT.md", "LEADERBOARD", lb, True),
            ("hf/org-card/README.md", "LEADERBOARD", lb, False), ("docs/MODEL_REGISTRY.md", "SERVING", sv, True),
            ("docs/PROJECT_STATUS.md", "SERVING", sv, True)]
    for rel, block, body, app in jobs:
        if inject(ROOT / rel, block, body, app):
            print("updated", rel)


if __name__ == "__main__":
    main()
