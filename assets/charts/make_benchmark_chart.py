"""ARCANA benchmark cards, generated from results/leaderboard.json (measured numbers only).

    python assets/charts/make_benchmark_chart.py [--hf hf/org-card]
      -> assets/charts/arcana_bench_v2.png        closed-book bench v2 (149 items), every model measured
         assets/charts/arcana_closed_book.png     closed-book bench v1 (32 items, historical)
         assets/charts/arcana_research_mode.png   research mode (with sources), raw and verified answers
         assets/charts/arcana_benchmark.png       bench v2 + research mode stacked
      --hf DIR also writes the *_en.png copies used by the Hugging Face org card.

Style: white card on a light-gray backdrop, sorted bars, value inside the bar, model name rotated
below with a small badge. Colors follow the model, never its rank (validated light-mode slots).
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent
BACK, CARD = "#e6e6ea", "#ffffff"
INK, INK2, GRID = "#191919", "#666666", "#e9e9ee"
LB = json.loads((Path(__file__).resolve().parents[2] / "results/leaderboard.json").read_text(encoding="utf-8"))
MODELS = {k: (v["color"], v["badge"], v["color"], v["label"]) for k, v in LB["models"].items()}


def rows(section):
    return {k: v for k, v in LB.get(section, {}).items() if not k.startswith("_") and isinstance(v, dict)}
plt.rcParams.update({"font.family": "DejaVu Sans"})


def card(fig, rect, title, subtitle):
    x, y, w, h = rect
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006",
                                      transform=fig.transFigure, fc=CARD, ec="#d9d9df", lw=1, zorder=-10))
    fig.text(x + 0.03, y + h - 0.045, title, fontsize=19, fontweight="bold", color=INK)
    fig.text(x + 0.03, y + h - 0.075, subtitle, fontsize=11.5, color=INK2, wrap=True)
    fig.text(x + w - 0.03, y + h - 0.045, "✦ ARCANA Foundation", fontsize=11, color=INK, ha="right",
             fontweight="bold")


def axes(fig, rect, ymax):
    ax = fig.add_axes(rect)
    ax.set_facecolor(CARD)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(plt.MaxNLocator(6))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelleft=False, labelbottom=False)
    return ax


def bar(ax, x, v, color, label, width=0.62, ymax=1.0):
    ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, v, boxstyle="round,pad=0,rounding_size=0.05",
                                mutation_aspect=ymax / 5, fc=color, ec="none"))
    ax.text(x, v * 0.5 if v > ymax * 0.12 else v + ymax * 0.03, label, ha="center", va="center",
            fontsize=13, fontweight="bold", color=ink_on(color) if v > ymax * 0.12 else INK)


def ink_on(hexcol):
    r, g, b = (int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else "white"


def badge(ax, x, key, y=-0.07):
    _, txt, col, name = MODELS[key]
    ax.text(x, y, txt, transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=13,
            fontweight="bold", color=col)
    ax.text(x + 0.06, y - 0.07, name, transform=ax.get_xaxis_transform(), ha="right", va="top", rotation=30,
            rotation_mode="anchor", fontsize=11.5, color=INK)


def bars_card(fig, rect, title, subtitle, data, ymax):
    """data: [(model_key, value 0..100)] sorted high to low."""
    x, y, w, h = rect
    card(fig, rect, title, subtitle)
    ax = axes(fig, [x + 0.04, y + 0.33 * h, w - 0.08, 0.44 * h], ymax)
    width = 0.5 if len(data) <= 4 else 0.62
    for i, (k, v) in enumerate(data):
        bar(ax, i, v, MODELS[k][0], f"{v:.1f}" if len(data) > 4 else f"{v:.0f}", width=width, ymax=ymax)
        badge(ax, i, k)
    ax.set_xlim(-0.6, len(data) - 0.4)


def bench_v2(fig, rect):
    b = rows("bench_v2")
    data = sorted(((k, v["mean"] * 100) for k, v in b.items() if k in MODELS), key=lambda d: -d[1])
    bars_card(fig, rect, "ARCANA Closed-Book Knowledge · Bench v2",
              "No retrieval · 149 expert questions in 14 traditions (Enochian, Hermetica, grimoires, alchemy, "
              "Qabalah, Golden Dawn, theurgy…) · keyword score × 100 · higher is better", data, 70)


def closed_book(fig, rect):
    b = rows("bench_v1")
    data = sorted(((k, v["mean"] * 100) for k, v in b.items() if k in MODELS), key=lambda d: -d[1])
    bars_card(fig, rect, "ARCANA Closed-Book Knowledge · Bench v1",
              "No retrieval · 32 expert questions · keyword score × 100 · higher is better (historical, rounds 3–5)",
              data, 60)


def research_mode(fig, rect):
    x, y, w, h = rect
    card(fig, rect, "ARCANA Research Mode (with sources)",
         "594 held-out questions answered from retrieved passages (BM25 + e5 + bge-reranker-v2-m3) · "
         "judged by Qwen3-14B · bar = share of best score · hatched = after verifier")
    series = [(k, False, v) for k, v in rows("grounded").items() if k in MODELS]
    series += [(k, True, v) for k, v in rows("grounded_verified").items() if k in MODELS]
    series.sort(key=lambda s: (LB["models"][s[0]]["round"], s[1]))
    metrics = [("Correctness", "correctness", 5, "{:.2f}"), ("Faithfulness to sources", "faithfulness", 5, "{:.2f}"),
               ("Hallucination-free answers", "hallucination_rate", 1, "{:.0f}%")]
    n = len(series)
    bw = min(0.7, 2.4 / max(n, 1))
    ax = axes(fig, [x + 0.04, y + 0.19 * h, w - 0.08, 0.56 * h], 100)
    for g, (m, key, mx, fmt) in enumerate(metrics):
        cx = g * 3
        for i, (k, ver, v) in enumerate(series):
            val = v.get(key)
            if val is None:
                continue
            pct = (1 - val) * 100 if key == "hallucination_rate" else val / mx * 100
            bx = cx + (i - (n - 1) / 2) * bw
            label = fmt.format(pct) if key == "hallucination_rate" else fmt.format(val)
            bar(ax, bx, pct, MODELS[k][0], label, width=bw * 0.9, ymax=100)
            if ver:
                ax.add_patch(plt.Rectangle((bx - bw * 0.45, 0), bw * 0.9, pct, fill=False, hatch="//",
                                           ec="white", lw=0))
        ax.text(cx, -0.04, m, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=12.5,
                color=INK, fontweight="bold")
    ax.set_xlim(-1.4, 7.4)
    fx = x + 0.03
    for k, ver, _ in series:
        name = MODELS[k][3] + (" + verifier" if ver else "")
        fig.patches.append(FancyBboxPatch((fx, y + 0.045 * h), 0.012, 0.024 * h / 0.45,
                                          boxstyle="round,pad=0,rounding_size=0.003", transform=fig.transFigure,
                                          fc=MODELS[k][0], ec="white", hatch="//" if ver else None, lw=0))
        fig.text(fx + 0.018, y + 0.045 * h + 0.012 * h / 0.45, name, fontsize=11, color=INK, va="center")
        fx += 0.03 + 0.0062 * len(name)


def render(name, builders, height):
    fig = plt.figure(figsize=(16, height), dpi=150, facecolor=BACK)
    n = len(builders)
    gap, top = 0.035 / n * 2, 0.03
    hh = (1 - top * 2 - gap * (n - 1)) / n
    for i, b in enumerate(builders):
        b(fig, (0.05, 1 - top - hh - i * (hh + gap), 0.90, hh))
    last = max((e.get("round") or 0 for e in LB.get("history", [])), default=0)
    fig.text(0.95, 0.008, "Measured numbers from results/leaderboard.json"
             + (f" (through round {last})" if last else "") + ". Keyword scoring is a coarse proxy: "
             "differences under ~5 points are noise.", fontsize=9, color=INK2, ha="right")
    fig.savefig(OUT / name, facecolor=BACK)
    plt.close(fig)
    print(OUT / name)


render("arcana_bench_v2.png", [bench_v2], 7.5)
render("arcana_closed_book.png", [closed_book], 7.5)
render("arcana_research_mode.png", [research_mode], 7.5)
render("arcana_benchmark.png", [bench_v2, research_mode], 14)
if "--hf" in sys.argv:
    dst = Path(sys.argv[sys.argv.index("--hf") + 1])
    for src, out in (("arcana_bench_v2.png", "bench_v2_en.png"), ("arcana_closed_book.png", "closed_book_en.png"),
                     ("arcana_research_mode.png", "research_mode_en.png")):
        shutil.copy(OUT / src, dst / out)
        print(dst / out)
