"""ARCANA benchmark cards (measured numbers only, from docs/EVALUATION_REPORT.md).

    python assets/charts/make_benchmark_chart.py
      -> assets/charts/arcana_benchmark.png            (both cards stacked)
         assets/charts/arcana_closed_book.png          (card 1)
         assets/charts/arcana_research_mode.png        (card 2)

Style: white card on a light-gray backdrop, sorted bars, value inside the bar, model name rotated
below with a small badge. Colors follow the model, never its rank (validated light-mode slots).
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent
BACK, CARD = "#e6e6ea", "#ffffff"
INK, INK2, GRID = "#191919", "#666666", "#e9e9ee"
MODELS = {  # name -> (color, badge text, badge color)
    "Qwen3-8B (base)": ("#f47230", "Q", "#f47230"),
    "ARCANA CPT": ("#6a4ce2", "✦", "#6a4ce2"),
    "ARCANA v3 (SFT)": ("#257de0", "✦", "#257de0"),
    "ARCANA v2 (CPT+SFT)": ("#00a888", "✦", "#00a888"),
}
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
            fontsize=13, fontweight="bold", color="white" if v > ymax * 0.12 else INK)


def badge(ax, x, name, y=-0.07):
    _, txt, col = MODELS[name]
    ax.text(x, y, txt, transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=13,
            fontweight="bold", color=col)
    ax.text(x + 0.06, y - 0.07, name, transform=ax.get_xaxis_transform(), ha="right", va="top", rotation=30,
            rotation_mode="anchor", fontsize=11.5, color=INK)


def closed_book(fig, rect):
    x, y, w, h = rect
    card(fig, rect, "ARCANA Closed-Book Knowledge",
         "Knowledge bench without retrieval · 32 expert questions (Enochian, Hermetica, grimoires, alchemy, "
         "Qabalah, theurgy) · keyword score × 100 · higher is better")
    data = sorted([("ARCANA CPT", 50.2), ("Qwen3-8B (base)", 47.6), ("ARCANA v3 (SFT)", 31.6),
                   ("ARCANA v2 (CPT+SFT)", 26.8)], key=lambda d: -d[1])
    ax = axes(fig, [x + 0.04, y + 0.33 * h, w - 0.08, 0.44 * h], 60)
    for i, (n, v) in enumerate(data):
        bar(ax, i, v, MODELS[n][0], f"{v:.0f}", width=0.5, ymax=60)
        badge(ax, i, n)
    ax.set_xlim(-0.6, len(data) - 0.4)


def research_mode(fig, rect):
    x, y, w, h = rect
    card(fig, rect, "ARCANA Research Mode (with sources)",
         "594 held-out questions answered from retrieved passages (BM25 + e5 + bge-reranker-v2-m3) · "
         "judged by Qwen3-14B · bar height = share of the best possible score")
    metrics = [("Correctness", 3.281, 3.682, 5, "{:.2f} / 5"), ("Faithfulness to sources", 3.258, 4.249, 5, "{:.2f} / 5"),
               ("Hallucination-free answers", 43.1, 83.2, 100, "{:.0f}%")]
    ax = axes(fig, [x + 0.04, y + 0.19 * h, w - 0.08, 0.56 * h], 100)
    for g, (m, base, v3, mx, fmt) in enumerate(metrics):
        cx = g * 3
        bar(ax, cx - 0.4, base / mx * 100, MODELS["Qwen3-8B (base)"][0], fmt.format(base), width=0.7, ymax=100)
        bar(ax, cx + 0.4, v3 / mx * 100, MODELS["ARCANA v3 (SFT)"][0], fmt.format(v3), width=0.7, ymax=100)
        ax.text(cx, -0.04, m, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=12.5,
                color=INK, fontweight="bold")
        gain = (v3 / base - 1) * 100
        ax.text(cx + 0.4, v3 / mx * 100 + 4, f"+{gain:.0f}%", ha="center", fontsize=12, fontweight="bold",
                color="#1a7f37")
    ax.set_xlim(-1.2, 7.2)
    for i, n in enumerate(["Qwen3-8B (base)", "ARCANA v3 (SFT)"]):
        fx = x + 0.03 + i * 0.17
        fig.patches.append(FancyBboxPatch((fx, y + 0.045 * h), 0.012, 0.024 * h / 0.45,
                                          boxstyle="round,pad=0,rounding_size=0.003", transform=fig.transFigure,
                                          fc=MODELS[n][0], ec="none"))
        fig.text(fx + 0.018, y + 0.045 * h + 0.012 * h / 0.45, n, fontsize=11.5, color=INK, va="center")
    fig.text(x + w - 0.03, y + 0.05 * h, "Hallucination rate: 56.9% → 16.8% (3.4× fewer)", fontsize=11.5,
             color=INK2, ha="right")


def render(name, builders, height):
    fig = plt.figure(figsize=(16, height), dpi=150, facecolor=BACK)
    n = len(builders)
    gap, top = 0.035 / n * 2, 0.03
    hh = (1 - top * 2 - gap * (n - 1)) / n
    for i, b in enumerate(builders):
        b(fig, (0.05, 1 - top - hh - i * (hh + gap), 0.90, hh))
    fig.text(0.95, 0.008, "Measured numbers (ARCANA rounds 3 and 5). Keyword scoring is a coarse proxy. "
             "Bench v2 (149 items) in progress.", fontsize=9, color=INK2, ha="right")
    fig.savefig(OUT / name, facecolor=BACK)
    plt.close(fig)
    print(OUT / name)


render("arcana_closed_book.png", [closed_book], 7.5)
render("arcana_research_mode.png", [research_mode], 7.5)
render("arcana_benchmark.png", [closed_book, research_mode], 14)
