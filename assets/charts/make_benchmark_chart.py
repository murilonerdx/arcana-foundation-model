"""Benchmark comparison figure for ARCANA (measured numbers only, from docs/EVALUATION_REPORT.md).

    python assets/charts/make_benchmark_chart.py   ->  assets/charts/arcana_benchmark.png
Palette: dark surface; base model = neutral gray (reference), v2 orange, v3 aqua, CPT blue
(validated with the dataviz validator: lightness, chroma, CVD, contrast all PASS).
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BG, PANEL = "#14121c", "#1c1a26"
INK, INK2, GRID = "#efefef", "#9c9c9c", "#2e2b3a"
C = {"base": "#8a8a8a", "v2": "#e76624", "v3": "#00a888", "cpt": "#338ced"}
GOLD = "#d9b45a"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=BG)


def panel(ax, title, sub):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=11)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=INK, pad=28)
    ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=10.5, color=INK2)


def bars(ax, xs, vals, cols, fmt, ymax):
    for x, v, c in zip(xs, vals, cols):
        ax.add_patch(FancyBboxPatch((x - 0.32, 0), 0.64, v, boxstyle="round,pad=0,rounding_size=0.06",
                                    mutation_aspect=ymax / 6, fc=c, ec="none"))
        ax.text(x, v + ymax * 0.02, fmt(v), ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=INK)
    ax.set_ylim(0, ymax)


# header
fig.text(0.04, 0.94, "ARCANA-8B · Benchmark", fontsize=26, fontweight="bold", color=INK)
fig.text(0.04, 0.905, "Qwen3-8B + LoRA trained on Hermeticism, alchemy, theurgy, grimoires, Qabalah, Golden Dawn and Enochian",
         fontsize=12, color=INK2)
fig.text(0.96, 0.94, "✦", fontsize=26, color=GOLD, ha="right")

# A: closed-book
ax = fig.add_axes([0.04, 0.14, 0.27, 0.66])
panel(ax, "Closed-book (no retrieval)", "Knowledge bench · 32 items · higher is better")
names = ["Qwen3-8B\nbase", "ARCANA\nv2 (CPT+SFT)", "ARCANA\nv3 (SFT)", "ARCANA\nCPT"]
vals = [0.476, 0.268, 0.316, 0.502]
bars(ax, range(4), vals, [C["base"], C["v2"], C["v3"], C["cpt"]], lambda v: f"{v:.3f}", 0.62)
ax.set_xticks(range(4), names, fontsize=10.5)
ax.set_xlim(-0.6, 3.6)
ax.text(3, 0.57, "best", ha="center", fontsize=12, fontweight="bold", color=GOLD)

# B: grounded scores
ax = fig.add_axes([0.38, 0.14, 0.30, 0.66])
panel(ax, "With sources (research / RAG)", "594 questions · Qwen3-14B judge · score 1–5 · higher is better")
groups = ["Correctness", "Faithfulness to sources"]
base, v3 = [3.281, 3.258], [3.682, 4.249]
for i in range(2):
    bars(ax, [i * 2.4], [base[i]], [C["base"]], lambda v: f"{v:.2f}", 5.0)
    bars(ax, [i * 2.4 + 0.8], [v3[i]], [C["v3"]], lambda v: f"{v:.2f}", 5.0)
ax.set_xticks([0.4, 2.8], groups, fontsize=11.5)
ax.set_xlim(-0.6, 3.8)
ax.text(2.8, 4.72, f"+{(4.249 / 3.258 - 1) * 100:.0f}%", ha="center", fontsize=13, fontweight="bold", color=GOLD)
ax.text(0.4, 4.0, f"+{(3.682 / 3.281 - 1) * 100:.0f}%", ha="center", fontsize=13, fontweight="bold", color=GOLD)

# C: hallucination
ax = fig.add_axes([0.75, 0.14, 0.21, 0.66])
panel(ax, "Hallucination", "% answers with an invented fact · lower is better")
bars(ax, [0, 1], [56.9, 16.8], [C["base"], C["v3"]], lambda v: f"{v:.1f}%", 70)
ax.set_xticks([0, 1], ["Qwen3-8B\nbase", "ARCANA\nv3"], fontsize=10.5)
ax.set_xlim(-0.6, 1.6)
ax.text(0.5, 63, "3.4× fewer", ha="center", fontsize=14, fontweight="bold", color=GOLD)

# legend
items = [("Qwen3-8B base (reference)", C["base"]), ("ARCANA v2", C["v2"]), ("ARCANA v3 (research mode)", C["v3"]),
         ("ARCANA CPT (closed-book mode)", C["cpt"])]
x = 0.04
for label, col in items:
    fig.patches.append(FancyBboxPatch((x, 0.052), 0.012, 0.022, boxstyle="round,pad=0,rounding_size=0.003",
                                      transform=fig.transFigure, fc=col, ec="none"))
    fig.text(x + 0.018, 0.063, label, fontsize=11, color=INK, va="center")
    x += 0.018 + len(label) * 0.0068 + 0.03
fig.text(0.04, 0.018, "Measured numbers (rounds 3 and 5). Retrieval: BM25 + e5 + bge-reranker-v2-m3 cross-encoder, full passages. "
         "Closed-book bench uses keyword scoring (coarse proxy). Bench v2 (149 items): round 6 running.",
         fontsize=9, color=INK2)

out = Path(__file__).with_name("arcana_benchmark.png")
fig.savefig(out, facecolor=BG)
print(out)
