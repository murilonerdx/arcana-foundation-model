"""Generate the ARCANA logo (original geometric sigil): SVG + PNG from the same geometry.

Gold on dark: double circle, heptagram {7/2}, and a constructed "A" monogram (lines only, no font).
Run: python assets/logo/make_logo.py   (needs Pillow; output next to this file)
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw

S = 512                      # canvas
C = S / 2                    # center
BG = "#14110d"
GOLD = "#d4af37"
GOLD_DIM = "#8c7328"
OUT = Path(__file__).parent


def heptagram(r, step=2, rot=-math.pi / 2):
    pts = [(C + r * math.cos(rot + 2 * math.pi * k / 7), C + r * math.sin(rot + 2 * math.pi * k / 7)) for k in range(7)]
    order = [pts[(i * step) % 7] for i in range(7)]
    return order + [order[0]]


STAR = heptagram(188)
# "A": apex, feet, crossbar, plus a small dot above the apex
A_APEX, A_L, A_R = (C, C - 92), (C - 62, C + 70), (C + 62, C + 70)
A_BAR = ((C - 38, C + 18), (C + 38, C + 18))
DOT = (C, C - 118, 7)


def svg():
    f = lambda p: f"{p[0]:.2f},{p[1]:.2f}"
    star = " ".join(f(p) for p in STAR)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}">
  <title>ARCANA</title>
  <rect width="{S}" height="{S}" fill="{BG}"/>
  <circle cx="{C}" cy="{C}" r="226" fill="none" stroke="{GOLD}" stroke-width="8"/>
  <circle cx="{C}" cy="{C}" r="206" fill="none" stroke="{GOLD_DIM}" stroke-width="3"/>
  <polyline points="{star}" fill="none" stroke="{GOLD}" stroke-width="6" stroke-linejoin="round"/>
  <polyline points="{f(A_L)} {f(A_APEX)} {f(A_R)}" fill="none" stroke="{GOLD}" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="{A_BAR[0][0]:.2f}" y1="{A_BAR[0][1]:.2f}" x2="{A_BAR[1][0]:.2f}" y2="{A_BAR[1][1]:.2f}" stroke="{GOLD}" stroke-width="10" stroke-linecap="round"/>
  <circle cx="{DOT[0]}" cy="{DOT[1]}" r="{DOT[2]}" fill="{GOLD}"/>
</svg>
"""


def png(scale=4):
    k = scale
    im = Image.new("RGB", (S * k, S * k), BG)
    d = ImageDraw.Draw(im)
    sc = lambda p: (p[0] * k, p[1] * k)

    def circle(r, w, col):
        d.ellipse([(C - r - w / 2) * k, (C - r - w / 2) * k, (C + r + w / 2) * k, (C + r + w / 2) * k], outline=col, width=int(w * k))

    def poly(pts, w):
        d.line([sc(p) for p in pts], fill=GOLD, width=int(w * k), joint="curve")
        for p in pts:  # round caps/joins
            d.ellipse([(p[0] - w / 2) * k, (p[1] - w / 2) * k, (p[0] + w / 2) * k, (p[1] + w / 2) * k], fill=GOLD)

    circle(226, 8, GOLD)
    circle(206, 3, GOLD_DIM)
    poly(STAR, 6)
    poly([A_L, A_APEX, A_R], 14)
    poly(list(A_BAR), 10)
    x, y, r = DOT
    d.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], fill=GOLD)
    return im.resize((S, S), Image.LANCZOS)


if __name__ == "__main__":
    (OUT / "arcana_logo.svg").write_text(svg(), encoding="utf-8")
    png().save(OUT / "arcana_logo.png", optimize=True)
    print("wrote", OUT / "arcana_logo.svg", OUT / "arcana_logo.png")
