"""Generate the ARCANA org-card banner (original art): 1500x500 PNG, sigil + wordmark, gold on dark.

Run: python assets/logo/make_banner.py   (needs Pillow and a serif TTF; falls back to Pillow's default font)
"""
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from make_logo import png as logo_png

W, H, K = 1500, 500, 2
GOLD, GOLD_DIM, BG_TOP, BG_BOT = (212, 175, 55), (140, 115, 40), (26, 21, 15), (10, 9, 8)
OUT = Path(__file__).parent


def font(size):
    for f in ("C:/Windows/Fonts/constan.ttf", "C:/Windows/Fonts/georgia.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main():
    im = Image.new("RGB", (W * K, H * K))
    d = ImageDraw.Draw(im)
    for y in range(H * K):  # vertical gradient
        t = y / (H * K)
        d.line([(0, y), (W * K, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOT)))
    rnd = random.Random(7)
    for _ in range(260):  # faint star field
        x, y, r = rnd.uniform(0, W * K), rnd.uniform(0, H * K), rnd.uniform(0.6, 2.2) * K
        c = int(rnd.uniform(60, 150))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(c, int(c * 0.85), int(c * 0.5)))
    cx, cy = 250 * K, 250 * K  # concentric construction circles behind the sigil
    for r in (235, 300, 390):
        d.ellipse([cx - r * K, cy - r * K, cx + r * K, cy + r * K], outline=GOLD_DIM, width=K)
    for i in range(7):  # seven rays
        a = -math.pi / 2 + 2 * math.pi * i / 7
        d.line([(cx + 235 * K * math.cos(a), cy + 235 * K * math.sin(a)),
                (cx + 390 * K * math.cos(a), cy + 390 * K * math.sin(a))], fill=GOLD_DIM, width=K)
    im = im.resize((W, H), Image.LANCZOS)

    logo = logo_png().resize((400, 400), Image.LANCZOS)
    mask = Image.new("L", logo.size, 0)
    ImageDraw.Draw(mask).ellipse([4, 4, 396, 396], fill=255)
    im.paste(logo, (50, 50), mask)

    d = ImageDraw.Draw(im)
    d.text((520, 135), "ARCANA", font=font(150), fill=GOLD)
    d.line([(525, 315), (1420, 315)], fill=GOLD_DIM, width=2)
    d.text((525, 335), "Research models for Western esotericism", font=font(40), fill=(225, 210, 170))
    d.text((525, 390), "Modelos de pesquisa em esoterismo ocidental  ·  Qwen3-8B + LoRA + RAG",
           font=font(28), fill=(170, 150, 105))
    im.save(OUT / "arcana_banner.png", optimize=True)
    print("wrote", OUT / "arcana_banner.png")


if __name__ == "__main__":
    main()
