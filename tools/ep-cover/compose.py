"""Assemble the EP cover: 2x2 headshot grid with the logo in the middle.

Usage: python compose.py <images_dir> <out.jpg> [RRGGBB]
Uses headshot-<name>-bw.png / -mask.png (from headshots.py) and peste-logo-outline-red-t.png.
Top-left and bottom-right squares get a red background; the logo's T is recoloured to match.
"""
import sys
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

D, out = sys.argv[1], sys.argv[2]
RED = tuple(int(sys.argv[3][i:i + 2], 16) for i in (0, 2, 4)) if len(sys.argv) > 3 else (0x96, 0x49, 0x48)
TILE, COVER = 1500, 3000
NAMES = ["matt", "george", "lew", "joe"]  # TL, TR, BL, BR
BGS = [RED, "white", "white", RED]

cover = Image.new("RGB", (COVER, COVER), "white")
for i, (n, bg) in enumerate(zip(NAMES, BGS)):
    t = Image.open(f"{D}/headshot-{n}-bw.png").convert("L")
    tile = t.convert("RGB")
    if bg != "white":
        # background = white pixels outside the person (mask shrunk slightly to avoid a white halo)
        person = Image.open(f"{D}/headshot-{n}-mask.png").convert("L").filter(ImageFilter.MinFilter(7))
        tile.paste(bg, mask=ImageChops.multiply(t, ImageChops.invert(person)))
    cover.paste(tile, ((i % 2) * TILE, (i // 2) * TILE))

d = ImageDraw.Draw(cover)
lw = 16
d.rectangle([TILE - lw // 2, 0, TILE + lw // 2, COVER], fill="black")
d.rectangle([0, TILE - lw // 2, COVER, TILE + lw // 2], fill="black")

L, b = 880, 16
logo = Image.open(f"{D}/peste-logo-outline-red-t.png").convert("RGB").resize((L, L), Image.LANCZOS)
la = np.asarray(logo).astype(np.float32)
redness = np.clip((la[..., 0] - la[..., 1]) / (200 - 16), 0, 1)[..., None]
la = la * (1 - redness) + np.array(RED, np.float32) * redness
logo = Image.fromarray(la.clip(0, 255).astype(np.uint8))
x = (COVER - L) // 2
d.rectangle([x - b, x - b, x + L + b - 1, x + L + b - 1], fill="black")
cover.paste(logo, (x, x))
cover.save(out, quality=95)
