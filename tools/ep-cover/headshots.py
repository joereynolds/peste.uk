"""Turn the colour headshots into square, high-contrast black & white tiles.

Usage: python headshots.py <images_dir>
Writes headshot-<name>-bw.png and headshot-<name>-mask.png (person cut-out) into <images_dir>.
Needs: pip install "rembg[cpu]" pillow numpy
"""
import sys
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from rembg import remove, new_session

SRC = sys.argv[1]
NAMES = ["matt", "george", "lew", "joe"]
TILE = 1500
SIDE = 1350  # crop size from the 2400x1600 originals
HEAD_PX = 300  # rows below the top of the head used to find its centre
DARK = {"matt": 55, "george": 48, "lew": 55, "joe": 46}  # % of the person that goes black
LOCAL = 0.6  # local contrast boost so facial shadows survive

session = new_session("u2net_human_seg")


def head_centre_x(m, top):
    xs = []
    for y in range(top, top + HEAD_PX):
        row = np.where(m[y])[0]
        if len(row):
            xs.append((row.min() + row.max()) / 2)
    return int(np.median(xs))


def process(name):
    im = Image.open(f"{SRC}/headshot-{name}.jpg").convert("RGB")
    mask = remove(im, session=session, only_mask=True)
    m = np.array(mask) > 128
    top = np.where(m.any(axis=1))[0].min()
    cx = head_centre_x(m, top)
    y0 = max(0, top - 120)
    x0 = cx - SIDE // 2
    box = (x0, y0, x0 + SIDE, y0 + SIDE)
    # crop() pads with black if the box runs off the image; pad image white, mask empty
    im = ImageOps.expand(im, SIDE, fill="white").crop(tuple(v + SIDE for v in box))
    mask = ImageOps.expand(mask, SIDE, fill=0).crop(tuple(v + SIDE for v in box))

    g = np.asarray(ImageOps.grayscale(im), dtype=np.float32)
    big = np.asarray(Image.fromarray(g.astype(np.uint8)).filter(ImageFilter.GaussianBlur(60)), dtype=np.float32)
    g = g + LOCAL * (g - big)
    g = np.asarray(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.5)), dtype=np.float32)
    mk = np.array(mask) > 128
    t = np.percentile(g[mk], DARK[name])
    bw = Image.fromarray(np.where(g > t, 255, 0).astype(np.uint8))

    mask = mask.point(lambda v: 255 if v > 128 else 0).filter(ImageFilter.MedianFilter(9))
    bw = Image.composite(bw, Image.new("L", bw.size, 255), mask).filter(ImageFilter.MedianFilter(5))
    bw.resize((TILE, TILE), Image.LANCZOS).point(lambda v: 255 if v > 127 else 0).save(f"{SRC}/headshot-{name}-bw.png")
    mask.resize((TILE, TILE), Image.LANCZOS).point(lambda v: 255 if v > 127 else 0).save(f"{SRC}/headshot-{name}-mask.png")


for n in NAMES:
    process(n)
