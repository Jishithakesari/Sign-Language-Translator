"""Trims the white border around figs/fig*.png into figs/cropped/ (pixels inside are untouched)."""
import os
from PIL import Image, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, "figs")
dst = os.path.join(src, "cropped")
os.makedirs(dst, exist_ok=True)
for n in range(1, 6):
    p = os.path.join(src, f"fig{n}.png")
    im = Image.open(p)
    rgb = im.convert("RGB")
    diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, (255, 255, 255)))
    box = diff.convert("L").point(lambda v: 255 if v > 12 else 0).getbbox()
    pad = 12
    box = (max(0, box[0] - pad), max(0, box[1] - pad),
           min(im.width, box[2] + pad), min(im.height, box[3] + pad))
    im.crop(box).save(os.path.join(dst, f"fig{n}.png"), dpi=im.info.get("dpi", (300, 300)))
    print(f"fig{n}", im.size, "->", (box[2] - box[0], box[3] - box[1]))
