#!/usr/bin/env python3
"""Render FLORES Hindi into images under multiple conditions (clean/blur/noise/lowdpi)
with multiple fonts. Writes ~/ocr-bench/images/<cond>/NNNN.png and out/gt.json."""
import glob, json, os, random
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.expanduser("~/ocr-bench")
IMG = os.path.join(ROOT, "images")
OUT = os.path.join(ROOT, "out")
FLORES = os.path.expanduser("~/eng-hindi-model/flores_test.jsonl")
CONDS = ["clean", "blur", "noise", "lowdpi"]

def find_fonts():
    want = [
        "DroidSansDevanagari-Regular.ttf",
        "Lohit-Devanagari.ttf",
        "NotoSansDevanagari-Regular.ttf",
        "NotoSansDevanagari-Medium.ttf",
        "NotoSansDevanagari-Condensed.ttf",
    ]
    out = []
    for name in want:
        hits = glob.glob(f"/usr/share/fonts/**/{name}", recursive=True)
        if hits:
            out.append(hits[0])
    if not out:  # fallback: any Devanagari font
        out = glob.glob("/usr/share/fonts/**/*Devanagari*.ttf", recursive=True)[:3]
    if not out:
        raise SystemExit("no Devanagari fonts")
    return out

def load_hi(n):
    out = []
    with open(FLORES) as f:
        for line in f:
            try:
                hi = json.loads(line)["translation"]["hi"].strip()
            except Exception:
                continue
            if hi and any("ऀ" <= c <= "ॿ" for c in hi):
                out.append(hi)
            if len(out) >= n:
                break
    return out

def wrap(draw, text, font, maxw):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= maxw:
            cur = t
        else:
            if cur: lines.append(cur)
            cur = w
    if cur: lines.append(cur)
    return lines or [text]

def render_clean(text, font, size=40, width=1400, pad=30):
    f = ImageFont.truetype(font, size)
    tmp = Image.new("RGB", (width, 100), "white")
    lines = wrap(ImageDraw.Draw(tmp), text, f, width - 2 * pad)
    lh = int(size * 1.6)
    img = Image.new("RGB", (width, pad * 2 + lh * len(lines)), "white")
    d = ImageDraw.Draw(img)
    for j, ln in enumerate(lines):
        d.text((pad, pad + j * lh), ln, fill="black", font=f)
    return img

def degrade(img, cond, rng):
    if cond == "clean":
        return img
    if cond == "blur":
        return img.filter(ImageFilter.GaussianBlur(rng.uniform(1.0, 1.8)))
    if cond == "noise":
        px = img.load()
        w, h = img.size
        amt = 28
        for _ in range(int(w * h * 0.06)):
            x, y = rng.randrange(w), rng.randrange(h)
            n = rng.randint(-amt, amt)
            r, g, b = px[x, y]
            px[x, y] = (max(0, min(255, r + n)),) * 3
        return img
    if cond == "lowdpi":
        w, h = img.size
        s = 0.45
        small = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BILINEAR)
    return img

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=100)
    a = ap.parse_args()
    fonts = find_fonts()
    print("fonts:", [os.path.basename(x) for x in fonts])
    texts = load_hi(a.n)
    print(f"loaded {len(texts)} sentences")
    os.makedirs(OUT, exist_ok=True)
    json.dump(texts, open(os.path.join(OUT, "gt.json"), "w"), ensure_ascii=False)
    for cond in CONDS:
        d = os.path.join(IMG, cond)
        os.makedirs(d, exist_ok=True)
        for i, t in enumerate(texts):
            rng = random.Random(1000 + i)          # reproducible per image
            font = fonts[i % len(fonts)]            # cycle fonts for variety
            img = degrade(render_clean(t, font), cond, rng)
            img.save(os.path.join(d, f"{i:04d}.png"))
        print(f"rendered {len(texts)} -> {cond}")

if __name__ == "__main__":
    main()
