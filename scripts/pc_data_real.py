#!/usr/bin/env python3
"""Build REAL OCR-noise training pairs: render held-out Hindi (multi-font, mixed
degradation), OCR with EasyOCR, pair (ocr_output -> clean). Matches test noise."""
import json, os, random, tempfile, unicodedata, argparse
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HM = os.path.expanduser("~/eng-hindi-model")
OUT = os.path.expanduser("~/ocr-bench/out")
SOURCES = ["tier1_iitb.jsonl", "tier2_general.jsonl"]   # NOT flores (held out as test)

def nfc(s): return unicodedata.normalize("NFC", s)

def fonts():
    import glob
    want = ["DroidSansDevanagari-Regular.ttf", "Lohit-Devanagari.ttf",
            "NotoSansDevanagari-Regular.ttf", "NotoSansDevanagari-Medium.ttf",
            "NotoSansDevanagari-Condensed.ttf"]
    out = []
    for n in want:
        h = glob.glob(f"/usr/share/fonts/**/{n}", recursive=True)
        if h: out.append(h[0])
    return out

def wrap(d, text, f, maxw):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= maxw: cur = t
        else:
            if cur: lines.append(cur)
            cur = w
    if cur: lines.append(cur)
    return lines or [text]

def render(text, font, size=40, width=1400, pad=30):
    f = ImageFont.truetype(font, size)
    tmp = Image.new("RGB", (width, 100), "white")
    lines = wrap(ImageDraw.Draw(tmp), text, f, width - 2*pad)
    lh = int(size*1.6)
    img = Image.new("RGB", (width, pad*2+lh*len(lines)), "white")
    d = ImageDraw.Draw(img)
    for j, ln in enumerate(lines):
        d.text((pad, pad+j*lh), ln, fill="black", font=f)
    return img

def degrade(img, cond, rng):
    if cond == "blur": return img.filter(ImageFilter.GaussianBlur(rng.uniform(1.0, 1.8)))
    if cond == "lowdpi":
        w, h = img.size; s = 0.45
        return img.resize((int(w*s), int(h*s)), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    if cond == "noise":
        px = img.load(); w, h = img.size
        for _ in range(int(w*h*0.05)):
            x, y = rng.randrange(w), rng.randrange(h); n = rng.randint(-28, 28)
            r = px[x, y][0]; px[x, y] = (max(0, min(255, r+n)),)*3
        return img
    return img

def load_clean(n, minlen=12, maxlen=160):
    seen, out = set(), []
    for src in SOURCES:
        fp = os.path.join(HM, src)
        if not os.path.exists(fp): continue
        for line in open(fp):
            try: hi = nfc(json.loads(line)["translation"]["hi"].strip())
            except Exception: continue
            if not (minlen <= len(hi) <= maxlen): continue
            if not any("ऀ" <= c <= "ॿ" for c in hi): continue
            if hi in seen: continue
            seen.add(hi); out.append(hi)
            if len(out) >= n: return out
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=6000)
    a = ap.parse_args()
    import easyocr
    rng = random.Random(7)
    fs = fonts(); print("fonts", len(fs))
    clean = load_clean(a.n); print("clean", len(clean))
    reader = easyocr.Reader(["hi", "en"], gpu=True)
    conds = ["clean", "clean", "blur", "noise", "lowdpi"]  # weight clean a bit
    path = os.path.join(OUT, "pc_real.jsonl")
    td = tempfile.mkdtemp()
    n_written = 0
    with open(path, "w") as w:
        for i, c in enumerate(clean):
            img = degrade(render(c, fs[i % len(fs)]), rng.choice(conds), rng)
            p = os.path.join(td, "x.png"); img.save(p)
            ocr = " ".join(reader.readtext(p, detail=0, paragraph=True)).strip()
            ocr = nfc(ocr)
            if ocr:
                w.write(json.dumps({"noisy": ocr, "clean": c}, ensure_ascii=False) + "\n")
                n_written += 1
            if (i + 1) % 1000 == 0:
                print(f"{i+1}/{len(clean)}", flush=True)
    print(f"wrote {n_written} real pairs -> {path}")

if __name__ == "__main__":
    main()
