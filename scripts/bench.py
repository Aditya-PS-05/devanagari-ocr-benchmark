#!/usr/bin/env python3
"""Minimal Hindi OCR benchmark: render FLORES Hindi -> images -> OCR -> CER/WER/chrF."""
import argparse, glob, json, os, sys, time, unicodedata
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.expanduser("~/ocr-bench")
IMG = os.path.join(ROOT, "images")
OUT = os.path.join(ROOT, "out")
FLORES = os.path.expanduser("~/eng-hindi-model/flores_test.jsonl")

def find_font():
    cands = glob.glob("/usr/share/fonts/**/*Devanagari*.ttf", recursive=True) + \
            glob.glob("/usr/share/fonts/**/*Devanagari*.otf", recursive=True)
    # prefer Noto over Droid
    cands.sort(key=lambda p: ("Noto" not in p, p))
    if not cands:
        sys.exit("No Devanagari font found")
    return cands[0]

def nfc(s):
    return unicodedata.normalize("NFC", s).strip()

def load_hi(n):
    out = []
    with open(FLORES) as f:
        for line in f:
            try:
                hi = json.loads(line)["translation"]["hi"].strip()
            except Exception:
                continue
            if hi and any('ऀ' <= c <= 'ॿ' for c in hi):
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

def render(texts, font_path, size=40, width=1400, pad=30):
    font = ImageFont.truetype(font_path, size)
    os.makedirs(IMG, exist_ok=True)
    paths = []
    for i, t in enumerate(texts):
        tmp = Image.new("RGB", (width, 100), "white")
        d = ImageDraw.Draw(tmp)
        lines = wrap(d, t, font, width - 2 * pad)
        lh = int(size * 1.6)
        h = pad * 2 + lh * len(lines)
        img = Image.new("RGB", (width, h), "white")
        d = ImageDraw.Draw(img)
        for j, ln in enumerate(lines):
            d.text((pad, pad + j * lh), ln, fill="black", font=font)
        p = os.path.join(IMG, f"{i:04d}.png")
        img.save(p)
        paths.append(p)
    return paths

def run_tesseract(paths):
    import pytesseract
    return [pytesseract.image_to_string(Image.open(p), lang="hin").strip() for p in paths]

def run_easyocr(paths):
    import easyocr
    r = easyocr.Reader(["hi", "en"], gpu=True)
    res = []
    for p in paths:
        lines = r.readtext(p, detail=0, paragraph=True)
        res.append(" ".join(lines).strip())
    return res

def score(refs, hyps):
    import jiwer, sacrebleu
    refs = [nfc(x) for x in refs]; hyps = [nfc(x) for x in hyps]
    cer = jiwer.cer(refs, hyps) * 100
    wer = jiwer.wer(refs, hyps) * 100
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score  # chrF++
    return dict(CER=round(cer, 2), WER=round(wer, 2), chrFpp=round(chrf, 2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--engines", default="easyocr")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    font = find_font(); print("font:", font)
    texts = load_hi(a.n); print(f"loaded {len(texts)} hi sentences")
    paths = render(texts, font); print(f"rendered {len(paths)} images")
    json.dump(texts, open(os.path.join(OUT, "gt.json"), "w"), ensure_ascii=False)

    runners = {"tesseract": run_tesseract, "easyocr": run_easyocr}
    rows = {}
    for eng in a.engines.split(","):
        eng = eng.strip()
        if eng not in runners: continue
        t0 = time.time()
        hyps = runners[eng](paths)
        dt = time.time() - t0
        json.dump(hyps, open(os.path.join(OUT, f"pred_{eng}.json"), "w"), ensure_ascii=False)
        m = score(texts, hyps); m["sec"] = round(dt, 1)
        rows[eng] = m
        print(f"[{eng}] {m}")

    print("\n=== RESULTS (n={}) ===".format(len(texts)))
    print(f"{'engine':<12}{'CER%':>8}{'WER%':>8}{'chrF++':>9}{'sec':>8}")
    for eng, m in rows.items():
        print(f"{eng:<12}{m['CER']:>8}{m['WER']:>8}{m['chrFpp']:>9}{m['sec']:>8}")
    json.dump(rows, open(os.path.join(OUT, "results.json"), "w"), indent=2)

if __name__ == "__main__":
    main()
