#!/usr/bin/env python3
"""Build a REAL printed-Devanagari eval set from HF (Sanskrit typed historical
scans, + Marathi if reachable). Saves images + gt.json under ~/ocr-bench/real/."""
import json, os, unicodedata, time
from datasets import load_dataset

ROOT = os.path.expanduser("~/ocr-bench/real")
IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
N = 300

def nfc(s): return unicodedata.normalize("NFC", s.strip())
def is_deva(s): return any("ऀ" <= c <= "ॿ" for c in s)

def grab(name, split, text_col, n, retries=4):
    for r in range(retries):
        try:
            return load_dataset(name, split=split)
        except Exception as e:
            print(f"retry {name}: {str(e)[:80]}"); time.sleep(10)
    return None

texts, idx = [], 0
ds = grab("Process-Venue/Sanskrit-OCR-Typed-Dataset", "train", "label", N)
if ds is not None:
    for ex in ds:
        lab = nfc(ex["label"])
        if len(lab) >= 3 and is_deva(lab):
            ex["image"].convert("RGB").save(os.path.join(IMG, f"{idx:04d}.png"))
            texts.append(lab); idx += 1
        if idx >= N: break
print(f"sanskrit -> {idx} images")

json.dump(texts, open(os.path.join(ROOT, "gt.json"), "w"), ensure_ascii=False)
print(f"wrote {len(texts)} real pairs to {ROOT}")
