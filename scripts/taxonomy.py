#!/usr/bin/env python3
"""Devanagari OCR error taxonomy. Align ref vs hyp (char level), classify each
diff into: conjunct, nukta, anusvara, matra, numeral, script, lookalike, other.
Skips catastrophic repetition samples (len(hyp) > 1.5*len(ref))."""
import json, os, unicodedata, argparse
from collections import Counter
from difflib import SequenceMatcher

OUT = os.path.expanduser("~/ocr-bench/out")
ENGINES = ["easyocr", "qwen", "unlimited", "deepseek"]
CATS = ["conjunct", "nukta", "anusvara", "matra", "numeral", "script", "lookalike", "other"]

def nfc(s): return unicodedata.normalize("NFC", s).strip()

def has(seg, lo, hi): return any(lo <= ord(c) <= hi for c in seg)
def hasc(seg, cp): return any(ord(c) == cp for c in seg)

MATRAS = set(range(0x093E, 0x094D)) | {0x093A, 0x093B, 0x094E, 0x094F, 0x0962, 0x0963}

def classify(refseg, hypseg):
    s = refseg + hypseg
    if hasc(s, 0x094D): return "conjunct"
    if hasc(s, 0x093C): return "nukta"
    if has(s, 0x0900, 0x0903): return "anusvara"
    if any(ord(c) in MATRAS for c in s): return "matra"
    if has(s, 0x0966, 0x096F) or any(c.isdigit() for c in s): return "numeral"
    if any(("a" <= c.lower() <= "z") for c in s): return "script"
    if len(refseg) <= 1 and len(hypseg) <= 1: return "lookalike"
    return "other"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="clean")
    a = ap.parse_args()
    refs = [nfc(x) for x in json.load(open(os.path.join(OUT, "gt.json")))]
    print(f"condition = {a.cond}\n")
    print(f"{'engine':<11}" + "".join(f"{c[:5]:>8}" for c in CATS) + f"{'total':>8}")
    confus = {}
    for eng in ENGINES:
        fp = os.path.join(OUT, f"pred_{eng}@{a.cond}.json")
        if not os.path.exists(fp): continue
        hyps = [nfc(x) for x in json.load(open(fp))]
        cnt = Counter(); conf = Counter(); skipped = 0
        for r, h in zip(refs, hyps):
            if len(h) > 1.5 * max(1, len(r)):   # skip repetition blowups
                skipped += 1; continue
            for op, i1, i2, j1, j2 in SequenceMatcher(None, r, h).get_opcodes():
                if op == "equal": continue
                rs, hs = r[i1:i2], h[j1:j2]
                cat = classify(rs, hs)
                cnt[cat] += 1
                if cat == "lookalike" and rs and hs:
                    conf[f"{rs}->{hs}"] += 1
        tot = sum(cnt.values())
        print(f"{eng:<11}" + "".join(f"{cnt.get(c,0):>8}" for c in CATS)
              + f"{tot:>8}" + (f"  (skip {skipped})" if skipped else ""))
        confus[eng] = conf

    print("\n=== top look-alike confusions (ref->hyp) ===")
    for eng in ENGINES:
        if eng in confus:
            top = ", ".join(f"{k}:{v}" for k, v in confus[eng].most_common(6))
            print(f"{eng:<11} {top}")

if __name__ == "__main__":
    main()
