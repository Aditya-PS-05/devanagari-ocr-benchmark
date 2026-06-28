#!/usr/bin/env python3
"""Robustness/repetition analysis over existing pred_<engine>@<cond>.json files.
Metrics per cell: catastrophic-CER rate (>50%), output blowup rate (len>1.5x ref),
mean length ratio, repetition-loop rate, mean char distinct-4."""
import json, os, unicodedata
import jiwer

OUT = os.path.expanduser("~/ocr-bench/out")
ENGINES = ["easyocr", "qwen", "unlimited", "deepseek"]
CONDS = ["clean", "blur", "noise", "lowdpi"]

def nfc(s): return unicodedata.normalize("NFC", s).strip()

def distinct_n(s, n=4):
    s = s.replace(" ", "")
    if len(s) < n: return 1.0
    grams = [s[i:i+n] for i in range(len(s)-n+1)]
    return len(set(grams)) / len(grams)

def loop_flag(s):
    """True if a short unit repeats consecutively to cover a big chunk of the text."""
    n = len(s)
    if n < 40: return False
    for p in range(1, 11):
        i = 0
        while i + 2*p <= n:
            if s[i:i+p] == s[i+p:i+2*p]:
                j = i + p
                while j + p <= n and s[j:j+p] == s[i:i+p]:
                    j += p
                if (j - i) >= max(40, 0.4*n):
                    return True
                i = j
            else:
                i += 1
    return False

def per_sample_cer(ref, hyp):
    ref = nfc(ref); hyp = nfc(hyp)
    if not ref: return 0.0
    return jiwer.cer([ref], [hyp]) * 100

def main():
    import statistics as st
    refs = json.load(open(os.path.join(OUT, "gt.json")))
    N = len(refs)
    print(f"n={N} per cell\n")
    hdr = (f"{'cell':<20}{'meanCER':>9}{'medCER':>8}{'p90CER':>8}"
           f"{'cat>50%':>9}{'maxLenx':>9}{'loop%':>7}")
    for cond in CONDS:
        print(f"\n--- {cond} ---")
        print(hdr)
        for eng in ENGINES:
            fp = os.path.join(OUT, f"pred_{eng}@{cond}.json")
            if not os.path.exists(fp): continue
            hyps = json.load(open(fp))
            cers = sorted(per_sample_cer(r, h) for r, h in zip(refs, hyps))
            mean = sum(cers)/N; med = st.median(cers); p90 = cers[int(0.9*N)]
            cat = 100*sum(c > 50 for c in cers)/N
            ratios = [len(h)/max(1, len(r)) for r, h in zip(refs, hyps)]
            maxlr = max(ratios)
            # fuzzy loop: very repetitive single sample (low distinct-4) and non-trivial length
            loop = 100*sum(distinct_n(h) < 0.5 and len(h) > 150 for h in hyps)/N
            print(f"{eng+'@'+cond:<20}{mean:>9.2f}{med:>8.2f}{p90:>8.2f}"
                  f"{cat:>9.1f}{maxlr:>9.1f}{loop:>7.1f}")

if __name__ == "__main__":
    main()
