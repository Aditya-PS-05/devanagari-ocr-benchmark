#!/usr/bin/env python3
"""Generate paper figures from benchmark results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

OUT = os.path.expanduser("~/ocr-bench/figs")
os.makedirs(OUT, exist_ok=True)
ENG = ["EasyOCR", "Qwen2.5-VL", "Unlimited-OCR", "DeepSeek-OCR"]
COL = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]
CONDS = ["clean", "blur", "noise", "lowdpi"]

# 1) CER by condition (log scale; DeepSeek blow-up)
CER = {
    "EasyOCR":      [2.82, 3.05, 2.97, 3.07],
    "Qwen2.5-VL":   [2.35, 2.54, 2.42, 2.54],
    "Unlimited-OCR":[3.20, 6.14, 4.17, 4.49],
    "DeepSeek-OCR": [3.58, 111.83, 3.43, 51.93],
}
x = np.arange(len(CONDS)); w = 0.2
fig, ax = plt.subplots(figsize=(7, 4))
for i, e in enumerate(ENG):
    ax.bar(x + (i - 1.5) * w, CER[e], w, label=e, color=COL[i])
ax.set_yscale("log")
ax.set_xticks(x); ax.set_xticklabels(CONDS)
ax.set_ylabel("Corpus CER (%, log scale)")
ax.set_title("Devanagari CER by image condition")
ax.legend(fontsize=8); ax.grid(axis="y", ls=":", alpha=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_cer.png", dpi=150); plt.close(fig)

# 2) mean vs median CER under blur
MEAN = [3.07, 2.55, 6.42, 73.65]; MED = [2.17, 2.23, 2.40, 1.50]
x = np.arange(len(ENG)); w = 0.35
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - w/2, MEAN, w, label="mean CER", color="#C44E52")
ax.bar(x + w/2, MED, w, label="median CER", color="#4C72B0")
ax.set_yscale("log")
ax.set_xticks(x); ax.set_xticklabels(ENG, rotation=15, fontsize=8)
ax.set_ylabel("CER under blur (%, log scale)")
ax.set_title("Mean vs. median CER: rare catastrophic failures inflate the mean")
for i, (m, md) in enumerate(zip(MEAN, MED)):
    ax.text(i - w/2, m, f"{m:g}", ha="center", va="bottom", fontsize=7)
    ax.text(i + w/2, md, f"{md:g}", ha="center", va="bottom", fontsize=7)
ax.legend(fontsize=8); ax.grid(axis="y", ls=":", alpha=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_meanmed.png", dpi=150); plt.close(fig)

# 3) error taxonomy (stacked, clean)
CATS = ["conjunct", "nukta", "anusvara", "matra", "numeral", "script", "look-alike", "other"]
TAX = {
    "EasyOCR":      [3, 4, 7, 13, 69, 16, 73, 12],
    "Qwen2.5-VL":   [37, 31, 21, 15, 3, 6, 84, 6],
    "Unlimited-OCR":[68, 48, 30, 44, 4, 10, 45, 6],
    "DeepSeek-OCR": [33, 51, 13, 24, 7, 7, 21, 2],
}
fig, ax = plt.subplots(figsize=(7, 4))
bottom = np.zeros(len(ENG))
cmap = plt.cm.tab10(np.linspace(0, 1, len(CATS)))
for j, cat in enumerate(CATS):
    vals = [TAX[e][j] for e in ENG]
    ax.bar(ENG, vals, bottom=bottom, label=cat, color=cmap[j])
    bottom += np.array(vals)
ax.set_ylabel("error count (clean)")
ax.set_title("Error taxonomy by category")
ax.set_xticklabels(ENG, rotation=15, fontsize=8)
ax.legend(fontsize=7, ncol=2); ax.grid(axis="y", ls=":", alpha=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_taxonomy.png", dpi=150); plt.close(fig)

# 4) post-correction chrF before/after (EasyOCR)
BEF = [93.55, 92.96, 93.27, 93.18]; AFT = [95.04, 94.35, 94.93, 94.10]
x = np.arange(len(CONDS)); w = 0.35
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - w/2, BEF, w, label="EasyOCR", color="#999999")
ax.bar(x + w/2, AFT, w, label="EasyOCR + ByT5 post-correction", color="#55A868")
ax.set_xticks(x); ax.set_xticklabels(CONDS)
ax.set_ylabel("chrF++"); ax.set_ylim(90, 96)
ax.set_title("Distribution-matched post-correction improves EasyOCR")
ax.legend(fontsize=8); ax.grid(axis="y", ls=":", alpha=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_pc.png", dpi=150); plt.close(fig)

print("wrote 4 figures to", OUT)
