import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, os
OUT = os.path.expanduser("~/ocr-bench/figs"); os.makedirs(OUT, exist_ok=True)

# (name, syn_clean_chrf, real_chrf, family)
rows = [
    ("Gemini 2.5 Flash", 96.45, 86.31, "frontier"),
    ("Claude Opus 4.7",  98.01, 82.22, "frontier"),
    ("Mistral OCR",      97.61, 77.56, "frontier"),
    ("Qwen3-VL-8B",      95.87, 75.24, "open"),
    ("GPT-5.5",          96.47, 58.50, "frontier"),
    ("EasyOCR",          93.55, 58.25, "classical"),
    ("Qwen2.5-VL-3B",    93.30, 45.35, "open"),
    ("olmOCR-7B",        93.41, 40.54, "open"),
    ("Unlimited-OCR",    91.04, 24.70, "specialised"),
    ("DeepSeek-OCR",     93.84, 10.38, "specialised"),
]
fam_col = {"frontier": "#3b6fb0", "open": "#3a9d5d",
           "classical": "#888888", "specialised": "#c44e52"}
names = [r[0] for r in rows]; syn = [r[1] for r in rows]; real = [r[2] for r in rows]
cols = [fam_col[r[3]] for r in rows]
x = np.arange(len(rows)); w = 0.4
fig, ax = plt.subplots(figsize=(9.5, 4.2))
ax.bar(x - w/2, syn, w, color="#cccccc", label="synthetic render (clean)")
ax.bar(x + w/2, real, w, color=cols, label="real printed scan (by family)")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
ax.set_ylabel("chrF++"); ax.set_ylim(0, 100)
ax.set_title("Devanagari OCR: synthetic vs real. Frontier+strong-open hold; "
             "specialised OCR-VLMs and GPT-5.5 drop")
for i, (s, r) in enumerate(zip(syn, real)):
    ax.text(i + w/2, r + 1, f"{r:.0f}", ha="center", fontsize=7)
from matplotlib.patches import Patch
leg = [Patch(facecolor="#cccccc", label="synthetic (clean)")] + \
      [Patch(facecolor=c, label=f) for f, c in fam_col.items()]
ax.legend(handles=leg, fontsize=7, ncol=5, loc="upper right")
ax.grid(axis="y", ls=":", alpha=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_real.png", dpi=150)
print("wrote fig_real.png (10 models)")
