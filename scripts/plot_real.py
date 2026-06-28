import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, os
OUT = os.path.expanduser("~/ocr-bench/figs"); os.makedirs(OUT, exist_ok=True)
ENG  = ["EasyOCR", "Qwen2.5-VL", "Unlimited", "DeepSeek", "Mistral", "Gemini"]
SYN  = [93.55, 93.30, 91.04, 93.84, 97.61, 96.45]   # synthetic clean chrF++
REAL = [58.25, 45.35, 24.70, 10.38, 77.56, 86.31]   # real printed chrF++
# colour open vs frontier
cols_s = ["#bbbbbb"] * 6
cols_r = ["#C44E52", "#C44E52", "#C44E52", "#C44E52", "#3a7d44", "#3a7d44"]
x = np.arange(len(ENG)); w = 0.38
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - w/2, SYN, w, label="synthetic render (clean)", color=cols_s)
ax.bar(x + w/2, REAL, w, label="real printed scan", color=cols_r)
ax.set_xticks(x); ax.set_xticklabels(ENG, rotation=15, fontsize=8)
ax.set_ylabel("chrF++"); ax.set_ylim(0, 100)
ax.set_title("Real Devanagari: open/specialised models collapse, frontier models hold")
for i, (s, r) in enumerate(zip(SYN, REAL)):
    ax.text(i - w/2, s + 1, f"{s:.0f}", ha="center", fontsize=7)
    ax.text(i + w/2, r + 1, f"{r:.0f}", ha="center", fontsize=7)
ax.axvline(3.5, ls="--", color="#888", lw=1)
ax.text(1.5, 5, "open / specialised", ha="center", fontsize=8, color="#555")
ax.text(4.5, 5, "frontier closed", ha="center", fontsize=8, color="#555")
ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", ls=":", alpha=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_real.png", dpi=150)
print("wrote fig_real.png")
