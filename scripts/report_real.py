import json, os, unicodedata, statistics as st
import jiwer, sacrebleu
R = os.path.expanduser("~/ocr-bench/real"); O = os.path.expanduser("~/ocr-bench/out")
def nfc(s): return unicodedata.normalize("NFC", s).strip()
refs = [nfc(x) for x in json.load(open(R + "/gt.json"))]
N = len(refs)
print(f"REAL printed Devanagari, n={N} (word/short-phrase level)\n")
print(f"{'engine':<12}{'meanCER':>8}{'medCER':>8}{'cat>50%':>9}{'meanLenx':>9}{'chrF++':>8}")
for e in ["easyocr", "qwen", "qwen3vl", "olmocr", "unlimited", "deepseek",
          "gpt", "claude", "mistral", "gemini"]:
    fp = os.path.join(O, f"pred_{e}@real.json")
    if not os.path.exists(fp): continue
    h = [nfc(x) for x in json.load(open(fp))]
    cers = sorted(jiwer.cer([r], [x]) * 100 for r, x in zip(refs, h))
    mean = sum(cers) / N; med = st.median(cers)
    cat = 100 * sum(c > 50 for c in cers) / N
    lr = sum(len(x) / max(1, len(r)) for r, x in zip(refs, h)) / N
    chrf = sacrebleu.corpus_chrf(h, [refs], word_order=2).score
    print(f"{e:<12}{mean:>8.1f}{med:>8.2f}{cat:>9.1f}{lr:>9.1f}{chrf:>8.2f}")
