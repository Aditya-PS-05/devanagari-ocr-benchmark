import json, os
OUT = os.path.expanduser("~/ocr-bench/out")
m = json.load(open(os.path.join(OUT, "results_matrix.json")))
engines = ["easyocr", "qwen", "unlimited", "deepseek"]
conds = ["clean", "blur", "noise", "lowdpi"]
for met in ["CER", "WER", "chrFpp"]:
    print(f"\n=== {met} ===")
    print(f"{'engine':<11}" + "".join(f"{c:>9}" for c in conds))
    for e in engines:
        row = ""
        for c in conds:
            v = m.get(f"{e}@{c}", {}).get(met, "-")
            row += f"{v:>9}"
        print(f"{e:<11}{row}")

p = json.load(open(os.path.join(OUT, "pred_deepseek@blur.json")))
lens = sorted(((len(x), i) for i, x in enumerate(p)), reverse=True)[:3]
print("\n=== deepseek@blur longest outputs (len, idx) ===", lens)
w = lens[0][1]
print(f"idx {w} len {len(p[w])}:")
print(repr(p[w][:220]))
