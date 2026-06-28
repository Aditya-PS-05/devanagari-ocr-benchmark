#!/usr/bin/env python3
"""Apply the trained ByT5 post-corrector to real OCR predictions; report CER/chrF
before vs after correction. Targets like easyocr@clean unlimited@clean ..."""
import json, os, unicodedata, argparse
import torch, jiwer, sacrebleu
from transformers import AutoTokenizer, T5ForConditionalGeneration

OUT = os.path.expanduser("~/ocr-bench/out")
SAVE = os.environ.get("PC_MODEL", os.path.expanduser("~/ocr-bench/pc_model"))
MAXLEN = 1024

def nfc(s): return unicodedata.normalize("NFC", s).strip()

def metrics(refs, hyps):
    refs = [nfc(x) for x in refs]; hyps = [nfc(x) for x in hyps]
    return (round(jiwer.cer(refs, hyps) * 100, 2),
            round(jiwer.wer(refs, hyps) * 100, 2),
            round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2))

def chunk(text, maxc=90):
    """Split into <=maxc-char pieces on word boundaries (corrector trained on short seqs)."""
    words, chunks, cur = text.split(" "), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > maxc and cur:
            chunks.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur: chunks.append(cur)
    return chunks or [text]

def _gen(model, tok, batch):
    enc = tok(batch, max_length=512, truncation=True, padding=True,
              return_tensors="pt").to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        gen = model.generate(**enc, max_new_tokens=512, num_beams=1)
    return tok.batch_decode(gen, skip_special_tokens=True)

def correct(model, tok, texts, bs=32):
    # flatten all chunks, correct in batches, then regroup per original text
    pieces, spans = [], []
    for t in texts:
        cs = chunk(t); spans.append((len(pieces), len(pieces) + len(cs))); pieces += cs
    fixed = []
    for k in range(0, len(pieces), bs):
        fixed += _gen(model, tok, pieces[k:k+bs])
    return [" ".join(x.strip() for x in fixed[a:b]).strip() for a, b in spans]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+")  # e.g. easyocr@clean unlimited@blur
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(SAVE)
    model = T5ForConditionalGeneration.from_pretrained(SAVE).cuda().eval()
    refs = json.load(open(os.path.join(OUT, "gt.json")))
    print(f"{'target':<20}{'CER_before':>11}{'CER_after':>10}{'chrF_before':>12}{'chrF_after':>11}")
    res = {}
    for t in a.targets:
        fp = os.path.join(OUT, f"pred_{t}.json")
        if not os.path.exists(fp):
            print(f"{t:<20} (missing)"); continue
        hyps = json.load(open(fp))
        corr = correct(model, tok, hyps)
        cb, wb, fb = metrics(refs, hyps)
        ca, wa, fa = metrics(refs, corr)
        print(f"{t:<20}{cb:>11}{ca:>10}{fb:>12}{fa:>11}")
        res[t] = dict(cer_before=cb, cer_after=ca, chrf_before=fb, chrf_after=fa,
                      wer_before=wb, wer_after=wa)
        json.dump(corr, open(os.path.join(OUT, f"corr_{t}.json"), "w"), ensure_ascii=False)
    json.dump(res, open(os.path.join(OUT, "pc_results.json"), "w"), indent=2)

if __name__ == "__main__":
    main()
