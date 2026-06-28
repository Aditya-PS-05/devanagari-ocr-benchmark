#!/usr/bin/env python3
"""Run a VLM OCR model on already-rendered ~/ocr-bench/images, score vs gt.json."""
import argparse, glob, json, os, time, unicodedata

ROOT = os.path.expanduser("~/ocr-bench")
IMG = os.path.join(ROOT, "images")
OUT = os.path.join(ROOT, "out")

import re
def nfc(s): return unicodedata.normalize("NFC", s).strip()

def clean(s):
    """Strip layout/grounding special tokens and bbox coords from VLM output."""
    s = re.sub(r"<\|.*?\|>", " ", s)              # <|det|>, <|ref|>, <|grounding|>, <|/det|>...
    s = re.sub(r"\[\s*\d+\s*(,\s*\d+\s*){1,3}\]", " ", s)  # [x, y, w, h] coords
    s = re.sub(r"</?(ref|det)>", " ", s)
    s = s.replace("<page>", " ")
    return re.sub(r"\s+", " ", s).strip()

def img_paths():
    return sorted(glob.glob(os.path.join(IMG, "*.png")))

def score(refs, hyps):
    import jiwer, sacrebleu
    refs = [nfc(x) for x in refs]; hyps = [nfc(x) for x in hyps]
    return dict(
        CER=round(jiwer.cer(refs, hyps) * 100, 2),
        WER=round(jiwer.wer(refs, hyps) * 100, 2),
        chrFpp=round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
    )

def run_qwen(paths):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    mid = "Qwen/Qwen2.5-VL-3B-Instruct"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        mid, torch_dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(mid)
    prompt = "Read all the text in this image exactly. Output only the text, no commentary."
    out = []
    for p in paths:
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": f"file://{p}"},
            {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(msgs)
        inp = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to("cuda")
        gen = model.generate(**inp, max_new_tokens=512, do_sample=False)
        trim = [o[len(i):] for i, o in zip(inp.input_ids, gen)]
        out.append(proc.batch_decode(trim, skip_special_tokens=True)[0].strip())
    return out

def run_unlimited(paths):
    import torch, tempfile
    from transformers import AutoModel, AutoTokenizer
    mid = "baidu/Unlimited-OCR"
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    model = AutoModel.from_pretrained(mid, trust_remote_code=True, use_safetensors=True,
                                      torch_dtype=torch.bfloat16).eval().cuda()
    out = []
    for p in paths:
        td = tempfile.mkdtemp(prefix="ul_")
        res = model.infer(tok, prompt="<image>document parsing.", image_file=p,
                          output_path=td, base_size=1024, image_size=640, crop_mode=True,
                          max_length=4096, no_repeat_ngram_size=35, ngram_window=128,
                          save_results=True)
        text = ""
        if isinstance(res, str) and res.strip():
            text = res
        else:
            # fall back to whatever file it wrote
            files = glob.glob(os.path.join(td, "*.mmd")) + glob.glob(os.path.join(td, "*.txt")) + \
                    glob.glob(os.path.join(td, "*.md"))
            if files:
                text = open(files[0], encoding="utf-8", errors="ignore").read()
        out.append(text.strip())
    return out

def run_deepseek(paths):
    import torch, tempfile
    from transformers import AutoModel, AutoTokenizer
    mid = "deepseek-ai/DeepSeek-OCR"
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    model = AutoModel.from_pretrained(mid, trust_remote_code=True, use_safetensors=True,
                                      torch_dtype=torch.bfloat16).eval().cuda()
    out = []
    for p in paths:
        td = tempfile.mkdtemp(prefix="ds_")
        res = model.infer(tok, prompt="<image>\nFree OCR.", image_file=p,
                          output_path=td, base_size=1024, image_size=640, crop_mode=True,
                          save_results=True)
        text = res if isinstance(res, str) and res.strip() else ""
        if not text:
            files = (glob.glob(os.path.join(td, "*.mmd")) + glob.glob(os.path.join(td, "*.txt"))
                     + glob.glob(os.path.join(td, "*.md")))
            if files:
                text = open(files[0], encoding="utf-8", errors="ignore").read()
        out.append(text.strip())
    return out

RUNNERS = {"qwen": run_qwen, "unlimited": run_unlimited, "deepseek": run_deepseek}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(RUNNERS))
    a = ap.parse_args()
    refs = json.load(open(os.path.join(OUT, "gt.json")))
    paths = img_paths()
    assert len(paths) == len(refs), f"{len(paths)} imgs vs {len(refs)} gt"
    t0 = time.time()
    hyps = [clean(h) for h in RUNNERS[a.model](paths)]
    dt = time.time() - t0
    json.dump(hyps, open(os.path.join(OUT, f"pred_{a.model}.json"), "w"), ensure_ascii=False)
    m = score(refs, hyps); m["sec"] = round(dt, 1)
    print(f"\n[{a.model}] n={len(refs)} {m}")
    # merge into results.json
    rp = os.path.join(OUT, "results.json")
    allr = json.load(open(rp)) if os.path.exists(rp) else {}
    allr[a.model] = m
    json.dump(allr, open(rp, "w"), indent=2)
    # sample
    print("--- sample (gt | pred) ---")
    for i in (0, 1):
        print("GT :", refs[i][:90])
        print("OCR:", hyps[i][:90]); print()

if __name__ == "__main__":
    main()
