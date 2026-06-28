#!/usr/bin/env python3
"""Unified OCR runner. Run ONE engine over ONE image dir, score vs gt.json,
append to out/results_matrix.json under key '<model>@<tag>'.
Engine imports are lazy so each runs in its own venv."""
import argparse, glob, json, os, re, tempfile, time, unicodedata

ROOT = os.path.expanduser("~/ocr-bench")
OUT = os.path.join(ROOT, "out")

def nfc(s): return unicodedata.normalize("NFC", s).strip()

def clean(s):
    s = re.sub(r"<\|.*?\|>", " ", s)
    s = re.sub(r"\[\s*\d+\s*(,\s*\d+\s*){1,3}\]", " ", s)
    s = re.sub(r"</?(ref|det)>", " ", s)
    s = s.replace("<page>", " ")
    return re.sub(r"\s+", " ", s).strip()

def score(refs, hyps):
    import jiwer, sacrebleu
    refs = [nfc(x) for x in refs]; hyps = [nfc(x) for x in hyps]
    return dict(
        CER=round(jiwer.cer(refs, hyps) * 100, 2),
        WER=round(jiwer.wer(refs, hyps) * 100, 2),
        chrFpp=round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
    )

def run_easyocr(paths):
    import easyocr
    r = easyocr.Reader(["hi", "en"], gpu=True)
    return [" ".join(r.readtext(p, detail=0, paragraph=True)).strip() for p in paths]

def run_qwen(paths):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    mid = "Qwen/Qwen2.5-VL-3B-Instruct"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(mid)
    prompt = "Read all the text in this image exactly. Output only the text, no commentary."
    out = []
    for p in paths:
        msgs = [{"role": "user", "content": [{"type": "image", "image": f"file://{p}"},
                                             {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(msgs)
        inp = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to("cuda")
        gen = model.generate(**inp, max_new_tokens=512, do_sample=False)
        trim = [o[len(i):] for i, o in zip(inp.input_ids, gen)]
        out.append(proc.batch_decode(trim, skip_special_tokens=True)[0].strip())
    return out

def _infer_model(mid, prompt, paths, extra):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    model = AutoModel.from_pretrained(mid, trust_remote_code=True, use_safetensors=True,
                                      torch_dtype=torch.bfloat16).eval().cuda()
    out = []
    for p in paths:
        td = tempfile.mkdtemp()
        res = model.infer(tok, prompt=prompt, image_file=p, output_path=td,
                          base_size=1024, image_size=640, crop_mode=True,
                          save_results=True, **extra)
        text = res if isinstance(res, str) and res.strip() else ""
        if not text:
            fs = (glob.glob(td + "/*.mmd") + glob.glob(td + "/*.txt") + glob.glob(td + "/*.md"))
            if fs: text = open(fs[0], encoding="utf-8", errors="ignore").read()
        out.append(text.strip())
    return out

def run_unlimited(paths):
    return _infer_model("baidu/Unlimited-OCR", "<image>document parsing.", paths,
                        dict(max_length=4096, no_repeat_ngram_size=35, ngram_window=128))

def run_deepseek(paths):
    return _infer_model("deepseek-ai/DeepSeek-OCR", "<image>\nFree OCR.", paths, {})

def run_paddle(paths):
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(use_angle_cls=True, lang="devanagari", show_log=False)
    out = []
    for p in paths:
        try:
            res = ocr.ocr(p, cls=True)
        except Exception:
            res = None
        lines = []
        if res and res[0]:
            for item in res[0]:
                lines.append(item[1][0])
        out.append(" ".join(lines).strip())
    return out

def run_got(paths):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    mid = "stepfun-ai/GOT-OCR-2.0-hf"   # transformers-native checkpoint
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForImageTextToText.from_pretrained(
        mid, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    out = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        inp = proc(img, return_tensors="pt").to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**inp, max_new_tokens=512, do_sample=False)
        t = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        out.append(t.strip())
    return out

def _key(name):
    p = os.path.expanduser("~/.ocr_keys")
    if os.path.exists(p):
        for line in open(p):
            if line.strip().startswith(name + "="):
                return line.split("=", 1)[1].strip()
    return os.environ.get(name)

def run_gemini(paths):
    import base64, time, requests
    key = _key("GEMINI_API_KEY"); assert key, "no GEMINI_API_KEY"
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           "gemini-2.5-flash:generateContent?key=" + key)
    out = []
    for p in paths:
        b = base64.b64encode(open(p, "rb").read()).decode()
        body = {"contents": [{"parts": [
            {"text": "Transcribe all text in this image exactly. Output only the text."},
            {"inline_data": {"mime_type": "image/png", "data": b}}]}],
            "generationConfig": {"temperature": 0}}
        t = ""
        for _ in range(5):
            try:
                r = requests.post(url, json=body, timeout=60)
                if r.status_code == 200:
                    t = r.json()["candidates"][0]["content"]["parts"][0]["text"]; break
                time.sleep(4)
            except Exception:
                time.sleep(4)
        out.append(t.strip())
    return out

def run_mistral(paths):
    import base64, time, requests
    key = _key("MISTRAL_API_KEY"); assert key, "no MISTRAL_API_KEY"
    url = "https://api.mistral.ai/v1/ocr"
    hdr = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    out = []
    for p in paths:
        b = base64.b64encode(open(p, "rb").read()).decode()
        body = {"model": "mistral-ocr-latest",
                "document": {"type": "image_url",
                             "image_url": "data:image/png;base64," + b}}
        t = ""
        for _ in range(5):
            try:
                r = requests.post(url, headers=hdr, json=body, timeout=120)
                if r.status_code == 200:
                    t = " ".join(pg.get("markdown", "") for pg in r.json().get("pages", [])); break
                time.sleep(4)
            except Exception:
                time.sleep(4)
        out.append(t.strip())
    return out

PROMPT = "Transcribe all text in this image exactly. Output only the text, no commentary."

def run_gpt(paths, model="gpt-5.5"):
    import base64, time, requests
    key = _key("OPENAI_API_KEY"); assert key, "no OPENAI_API_KEY"
    url = "https://api.openai.com/v1/chat/completions"
    hdr = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    out = []
    for p in paths:
        b = base64.b64encode(open(p, "rb").read()).decode()
        body = {"model": model, "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}}]}],
            "max_completion_tokens": 2048, "reasoning_effort": "low"}
        t = ""
        for _ in range(5):
            try:
                r = requests.post(url, headers=hdr, json=body, timeout=90)
                if r.status_code == 200:
                    t = r.json()["choices"][0]["message"]["content"]; break
                time.sleep(4)
            except Exception:
                time.sleep(4)
        out.append((t or "").strip())
    return out

def run_claude(paths, model="claude-opus-4-7"):
    import base64, time, requests
    key = _key("ANTHROPIC_API_KEY"); assert key, "no ANTHROPIC_API_KEY"
    url = "https://api.anthropic.com/v1/messages"
    hdr = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    out = []
    for p in paths:
        b = base64.b64encode(open(p, "rb").read()).decode()
        body = {"model": model, "max_tokens": 1024, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b}},
            {"type": "text", "text": PROMPT}]}]}
        t = ""
        for _ in range(5):
            try:
                r = requests.post(url, headers=hdr, json=body, timeout=90)
                if r.status_code == 200:
                    t = r.json()["content"][0]["text"]; break
                time.sleep(4)
            except Exception:
                time.sleep(4)
        out.append((t or "").strip())
    return out

def run_llamaparse(paths):
    import time, requests
    key = _key("LLAMAPARSE_API_KEY"); assert key, "no LLAMAPARSE_API_KEY"
    base = "https://api.cloud.llamaindex.ai/api/parsing"
    hdr = {"Authorization": "Bearer " + key, "accept": "application/json"}
    out = []
    for p in paths:
        t = ""
        try:
            with open(p, "rb") as f:
                up = requests.post(base + "/upload", headers=hdr,
                                   files={"file": (os.path.basename(p), f, "image/png")},
                                   timeout=60)
            jid = up.json().get("id")
            if jid:
                for _ in range(30):
                    time.sleep(3)
                    st = requests.get(f"{base}/job/{jid}", headers=hdr, timeout=30).json()
                    if st.get("status") in ("SUCCESS", "COMPLETED", "ERROR"):
                        break
                res = requests.get(f"{base}/job/{jid}/result/markdown", headers=hdr, timeout=60)
                if res.status_code == 200:
                    t = res.json().get("markdown", "")
        except Exception:
            t = ""
        out.append((t or "").strip())
    return out

def _vl_chat(mid, paths):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from qwen_vl_utils import process_vision_info
    model = AutoModelForImageTextToText.from_pretrained(
        mid, dtype=torch.bfloat16, device_map="cuda").eval()
    proc = AutoProcessor.from_pretrained(mid)
    out = []
    for p in paths:
        msgs = [{"role": "user", "content": [{"type": "image", "image": f"file://{p}"},
                                             {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(msgs)
        inp = proc(text=[text], images=imgs, videos=vids, padding=True,
                   return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=512, do_sample=False)
        trim = [o[len(i):] for i, o in zip(inp.input_ids, gen)]
        out.append(proc.batch_decode(trim, skip_special_tokens=True)[0].strip())
    return out

def run_qwen3vl(paths): return _vl_chat("Qwen/Qwen3-VL-8B-Instruct", paths)
def run_olmocr(paths):  return _vl_chat("allenai/olmOCR-7B-0225-preview", paths)

RUNNERS = {"easyocr": run_easyocr, "qwen": run_qwen,
           "unlimited": run_unlimited, "deepseek": run_deepseek,
           "paddle": run_paddle, "got": run_got,
           "gemini": run_gemini, "mistral": run_mistral,
           "gpt": run_gpt, "claude": run_claude, "llamaparse": run_llamaparse,
           "qwen3vl": run_qwen3vl, "olmocr": run_olmocr}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(RUNNERS))
    ap.add_argument("--imgdir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gt", default=os.path.join(OUT, "gt.json"))
    a = ap.parse_args()
    refs = json.load(open(a.gt))
    paths = sorted(glob.glob(os.path.join(a.imgdir, "*.png")))
    assert len(paths) == len(refs), f"{len(paths)} imgs vs {len(refs)} gt"
    t0 = time.time()
    hyps = [clean(h) for h in RUNNERS[a.model](paths)]
    m = score(refs, hyps); m["sec"] = round(time.time() - t0, 1)
    key = f"{a.model}@{a.tag}"
    print(f"[{key}] n={len(refs)} {m}")
    json.dump(hyps, open(os.path.join(OUT, f"pred_{key}.json"), "w"), ensure_ascii=False)
    rp = os.path.join(OUT, "results_matrix.json")
    allr = json.load(open(rp)) if os.path.exists(rp) else {}
    allr[key] = m
    json.dump(allr, open(rp, "w"), indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
