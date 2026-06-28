import base64, glob, os, json, time, requests
def key(n):
    for l in open(os.path.expanduser("~/.ocr_keys")):
        if l.startswith(n+"="): return l.split("=",1)[1].strip()
p = sorted(glob.glob(os.path.expanduser("~/ocr-bench/images/clean/*.png")))[0]
b = base64.b64encode(open(p,"rb").read()).decode()
PROMPT = "Transcribe all text in this image exactly. Output only the text."

# ---- OpenAI: find a working vision model id ----
ok = key("OPENAI_API_KEY")
print("=== OpenAI models (vision-ish) ===")
try:
    r = requests.get("https://api.openai.com/v1/models",
                     headers={"Authorization":"Bearer "+ok}, timeout=30)
    ids = [m["id"] for m in r.json().get("data",[])]
    print([i for i in ids if any(x in i for x in ["gpt-5","gpt-4o","o4"])][:15])
except Exception as e: print("list fail", str(e)[:120])
for model in ["gpt-5.5","gpt-5.1","gpt-5","gpt-4o"]:
    body={"model":model,"messages":[{"role":"user","content":[
        {"type":"text","text":PROMPT},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,"+b}}]}],
        "max_completion_tokens":256}
    r=requests.post("https://api.openai.com/v1/chat/completions",
                    headers={"Authorization":"Bearer "+ok,"Content-Type":"application/json"},
                    json=body, timeout=90)
    print(model, r.status_code, (r.json().get("choices",[{}])[0].get("message",{}).get("content","")[:50] if r.status_code==200 else str(r.text)[:90]))
    if r.status_code==200: break

# ---- Anthropic: list + try ----
ak = key("ANTHROPIC_API_KEY")
print("\n=== Anthropic models ===")
try:
    r=requests.get("https://api.anthropic.com/v1/models",
                   headers={"x-api-key":ak,"anthropic-version":"2023-06-01"},timeout=30)
    print([m["id"] for m in r.json().get("data",[])][:12])
except Exception as e: print("list fail", str(e)[:120])
for model in ["claude-opus-4-7","claude-opus-4-1-20250805","claude-opus-4-20250514"]:
    body={"model":model,"max_tokens":256,"messages":[{"role":"user","content":[
        {"type":"image","source":{"type":"base64","media_type":"image/png","data":b}},
        {"type":"text","text":PROMPT}]}]}
    r=requests.post("https://api.anthropic.com/v1/messages",
                    headers={"x-api-key":ak,"anthropic-version":"2023-06-01","content-type":"application/json"},
                    json=body, timeout=90)
    print(model, r.status_code, (r.json()["content"][0]["text"][:50] if r.status_code==200 else str(r.text)[:90]))
    if r.status_code==200: break

# ---- LlamaParse ----
lk = key("LLAMAPARSE_API_KEY")
print("\n=== LlamaParse ===")
try:
    with open(p,"rb") as f:
        up=requests.post("https://api.cloud.llamaindex.ai/api/parsing/upload",
            headers={"Authorization":"Bearer "+lk,"accept":"application/json"},
            files={"file":(os.path.basename(p),f,"image/png")},timeout=60)
    print("upload", up.status_code, str(up.text)[:120])
    jid=up.json().get("id")
    if jid:
        for _ in range(20):
            time.sleep(3)
            st=requests.get(f"https://api.cloud.llamaindex.ai/api/parsing/job/{jid}",
                headers={"Authorization":"Bearer "+lk,"accept":"application/json"},timeout=30).json()
            if st.get("status") in ("SUCCESS","COMPLETED","ERROR","PENDING")=="ERROR": break
            if st.get("status") in ("SUCCESS","COMPLETED"): break
        res=requests.get(f"https://api.cloud.llamaindex.ai/api/parsing/job/{jid}/result/markdown",
            headers={"Authorization":"Bearer "+lk,"accept":"application/json"},timeout=60)
        print("result", res.status_code, str(res.json().get("markdown",""))[:60] if res.status_code==200 else str(res.text)[:90])
except Exception as e: print("llamaparse fail", str(e)[:150])
