import sys, os, glob
sys.path.insert(0, os.path.expanduser("~/ocr-bench"))
import runner
ps = sorted(glob.glob(os.path.expanduser("~/ocr-bench/images/clean/*.png")))[:2]
print("paths:", [p.split("/")[-1] for p in ps])
try:
    print("GEMINI:", [t[:60] for t in runner.run_gemini(ps)])
except Exception as e:
    print("GEMINI FAIL:", str(e)[:200])
try:
    print("MISTRAL:", [t[:60] for t in runner.run_mistral(ps)])
except Exception as e:
    print("MISTRAL FAIL:", str(e)[:200])
