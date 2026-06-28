#!/usr/bin/env python3
"""Generate synthetic (noisy, clean) Hindi pairs for OCR post-correction training.
Noise model uses real confusion types observed in the benchmark taxonomy:
look-alike consonants, matra drop/swap, nukta drop, conjunct break, numeral &
punctuation script swaps, plus light random edit noise."""
import json, os, random, unicodedata, argparse

HM = os.path.expanduser("~/eng-hindi-model")
OUT = os.path.expanduser("~/ocr-bench/out")
SOURCES = ["tier2_general.jsonl", "tier1_iitb.jsonl", "bpcc_daily.jsonl"]

def nfc(s): return unicodedata.normalize("NFC", s)

# look-alike consonant confusions (bidirectional), seeded from observed errors
PAIRS = [("ब","व"),("घ","ध"),("म","भ"),("द","ध"),("त","ट"),("फ","प"),
         ("श","स"),("च","र"),("द","ह"),("ग","म"),("र","स"),("ह","न"),
         ("थ","य"),("ड","ङ"),("ख","रव"),("ष","ब")]
CONF = {}
for a, b in PAIRS:
    CONF.setdefault(a, []).append(b)
    CONF.setdefault(b, []).append(a)

MATRA_SWAP = {"े":"ै","ै":"े","ो":"ौ","ौ":"ो","ि":"ी","ी":"ि","ु":"ू","ू":"ु"}
MATRAS = set("ािीुूृेैोौंँः")
DEV2AR = {d: str(i) for i, d in enumerate("०१२३४५६७८९")}
AR2DEV = {v: k for k, v in DEV2AR.items()}

def corrupt(text, rng, p_look=.18, p_matra=.15, p_nukta=.5, p_conj=.2,
            p_num=.4, p_punct=.5, p_del=.01, p_dup=.01):
    out = []
    for c in text:
        r = rng.random()
        if c in CONF and r < p_look:
            out.append(rng.choice(CONF[c])); continue
        if c in MATRA_SWAP and r < p_matra:
            out.append("" if rng.random() < .4 else MATRA_SWAP[c]); continue
        if c in MATRAS and r < p_matra * .5:
            continue  # drop matra
        if c == "़" and r < p_nukta:
            continue  # drop nukta
        if c == "्" and r < p_conj:
            continue  # break conjunct
        if c in DEV2AR and r < p_num:
            out.append(DEV2AR[c]); continue
        if c in AR2DEV and r < p_num:
            out.append(AR2DEV[c]); continue
        if c in "।." and r < p_punct:
            out.append("." if c == "।" else "।"); continue
        rr = rng.random()
        if rr < p_del:
            continue
        out.append(c)
        if rr > 1 - p_dup:
            out.append(c)
    s = "".join(out)
    return s if s != text else s  # may equal occasionally; fine

def load_clean(n, minlen=12, maxlen=120):
    seen = set(); out = []
    for src in SOURCES:
        fp = os.path.join(HM, src)
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                try:
                    hi = nfc(json.loads(line)["translation"]["hi"].strip())
                except Exception:
                    continue
                if not (minlen <= len(hi) <= maxlen): continue
                if not any("ऀ" <= ch <= "ॿ" for ch in hi): continue
                if hi in seen: continue
                seen.add(hi); out.append(hi)
                if len(out) >= n: return out
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=40000)
    a = ap.parse_args()
    rng = random.Random(42)
    clean = load_clean(a.n)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "pc_train.jsonl")
    changed = 0
    with open(path, "w") as w:
        for c in clean:
            noisy = corrupt(c, rng)
            if noisy != c: changed += 1
            w.write(json.dumps({"noisy": noisy, "clean": c}, ensure_ascii=False) + "\n")
    print(f"wrote {len(clean)} pairs to {path}; {changed} changed ({100*changed/len(clean):.1f}%)")
    # quick CER sanity of injected noise
    import jiwer
    ns = [json.loads(l) for l in open(path)]
    sample = ns[:500]
    cer = jiwer.cer([x["clean"] for x in sample], [x["noisy"] for x in sample]) * 100
    print(f"injected noise CER on 500 = {cer:.2f}%")
    for x in ns[:3]:
        print("CLEAN:", x["clean"][:70]); print("NOISY:", x["noisy"][:70]); print()

if __name__ == "__main__":
    main()
