# Can OCR-VLMs Read Devanagari?

A stress-test benchmark of **10 OCR systems** on Devanagari (Hindi), across
synthetic degradation conditions and **300 real printed scans**, plus a
distribution-matched ByT5 post-corrector.

📄 Paper: [`paper.pdf`](paper.pdf) · 📊 Figures: [`figs/`](figs/)

## TL;DR findings

- **Clean rendered text does not discriminate** — all 10 systems score chrF++ 91–98.
- **Real scans spread them across a 76-point range** — synthetic benchmarks
  drastically overstate Devanagari OCR quality (e.g. EasyOCR chrF++ 93.6 → 58.3).
- **Strong English OCR ≠ strong Indic OCR.** GPT-5.5 drops to chrF++ 58.5 (ties
  classical EasyOCR); olmOCR-7B (the olmOCR-Bench model) collapses to 40.5; the
  open **Qwen3-VL-8B (75.2) beats GPT-5.5** and runs on a single 24 GB GPU.
  Gemini (86.3) and Claude (82.2) lead.
- **Specialised OCR-VLMs are least safe**: DeepSeek-OCR suffers catastrophic
  repetition (output up to 71× the reference); Unlimited-OCR hallucinates 4×.
  Report **median + catastrophic-rate**, not mean.

## Real-data ranking (chrF++ ↑, 300 printed scans)

| Model | Family | mean CER | median CER | chrF++ |
|---|---|---|---|---|
| Gemini 2.5 Flash | frontier | 4.4 | 0.0 | **86.3** |
| Claude Opus 4.7 | frontier | 5.1 | 0.0 | 82.2 |
| Mistral OCR | frontier | 90.7 | 0.0 | 77.6 |
| Qwen3-VL-8B | open | 9.3 | 0.0 | 75.2 |
| GPT-5.5 | frontier | 18.4 | 12.5 | 58.5 |
| EasyOCR | classical | 34.3 | 16.7 | 58.3 |
| Qwen2.5-VL-3B | open | 26.4 | 20.3 | 45.4 |
| olmOCR-7B | open | 59.1 | 20.0 | 40.5 |
| Unlimited-OCR | specialised | 359.8 | 50.0 | 24.7 |
| DeepSeek-OCR | specialised | 112.0 | 100.0 | 10.4 |

## Benchmark setup

- **Source text:** FLORES Hindi (held out), 100 sentences rendered with 5
  Devanagari fonts (Droid, Lohit, Noto ×3).
- **Conditions:** clean, Gaussian blur, sensor noise, low-DPI.
- **Real set:** 300 printed-Devanagari scans (Sanskrit-OCR-Typed historical print).
- **Metrics:** CER, WER, chrF++ — all NFC-normalised. We report median CER and
  catastrophic-rate (CER>50%) alongside the mean.
- **Hardware:** single NVIDIA A10G (24 GB); local models run one-at-a-time in bf16.

## Repository layout (scripts run on the GPU host under `~/ocr-bench/`)

| Script | Purpose |
|---|---|
| `render.py` | FLORES Hindi → images (multi-font, 4 degradation conditions) |
| `make_real.py` | Build the 300-image real printed-Devanagari set from HF |
| `runner.py` | Unified runner for all engines (`--model`, `--imgdir`, `--gt`, `--tag`) |
| `report.py` / `report_real.py` | Aggregate results / median+catastrophic stats |
| `robust.py` | Robustness analysis (mean vs median, length blow-up) |
| `taxonomy.py` | Devanagari error taxonomy (conjunct/matra/nukta/…) |
| `pc_data_real.py` / `pc_train.py` / `pc_eval.py` | Post-corrector data, training, eval |
| `plot_final.py` | Figures |

## Models

Classical: **EasyOCR**. Open VLMs: **Qwen2.5-VL-3B, Qwen3-VL-8B, olmOCR-7B**.
Specialised OCR-VLMs: **DeepSeek-OCR, Unlimited-OCR**. Frontier closed (API):
**Gemini 2.5 Flash, Claude Opus 4.7, GPT-5.5, Mistral OCR**.

> Omitted: PaddleOCR & GOT-OCR2 (would not run reliably on Amazon Linux 2023);
> LlamaParse (returned non-Devanagari Latin output on every image).

## Reproducing

1. Install per-engine venvs (uv): `it2env311` (EasyOCR), `ocrenv` (transformers
   4.57.1 — Qwen/Unlimited/Qwen3-VL/olmOCR + API runners), `dsenv` (transformers
   4.46.3 — DeepSeek-OCR).
2. `python render.py -n 100` and `python make_real.py`.
3. For each model: `python runner.py --model <m> --imgdir images/<cond> --tag <cond>`.
4. API keys go in `~/.ocr_keys` (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`,
   `OPENAI_API_KEY`, `MISTRAL_API_KEY`).

## Citation

```bibtex
@misc{singh2026devanagari,
  title  = {Can OCR-VLMs Read Devanagari? A Stress-Test Benchmark and Post-Correction Study},
  author = {Aditya Pratap Singh},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## Limitations

Real set is word/short-phrase level and Sanskrit-typeset (a confound for
page-oriented models); CER is code-point not grapheme-cluster level; closed-model
results reflect API versions at eval time. See the paper's Limitations section.
