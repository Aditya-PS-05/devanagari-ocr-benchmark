# Submission Plan — "Can OCR-VLMs Read Devanagari?"

Status as of **2026-06-28**. Paper: `paper.pdf` (9 pp, 5 figs). Type: **evaluation /
benchmark** (no novel method) → target **workshops** and **eval/benchmark tracks**,
not ML main tracks.

---

## 0. Do first (this week)
- [ ] **Post to arXiv** — primary `cs.CL`, cross-list `cs.CV`. Timestamps the "first
      Devanagari eval of these models" claim while the models are current.
      (May need a cs.CL endorsement on first submission.)
- [ ] Push code + `README.md` to a public **GitHub repo**; link it in the paper.
- [ ] **Rotate all 5 API keys** (Gemini, Mistral, OpenAI, Anthropic, LlamaParse).

---

## 1. EMNLP 2026 — Document Intelligence & Understanding workshop ⭐ PRIMARY
- **Venue:** EMNLP 2026, Budapest, Oct 24–29, 2026.
- **Fit:** best — OCR/document is the workshop's core topic.
- **Status:** workshop accepted; **paper CFP not posted yet** (expected ~July;
  deadline likely **~mid/late Aug 2026**).
- **Format:** short (4 pg) or long (8 pg) ACL style; **Limitations section required**
  (we have one ✓). Usually archival (ACL Anthology) — check the specific CFP.
- **Action:** watch the workshop page from early July; submit on open.
- Backups at same conf: **WiNLP** (Widening NLP — Indic/under-served, often
  non-archival, easier) and **MRL** (Multilingual Representation Learning, archival).

## 2. NeurIPS 2026 workshops 🔜 SECONDARY
- **Venue:** NeurIPS 2026, Dec 6–12 (Sydney / Paris / Atlanta).
- **Status:** organizer proposals closed Jun 6; **accepted-workshop list ~July**;
  per-workshop **paper deadlines ~late Aug–mid Sept 2026** (mandatory author
  notification **Sept 29, 2026**).
- **Fit:** look for workshops on multimodal, document AI, low-resource/multilingual.
  Topical fit weaker than EMNLP, but strong brand + often non-archival (can co-submit).
- **Action:** in July, scan accepted workshops; submit to the best match.

## 3. NeurIPS Evaluations & Datasets Track — ⚠️ 2026 CLOSED → target 2027
- **2026 deadline:** May 4–6, 2026 — **missed.**
- **Fit:** *ideal* track for a benchmark — but needs scaling to be competitive:
  multi-script (not just Devanagari), larger N, real **sentence/page-level** Hindi.
- **Action (ambitious):** treat as the **NeurIPS 2027** target; spend the runway
  expanding the benchmark. This is the path to a genuine top-tier paper.
- Alt eval/benchmark track this cycle: **KDD 2026 Datasets & Benchmarks** (check date).

---

## Per-venue checklist
- [ ] Reformat to the venue's style (ACL/ARR for EMNLP; NeurIPS workshop style varies).
- [ ] Confirm page limit (4 vs 8) and archival vs non-archival.
- [ ] Anonymize if double-blind (most ACL/NeurIPS workshops are).
- [ ] Keep Limitations + ethics/repro statements.
- [ ] Camera-ready: de-anonymize, add GitHub + arXiv links.

## Recommended path
arXiv now → **EMNLP Document Intelligence (Aug)** as primary → optionally a
**NeurIPS 2026 workshop (Sept)** → scale up for **NeurIPS 2027 Eval & Datasets**.
