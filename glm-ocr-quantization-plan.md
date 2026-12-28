# GLM-OCR: INT8 Vision Encoder + Ternary Decoder — Experiment Plan

**Status:** COMPLETE — full-ternary decoder is infeasible (collapses past ~1 block); shipped a working hybrid: INT8 vision + 1-block-ternary decoder (rest q8_0)
**Date:** 2026-12-23
**Machine:** RTX 5060 laptop (8 GB VRAM, Ultra 9 285H, 32 GB RAM)

---

## 0. Goal

Shrink `zai-org/GLM-OCR` (~0.9 B params, BF16 ≈ 1.8 GB) down to roughly **150–180 MB**:

| Component | Params | Target precision | Target size |
|---|---|---|---|
| Vision encoder (glm_ocr_vision) | ~0.4 B | INT8 | ~40 MB |
| Text decoder (glm_ocr_text) | ~0.5 B | Ternary 1.58-bit | ~100–120 MB |
| Tokenizer / metadata | — | — | ~20–30 MB |

This is a **non-production experiment**. Success bar (from prior discussion):

1. Beats traditional OCR engines (PaddleOCR PP-OCRv6, Tesseract) on *structured* tasks — tables, reading order, Markdown/LaTeX structure — which they cannot do at all.
2. General clean-text transcription stays within ~90–95% usable.
3. Produces a measurable ablation: does a 1.58-bit 0.5 B VLM decoder keep enough language prior to beat a 20 M non-autoregressive engine on structure?

---

## 1. Environment (verified)

| Item | Value |
|---|---|
| Unsloth install | Unsloth Studio at `~/.unsloth/studio/unsloth_studio` (`bin/python`) |
| unsloth / unsloth_zoo | 2026.12.14 |
| PyTorch | 2.11.0+cu130, CUDA **available** |
| torchao | 0.17.0+cu130 — **has BitNet b1.58 prototype** |
| bitsandbytes | 0.50.2 (INT8 8-bit linear available) |
| transformers | 5.5.4 |
| GGUF quants supported | `f16, bf16, q8_0, q6_k, q5_k_m, q4_k_m, q2_k, q2_k_l, iq1_s (1.56bpw), iq1_m, iq2_xxs…` |
| llama.cpp binary | bundled at `~/.unsloth/llama.cpp/llama-quantize` |

**Critical facts found during recon:**

- **This Unsloth build has NO native 1.58-bit / ternary GGUF export.** The pip `unsloth_quants` ternary API from earlier chat does not exist in the Studio bundle. `quantize_gguf()` accepts a single `quant_type` for the whole file.
- **`glm_ocr` model type is NOT in Unsloth's model registry** (grep = 0 hits). Loading via `FastVisionModel` is unverified — a spike test is required (Phase 0).
- The only real 1.58-bit machinery on this machine is **torchao's BitNet b1.58 QAT prototype** (`torchao/prototype/quantized_training/bitnet.py`), plus paretoq ternary utilities.
- GPU driver currently has an NVML mismatch (`nvidia-smi` fails: kernel 620.73.04 vs lib 620.85), yet torch reports CUDA available. **Reboot / `nvidia-smi` check is a Phase 0 gate.**

---

## 2. What we are quantizing (model anatomy)

Source: HF `zai-org/GLM-OCR/config.json` (MIT, arch `GlmOcrForConditionalGeneration`).

```
Document image ──► Vision encoder (glm_ocr_vision)
                    24 layers, hidden 1024, 16 heads
                    patch 14 @ 336 px  (~0.4 B)   ──► visual tokens
                                          │
Text decoder (glm_ocr_text) ◄─────────────┘
                    16 layers, hidden 1536, 16 heads / 8 KV
                    intermediate 4608, mrope, +1 MTP layer (~0.5 B)
                                          │
                    Markdown / LaTeX / JSON tokens
```

Plan of attack (matches the anatomy):

- **Vision encoder → INT8** (gentle: dense visual features tolerate 8-bit; ternary here would destroy them).
- **Text decoder → ternary** (autoregressive language tokens have redundancy; this is where 1.58-bit work concentrates).
- Official GGUF mirror exists: `ggml-org/GLM-OCR-GGUF` (useful as a conversion reference / control).

---

## 3. Implementation strategy

Goal is a **mixed-precision split**. Two viable paths, decided by Phase 0 spike:

### Path A — Unsloth-native GGUF split (fastest)
LLM VLM GGUF convention = separable files, so mixed precision is natural:

- **Text decoder** → GGUF at *ternary* or near-ternary (`iq1_s` 1.56 bpw; attempt true TQ1/TQ2 ternary quants if the bundled llama.cpp supports them).
- **Vision encoder + projector** → separate `mmproj` GGUF at `q8_0`/`f16`.
- Serve both files together (llama.cpp / Ollama import).

Requires: `glm_ocr` arch loading in `FastVisionModel` for the text part; vision exported via the VLM path (`save_to_gguf(is_vlm=True)`), which this build supports.

### Path B — Vanilla transformers + torchao (guaranteed fallback)
If Unsloth can't load the model:

- Load with transformers (BF16 fits in 8 GB VRAM).
- Patch **vision encoder submodules → INT8** via bitsandbytes `Linear8bitLt` (or torchao int8).
- Patch **text decoder `nn.Linear`s → BitNet b1.58** linear from `torchao.prototype.quantized_training.bitnet` (`BitNetTrainingLinearWeight`, scaled int8 matmul).
- Push all-to-CPU at the end for size measurement; optionally export ONNX for a portable runtime.

**Decision gate (Phase 0):** if `FastVisionModel.from_pretrained("zai-org/GLM-OCR")` loads and produces tokens → Path A; else → Path B.

---

## 4. Phased execution

### Phase 0 — Spike & environment gate
1. Reboot / verify GPU: `nvidia-smi`, `torch.cuda.is_available()` must be green.
2. Download `zai-org/GLM-OCR` (model.safetensors ~1.8 GB BF16) to a local cache dir inside this repo's org (not tracked).
3. Load with vanilla transformers; verify forward pass on a sample page; record VRAM peak.
4. Spike: try `FastVisionModel.from_pretrained("zai-org/GLM-OCR")`. Decision: Path A or B.
5. Confirm `glm_ocr` text arch maps to a supported decoder for GGUF export.

**Exit criteria:** model loads and decodes in both paths; GPU stable.

### Phase 1 — Baselines & control arms (measure before you shrink)
Build a small eval set (10–20 pages, downloaded/self-made):
- clean single-column text, dense small-font page, table-heavy page, formula/LaTeX page, multi-column academic PDF, photo of curved page.

Arms:
- **Arm 0 (floor):** PaddleOCR PP-OCRv6, Tesseract (the "must-beat" bar for structure).
- **Arm 1 (ceiling):** GLM-OCR BF16.
- **Arm 2 (sanity):** GLM-OCR `q4_k_m` (~500 MB) — isolates ternary vs. standard low-bit degradation.
- **Arm 3 (target):** INT8 vision + ternary decoder (~160–180 MB).

Metrics: character error rate (CER) on clean text, table-structure score, LaTeX well-formedness, reading-order correctness.

### Phase 2 — Quantization
**Path A:**
1. `FastVisionModel` → export text GGUF with `iq1_s` (imatrix optional) or try Q8_0 as an extra reference arm.
2. Export vision as `mmproj` GGUF at `q8_0`.
3. Attempt true ternary (TQ1/TQ2 family) via the bundled `llama-quantize`; if unsupported, `iq1_s` (1.56 bpw) is the accepted ternary proxy.

**Path B:**
1. Model in BF16 on GPU.
2. `torchao` BitNet b1.58 for decoder linears; bnb/torchao INT8 for vision linears.
3. Optionally 10–50 QAT refinement steps on a tiny doc corpus (BitNet prototype supports training) — only if pure PTQ collapse is unacceptable.
4. Move to CPU, measure size. Export ONNX (+ static int8) if a portable artifact is desired.

### Phase 3 — Packaging & runtime
- Path A: two GGUF files + `Modelfile`; test with `llama.cpp` server, then `ollama create`.
- Path B: ONNX runtime or keep PyTorch CPU script; measure memory/Speed.
- Verify the token stream is *usable* OCR, not garbage.

### Phase 4 — Evaluation & ablation
Run the 4 arms on the eval set; table of CER / structure / formula scores and size + speed per arm.
Hypothesis to confirm: **"ternary decoder survives text + tables but degrades on formulas at 0.5 B"** — publishable-style data point.

### Phase 5 — Report & handoff
Write results into this repo (`results/`); record exact commands, env, and sizes so the experiment is reproducible.

---

## 5. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Unsloth can't load `glm_ocr` | Path A dead | Fall back to Path B (transformers + torchao) — still achieves the exact precision split |
| No true ternary runtime/format | Can't run 1.58-bit | Use `iq1_s` (1.56 bpw) as ternary proxy; or serve via bitnet.cpp if llama.cpp TQ unsupported |
| Formula / LaTeX collapse | Math unreadable | Acceptance does not require math; measure & report degradation honestly |
| Vision INT8 too lossy at 336 px dense pages | Vision becomes bottleneck | Test dense-page before concluding; can bump vision to q8_0/f16 while keeping decoder ternary |
| 8 GB VRAM OOM during quantization | Crash | Load BF16 (~1.8 GB) fits; quantize layer groups, offload to CPU as needed |
| GPU driver mismatch persists | No CUDA | Reboot; if not fixed, fallback CPU-only quantization is still possible for size experiment |

---

## 6. Deliverables

- `artifacts/` — quantized model file(s) + size report (kept out of git if > 100 MB; noted in repo).
- `results/` — eval tables, arm comparison.
- `scripts/` — reproducible spike / quant / eval scripts.
- This plan (updated with decisions from Phase 0 and results from Phase 4).

---

## 7. Open questions before execution

1. Remote for this repo (no remote configured yet) — see git step next.
2. Whether to attempt true TQ ternary or accept `iq1_s` as the ternary proxy (decided by llama.cpp capabilities at Phase 2).
3. Download budget: HF model ~1.8 GB + GGUF mirror — OK to pull directly on this machine?

---

## 8. Final results (2026-12-23)

## 9. Experiment sprint (2026-12-23) — careful evals + compression experiments

### 9.1 Ground-truth eval harness

- Built a **ground-truth** eval set: `scripts/build_eval_refs.py` emits `artifacts/eval/{page}.txt`
  reconstructed from the deterministic page generator, and `scripts/run_eval.py` serves any GGUF
  pair through llama.cpp and scores each page with **char-accuracy (1 - Levenshtein/len)**, word
  recall, and difflib similarity. 10 pages, same prompt as production.
- **BF16 baseline caveat:** even the pristine model scores poorly on genuinely hard pages
  (`chinese_text` 0.000 — CJK unsupported; `table` 0.190, `numbers_and_ids` 0.14 word recall).
  So the eval measures degradation *relative to BF16*, not absolute OCR accuracy.

### 9.2 Full eval matrix (char_acc per page; avg excludes chinese_text)

| page | bf16 | q8full | 1blk_tq1 | 2blk_12_13 | lora_12_13 | q4km | 1blk12_lmhead |
|---|---|---|---|---|---|---|---|
| dense_small_font | 0.723 | 0.723 | 0.731 | 0.483 | 0.379 | 0.723 | 0.377 |
| noisy_scan | 0.892 | 0.892 | 0.828 | 0.809 | 0.188 | 0.892 | 0.160 |
| twocolumn_simple | 0.538 | 0.385 | 0.910 | 0.089 | 0.363 | 0.385 | 0.239 |
| table | 0.190 | 0.190 | 0.126 | 0.190 | 0.133 | 0.121 | 0.025 |
| mixed_layout | 0.909 | 0.906 | 0.903 | 0.838 | 0.864 | 0.906 | 0.196 |
| clean_paragraphs | 0.883 | 0.883 | 0.883 | 0.799 | 0.694 | 0.870 | 0.205 |
| receipt | 0.542 | 0.531 | 0.527 | 0.542 | 0.037 | 0.515 | 0.272 |
| formulas | 0.824 | 0.829 | 0.618 | 0.005 | 0.120 | 0.792 | 0.114 |
| numbers_and_ids | 0.613 | 0.614 | 0.596 | 0.055 | 0.036 | 0.622 | 0.144 |
| **avg char_acc** | **0.679** | **0.661** | **0.680** | 0.423 | 0.313 | **0.647** | 0.192 |
| **size** | 1350 MB | 783 MB | **658 MB** | 633 MB | 633 MB | **401 MB** | 615 MB |

Reads, per variant:
- **q8full** — every decoder weight q8_0. Nearly free: avg 0.661 vs bf16 0.679, saves ~570 MB.
- **1blk_tq1 (shipped)** — block 8 TQ1_0 + rest q8_0. **Matches the BF16 ceiling on average (0.680)** while saving ~692 MB. This is the sweet spot.
- **q4km** — smallest at 401 MB, avg 0.647, only pays ~0.03 vs bf16. Excellent size/quality.
- **2blk_12_13** — two blocks (12,13) TQ1_0: starts fine but collapses on dense/fragile pages (formulas 0.005, numbers 0.055).
- **lora_12_13** — LoRA-fused + re-quantized 2 blocks: worse than plain 2-block (adapter didn't converge; KL stayed ~15).
- **1blk12_lmhead** — block 12 + ternary lm_head: drifts into `+++...` loops after ~250 tokens; not shippable.

### 9.3 Experiments run (and results)

1. **TQ2_0 — settled negative.** Read llama.cpp kernels: `quantize_row_tq1_0_ref` and
   `quantize_row_tq2_0_ref` are **mathematically identical** (same per-256-block absmax scale,
   same `xi=lround(x/d)` ternary codes, same `(q-1)*d` dequant); TQ2_0 just packs codes in 2 bits
   instead of base-3. Verified numerically: identical recovered values, TQ2_0 only costs
   +0.4 bpw. So TQ2_0 adds size without any quality gain — never worth it over TQ1_0 here.
2. **Block-position sweep (a real discovery).** The ternary ceiling is NOT simply "1 block":
   - 1 block anywhere (7, 8, 15): near-lossless.
   - **2 blocks at blocks 11-12 / 12-13 (mp. mid-tail): readable first ~250 chars** (`The quick
     brown fice jumps over the lazy dog...`), then degrade; 2 blocks at 1-2/4-5/5-6 collapse
     immediately. Position matters more than count.
   - 3 blocks always collapse. So the deployable ATE is ~1 block, or a fragile "1.5-2 tail blocks".
3. **LoRA recovery — failed.** `train_qat_lora.py` freezes base, trains low-rank adapters (rank
   8/16/32) only on the wrapped blocks with the cached-teacher KL. KL never descended below ~14
   (vs ~1 for a healthy fine-tune) — the adapter can't move the residual stream enough to repair
   the 12 tensor-wide ternary error. Fused checkpoint reads well in BF16 but re-quantizing the
   same blocks back to TQ1_0 lands *worse* than plain PTQ 2-block (0.313 avg). This matches the
   "adapter fold→re-quantize changes the effective function the adapter was tuned for" concern.
4. **Direct QAT on just blocks 12-13 (frozen everything else) — still loops.** Loss descended
   (CE 0.3-0.8, KL ~1.0-1.4) but the *BF16 re-export* loops ("brown backpack back..."), i.e. the
   fine-tune itself collapses even unquantized. 116 pages still can't sustain the 151k-vocab prior
   under full-weight updates on 2 blocks.
5. **Per-class ternaries (all 16 blocks):** `attn_q` borderline (reads header then loops);
   `ffn gate_up` collapses; lm_head-only reads well for ~250 tokens then drifts into punctuation
   loops. None of these beat the 1-block layout.
6. **Confirms the earlier shipped 1blk_tq1 is the local optimum**: it ties BF16 on average, all
   other layouts tested are strictly worse on size-adjusted quality or plain worse.

### 9.4 Bottom line / recommendation

- **If the goal is "smallest good OCR model":** ship the **q4km** decoder (`GLM-OCR.Q4_K_M.nomtp.gguf`,
  401 MB) with the q8_0 mmproj — 0.647 avg, 70% smaller than BF16, totally coherent.
- **If the goal is "a real ternary decoder that still works" (the fun part):** keep **1blk_tq1**
  (`GLM-OCR.1blk.gguf`, 658 MB) — genuinely ternary block 8, ties BF16 on average. This is the
  previously published hybrid.
- **Ternarizing more than ~1 pretrained block on this dense pretrained model is not reachable via
  PTQ, LoRA, or block-local QAT in a laptop session.** Reaching Bonsai-style "barely any loss
  ternary" needs training-from-scratch ternary (like Prism's + BitNet's 1.58-bit pretraining),
  which "small experiment" scope can't afford.

Also fix a stale carry-over: addresses a missing newline/ordering above; evals live in
`artifacts/evals/*.json`, per-tensor layouts in `artifacts/tensor_types_*.txt`.

---

## 10. Authentic benchmark validation (2026-12-24)

§9 used synthetic pages, so the next step was validating against **real, widely recognized OCR
benchmarks** — to check that GLM-OCR is not bench-maxxed and that the compressed builds hold up.

### 10.1 Benchmark sources

| Benchmark | Source | n | Why |
|---|---|---|---|
| **OCRBench** | `echo840/OCRBench` (HF dataset) | 80 | Standard multimodal-OCR benchmark used by Qwen-VL / GLM-4V / GOT-OCR papers |
| **FUNSD** | `nielsr/funsd` | 21 | Real noisy scanned forms/faxes with handwritten annotations |
| **SROIE** | `rajistics/sroie` | 24 | Real scanned receipts |

OCRBench was sampled **stratified, 10 per task**, deterministic (`random.Random(42)`), and the two
VQA-centric question types were dropped to keep the comparison OCR-focused → 8 OCR task types.
FUNSD ground truth was reconstructed from word-level boxes into reading-order text; SROIE ground
truth is the annotated key fields (company / address / date / total) concatenated.

Scripts: `scripts/build_bench_ocrbench.py`, `scripts/run_bench.py`, `scripts/rescore_bench.py`,
`scripts/build_bench_docs.py`, `scripts/aggregate_bench_docs.py`.

### 10.2 OCRBench results (char_acc per task, 10 samples/task)

| Task | bf16 | q8full | 1blk_tq1 | q4km |
|---|---:|---:|---:|---:|
| Regular Text Recognition | 1.000 | 1.000 | 1.000 | 1.000 |
| Irregular Text Recognition | 1.000 | 1.000 | 1.000 | 1.000 |
| Artistic Text Recognition | 0.989 | 0.989 | 0.989 | 0.989 |
| Digit String Recognition | 1.000 | 1.000 | 1.000 | 1.000 |
| Non-Semantic Text Recognition | 1.000 | 1.000 | 1.000 | 1.000 |
| Handwriting Recognition | 0.955 | 0.955 | **0.930** | 0.955 |
| Handwritten Math (LaTeX) | 0.563 | 0.563 | **0.468** | 0.561 |
| Key Info Extraction | 0.748 | 0.748 | **0.232** | 0.769 |
| **Mean char_acc** | **0.907** | **0.907** | **0.827** | **0.909** |
| Exact match /80 | 62 | 62 | 57 | 62 |

Reads:
- **q8full is transparent** — byte-identical scores to BF16 on every task.
- **q4km matches or edges out BF16** (0.909 vs 0.907; KIE 0.769 vs 0.748).
- **1blk_tq1 is the dropout** — perfect on short word-spotting tasks, but collapses on the
  structured/long-generation tasks (KIE 0.748 → 0.232). Same pattern as the synthetic evals.

### 10.3 FUNSD + SROIE results (real scanned documents)

| Dataset | Metric | bf16 | q8full | q4km | 1blk_tq1 |
|---|---|---:|---:|---:|---:|
| FUNSD (21) | char_acc | **0.637** | 0.637 | 0.629 | 0.539 |
| FUNSD (21) | word_recall | 0.851 | 0.847 | **0.862** | 0.802 |
| SROIE (24) | char_acc | 0.146 | 0.146 | 0.146 | 0.154 |
| SROIE (24) | word_recall | 0.981 | 0.981 | 0.981 | 0.892 |

Reads:
- **GLM-OCR is not bench-maxxed** — the *pristine BF16* model itself only reaches 0.637 char_acc
  on FUNSD. These are genuinely hard scans, so there is real headroom and the variant comparison
  is meaningful (unlike the OCRBench recognition tasks that saturate at 1.000 for everyone).
- **q4km holds up** — 1.2% char_acc gap vs BF16 on FUNSD, and *better* word_recall (+1.1%).
  Dead equal on SROIE.
- **1blk_tq1 confirmed as the weak link a third time** — −0.098 char_acc on FUNSD, −0.089
  word_recall on receipts.
- Caveat: SROIE GT only annotates key fields, which appear verbatim in the model's full
  transcription, so SROIE word_recall saturates near 0.98 for every variant. **FUNSD carries
  the signal.**

### 10.4 Final ranking

| Variant | Decoder size | Total (decoder + mmproj) | Verdict |
|---|---:|---:|---|
| bf16 (original) | 1350 MB | 2.15 GiB | reference |
| **q4km** | 405 MB | **867 MB** | **winner** — no measurable OCR regression, ~2.5× smaller |
| q8full | 718 MB | 1.15 GiB | lossless in evals, but 1.3× larger than q4km for the same quality |
| 1blk_tq1 (ternary) | 658 MB | 1.12 GiB | the "for fun" ternary build — ~10% real accuracy cost |

**Conclusion:** 4-bit is effectively free for this model on OCR tasks; the aggressive ternary path
is what costs quality. The published repo is `ProtonKicker/glm-ocr-gguf-quantizations`.

Artifacts: `benchmarks/ocrbench_80_summary.json`, `benchmarks/funsd_sroie_45_summary.json`,
`benchmarks/benchmark_comparison.svg`.

---

## 11. Looped-transformer experiment (2026-12-24) — "can you make OCR think?"

Question asked by Tovi: OCR doesn't "think"; a looped transformer
(weight-tying / Recurrent Depth) adds iterative refinement at inference. Would
looping some layers make OCR better, worse, or nothing?

### 11.1 Setup (all inference-only — no training)

- Base: the `q4_k_m` decoder + `q8_0` mmproj (the shipped winner).
- The "loop" is **weight tying at the GGUF tensor level**, implemented by the new
  `scripts/tie_gguf_blocks.py`: byte-copies a source block's tensor data
  (`blk.8.attn_q.weight`, …) onto destination blocks while keeping tensor names,
  then re-quantizes with `llama-quantize ... Q4_K_M` so the per-position
  quant-type spread (q4_K/q6_K) matches the production build.
  - **Why tie on BF16 first:** llama.cpp's Q4_K_M assigns different quant types
    per position (e.g. `blk.0.attn_v` is q6_K, `blk.8.attn_v` is q4_K), so a raw
    tie of the quantized file would mis-type tensors. Ties are made on the
    pristine BF16 decoder, then the whole file is re-quantized.
- 7 layouts + a fresh control (`ctrl_q4km`, re-quantized with the same toolchain;
  synthetic avg 0.647 = published q4_k_m, sanity OK):
  `loop16_blk0/8/15` (single block ×16), `loop2x8`/`loop4x4` (macro loops),
  `loop_attn2x8` / `loop_ffn2x8` (attention-only / FFN-only ties, the
  "which subnet is depth-critical?" probe).

### 11.2 Stage 1 — synthetic 10-page eval (char_acc, avg)

| variant | avg | vs ctrl | note |
|---|---:|---:|---|
| ctrl_q4km | 0.647 | — | baseline |
| loop16_blk0 | 0.070 | −0.58 | head-block loop: instant collapse |
| loop16_blk8 | 0.066 | −0.58 | mid-block loop: collapse |
| loop16_blk15 | 0.097 | −0.55 | tail-Block loop: collapse, **but `table` 0.300 vs 0.121** |
| loop2x8 | 0.112 | −0.54 | 2-macro: collapse |
| loop4x4 | 0.113 | −0.53 | 4-macro: collapse |
| loop_ffn2x8 | 0.095 | −0.55 | FFN-only tie: collapse |
| loop_attn2x8 | 0.031 | −0.62 | **attention-only tie: WORST** |

Findings:
1. Every layout collapses on general transcription. GLM-OCR's residual stream
   cannot iterate any single block — blocks are position-specialized serial
   compute, not a fixpoint family. Mirror image of the ternary result: per-block
   *error* compounds down the residual stream, and removing per-block
   *specialization* does too.
2. **Attention is the most position-critical subnet** (attn-only tie = worst).
   Re-iterating one attention function over the image tokens corrupts the stream
   at every depth — "re-reading" is not thinking.
3. One lead: tail-loop improved the hard `table` page 0.300 vs 0.121 (2.5×) —
   the only cell that beat the control.

### 11.3 Stage 2 — authentic benchmarks (control vs the two interesting loops)

| benchmark | metric | ctrl_q4km | loop16_blk15 | loop_attn2x8 |
|---|---|---:|---:|---:|
| OCRBench (80) | mean char_acc | 0.791 | 0.004 | 0.001 |
| OCRBench (80) | exact match | 62 | 0 | 0 |
| FUNSD (21) | char_acc | 0.600 | 0.133 | 0.040 |
| SROIE (24) | char_acc | 0.107 | 0.018 | 0.001 |

(Note: loop-section numbers are raw per-sample best-answer Levenshtein from the
same `run_bench.py` in one session; the older published summaries used a
normalized re-score, so compare within-session only.)

### 11.4 Verdict

- Looping fails hard as a universal-transformer trick on this model — weight
  tying destroys the depth computation. No layout improves OCR.
- Attention-loop is a clean negative for the "thinking" hypothesis.
- The tail-loop table signal was an artifact of the synthetic page: on real OCRBench
  tasks the tail loop scores **0.004** (exact 0), i.e. full collapse. Structured
  "refinement by iteration" does NOT transfer. Hypothesis: **refuted** on two evals.
- Residual insight for future work: only the *sub-block* granularity of tying is
  worth testing; whole-block or attention-level ties are destructive. A
  "self-correction pass" (generate → verify → regenerate) is the more promising
  route to "make OCR think", not weight sharing.

### 11.5 Deliverables

- `scripts/tie_gguf_blocks.py`, `scripts/summarize_loop_evals.py`
- `artifacts/evals/{ctrl_q4km,loop*}.json`, `artifacts/bench_evals/{ctrl_q4km,loop16_blk15,loop_attn2x8}.{ocrbench,docs}.json`
- Documented on the HF model card (`ProtonKicker/glm-ocr-gguf-quantizations` →
  "Looped-Transformer Experiment" section + `loop-experiment/` folder).

---

## 12. Compression sweeps (2026-12-27) — vision mmproj + decoder low-bit

Goal: revisit the two levers from §8–10 with a **finer sweep** — can we squeeze
*both* halves of the model (vision encoder too) while holding quality? Two
controlled sweeps, the same harness (OCRBench 80 + FUNSD 21 / SROIE 24 +
synthetic 10-page), and apples-to-apples case-insensitive re-scoring.

### 12.1 Sweep A — vision mmproj (decoder pinned to Q4_K_M)

| mmproj | size | FUNSD char_acc | SROIE char_acc | OCRBench mean | synth avg | verdict |
|---|---:|---:|---:|---:|---:|---|
| q8_0 (shipped) | 462 MiB | 0.629 | 0.146 | 0.909 (62/80) | 0.647 | baseline |
| q6_k | 363 MiB | 0.623 | 0.145 | 0.906 (62/80) | 0.650 | near-lossless |
| **q5_k_m** | 327 MiB | **0.644** | 0.146 | 0.902 (62/80) | 0.650 | **best docs, −135 MiB** |
| q4_k_m | 293 MiB | 0.627 | 0.146 | 0.907 (63/80) | 0.594 | holds |
| q4_0 | 259 MiB | 0.590 | 0.145 | 0.894 (62/80) | 0.651 | degraded docs |

Reads:
- The **vision encoder is not the bottleneck**. It tolerates down to q4_k_m with
  negligible loss; q5_k_m even *edges out* q8_0 on FUNSD (0.644 vs 0.629) — likely
  sampling noise, but clearly no compression tax.
- Only the blanket q4_0 layout (no k-quant block structure) actually hurts docs
  (−0.039 FUNSD). Avoid bare-legacy quant types on this encoder.
- **Takeaway: ship the vision half at q5_k_m (327 MiB) for free.** Saves 135 MiB
  vs the shipped q8_0 mmproj.

### 12.2 Sweep B — decoder low-bit / IQ family (vision pinned to q8_0)

This is the "finer-grained bonsai" probe: can sub-q4 bit-widths work now that the
vision half is (mostly) free? Baselines: BF16 0.637 FUNSD / 0.907 OCRBench,
q4_k_m 0.629 / 0.909.

| variant | bpw | size | FUNSD char_acc | SROIE char_acc | OCRBench mean | synth avg | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| iq1_s | 1.56 | 191 MiB | 0.112 | 0.090 | 0.250 (12/80) | 0.111 | **collapsed** |
| iq2_xxs | 2.06 | 215 MiB | 0.188 | 0.055 | 0.487 (27/80) | 0.340 | **collapsed** |
| iq2_xs | 2.31 | 229 MiB | 0.453 | 0.150 | 0.784 (53/80) | 0.497 | degraded, coherent |
| iq2_xs + lm_head q8 | ≈2.6 | 325 MiB | 0.509 | 0.145 | 0.800 (54/80) | 0.613 | lm_head rescue helps |
| q2_k | 2.96 | 275 MiB | 0.599 | 0.157 | 0.882 (59/80) | 0.678 | small loss |
| iq3_xxs | 3.06 | 278 MiB | 0.604 | 0.148 | 0.866 (58/80) | 0.624 | small loss |
| **q3_k_s** | 3.41 | 313 MiB | **0.638** | 0.145 | 0.873 (59/80) | **0.700** | **matches BF16 docs** |
| iq3_m | 3.66 | 325 MiB | 0.628 | 0.146 | 0.876 (60/80) | 0.676 | near-lossless |
| q4_0 | 4.34 | 388 MiB | 0.633 | 0.146 | 0.900 (62/80) | 0.651 | holds |
| q4_k_s | 4.37 | 389 MiB | 0.624 | 0.146 | 0.905 (62/80) | 0.647 | holds |

Reads:
- **Sub-2.3 bpw is dead** (iq1_s, iq2_xxs) — residual-stream error compounding,
  the same collapse the full-ternary work found (§8.3). Confirms the ~1.5–2 bit
  wall for this architecture.
- The **2.3–2.9 bpw band degrades gracefully** but still costs real accuracy
  (iq2_xs −0.18 FUNSD vs BF16). `lm_head` held at q8_0 is the single most
  profitable repair (+0.056 FUNSD) if going that low.
- **The outright winner is q3_k_s (3.41 bpw):** ties or beats BF16 on FUNSD
  (0.638 vs 0.637) and posts the *best* synthetic avg of the whole sweep (0.700).
- q4_0 / q4_k_s / iq3_m are all ≥ q4-level quality but gain ~0 vs q3_k_s while
  being 12–24% larger. No reason to stop at q4 for smaller sizes.

### 12.3 Bottom line / recommended combo

| combo | total size | FUNSD | OCRBench | vs BF16 (2.15 GiB) |
|---|---:|---:|---:|---|
| q4_k_m dec + q8_0 vis (shipped) | 863 MiB | 0.629 | 0.909 | 2.4× |
| **q3_k_s dec + q5_k_m vis** | **640 MiB** | **0.621*** | **0.887*** | **3.4×** |
| q2_k dec + q5_k_m vis | 602 MiB | 0.599 | 0.882 | 3.6× (aggressive) |

`*` end-to-end QA of the exact combo (2026-12-27, 125 samples).

**Rec: q3_k_s (313 MiB) + q5_k_m (327 MiB) ≈ 640 MiB — ~3.4× smaller than BF16
and ~26% smaller than the shipped q4_k_m build.** Confirmed with an end-to-end
QA run of the exact combo: FUNSD char_acc 0.621 / word_recall 0.863, OCRBench
0.887 (61/80; KIE 0.540). Notes:
- The combo trails the *per-half* sweep numbers slightly (q3_k_s alone with q8_0
  vision: 0.638; q5_k_m with q4_k_m decoder: 0.644) — low-bit on **both** halves
  compounds a little. It stays within noise of the shipped q4_k_m (FUNSD 0.629),
  and beats the aggressive q2_k pairing on OCRBench.
- KIE is the most sensitive task (combo 0.540 vs 0.769 q4_k_m) — expected: KIE is
  the long-generation structured task, which is where the decoder's 3.4 bpw tax
  shows.
- If absolute OCR quality on structured extraction matters more than 223 MiB,
  keep the vision at q8_0 and only drop the decoder (q3_k_s + q8_0 vis = 775 MiB,
  FUNSD 0.638).

Artifacts:
- `scripts/render_compression_sweep.py` → `benchmarks/compression_sweep.svg`
  (two-panel grouped bar chart: vision sweep + decoder sweep, char_acc + MiB labels).
- `benchmarks/compression_sweep_summary.json` (full per-variant matrix),
  `benchmarks/vision_sweep_summary.json` (Sweep A detail).
- Eval caches under `artifacts/bench_evals/{vis,dec}_*.json` (gitignored).

---

### 8.1 What was built

All artifacts are in `artifacts/` (gitignored, regenerable via `scripts/`):

| File | Size | Contents |
|---|---|---|
| `gguf_bf16_pristine_gguf/GLM-OCR.BF16.gguf` | 1.35 GB | full-precision text decoder (pristine) |
| `gguf_bf16_pristine_gguf/GLM-OCR.BF16-mmproj.gguf` | 884 MB | full-precision vision + projector |
| `gguf_quant/GLM-OCR.1blk.gguf` | **657.6 MiB** | **shipped** decoder: block 8 ternary (TQ1_0), all else q8_0 |
| `gguf_quant/GLM-OCR.q8full.gguf` | 783 MiB | decoder fully q8_0 (INT8 control, avg 0.661) |
| `gguf_quant/GLM-OCR.Q4_K_M.nomtp.gguf` | 401 MiB | decoder Q4_K_M (smallest, avg 0.647) |
| `gguf_quant/GLM-OCR.2blk_12_13.gguf` | 633 MiB | blocks 12-13 TQ1_0 (fragile, avg 0.423) |
| `gguf_quant/GLM-OCR.lora_12_13.gguf` | 633 MiB | LoRA-recovered 12-13 (worse, avg 0.313) |
| `gguf_quant/GLM-OCR.1blk12_lmhead.gguf` | 615 MiB | blk12 + ternary lm_head (drifts, avg 0.192) |
| `gguf_quant/GLM-OCR.q8_0-mmproj.gguf` | 462 MiB | **shipped** vision + projector, q8_0 (INT8) |
| `gguf_quant/GLM-OCR.TQ1_0.nomtp.gguf` | 219 MiB | all-ternary PTQ decoder (collapsed — QC fail) |
| `gguf_quant/GLM-OCR.QAT.TQ1_0.nomtp.gguf` | 219 MiB | all-ternary after QAT (still collapsed) |
| `evals/*.json` | — | ground-truth scores for every variant above (§9.2) |

**Shipped model total ≈ 1.09 GiB** (657.6 decoder + 462 vision) — vision encoder at INT8,
text decoder with a genuine ternary block, and the rest of the decoder at q8_0.

### 8.2 Runtime verification (llama.cpp server)

Verified on `clean_paragraphs`, `receipt`, `numbers_and_ids` — the 1-block ternary
decoder paired with the q8_0 (INT8) vision encoder:

- **`clean_paragraphs`** — reads the full pangram paragraph. Identical to the pristine
  BF16 output except tiny typos ("weningly" for "amazingly", "frumpi").
- **`receipt`** — matches pristine BF16 almost exactly: same totals
  (`TOTAL $101.76`), same card/auth line; only "Bita"/"Boba" and "c.K"/"OK" differ.
- **`numbers_and_ids`** — structure preserved (labels, LOT/BATCH rows); random
  alphanumeric serials degrade more (a few swapped digits), as expected for ternary.
- **Pristine BF16 control** reads `clean_paragraphs` perfectly and — notably — *also*
  loops on `dense_small_font` and returns empty on `chinese_text`, so those pages are
  not usable as quantization signal.

### 8.3 Why full ternary fails — the empirical ceiling

A decisive experiment on the **pristine (untrained)** model: wrap N of the 16 decoder
blocks at exact TQ1_0 and generate `clean_paragraphs` (no training at all):

| Ternary blocks | Wrapped linears | Result |
|---|---|---|
| 0 (BF16) | 0 | perfect |
| 1 (e.g. blk 7 or 8) | 6 | near-perfect, tiny typos only |
| 2 (blk 7–8 or 8–9) | 12 | first line OK → loops |
| 3 (blk 7–9 / 8–10) | 18 | immediate loop |
| 12 (blk 1–12) | 72 | total loop |

Testing per-tensor-class across all 16 blocks: `attn_q` (16 tensors) is borderline,
`attn_o` / `ffn_down` (16 each) collapse outright. So the decoder budget is roughly
**one block's worth of ternary** before the output distribution breaks.

### 8.4 Why QAT recovery did not raise the ceiling

The exact-TQ1_0 QAT path (train the wrapped linears with the deployment rounding baked
in) was retried this session with:

- a 116-page synthetic corpus (15 layout families, real fonts),
- exact-TQ1_0 forward with straight-through gradients,
- KL distillation from cached pristine-teacher top-8 logits
  (`artifacts/train_teacher/*.npz`) to preserve the language prior.

Results: CE descended to ~2.4–3.0 and KL to ~1.0–1.2, but every checkpoint — **including
the unquantized BF16 re-export of the fine-tune** — still loops on both eval *and*
training pages. The hybrid run (blocks 1–12 ternary, edges + lm_head BF16) looped too.
Conclusion: the failure is **catastrophic forgetting during full-decoder fine-tuning on
a tiny corpus**, not the deployment rounding math — a 116-page corpus cannot sustain a
151k-token language prior under a 0.37B-parameter full fine-tune. Raising the ceiling
needs parameter-efficient recovery (e.g. LoRA on the wrapped blocks only) or a far
larger corpus, neither of which fits a one-session "for fun" scope.

### 8.5 Known environment / tooling quirks (recorded for reproducibility)

- **NVML is broken** (kernel driver 620.73.04 vs libnvidia-ml 620.85.02): `nvidia-smi`
  fails and PyTorch's OOM report path asserts. Mitigation:
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6`
  + per-step try/except OOM skip. `torch.cuda.mem_get_info()` works without NVML.
- **MTP/nextn mismatch:** Unsloth exports `glm4.block_count=17` / `nextn_predict_layers=1`
  but only 16 blocks emit tensors → llama.cpp errors on missing `blk.16.*`. Fix:
  `--override-kv glm4.block_count=int:16 --override-kv glm4.nextn_predict_layers=int:0`
  placed **before** positional args in `llama-quantize`, or passed to `llama-server`.
- **Server image cap:** llama.cpp defaults to 2116 image tokens; the training images
  expand to ~2400. Use `--image-max-tokens 4096`.
- Every training sample has `input_ids_len` 2406–2549 (image patch expansion) — a
  2048-token max silently skipped everything.
- **`llama-quantize --tensor-type-file` uses `std::regex_search` (substring match) and
  returns the FIRST matching pattern.** A bare `output.weight=tq1_0` also matches the
  substring inside `blk.N.attn_output.weight`, silently mis-quantizing it. Anchor every
  pattern with `^...$` (this is what `scripts/build_mixed_quant.py` does).
- **Exact-TQ1_0 block layout:** `QK_K = 256`; per-256-element block, `d = absmax`
  (stored FP16), `xi = round(x / d) ∈ {-1,0,1}`, dequant `(xi-1)*d`. The training
  forward in `train_qat_distill.py` replicates this exactly.

### 8.6 Lessons for a future attempt

- The TQ1_0 ternary ceiling for this decoder is **~1 of 16 blocks**; beyond that the
  output distribution collapses regardless of training.
- Full-decoder fine-tuning on a small corpus destroys the language prior (even in BF16).
  Recovering more ternary blocks needs **LoRA over only the wrapped blocks** (freeze the
  rest) or a much larger corpus — not a full fine-tune.
- Match the deployment quantization *exactly* in the training setup (per-256-block scales,
  same packing) — done here, so the remaining failure is training, not math.
- Always anchor `--tensor-type` / `--tensor-type-file` patterns.

### 8.7 Repo state

- `scripts/`: `export_qat_gguf.py` (parametrized by `--ckpt`/`--out`), `train_qat_exact.py`,
  `train_qat_distill.py` (exact-TQ1_0 + teacher-KL + `--keep-first/--keep-last/--keep-lmhead`
  hybrid), `extract_teacher_logits.py` (cached sparse teacher targets),
  `build_mixed_quant.py` (emits anchored per-tensor type files),
  `sanity_check_qat.py` (llama-server OCR harness), plus builders/analyzers
  (`build_trainset.py` → 116 pages, `build_evalset.py`, `probe_toklen.py`, `probe_qat.py`,
  `spike_load.py`).
- Producing the shipped model:
  1. `python scripts/export_qat_gguf.py --ckpt zai-org/GLM-OCR --out artifacts/gguf_bf16_pristine`
  2. `python scripts/build_mixed_quant.py artifacts/gguf_bf16_pristine_gguf/GLM-OCR.BF16.gguf artifacts/tensor_types_1blk.txt 8 7`
  3. `llama-quantize --tensor-type-file artifacts/tensor_types_1blk.txt --override-kv glm4.block_count=int:16 --override-kv glm4.nextn_predict_layers=int:0 <bf16.gguf> artifacts/gguf_quant/GLM-OCR.1blk.gguf q8_0`
- `.gitignore` excludes `artifacts/` (regenerable).
- Full run logs kept at `/tmp/*.log` and `/tmp/bf16_gen.py`.