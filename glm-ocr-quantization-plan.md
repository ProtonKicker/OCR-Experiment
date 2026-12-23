# GLM-OCR: INT8 Vision Encoder + Ternary Decoder — Experiment Plan

**Status:** COMPLETE — ternary decoder failed QAT recovery; pragmatic Q4_K_M build delivered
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

### 8.1 What was built

All artifacts are in `artifacts/` (gitignored, regenerable via `scripts/`):

| File | Size | Contents |
|---|---|---|
| `gguf_bf16_gguf/GLM-OCR.BF16.gguf` | 1.35 GB | full-precision text decoder (Unsloth export) |
| `gguf_bf16_gguf/GLM-OCR.BF16-mmproj.gguf` | 1.35 GB | full-precision vision + projector |
| `gguf_quant/GLM-OCR.Q4_K_M.nomtp.gguf` | 401 MiB | **shipped** text decoder, Q4_K_M, MTP-stripped |
| `gguf_quant/GLM-OCR.q8_0-mmproj.gguf` | 462 MiB | **shipped** vision + projector, q8_0 |
| `gguf_quant/GLM-OCR.TQ1_0.nomtp.gguf` | 219 MiB | ternary PTQ text decoder (collapsed — QC fail) |
| `gguf_quant/GLM-OCR.QAT.TQ1_0.nomtp.gguf` | 219 MiB | ternary after QAT fine-tune (still collapsed) |

**Shipped model total ≈ 863 MiB** (401 text + 462 vision). That deviates from the planned
150–180 MB — the ternary text decoder was expected to shrink far more than the vision
half, and the ternary path ultimately failed (see below).

### 8.2 Runtime verification (llama.cpp server, 5 eval pages)

- **BF16 control (unquantized):** reads `clean_paragraphs` page perfectly
  ("The quick brown fox jumps over the lazy dog…").
- **Q4_K_M text + q8_0 vision (shipped):** all 5 pages readable — clean paragraphs,
  receipt total math, table row/column names, serial-number columns. Minor character
  flubs only (e.g. "Tarasduah" for tapioca), typical of Q4.
- **TQ1_0 PTQ:** pure token soup ("chmarkchmark…", "琅…") — expected without recovery.
- **TQ1_0 + QAT recovery:** loss trained 6.76 → 1.88 but generation remained degenerate
  soup; the fine-tune itself collapsed (even the _unquantized_ fine-tuned BF16 checkpoint
  loops "attention attention…").

### 8.3 Why the ternary decoder failed (root cause)

1. **Scale mismatch between training and deployment.**
   torchao BitNet QAT quantizes each weight with a single tensor-wide abs-mean scale,
   then rounds to {-1,0,1}. llama.cpp's TQ1_0 stores a *per-32-block* scale. The model
   adapts to one quantization shape and is served with another.
2. **Recovery fine-tune collapsed the decoder.** A 21-image synthetic corpus × 6 epochs
   at lr 3e-4 wrecked the text decoder's learned output distribution even in BF16
   (post-training forward devolves into a fixed token loop). QAT on such a tiny corpus
   without a stronger curriculum is not a viable ternary recovery.
3. Net: TQ1_0 ternary is not usable for GLM-OCR via this toolchain in a single session.

### 8.4 Known environment quirks (recorded for reproducibility)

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

### 8.5 Lessons for a future attempt

- Match the deployment quantization *exactly* in the training setup (per-block scales,
  same packing) or the QAT can't transfer.
- Train on a realistic corpus (hundreds of pages), far longer than 6 epochs of 21 images.
- Consider serving QAT checkpoints through the actual runtime before committing.

### 8.6 Repo state

- `scripts/`: `export_bf16_gguf.py`, `export_qat_gguf.py`, `train_qat_recovery.py`
  (QAT recovery pipeline, hardened against NVML/OOM), `sanity_check_qat.py`
  (llama-server OCR harness), plus builders/analyzers (`build_trainset.py`,
  `build_evalset.py`, `probe_toklen.py`, `probe_qat.py`, `spike_load.py`).
- `.gitignore` excludes `artifacts/` (regenerable).
- Full run logs kept at `/tmp/qat_*.log`.