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

### 8.1 What was built

All artifacts are in `artifacts/` (gitignored, regenerable via `scripts/`):

| File | Size | Contents |
|---|---|---|
| `gguf_bf16_pristine_gguf/GLM-OCR.BF16.gguf` | 1.35 GB | full-precision text decoder (pristine) |
| `gguf_bf16_pristine_gguf/GLM-OCR.BF16-mmproj.gguf` | 884 MB | full-precision vision + projector |
| `gguf_quant/GLM-OCR.1blk.gguf` | **657.6 MiB** | **shipped** decoder: block 8 ternary (TQ1_0), all else q8_0 |
| `gguf_quant/GLM-OCR.q8_0-mmproj.gguf` | 462 MiB | **shipped** vision + projector, q8_0 (INT8) |
| `gguf_quant/GLM-OCR.TQ1_0.nomtp.gguf` | 219 MiB | all-ternary PTQ decoder (collapsed — QC fail) |
| `gguf_quant/GLM-OCR.QAT.TQ1_0.nomtp.gguf` | 219 MiB | all-ternary after QAT (still collapsed) |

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