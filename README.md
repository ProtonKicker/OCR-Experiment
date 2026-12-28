# OCR-Experiment — GLM-OCR Quantization & Compression Ablations

An experiment log + reproducible toolchain for aggressive compression of
[`zai-org/GLM-OCR`](https://github.com/zai-org/GLM-OCR) (Z.ai, Apache-2.0) — a
0.9B multimodal OCR model (CogViT vision encoder + GLM-0.5B text decoder).

Everything here is inference-only: we measure how far the model can be squeezed
by quantization, what breaks, and what the practical sweet spot is.

> Shipped models: **[ProtonKicker/glm-ocr-gguf-quantizations](https://huggingface.co/ProtonKicker/glm-ocr-gguf-quantizations)**
> on Hugging Face (GGUF, ready for llama.cpp / Ollama).

---

## TL;DR — findings

| Variant | Decoder size | Total (decoder + mmproj) | Verdict |
|---|---:|---:|---|
| **`q3_k_s` + `q5_k_m` vis** | 313 MB | **640 MB** | 🏆 **new winner** — ~3.4× smaller, 26% < q4_k_m build (end-to-end QA'd) |
| **`q4_k_m`** | 405 MB | 863 MB | previous winner — no measurable OCR regression |
| `q8_0` (q8full) | 718 MB | 1.15 GiB | lossless vs BF16 in evals, but larger than q4_k_m |
| `1blk_tq1` (ternary) | 658 MB | 1.12 GiB | the "for fun" ternary build — ~10% real accuracy cost |
| full ternary (TQ1_0) | 219 MB | — | **collapses** — decoder tolerates ≤ ~1 quantized block |
| `iq1_s` / `iq2_xxs` | 191 / 215 MB | — | **collapse** (sub-2.3 bpw wall) |

- **New (2026-12-27) compression sweeps — both halves now quantified:**
  - **Vision mmproj is free to compress**: q5_k_m (327 MiB, down from q8_0's
    462 MiB) actually *edges out* q8_0 on FUNSD (0.644 vs 0.629); only a bare
    q4_0 layout hurts (−0.039).
  - **Decoder floor is ~3.4 bpw**: q3_k_s (313 MiB) ties BF16 on FUNSD (0.638
    vs 0.637) with the best synthetic avg of the sweep (0.700). Everything
    below 2.3 bpw collapses (iq1_s/iq2_xxs = residual-stream compounding).
  - **Recommended combo ≈ 640 MB total** (q3_k_s + q5_k_m) — 3.4× smaller than
    BF16, 26% smaller than the shipped q4_k_m build. End-to-end QA (125 samples):
    FUNSD char_acc 0.621 / OCRBench 0.887 (61/80) — within noise of q4_k_m, KIE
    leans on quality. See §12 of the plan.
- **Q4_K_M (4-bit decoder + 8-bit vision) was the prior practical build**: 863 MB
  total, near-lossless on authentic OCR (OCRBench mean 0.909 vs 0.907 BF16; FUNSD
  char_acc 0.629 vs 0.637). See `glm-ocr-quantization-plan.md` §10 for the matrix.
- **Ternary past one block is unreachable** by PTQ, LoRA recovery, or block-local
  QAT on this pretrained dense model: per-block error compounds in the residual
  stream, and full fine-tunes on small corpora destroy the 151k-token language prior.
- **Looped-transformer ablation (negative result)**: weight-tying decoder blocks
  (Universal-Transformer style) collapses every layout on synthetic *and* authentic
  benchmarks — this model's depth computation is serial and not iterable. See
  `glm-ocr-quantization-plan.md` §11 and the HF model card.

---

## Repo layout

```
scripts/                         # everything reproducible
  export_bf16_gguf.py            # pristine BF16 -> GGUF
  build_mixed_quant.py           # per-tensor quant-type file (anchored ^...$ patterns)
  run_eval.py                    # harness: synthetic 10-page ground-truth eval (char_acc)
  run_bench.py                   # harness: OCRBench / FUNSD / SROIE
  build_bench_ocrbench.py        # build OCRBench subset (80 img, 8 tasks)
  build_bench_docs.py            # build FUNSD(21) + SROIE(24) scan set
  aggregate_bench_docs.py        # aggregate docs bench
  tie_gguf_blocks.py             # [loop experiment] weight-tie blocks in a GGUF
  summarize_loop_evals.py        # [loop experiment] eval aggregation
  summarize_compression.py       # [sweep] aggregate vision/decoder sweep evals
  render_compression_sweep.py    # [sweep] two-panel grouped bar chart (sweep.svg)
  train_qat_{exact,distill,lora}.py   # QAT recovery attempts (all failed -> documented)
  ...                            # probes, builders, chart renderers
benchmarks/
  ocrbench_80_summary.json       # OCRBench results, all variants
  funsd_sroie_45_summary.json    # FUNSD + SROIE results, all variants
  benchmark_comparison.svg       # light-theme eval chart (HF model card)
  compression_sweep.svg          # [2026-12-27] vision + decoder low-bit sweep chart
  compression_sweep_summary.json # [2026-12-27] full sweep matrix
  vision_sweep_summary.json      # [2026-12-27] vision mmproj sweep detail
glm-ocr-quantization-plan.md     # the full worklog: setup, results, lessons learned
```

GGUF models and eval artifacts live in `artifacts/` (gitignored, regenerable via
`scripts/`).

---

## Key results

### OCRBench subset (80 images, 8 OCR tasks)

| Task | BF16 | q8full | q4_k_m | 1blk_tq1 |
|---|---:|---:|---:|---:|
| Regular / Irregular / Digit / Non-Semantic | 1.000 | 1.000 | 1.000 | 1.000 |
| Artistic Text Recognition | 0.989 | 0.989 | 0.989 | 0.989 |
| Handwriting Recognition | 0.955 | 0.955 | 0.955 | 0.930 |
| Handwritten Math (LaTeX) | 0.563 | 0.563 | 0.561 | 0.468 |
| **Key Info Extraction** | 0.748 | 0.748 | **0.769** | **0.232** |
| **Mean char_acc** | **0.907** | **0.907** | **0.909** | **0.827** |

### FUNSD (21 scanned forms) + SROIE (24 receipts) — real scans

| Dataset | Metric | BF16 | q8full | q4_k_m | 1blk_tq1 |
|---|---|---:|---:|---:|---:|
| FUNSD | char_acc | 0.637 | 0.637 | 0.629 | 0.539 |
| FUNSD | word_recall | 0.851 | 0.847 | **0.862** | 0.802 |
| SROIE | char_acc | 0.146 | 0.146 | 0.146 | 0.154 |
| SROIE | word_recall | 0.981 | 0.981 | 0.981 | 0.892 |

Takeaways:

- `q8_0` is transparent (byte-identical scores to BF16).
- `q4_k_m` matches or edges out BF16 (its KIE is *better* than BF16: 0.769 vs 0.748).
- `1blk_tq1`'s ternary block is the weak link — perfect on word-spotting, collapses
  on structured/long-generation tasks.

---

## Looped-transformer experiment ("can you make OCR think?")

Hypothesis: running the same blocks repeatedly (weight tying / Recurrent Depth)
might add test-time refinement — maybe even improve structured extraction.

**Method:** tie blocks at the GGUF tensor level (`tie_gguf_blocks.py`), tying on
the BF16 decoder then re-quantizing to Q4_K_M so the per-position quant-type
spread matches the production build.

**Result:** every layout collapses — head/mid/tail single-block loops (0.066–0.097
vs 0.647 control) and 2×/4× macro loops (0.11), with the attention-only tie the
worst (0.031). Authentic benchmarks confirm: tail-loop OCRBench 0.004 (exact 0),
FUNSD 0.133; attn-loop 0.001. This model's depth is serial, not iterable.

Full details: `glm-ocr-quantization-plan.md` §11 + the HF model card's
"Looped-Transformer Experiment" section (with data files).

---

## Reproducing

Environment used: RTX 5060 laptop (8 GB VRAM, Ultra 9 285H, 32 GB RAM); Unsloth
studio build, llama.cpp (`llama-quantize`, `llama-server`), torchao, bitsandbytes.

Notable environment quirks (log in `glm-ocr-quantization-plan.md` §8.5):

```bash
# NVML is broken on this box -> allocator flags + per-step OOM skip
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6

# MTP/nextn mismatch: GLM-OCR exports 17 blocks but only 16 emit tensors
llama-quantize --override-kv glm4.block_count=int:16 \
               --override-kv glm4.nextn_predict_layers=int:0 <in> <out> q4_k_m

# --tensor-type-file uses substring regex: ALWAYS anchor patterns with ^...$
python scripts/build_mixed_quant.py ...
```

Produce the shipped q4_k_m from a pristine BF16 export:

```bash
python scripts/export_bf16_gguf.py --ckpt zai-org/GLM-OCR --out artifacts/gguf_bf16_pristine
llama-quantize --override-kv glm4.block_count=int:16 \
               --override-kv glm4.nextn_predict_layers=int:0 \
               artifacts/gguf_bf16_pristine/GLM-OCR.BF16.gguf \
               artifacts/gguf_quant/GLM-OCR.Q4_K_M.nomtp.gguf q4_k_m
```

---

## Acknowledgements & license

- **Original model** — [GLM-OCR](https://github.com/zai-org/GLM-OCR) by
  [Z.ai (zai-org)](https://github.com/zai-org), Apache-2.0.
  Model weights: [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) on
  Hugging Face.
  - Referenced in the plan as: *"GLM-OCR: Accurate × Fast × Comprehensive"* —
    CogViT visual encoder + GLM-0.5B decoder with Multi-Token Prediction.
- **Runtime** — [llama.cpp](https://github.com/ggml-org/llama.cpp) (GGUF format,
  `llama-quantize` / `llama-server`), [Unsloth](https://github.com/unslothai/unsloth)
  (HF export toolchain), [torchao](https://github.com/pytorch/ao) & [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) (training-time quant prototypes).
- **Benchmarks** — [OCRBench](https://huggingface.co/datasets/echo840/OCRBench)
  (`echo840/OCRBench`), [FUNSD](https://huggingface.co/datasets/nielsr/funsd)
  (`nielsr/funsd`), [SROIE](https://huggingface.co/datasets/rajistics/sroie)
  (`rajistics/sroie`).

This repository is an independent research/experimentation log over the
Apache-2.0 upstream model and follows the same license.