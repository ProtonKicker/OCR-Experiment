---
license: apache-2.0
base_model: zai-org/GLM-OCR
pipeline_tag: image-text-to-text
library_name: llama.cpp
---

# GLM-OCR GGUF for llama.cpp

Quantized GGUF builds of `zai-org/GLM-OCR` for `llama.cpp`, plus the benchmark
artifacts behind the main compression sweep.

Companion pages:

- GitHub source repo: [ProtonKicker/glm-ocr-gguf-quantizations](https://github.com/ProtonKicker/glm-ocr-gguf-quantizations)
- Hugging Face model repo: [ProtonKicker/glm-ocr-gguf-quantizations](https://huggingface.co/ProtonKicker/glm-ocr-gguf-quantizations)

If you are new here, start with one of these two pairings:

| Use case | Decoder | Vision | Total size | Notes |
|---|---|---|---:|---|
| Safest default | `GLM-OCR.Q4_K_M.nomtp.gguf` | `mmproj/GLM-OCR.mmproj.q5_k_m.gguf` | ~728 MiB | Best balance of size and quality |
| Smaller option | `decoder/GLM-OCR.Q3_K_S.gguf` | `mmproj/GLM-OCR.mmproj.q5_k_m.gguf` | ~640 MiB | Smaller, but weaker on OCRBench and structured extraction |
| Reference | `GLM-OCR.q8full.gguf` | `GLM-OCR.q8_0-mmproj.gguf` | ~1.15 GiB | Near-lossless baseline |

## What to use

### Recommended

- `GLM-OCR.Q4_K_M.nomtp.gguf`
- `mmproj/GLM-OCR.mmproj.q5_k_m.gguf`

This is the best default if you want a model that is still strong on real OCR
documents without carrying the larger q8 vision file.

### If you want the smallest still-usable build

- `decoder/GLM-OCR.Q3_K_S.gguf`
- `mmproj/GLM-OCR.mmproj.q5_k_m.gguf`

This is the main "compression frontier" result from the sweep. It stays usable,
but it is not the safest quality-first recommendation.

### Research only

- `GLM-OCR.1blk.gguf`
- `decoder/GLM-OCR.Q2_K.gguf`
- `decoder/GLM-OCR.IQ3_XXS.gguf`
- `decoder/GLM-OCR.IQ2_XS.gguf`
- `decoder/GLM-OCR.IQ2_XS_LMHEAD8.gguf`

### Do not use

- `decoder/GLM-OCR.IQ1_S.gguf`
- `decoder/GLM-OCR.IQ2_XXS.gguf`

These collapsed in evaluation and are published only for reproducibility.

## Quick start

```bash
llama-server \
  -m GLM-OCR.Q4_K_M.nomtp.gguf \
  --mmproj mmproj/GLM-OCR.mmproj.q5_k_m.gguf \
  --override-kv glm4.block_count=int:16,glm4.nextn_predict_layers=int:0 \
  --image-max-tokens 4096 \
  -ngl 99 -fa 1
```

If you prefer the reference pairing, swap in `GLM-OCR.q8full.gguf` and
`GLM-OCR.q8_0-mmproj.gguf`.

## Benchmark summary

- Vision quantization is mostly free: `q5_k_m` mmproj was the best practical
  vision file in the sweep.
- `Q4_K_M` remains the safest decoder choice.
- `Q3_K_S` is the smallest decoder that still looks broadly healthy.
- Below about 2.3 bpw, decoder quality collapses.

![Benchmark snapshot](benchmark_comparison.svg)

![Compression sweep](compression_sweep.svg)

## Notes

- The base model is [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR).
- License follows the upstream Apache-2.0 model license.
- Full experiment history, scripts, and detailed tables live in the companion
  GitHub repo: [ProtonKicker/glm-ocr-gguf-quantizations](https://github.com/ProtonKicker/glm-ocr-gguf-quantizations)
