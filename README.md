# OCR-Experiment

Inference-only compression experiments for
[`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR), focused on finding
the smallest `llama.cpp` GGUF pairings that still behave well on real OCR
documents.

If you just want the files, use the Hugging Face repo:
[ProtonKicker/glm-ocr-gguf-quantizations](https://huggingface.co/ProtonKicker/glm-ocr-gguf-quantizations)

## Start here

These are the two pairings a new user should care about:

| Goal | Decoder | Vision | Total size | Why |
|---|---|---|---:|---|
| Safest default | `Q4_K_M` | `q5_k_m` mmproj | ~728 MiB | Best balance of quality and size |
| Smaller option | `Q3_K_S` | `q5_k_m` mmproj | ~640 MiB | Smaller, but weaker on OCRBench and KIE |
| Reference | `q8full` | `q8_0` mmproj | ~1.15 GiB | Near-lossless baseline |

The main newcomer takeaway is simple:

- `q5_k_m` is the best practical vision file.
- `Q4_K_M` is still the safest decoder.
- `Q3_K_S` is the smallest decoder that still looks broadly healthy.
- Below about 2.3 bpw, decoder quality collapses.

## What this repo contains

- `scripts/`: export, quantization, evaluation, and chart-generation scripts.
- `benchmarks/`: summarized benchmark JSON files and the SVG charts used on the
  Hugging Face page.
- [glm-ocr-quantization-plan.md](file:///home/tovi/Documents/GitHub/OCR-Experiment/glm-ocr-quantization-plan.md):
  the full worklog, including false starts, negative results, and environment notes.

The GGUF builds themselves are published on Hugging Face rather than committed
to this repository.

## Main results

### Vision sweep

The vision encoder was much easier to compress than expected:

- `q8_0` mmproj: 462 MiB, FUNSD char_acc `0.629`
- `q5_k_m` mmproj: 327 MiB, FUNSD char_acc `0.644`
- `q4_0` mmproj: 259 MiB, FUNSD char_acc `0.590`

That is why `q5_k_m` is now the default vision recommendation.

### Decoder sweep

The decoder had a clear floor:

- `Q4_K_M` (401 MiB): OCRBench `0.909`, FUNSD `0.629`
- `Q3_K_S` (313 MiB): OCRBench `0.873`, FUNSD `0.638`
- `IQ3_M` (325 MiB): OCRBench `0.876`, FUNSD `0.628`
- `IQ2_XS` (229 MiB): OCRBench `0.784`, FUNSD `0.453`
- `IQ2_XXS` / `IQ1_S`: collapsed

In practice, this means `Q4_K_M` is the quality-first pick, while `Q3_K_S` is
the interesting small-model frontier if you can tolerate some regression.

## Charts

![Benchmark snapshot](benchmarks/benchmark_comparison.svg)

![Compression sweep](benchmarks/compression_sweep.svg)

The raw summaries behind those charts are:

- [OCRBench summary](file:///home/tovi/Documents/GitHub/OCR-Experiment/benchmarks/ocrbench_80_summary.json)
- [FUNSD + SROIE summary](file:///home/tovi/Documents/GitHub/OCR-Experiment/benchmarks/funsd_sroie_45_summary.json)
- [Compression sweep summary](file:///home/tovi/Documents/GitHub/OCR-Experiment/benchmarks/compression_sweep_summary.json)

## Reproducing

The typical flow is:

1. Export a pristine BF16 GGUF from `zai-org/GLM-OCR`.
2. Quantize the decoder or mmproj with `llama-quantize`.
3. Run `scripts/run_eval.py` and `scripts/run_bench.py`.
4. Aggregate results and render the charts.

Two important quirks from this project:

```bash
# GLM-OCR exports 17 blocks, but only 16 emit tensors in this workflow
llama-quantize --override-kv glm4.block_count=int:16 \
               --override-kv glm4.nextn_predict_layers=int:0 <in> <out> q4_k_m

# tensor-type regexes must be anchored or similarly named tensors get caught
python scripts/build_mixed_quant.py ...
```

The detailed commands, environment notes, and experiment history are kept in
[glm-ocr-quantization-plan.md](file:///home/tovi/Documents/GitHub/OCR-Experiment/glm-ocr-quantization-plan.md).

## Negative results worth knowing

- Full ternary and sub-2.3 bpw decoder variants collapse.
- Recovery attempts with LoRA and small-corpus QAT did not fix that.
- Weight-tied "looped transformer" variants also collapsed on authentic OCR.

Those failures are still documented because they help explain where the model's
real compression wall is.

## Acknowledgements

- Upstream model: [Z.ai GLM-OCR](https://github.com/zai-org/GLM-OCR)
- Runtime: [llama.cpp](https://github.com/ggml-org/llama.cpp)
- Benchmarks: [OCRBench](https://huggingface.co/datasets/echo840/OCRBench),
  [FUNSD](https://huggingface.co/datasets/nielsr/funsd),
  [SROIE](https://huggingface.co/datasets/rajistics/sroie)

This repository is an independent experiment log over the upstream Apache-2.0
model and follows the same license.
