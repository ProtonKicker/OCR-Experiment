"""Phase 2b: Export the QAT fine-tuned GLM-OCR to full-precision GGUF via Unsloth.

Loads the local fine-tuned checkpoint (artifacts/qat_bf16), then emits
  <name>.gguf       (text decoder, BF16)   and
  <name>-mmproj.gguf (vision encoder + projector, BF16)
so the text decoder can be re-quantized to TQ1_0 ternary afterwards.

Usage:  python scripts/export_qat_gguf.py [--ckpt zai-org/GLM-OCR] [--out artifacts/gguf_bf16_pristine]
"""
import os, time, traceback, argparse

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
AP = argparse.ArgumentParser()
AP.add_argument("--ckpt", type=str, default=os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts", "qat_bf16")))
AP.add_argument("--out", type=str, default=os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "artifacts", "gguf_bf16_qat")))
args = AP.parse_args()
CKPT = args.ckpt
OUT = args.out

try:
    from unsloth import FastVisionModel
    model, tokenizer = FastVisionModel.from_pretrained(
        CKPT, load_in_4bit=False, load_in_8bit=False,  # keep BF16 for GGUF
    )
    model.eval()

    save_fn = None
    for name in ["save_pretrained_gguf", "unsloth_save_pretrained_gguf"]:
        if hasattr(model, name):
            save_fn = getattr(model, name)
            print("using", name)
            break
    if save_fn is None:
        raise RuntimeError("no gguf save method on model")

    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = save_fn(
        save_directory=OUT,
        quantization_method="bf16",   # full precision first pass
        tokenizer=tokenizer,          # Glm46VProcessor (has .tokenizer)
    )
    print("export done in", round(time.time() - t0, 1), "s")
    print("result keys:", list(res.keys()) if isinstance(res, dict) else type(res))

    files = sorted(os.listdir(OUT))
    for f in files:
        p = os.path.join(OUT, f)
        print(f"  {f:60s} {os.path.getsize(p)/1e6:8.1f} MB")
except Exception:
    traceback.print_exc()
    raise