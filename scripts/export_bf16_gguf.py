"""Phase 2a: Export GLM-OCR to full-precision GGUF via Unsloth.

A VLM export yields:  <name>.gguf  (text decoder)   and
                      <name>-mmproj.gguf  (vision encoder + projector),
which lets us quantize the two halves to different precisions.

Usage:  python scripts/export_bf16_gguf.py
"""
import os, time, traceback

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
MODEL = "zai-org/GLM-OCR"
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts", "gguf_bf16"))

try:
    from unsloth import FastVisionModel
    model, tokenizer = FastVisionModel.from_pretrained(
        MODEL, load_in_4bit=False, load_in_8bit=False,  # keep BF16 for GGUF
    )
    model.eval()

    # Find the instance-level save-to-gguf entry point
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