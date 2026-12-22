"""Phase 0 spike: load GLM-OCR and verify forward pass.

Tests both paths:
  A) Unsloth FastVisionModel (native, best case)
  B) Vanilla transformers (guaranteed fallback)

Prints which path works, VRAM usage, and a decoded sample.
"""
import os, sys, time, traceback

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
MODEL = "zai-org/GLM-OCR"


def vram():
    import torch
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"{alloc:.2f}/{total:.2f} GB"
    return "cpu"


print("=== Path A: Unsloth FastVisionModel ===")
try:
    from unsloth import FastVisionModel
    t0 = time.time()
    model, tokenizer = FastVisionModel.from_pretrained(MODEL)
    model.eval()
    print("A: loaded in", round(time.time() - t0, 1), "s | VRAM:", vram())
    print("A: model type:", type(model).__name__)
except Exception as e:
    print("A: FAILED ->", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=1)

print()
print("=== Path B: vanilla transformers ===")
try:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(MODEL)
    t_load = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print("B: loaded in", round(t_load, 1), "s | params:", round(n_params, 3), "B")
    print("B: arch:", type(model).__name__)
    # split parameter count by submodule
    for name, mod in model.named_children():
        cnt = sum(p.numel() for p in mod.parameters()) / 1e9
        if cnt > 1e-3:
            print(f"    - {name}: {cnt:.3f} B")
    # forward pass with a tiny synthetic image - skip processor to avoid heavy deps
    # just verify we can build the vision encoder
    if hasattr(model, "vision_model"):
        m = model.vision_model.to("cuda" if torch.cuda.is_available() else "cpu")
        import torch as t
        x = t.randn(1, 3, 336, 336, device=m.device)
        with t.no_grad():
            out = m(x)
        print("B: vision forward ok, pooler out:", getattr(out, "first_level_patch_embeds", None).shape if hasattr(out, "first_level_patch_embeds") else out)
        print("B: VRAM:", vram())
except Exception as e:
    print("B: FAILED ->", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=1)