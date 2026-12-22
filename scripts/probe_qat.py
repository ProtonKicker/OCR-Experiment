"""Probe: verify GLM-OCR module layout, chat template, and that torchao
BitNet QAT wrapper works with a forward/backward pass on the text decoder.

Not a training run - just concrete ingredients for scripts/train_qat_recovery.py.
"""
import os, sys, time, traceback
import torch

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
MODEL = "zai-org/GLM-OCR"
torch.manual_seed(0)

from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import numpy as np

# Tiny synthetic image
im = Image.new("RGB", (336, 336), (255, 255, 255))
d = None
try:
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    d.text((20, 20), "Hello world 123", fill=(0, 0, 0))
except Exception:
    pass
im.save("/tmp/probe_page.png")

model = AutoModelForImageTextToText.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
)
processor = AutoProcessor.from_pretrained(MODEL)

print("== module layout (text decoder submodule names) ==")
for name, mod in model.named_children():
    if hasattr(mod, "parameters"):
        n = sum(p.numel() for p in mod.parameters())
        if n > 1e6:
            print(f"  child {name}: {n/1e9:.3f} B")

print("== locating text decoder linears ==")
print("model.model children:", [c[0] for c in model.model.named_children()])
lang = model.model.language_model
print("language_model children (top):", [c[0] for c in lang.named_children()][:12], "...")
print("visual children (top):", [c[0] for c in model.model.visual.named_children()][:6], "...")
nlin = sum(1 for n, m in model.model.language_model.named_modules() if isinstance(m, torch.nn.Linear))
print("linear modules in language_model:", nlin)

print("== template check ==")
msgs = [
    {"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "Extract all text from this image."},
    ]},
]
try:
    t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print("applied template:\n", t[:500])
except Exception as e:
    print("template FAILED:", type(e).__name__, str(e)[:300])

print("== processor inputs check ==")
try:
    text = t
    inputs = processor(
        text=[text],
        images=[im],
        return_tensors="pt",
    )
    print("inputs keys:", {k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__) for k, v in inputs.items()})
except Exception as e:
    print("processor FAILED:", type(e).__name__, str(e)[:400])
    # try with vision_infos
    try:
        vision_infos = [{"type": "image", "image": im}]
        inputs = processor(text=[text], images=[im], vision_infos=vision_infos, return_tensors="pt")
        print("inputs keys (with vision_infos):", list(inputs.keys()))
    except Exception as e2:
        print("processor w/ vision_infos FAILED:", type(e2).__name__, str(e2)[:400])

# Try bitnet swap on text decoder
print("== torchao BitNet QAT swap test ==")
try:
    from torchao.prototype.quantized_training.bitnet import BitNetTrainingConfig
    from torchao.quantization import quantize_

    def bitnet_filter(m, fqn):
        # text decoder = model.model.language_model (exclude MTP/nextn layers and visual)
        return isinstance(m, torch.nn.Linear) and "language_model" in fqn and "nextn" not in fqn

    n0 = sum(p.numel() for p in model.parameters())
    quantize_(model, BitNetTrainingConfig(), filter_fn=bitnet_filter)
    wrapped = sum(1 for n, m in model.named_modules()
                  if isinstance(m, torch.nn.Linear)
                  and type(m.weight.data).__name__ == "BitNetTrainingLinearWeight")
    print("wrapped linears:", wrapped)
    print("params before:", n0, "after:", sum(p.numel() for p in model.parameters()), "delta:", sum(p.numel() for p in model.parameters())-n0)

    # forward/backward smoke test on one wrapped linear
    lin = next(m for n, m in model.named_modules()
              if isinstance(m, torch.nn.Linear)
              and type(m.weight.data).__name__ == "BitNetTrainingLinearWeight")
    lin = lin.to("cuda")
    x = torch.randn(2, int(lin.in_features), device="cuda", dtype=torch.bfloat16)
    y = lin(x)
    print("bitnet linear fwd ok:", tuple(y.shape), y.dtype)
    loss = y.float().abs().mean()
    loss.backward()
    g = lin.weight.grad
    print("bitnet linear grad ok:", None if g is None else tuple(g.shape))
except Exception as e:
    print("BitNet swap FAILED:", type(e).__name__)
    traceback.print_exc(limit=2)

# memory report
if torch.cuda.is_available():
    alloc = torch.cuda.memory_allocated()/1e9
    total = torch.cuda.get_device_properties(0).total_memory/1e9
    print(f"VRAM: {alloc:.2f}/{total:.2f} GB")