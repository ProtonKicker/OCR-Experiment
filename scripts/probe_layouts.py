#!/usr/bin/env python3
"""Fast torch screening for ternary variants WITHOUT llama-server.

Wraps arbitrary decoder blocks with the exact TQ1/TQ2 per-256-block matmul
(TQ2_0 shares TQ1_0's math — only packing differs) on a pristine BF16 model
and generates on a small set of pages. Used to triage candidate layouts
before spending 15 min/model on the llama-server ground-truth eval.

Usage:
  python scripts/probe_layouts.py --pages clean_paragraphs receipt \
      --layouts "1blk_tq2:8-9" "ffn_tq2:ffn" "2blk_tq1:8-10"
"""
import argparse
import os
import sys

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.6"

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
import torch.nn.functional as F

MODEL = "zai-org/GLM-OCR"
EVAL = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts", "eval"))
PROMPT = "Read all the text in this image. Output only the transcribed text exactly as written."


class TQ1Quant(torch.autograd.Function):
    BLOCK = 256

    @staticmethod
    def forward(ctx, w):
        wf = w.float()
        k = wf.shape[-1]
        pad = (-k) % TQ1Quant.BLOCK
        if pad:
            wf = F.pad(wf, (0, pad))
        w3 = wf.view(*wf.shape[:-1], -1, TQ1Quant.BLOCK)
        d = w3.abs().amax(dim=-1, keepdim=True)
        d16 = d.half().float()
        id_ = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        q = torch.sign(w3) * torch.floor(w3.abs() * id_ + 0.5)
        q = q.clamp(-1.0, 1.0)
        wq = q * d16
        if pad:
            wq = wq.reshape(*w3.shape[:-2], -1)[..., :k]
        else:
            wq = wq.reshape(*w3.shape[:-2], -1)
        return wq.to(w.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad


class TQ1Linear(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x):
        return F.linear(x, TQ1Quant.apply(self.weight), self.bias)


def set_module(root, fqn, new):
    parts = fqn.split(".")
    m = root
    for p in parts[:-1]:
        m = m._modules[p]
    m._modules[parts[-1]] = new


def apply_layout(model, layout):
    """layout: 'N:blkA-bhkB' (e.g. 'blk8-blk9') or 'ffn' (all ffn_up/ffn_down)."""
    n = 0
    if layout == "ffn":
        for fqn, m in list(model.named_modules()):
            if not isinstance(m, torch.nn.Linear):
                continue
            if "visual" in fqn or "nextn" in fqn:
                continue
            leaf = fqn.split(".")[-1]
            if leaf in ("gate_up_proj", "down_proj"):
                set_module(model, fqn, TQ1Linear(m))
                n += 1
        return n
    # block range: "lo:hi" (hi inclusive)
    if ":" not in layout and "-" in layout:
        layout = layout.replace("-", ":")
    if ":" not in layout:
        raise SystemExit(f"bad layout {layout!r} (use lo:hi or ffn)")
    lo, hi = layout.split(":")
    lo, hi = int(lo), int(hi)
    for fqn, m in list(model.named_modules()):
        if not isinstance(m, torch.nn.Linear):
            continue
        if "visual" in fqn or "nextn" in fqn:
            continue
        parts = fqn.split(".")
        if "layers" not in parts:
            continue
        bi = int(parts[parts.index("layers") + 1])
        if lo <= bi <= hi:
            set_module(model, fqn, TQ1Linear(m))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", nargs="+", default=["clean_paragraphs", "receipt"])
    ap.add_argument("--layouts", nargs="+", required=True,
                    help="e.g. '8-9' (blocks), 'ffn' (mlp only)")
    ap.add_argument("--max-tok", type=int, default=180)
    ap.add_argument("--list-blocks", action="store_true", help="print block->linears map and exit")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
    proc = AutoProcessor.from_pretrained(MODEL)

    if args.list_blocks:
        from collections import defaultdict
        blocks = defaultdict(list)
        for fqn, m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and "visual" not in fqn and "nextn" not in fqn:
                parts = fqn.split(".")
                if "layers" in parts:
                    blocks[int(parts[parts.index("layers") + 1])].append(parts[-1])
        for k in sorted(blocks):
            print(k, sorted(set(blocks[k])))
        return

    pngs = {p: Image.open(f"{EVAL}/{p}.png").convert("RGB") for p in args.pages}
    for layout in args.layouts:
        m = AutoModelForImageTextToText.from_pretrained(
            MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
        n = apply_layout(m, layout)
        print(f"\n===== layout {layout} (wrapped {n} linears) =====", flush=True)
        for page, im in pngs.items():
            msgs = [{"role": "user", "content": [{"type": "image"},
                    {"type": "text", "text": PROMPT}]}]
            prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[prompt], images=[im], return_tensors="pt").to(device)
            with torch.inference_mode():
                out = m.generate(**inp, max_new_tokens=args.max_tok,
                                 temperature=0.0, do_sample=False)
            gen = out[0][inp["input_ids"].shape[1]:]
            text = proc.decode(gen, skip_special_tokens=True)
            print(f"  [{page}] {text[:220].replace(chr(10), ' / ')}", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()