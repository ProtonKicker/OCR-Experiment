"""TQ1_0-exact QAT recovery fine-tune for GLM-OCR's text decoder.

Attempt #2: train the decoder with the rounding math that **exactly matches**
llama.cpp's TQ1_0 quantization, so the training-time forward is what the
served model sees at inference:

  - per-256-element-block scale:  d = absmax(block)   (stored FP16)
  - weights rounded half-away-from-zero to {-1,0,1}
  - forward weight = q * fp16(d)
  - straight-through gradient (BitNet-style)

The vision encoder stays frozen in BF16 (deployed as the existing q8_0 mmproj).
Weights are unwrapped and saved as a plain BF16 HF checkpoint for re-export +
re-quantization to TQ1_0.

Gentler recipe than attempt #1 (which collapsed the decoder): 1 epoch,
lr 6e-5 (5x lower), no sample repetition.

Usage:
  python scripts/train_qat_exact.py [--smoke] [--epochs 1] [--lr 6e-5] [--out artifacts/qat_bf16]
"""
import argparse
import gc
import glob
import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
# --- GPU memory safety ------------------------------------------------
# This laptop's NVML is broken (driver 620.73.04 vs lib 620.85.02). When the CUDA
# caching allocator hits a failed cudaMalloc it tries to report "which other
# processes use the GPU" via NVML -- which fatally asserts in this environment.
# expandable_segments avoids treating the GPU as one contiguous blob (far fewer
# giant cudaMalloc calls), and garbage_collection_threshold proactively releases
# cached blocks, so we rarely trip the failure path. The training loop below also
# wraps forward+backward+step so any residual OOM skips the sample gracefully.
# NOTE: must be set before torch imports / initializes CUDA.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.6"
MODEL = "zai-org/GLM-OCR"


# --------------------------------------------------------------------------
# Exact TQ1_0 replica (ggml/src/ggml-quants.c: quantize_row_tq1_0_ref /
# dequantize_row_tq1_0). Block size QK_K = 256; consecutive groups of 256
# weights along the (input) dimension share one scale.
# --------------------------------------------------------------------------
class TQ1Quant(torch.autograd.Function):
    BLOCK = 256

    @staticmethod
    def forward(ctx, w):
        # w: [..., K]. Quantize along the last dim in blocks of 256.
        wf = w.float()
        k = wf.shape[-1]
        pad = (-k) % TQ1Quant.BLOCK
        if pad:
            wf = F.pad(wf, (0, pad))
        w3 = wf.view(*wf.shape[:-1], -1, TQ1Quant.BLOCK)

        d = w3.abs().amax(dim=-1, keepdim=True)      # fp32 absmax per block
        d16 = d.half().float()                        # stored FP16 like llama.cpp
        id_ = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))  # 1/d like C

        # lroundf(x*id): round half away from zero
        q = torch.sign(w3) * torch.floor(w3.abs() * id_ + 0.5)
        q = q.clamp(-1.0, 1.0)

        wq = q * d16                                  # dequant: q * fp16(d)
        if pad:
            wq = wq.reshape(*w3.shape[:-2], -1)[..., :k]
        else:
            wq = wq.reshape(*w3.shape[:-2], -1)
        return wq.to(w.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad  # straight-through estimator


class TQ1Linear(torch.nn.Module):
    """nn.Linear stand-in whose weight is quantized exactly like TQ1_0 each forward."""

    def __init__(self, linear: torch.nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight   # same Parameter object (trainable)
        self.bias = linear.bias

    def forward(self, x):
        wq = TQ1Quant.apply(self.weight)
        return F.linear(x, wq, self.bias)


def set_module(root, fqn, new):
    parts = fqn.split(".")
    m = root
    for p in parts[:-1]:
        m = m._modules[p]
    m._modules[parts[-1]] = new


def wrap_decoder_linears(root):
    """Replace decoder/lm_head nn.Linear with TQ1Linear (keeps state_dict keys)."""
    n = 0
    for fqn, m in list(root.named_modules()):
        if not isinstance(m, torch.nn.Linear):
            continue
        if "nextn" in fqn or "visual" in fqn:
            continue
        if "language_model" in fqn or fqn == "lm_head":
            set_module(root, fqn, TQ1Linear(m))
            n += 1
    return n


def unwrap_linears(root):
    """Copy trained weights back into plain nn.Linear before saving."""
    for fqn, m in list(root.named_modules()):
        if isinstance(m, TQ1Linear):
            lin = torch.nn.Linear(m.in_features, m.out_features, bias=m.bias is not None)
            with torch.no_grad():
                lin.weight.copy_(m.weight.detach())
                if m.bias is not None:
                    lin.bias.copy_(m.bias.detach())
            set_module(root, fqn, lin)


def fmt_vram():
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"{alloc:.2f}/{total:.2f} GB"
    return "CPU"


def build_dataset(dir_path):
    from PIL import Image
    samples = []
    for png in sorted(glob.glob(os.path.join(dir_path, "*.png"))):
        label_path = png[:-4] + ".txt"
        if not os.path.exists(label_path):
            continue
        with open(label_path, encoding="utf-8") as fh:
            label = fh.read().strip()
        samples.append((Image.open(png).convert("RGB"), label))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="run few steps then exit")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--out", type=str, default="artifacts/qat_bf16")
    ap.add_argument("--max-len", type=int, default=4096,
                    help="max input_ids length; skip longer samples (image expansion adds ~2400 tokens)")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| VRAM before model:", fmt_vram())

    print("loading pristine model (BF16)...")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL)
    model.train()
    print("model loaded | VRAM:", fmt_vram())

    # ---- freeze everything, then wrap the text decoder + lm_head linears ----
    for p in model.parameters():
        p.requires_grad_(False)

    n_wrapped = wrap_decoder_linears(model)
    print("wrapped TQ1_0-exact linears:", n_wrapped)

    trainable = []
    for fqn, m in model.named_modules():
        if isinstance(m, TQ1Linear):
            if m.weight is not None:
                m.weight.requires_grad_(True)
                trainable.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True)
                trainable.append(m.bias)
    n_tr = sum(p.numel() for p in trainable) / 1e9
    print(f"trainable params: {n_tr:.3f} B | VRAM:", fmt_vram())

    # gradient checkpointing if supported, to cut activation memory
    try:
        model.gradient_checkpointing_enable()
        print("gradient checkpointing enabled")
    except Exception as e:
        print("gradient checkpointing not available:", type(e).__name__, str(e)[:120])

    # ---- optimizer (8-bit to stay inside 8 GB VRAM) ----
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
        print("optimizer: bitsandbytes AdamW8bit")
    except Exception as e:
        print("bnb 8bit unavailable, falling back to AdamW:", type(e).__name__, str(e)[:120])
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    # ---- dataset + per-sample preprocess helper ----
    samples = build_dataset("artifacts/train")
    print(f"training samples: {len(samples)}")

    def message_pair(label):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Extract all text from this image."},
                ],
            },
            {"role": "assistant", "content": label},
        ]

    def tokenize_pair(im, label):
        msgs_full = message_pair(label)
        msgs_prompt = msgs_full[:1]
        prompt_str = processor.apply_chat_template(
            msgs_prompt, tokenize=False, add_generation_prompt=True
        )
        full_str = processor.apply_chat_template(msgs_full, tokenize=False)
        full = processor(
            text=[full_str], images=[im],
            padding=False, return_tensors="pt",
        )
        prompt = processor(
            text=[prompt_str], images=[im],
            padding=False, return_tensors="pt",
        )
        input_ids = full["input_ids"][0]
        labels = input_ids.clone()
        plen = prompt["input_ids"].shape[1]
        labels[:plen] = -100
        return {
            "input_ids": full["input_ids"],
            "attention_mask": full["attention_mask"],
            "mm_token_type_ids": full.get("mm_token_type_ids"),
            "pixel_values": full["pixel_values"],
            "image_grid_thw": full["image_grid_thw"],
            "labels": labels.unsqueeze(0),
        }

    # ---- training loop ----
    total_steps = args.epochs * len(samples)
    print(f"epochs={args.epochs} samples={len(samples)} "
          f"grad_accum={args.grad_accum} -> ~{total_steps // args.grad_accum} optimizer steps")

    max_len = args.max_len
    t0 = time.time()
    step = 0
    optim_step = 0
    accum_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        for i, (im, label) in enumerate(samples):
            if step >= total_steps:
                break
            try:
                batch = tokenize_pair(im, label)
            except Exception as e:
                print("tokenize failed at step", step, type(e).__name__, str(e)[:200])
                continue
            batch = {k: v.to(device) for k, v in batch.items() if v is not None}
            if batch["input_ids"].shape[1] > max_len:
                continue
            try:
                torch.cuda.empty_cache()
                out = model(**batch)
                loss = out.loss
                loss = loss / args.grad_accum
                loss.backward()
                loss_val = loss.item() * args.grad_accum
            except torch.cuda.OutOfMemoryError:
                print(f"[OOM] at step {step} - skipping sample; VRAM:", fmt_vram())
                for k in list(batch):
                    del batch[k]
                if "out" in locals():
                    del out
                if "loss" in locals():
                    del loss
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"[step failed] step {step}: {type(e).__name__}: {str(e)[:200]}")
                traceback.print_exc(limit=1)
                for k in list(batch):
                    del batch[k]
                if "out" in locals():
                    del out
                if "loss" in locals():
                    del loss
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue

            accum_loss += loss_val
            step += 1
            del batch, out, loss

            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optim_step += 1
                if optim_step % 5 == 0 or args.smoke:
                    print(
                        f"epoch {epoch+1}/{args.epochs} step {step}/{total_steps} "
                        f"loss {accum_loss/args.grad_accum:.3f} "
                        f"lr {optimizer.param_groups[0]['lr']:.2e} "
                        f"elapsed {time.time()-t0:.0f}s VRAM {fmt_vram()}"
                    )
                accum_loss = 0.0

            if args.smoke and step >= args.grad_accum * 2:
                break
        if args.smoke:
            break
        torch.cuda.empty_cache()

    print("training finished | total micro-steps:", step, "| optimizer steps:", optim_step)

    # ---- unwrap TQ1Linear back to plain nn.Linear ----
    unwrap_linears(model)
    print("unwrapped QAT weights")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    # ---- save BF16 HF checkpoint for re-export ----
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    processor.save_pretrained(out)
    print("saved QAT checkpoint ->", out)
    for f in sorted(os.listdir(out)):
        p = os.path.join(out, f)
        print(f"  {f:50s} {os.path.getsize(p)/1e6:8.1f} MB")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)