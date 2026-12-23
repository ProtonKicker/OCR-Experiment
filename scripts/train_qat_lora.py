"""LoRA recovery for TQ1_0/TQ2_0-wrapped GLM-OCR decoder blocks.

Earlier full-decoder QAT fine-tunes collapsed the language prior (even the
unquantized BF16 re-export loops) because updating 0.37B weights on a tiny
116-page corpus destroys the pretrained 151k-vocab distribution.

This trainer instead freezes the base weights and learns ONLY low-rank
adapters over the ternary-wrapped blocks:

    w_eff = base         (frozen)
          + alpha * (A @ B)     (trainable LoRA, rank r)

The effective weight is quantized with the exact TQ1_0 (or TQ2_0) matmul
during the forward (straight-through gradient), so at serve time we fuse
alpha*(A@B) into the base, re-export BF16, and mixed-quantize to the SAME
per-block ternary layout the adapters were trained against.

Loss = CE(student, labels) + kl_weight * KL(student || cached teacher probs)
(the pristine-teacher sparse top-8 targets from artifacts/train_teacher/).

Usage:
  python scripts/train_qat_lora.py --wrap 2blk [--epochs 3] [--lr 2e-4]
      [--rank 16] [--alpha 32] [--out artifacts/qat_lora_2blk_bf16]
"""
import argparse
import gc
import glob
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.6"
MODEL = "zai-org/GLM-OCR"
TRAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts", "train"))
TEACHER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts", "train_teacher"))


# --------------------------------------------------------------------------
# Exact TQ1_0 / TQ2_0 replica (ggml/src/ggml-quants.c) — block 256, fp16 scale.
# TQ1_0 and TQ2_0 share the same per-block absmax scale + ternary quantization
# matmul; they differ only in the packing of the ternary codes at store time.
# --------------------------------------------------------------------------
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
        return grad  # straight-through


class LoRATQ1Linear(torch.nn.Module):
    """Frozen base weight + trainable low-rank adapter, quantized exactly like
    llama.cpp TQ1_0/TQ2_0 in the forward."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias
        self.rank = rank
        self.alpha = alpha
        with torch.no_grad():
            self.base = torch.nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
            self._dtype = linear.weight.dtype
        # LoRA matrices: A (out, r), B (r, in). Standard init: A ~ N(0, sigma),
        # B = 0 so the adapter starts as identity.
        dev = linear.weight.device
        sigma = 1.0 / (linear.in_features ** 0.5)
        self.lora_A = torch.nn.Parameter(
            torch.empty(self.out_features, rank, device=dev, dtype=self._dtype))
        self.lora_B = torch.nn.Parameter(
            torch.zeros(rank, self.in_features, device=dev, dtype=self._dtype))
        with torch.no_grad():
            self.lora_A.normal_(mean=0.0, std=sigma)

    def forward(self, x):
        w = self.base + (self.alpha / self.rank) * (self.lora_A @ self.lora_B)
        wq = TQ1Quant.apply(w)
        return F.linear(x, wq, self.bias)

    def fused_weight(self):
        return (self.base + (self.alpha / self.rank) * (self.lora_A @ self.lora_B)).detach().float()


def set_module(root, fqn, new):
    parts = fqn.split(".")
    m = root
    for p in parts[:-1]:
        m = m._modules[p]
    m._modules[parts[-1]] = new


def wrap_decoder_linears_lora(root, num_blocks, block_set, rank, alpha):
    """Wrap decoder blocks in block_set (list of block indices) + optional lm_head.
    `.weight`-owning blocks outside the set stay plain nn.Linear (frozen)."""
    wrap_idx = set(block_set)
    n = 0
    for fqn, m in list(root.named_modules()):
        if not isinstance(m, torch.nn.Linear):
            continue
        if "nextn" in fqn or "visual" in fqn:
            continue
        parts = fqn.split(".")
        block_idx = None
        if "layers" in parts:
            bi = parts.index("layers") + 1
            if bi < len(parts):
                try:
                    block_idx = int(parts[bi])
                except ValueError:
                    block_idx = None
        if block_idx is None or block_idx not in wrap_idx:
            continue
        set_module(root, fqn, LoRATQ1Linear(m, rank, alpha))
        n += 1
    return n


def unwrap_lora(root):
    for fqn, m in list(root.named_modules()):
        if isinstance(m, LoRATQ1Linear):
            lin = torch.nn.Linear(m.in_features, m.out_features, bias=m.bias is not None)
            with torch.no_grad():
                lin.weight.copy_(m.fused_weight())
                if m.bias is not None:
                    lin.bias.copy_(m.bias.detach())
            set_module(root, fqn, lin)


def fmt_vram():
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"{alloc:.2f}/{total:.2f} GB"
    return "CPU"


def build_dataset():
    from PIL import Image
    samples = []
    for png in sorted(glob.glob(os.path.join(TRAIN_DIR, "*.png"))):
        name = os.path.basename(png)[:-4]
        label_path = png[:-4] + ".txt"
        target_path = os.path.join(TEACHER_DIR, name + ".npz")
        if not (os.path.exists(label_path) and os.path.exists(target_path)):
            continue
        with open(label_path, encoding="utf-8") as fh:
            label = fh.read().strip()
        tgt = np.load(target_path)
        samples.append((
            name,
            Image.open(png).convert("RGB"),
            label,
            torch.from_numpy(tgt["rows"].astype(np.int64)),
            torch.from_numpy(tgt["ids"].astype(np.int64)),
            torch.from_numpy(tgt["logp"].astype(np.float32)),
        ))
    return samples


def kl_loss(lg_student, t_rows, t_ids, t_logp):
    B = lg_student.shape[0]
    flat = lg_student.reshape(-1, lg_student.shape[-1])
    pos = t_rows + torch.arange(B, device=lg_student.device) * lg_student.shape[1]
    s_top = flat[pos][:, t_ids]
    s_logp = F.log_softmax(s_top, dim=-1)
    t_p = t_logp.exp()
    kl = (t_p * (t_logp - s_logp)).sum(dim=-1).mean()
    return kl


def parse_blocks(wrap):
    """'1blk'/'2blk'/'3blk' -> block 8 slices; 'ffn' -> None; '12:13' -> range."""
    if wrap == "1blk":
        return list(range(8, 9)), ["8", "7"]
    if wrap == "2blk":
        return list(range(8, 10)), ["8", "6"]
    if wrap == "3blk":
        return list(range(8, 11)), ["8", "5"]
    if wrap == "ffn":
        return None, ["ffn"]
    if ":" in wrap:
        a, b = wrap.split(":")
        return list(range(int(a), int(b) + 1)), None
    raise SystemExit(f"unknown --wrap {wrap!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrap", type=str, default="2blk",
                    help="'1blk'|'2blk'|'3blk'|'ffn'|'12:13' (arbitrary block range)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--out", type=str, default="artifacts/qat_lora_2blk_bf16")
    ap.add_argument("--max-len", type=int, default=4096)
    args = ap.parse_args()

    block_set, _quant_cli = parse_blocks(args.wrap)
    print("wrap:", args.wrap, "blocks:", block_set)

    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| VRAM:", fmt_vram())

    print("loading pristine model (BF16) -> student base...")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True,
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL)
    model.train()
    print("model loaded | VRAM:", fmt_vram())

    for p in model.parameters():
        p.requires_grad_(False)

    num_blocks = model.config.text_config.num_hidden_layers
    n_wrapped = wrap_decoder_linears_lora(model, num_blocks, block_set, args.rank, args.alpha)
    print(f"wrapped LoRA+TQ1 linears: {n_wrapped} | rank={args.rank} alpha={args.alpha}")

    trainable = []
    for fqn, m in model.named_modules():
        if isinstance(m, LoRATQ1Linear):
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)
            trainable += [m.lora_A, m.lora_B]
    n_tr = sum(p.numel() for p in trainable) / 1e6
    print(f"trainable params: {n_tr:.2f} M | VRAM:", fmt_vram())

    try:
        model.gradient_checkpointing_enable()
    except Exception as e:
        print("gc not available:", type(e).__name__, str(e)[:100])

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
        print("optimizer: bitsandbytes AdamW8bit")
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        print("optimizer: torch AdamW")

    samples = build_dataset()
    print(f"training samples (with teacher targets): {len(samples)}")

    def message_pair(label):
        return [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Extract all text from this image."},
            ]},
            {"role": "assistant", "content": label},
        ]

    def tokenize_pair(im, label):
        msgs_full = message_pair(label)
        msgs_prompt = msgs_full[:1]
        prompt_str = processor.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
        full_str = processor.apply_chat_template(msgs_full, tokenize=False)
        full = processor(text=[full_str], images=[im], padding=False, return_tensors="pt")
        prompt = processor(text=[prompt_str], images=[im], padding=False, return_tensors="pt")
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

    total_steps = args.epochs * len(samples)
    max_len = args.max_len
    t0 = time.time()
    step = 0
    optim_step = 0
    accum_ce = 0.0
    accum_kl = 0.0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        for _name, im, label, t_rows, t_ids, t_logp in samples:
            if step >= total_steps:
                break
            try:
                batch = tokenize_pair(im, label)
            except Exception as e:
                print("tokenize failed", type(e).__name__, str(e)[:150])
                continue
            batch = {k: v.to(device) for k, v in batch.items() if v is not None}
            if batch["input_ids"].shape[1] > max_len:
                continue
            t_rows = t_rows.to(device)
            t_ids = t_ids.to(device)
            t_logp = t_logp.to(device)
            try:
                torch.cuda.empty_cache()
                out = model(**batch)
                ce = out.loss
                kl = kl_loss(out.logits[:, :-1, :], t_rows, t_ids, t_logp)
                loss = ce + args.kl_weight * kl
                loss.backward()
                ce_val = ce.item()
                kl_val = kl.item()
            except torch.cuda.OutOfMemoryError:
                print(f"[OOM] step {step}; VRAM:", fmt_vram())
                for k in list(batch):
                    del batch[k]
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"[step failed] step {step}: {type(e).__name__}: {str(e)[:200]}")
                traceback.print_exc(limit=1)
                for k in list(batch):
                    del batch[k]
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue

            accum_ce += ce_val
            accum_kl += kl_val
            step += 1
            del batch, out, loss
            del t_rows, t_ids, t_logp

            if step % 1 == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optim_step += 1
                if optim_step % 10 == 0:
                    print(
                        f"epoch {epoch+1}/{args.epochs} step {step}/{total_steps} "
                        f"ce {accum_ce:6.3f} kl {accum_kl:6.3f} "
                        f"elapsed {time.time()-t0:.0f}s VRAM {fmt_vram()}", flush=True)
                    accum_ce = 0.0
                    accum_kl = 0.0
        torch.cuda.empty_cache()

    print("training finished | steps:", step, "| optimizer steps:", optim_step)

    unwrap_lora(model)
    print("unwrapped LoRA (fused into base)")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    processor.save_pretrained(out)
    print("saved ->", out)
    for f in sorted(os.listdir(out)):
        p = os.path.join(out, f)
        print(f"  {f:50s} {os.path.getsize(p)/1e6:8.1f} MB")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)