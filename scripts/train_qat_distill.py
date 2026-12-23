"""Distillation QAT for GLM-OCR's text decoder — TQ1_0-exact + teacher KL.

Like train_qat_exact.py, but the loss is now:
    L = CE(student, labels) + kl_weight * KL(student_logits || teacher_probs)

The teacher is the PRISTINE BF16 GLM-OCR, whose per-position top-8 sparse
log-probs were precomputed (scripts/extract_teacher_logits.py) and cached as
artifacts/train_teacher/{name}.npz. Because the teacher never changes we never
hold a second model in VRAM.

The KL term pulls the quantized student's distribution back toward the intact
language prior every step, which plain cross-entropy on a tiny synthetic corpus
cannot by itself reconstruct (~12 nat damage vs 0.69 pristine loss).

Sparse KL: for each position we kept teacher top-8 (id, logp). Student
logits are gathered at those same ids' and normalized (log-softmax over the 8),
then  KL = sum exp(tp) * (tp - sp) over the 8 tokens.

Usage:
  python scripts/train_qat_distill.py [--smoke] [--epochs 4] [--lr 2e-4]
      [--kl-weight 1.0] [--out artifacts/qat_distill_bf16]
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
# Exact TQ1_0 replica (ggml/src/ggml-quants.c) — block 256, fp16 scale.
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


class TQ1Linear(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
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


def wrap_decoder_linears(root, num_blocks, keep_first=0, keep_last=0, keep_lmhead=False):
    """Wrap decoder + optional lm_head linears in TQ1Linear.

    Hybrid mode: the first `keep_first` and last `keep_last` of the decoder
    blocks, and lm_head when `keep_lmhead`, stay as plain BF16 nn.Linear;
    everything in between is wrapped at TQ1_0 so those tensors match llama.cpp's
    tq1_0 rounding at serve time.
    """
    wrap_idx = set(range(keep_first, num_blocks - keep_last))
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
        if block_idx is not None and block_idx not in wrap_idx:
            continue  # edge block -> keep plain BF16 linear
        if fqn == "lm_head" and keep_lmhead:
            continue  # lm_head -> keep plain BF16 linear
        set_module(root, fqn, TQ1Linear(m))
        n += 1
    return n


def unwrap_linears(root):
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
            torch.from_numpy(tgt["rows"].astype(np.int64)),   # (n,) positions in logits[:, :-1]
            torch.from_numpy(tgt["ids"].astype(np.int64)),    # (n, K) token ids
            torch.from_numpy(tgt["logp"].astype(np.float32)),  # (n, K)
        ))
    return samples


# ---------- distillation loss ----------
def kl_loss(lg_student, t_rows, t_ids, t_logp):
    """lg_student: (B, T', V) — student logits ALREADY shifted (logits[:, :-1]).
    t_rows: (n,) positions in the T' dim where the teacher scored.
    t_ids / t_logp: (n, K) top-8 teacher token ids + log-probs.
    One position per sample (B=1), so row index in T' dimension."""
    B = lg_student.shape[0]
    flat = lg_student.reshape(-1, lg_student.shape[-1])      # (B*T', V)
    pos = t_rows + torch.arange(B, device=lg_student.device) * lg_student.shape[1]
    s_top = flat[pos][:, t_ids]                              # (n, K)
    s_logp = F.log_softmax(s_top, dim=-1)
    t_p = t_logp.exp()
    kl = (t_p * (t_logp - s_logp)).sum(dim=-1).mean()
    return kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--out", type=str, default="artifacts/qat_distill_bf16")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--keep-first", type=int, default=0,
                    help="hybrid: leave first N decoder blocks in BF16")
    ap.add_argument("--keep-last", type=int, default=0,
                    help="hybrid: leave last N decoder blocks in BF16")
    ap.add_argument("--keep-lmhead", action="store_true",
                    help="hybrid: leave lm_head in BF16 instead of TQ1_0")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| VRAM:", fmt_vram())

    print("loading pristine model (BF16) -> student...")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True,
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL)
    model.train()
    print("model loaded | VRAM:", fmt_vram())

    for p in model.parameters():
        p.requires_grad_(False)
    num_blocks = model.config.text_config.num_hidden_layers
    n_wrapped = wrap_decoder_linears(
        model, num_blocks,
        keep_first=args.keep_first, keep_last=args.keep_last,
        keep_lmhead=args.keep_lmhead)
    print(f"wrapped TQ1_0-exact linears: {n_wrapped} | "
          f"blocks kept BF16: first {args.keep_first}, last {args.keep_last}, "
          f"lm_head BF16={'yes' if args.keep_lmhead else 'no'}")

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

    try:
        model.gradient_checkpointing_enable()
        print("gradient checkpointing enabled")
    except Exception as e:
        print("gc not available:", type(e).__name__, str(e)[:100])

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
        print("optimizer: bitsandbytes AdamW8bit")
    except Exception as e:
        print("bnb fallback to AdamW:", type(e).__name__)
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    samples = build_dataset()
    print(f"training samples (with teacher targets): {len(samples)}")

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
            msgs_prompt, tokenize=False, add_generation_prompt=True)
        full_str = processor.apply_chat_template(msgs_full, tokenize=False)
        full = processor(
            text=[full_str], images=[im], padding=False, return_tensors="pt")
        prompt = processor(
            text=[prompt_str], images=[im], padding=False, return_tensors="pt")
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
    print(f"epochs={args.epochs} samples={len(samples)} "
          f"grad_accum={args.grad_accum} -> ~{total_steps // args.grad_accum} optimizer steps")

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
                loss = (ce + args.kl_weight * kl) / args.grad_accum
                loss.backward()
                ce_val = ce.item()
                kl_val = kl.item()
            except torch.cuda.OutOfMemoryError:
                print(f"[OOM] step {step}; VRAM:", fmt_vram())
                for k in list(batch):
                    del batch[k]
                for x in ("out", "loss", "ce", "kl", "t_rows", "t_ids", "t_logp"):
                    if x in locals():
                        del locals()[x]
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"[step failed] step {step}: {type(e).__name__}: {str(e)[:200]}")
                traceback.print_exc(limit=1)
                for k in list(batch):
                    del batch[k]
                for x in ("out", "loss", "ce", "kl", "t_rows", "t_ids", "t_logp"):
                    if x in locals():
                        del locals()[x]
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue

            accum_ce += ce_val
            accum_kl += kl_val
            step += 1
            del batch, out, loss
            del t_rows, t_ids, t_logp

            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optim_step += 1
                if optim_step % 5 == 0 or args.smoke:
                    print(
                        f"epoch {epoch+1}/{args.epochs} step {step}/{total_steps} "
                        f"ce {accum_ce/args.grad_accum:.3f} "
                        f"kl {accum_kl/args.grad_accum:.3f} "
                        f"lr {optimizer.param_groups[0]['lr']:.2e} "
                        f"elapsed {time.time()-t0:.0f}s VRAM {fmt_vram()}"
                    )
                accum_ce = 0.0
                accum_kl = 0.0

            if args.smoke and step >= args.grad_accum * 2:
                break
        if args.smoke:
            break
        torch.cuda.empty_cache()

    print("training finished | micro-steps:", step, "| optimizer steps:", optim_step)

    unwrap_linears(model)
    print("unwrapped QAT weights")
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