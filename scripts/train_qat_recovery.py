"""QAT recovery fine-tune for GLM-OCR's text decoder.

Goal: the pure-PTQ TQ1_0 ternary export produces garbage. This script re-trains
the text decoder **with the 1-bit rounding baked into the forward math**
(torchao BitNetTrainingLinearWeight, straight-through gradient). The vision
encoder stays frozen in BF16 (it gets its own q8_0 quant later).

After training, weights are unwrapped and saved as a normal BF16 HF checkpoint
for re-export + re-quantization.

Usage:
  python scripts/train_qat_recovery.py [--smoke] [--epochs 6] [--grad-accum 2] [--out artifacts/qat_bf16]
"""
import argparse
import gc
import glob
import os
import sys
import time
import traceback

import torch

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
    ap.add_argument("--smoke", action="store_true", help="run 2 steps then exit")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", type=str, default="artifacts/qat_bf16")
    ap.add_argument("--max-len", type=int, default=4096,
                    help="max input_ids length; skip longer samples (image expansion adds ~2400 tokens)")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| VRAM before model:", fmt_vram())

    print("loading model (BF16)...")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL)
    model.train()
    print("model loaded | VRAM:", fmt_vram())

    # ---- freeze everything, then QAT-wrap the text decoder + lm_head linears ----
    for p in model.parameters():
        p.requires_grad_(False)

    from torchao.prototype.quantized_training.bitnet import BitNetTrainingConfig
    from torchao.quantization import quantize_

    def bitnet_filter(m, fqn):
        # text decoder = model.model.language_model (skip MTP/nextn layers);
        # also wrap the top-level lm_head. Vision stays BF16/frozen.
        if not isinstance(m, torch.nn.Linear):
            return False
        if "nextn" in fqn:
            return False
        return ("language_model" in fqn) or (fqn == "lm_head")

    quantize_(model, BitNetTrainingConfig(), filter_fn=bitnet_filter)
    print("validation:", sum(
        1 for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and type(m.weight.data).__name__ == "BitNetTrainingLinearWeight"
    ), "wrapped linears")

    trainable = [p for p in model.parameters() if p.requires_grad]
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
        # prompt version (generation prompt) vs full transcript version
        msgs_full = message_pair(label)
        msgs_prompt = msgs_full[:1]  # user only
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
                for k in batch:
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
                for k in batch:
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

    # ---- unwrap BitNet weights back to plain Parameters ----
    def unwrap(m: torch.nn.Module):
        for sub in m.modules():
            if isinstance(sub, torch.nn.Linear):
                w = sub.weight
                if type(w.data).__name__ == "BitNetTrainingLinearWeight":
                    sub.weight = torch.nn.Parameter(w.data._data.detach().clone(),
                                                    requires_grad=False)

    unwrap(model)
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