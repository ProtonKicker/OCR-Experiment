"""Extract sparse teacher logits (top-8 per position) from the PRISTINE BF16
GLM-OCR over every training sample, for distillation QAT.

The teacher is frozen and never changes during student training, so we compute
its per-position top-8 (token-id, log-prob) once and cache as {name}.pt.
The QAT training script then only needs the wrapped (quantized) student and
these cached soft targets -- no second model in VRAM.

Sparse softmax: log-softmax over the top-8 logits only (standard approximation).

Usage:  python scripts/extract_teacher_logits.py [--out artifacts/train_teacher]
"""
import argparse
import os
import time
import traceback

import numpy as np
import torch

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.6"
MODEL = "zai-org/GLM-OCR"
TOP_K = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="artifacts/train_teacher")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda"
    print("loading pristine teacher (BF16)...")
    teacher = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True,
    ).to(device)
    teacher.eval()
    processor = AutoProcessor.from_pretrained(MODEL)

    samples = []
    for png in sorted(os.listdir("artifacts/train")):
        if not png.endswith(".png"):
            continue
        name = png[:-4]
        if not os.path.exists(os.path.join("artifacts/train", name + ".txt")):
            continue
        samples.append((name, os.path.join("artifacts/train", png)))

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    print(f"extracting teacher targets for {len(samples)} samples -> {out_dir}")
    t0 = time.time()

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

    for i, (name, png) in enumerate(samples):
        with open(os.path.join("artifacts/train", name + ".txt"), encoding="utf-8") as fh:
            label = fh.read().strip()
        im = Image.open(png).convert("RGB")
        msgs_full = message_pair(label)
        msgs_prompt = msgs_full[:1]
        prompt_str = processor.apply_chat_template(
            msgs_prompt, tokenize=False, add_generation_prompt=True)
        full_str = processor.apply_chat_template(msgs_full, tokenize=False)
        full = processor(
            text=[full_str], images=[im], padding=False, return_tensors="pt")
        prompt = processor(
            text=[prompt_str], images=[im], padding=False, return_tensors="pt")

        batch = {
            "input_ids": full["input_ids"],
            "attention_mask": full["attention_mask"],
            "mm_token_type_ids": full.get("mm_token_type_ids"),
            "pixel_values": full["pixel_values"],
            "image_grid_thw": full["image_grid_thw"],
        }
        for k, v in batch.items():
            if v is not None:
                batch[k] = v.to(device)

        try:
            with torch.inference_mode():
                out = teacher(**batch)
            logits = out.logits  # (1, T, V)
            labels = full["input_ids"][0].clone()
            plen = prompt["input_ids"].shape[1]
            labels[:plen] = -100
            # shift: position t predicts labels[t+1] (matches internal CE)
            lg = logits[0, :-1, :]        # (T-1, V)
            tg = labels[1:]               # (T-1,)
            valid = tg != -100            # positions we should supervise
            rows = valid.nonzero(as_tuple=False).reshape(-1)   # (n,) positions in lg
            topv, topi = lg[rows].topk(TOP_K, dim=-1)  # (n, K)
            logp = topv.log_softmax(dim=-1).float().cpu().numpy()
            ids = topi.cpu().numpy()
            np.savez_compressed(
                os.path.join(out_dir, f"{name}.npz"),
                ids=ids.astype(np.int32),
                rows=rows.cpu().numpy().astype(np.int32),
                logp=logp.astype(np.float32),
            )
        except Exception as e:
            print(f"[skip {name}] {type(e).__name__}: {str(e)[:150]}")
            continue
        finally:
            torch.cuda.empty_cache()

        if i % 10 == 0 or args.smoke:
            print(f"  {i+1}/{len(samples)} {name} "
                  f"valid_pos={lg[rows].shape[0]} elapsed={time.time()-t0:.0f}s")
        if args.smoke and i >= 1:
            break

    print("teacher extraction done")
    for f in sorted(os.listdir(out_dir))[:6]:
        p = os.path.join(out_dir, f)
        print(f"  {f:40s} {os.path.getsize(p)/1e3:8.1f} KB")


if __name__ == "__main__":
    try:
        t0 = time.time()
        main()
        print("total", round(time.time() - t0, 1), "s")
    except Exception:
        traceback.print_exc()
        raise