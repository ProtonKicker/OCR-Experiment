#!/usr/bin/env python3
"""Build an authentic *document-level* OCR benchmark: real scanned pages with
hard transcription, where a document VLM is NOT saturated.

Sets built (deterministic, downsampled for runtime):
  funsd   - FUNSD form-understanding test set (50 noisy scanned forms with
            handwriting). GT words reconstructed into reading order from
            per-word boxes (nielsr/funsd parquet, already cached).
  sroie   - SROIE receipt corpus (rajistics/sroie). GT = company/address/
            date/total values concatenated (the benchmark's annotated fields).

Writes artifacts/bench_docs/{funsd,sroie}/img/* and manifest.json:
  {id, dataset, source, prompt, image, answers:[gt_str]}
"""
import argparse
import io
import json
import os
import re
import sys

import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "artifacts", "bench_docs")
PROMPT = "Read all the text in this image. Output only the transcribed text exactly as written."
CACHE = "/tmp/bench_scout"
FUNSD_PQ = os.path.join(CACHE, "funsd.parquet")
SROIE_PQ = os.path.join(CACHE, "sroie_train0.parquet")
SROIE_URL = "https://huggingface.co/datasets/rajistics/sroie/resolve/main/data/train-00000-of-00002-6faf7ea2b2edf041.parquet"


def fetch(url, dest):
    if os.path.exists(dest):
        return
    import urllib.request
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print("downloading", url, flush=True)
    urllib.request.urlretrieve(url, dest)


def save_image(subdir, idx, im: Image.Image) -> str:
    im = im.convert("RGB")
    # cap the long side at 2048 to keep llama.cpp prompt budget sane
    if max(im.size) > 2048:
        r = 2048 / max(im.size)
        im = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
    os.makedirs(os.path.join(OUT, subdir, "img"), exist_ok=True)
    path = os.path.join(subdir, "img", f"{idx:04d}.png")
    im.save(os.path.join(OUT, path))
    return path


def funsd_reading_order(words, bboxes):
    """Sort words into reading order: group by line (y-center tolerance), then x."""
    items = []
    for w, b in zip(words, bboxes):
        x1, y1, x2, y2 = [int(v) for v in b]
        items.append((w, (y1 + y2) / 2, (x1 + x2) / 2))
    items.sort(key=lambda t: (round(t[1] / 25), t[2]))
    return " ".join(w for w, _, _ in items)


def build_funsd(max_n=50):
    df = pd.read_parquet(FUNSD_PQ)
    manifest = []
    for i, row in df.iterrows():
        if i >= max_n:
            break
        im = Image.open(io.BytesIO(row["image"]["bytes"]))
        gt = funsd_reading_order(row["words"], row["bboxes"])
        rel = save_image("funsd", i, im)
        manifest.append({
            "id": f"funsd-{i:03d}", "dataset": "funsd", "source": "FUNSD test",
            "prompt": PROMPT, "image": rel, "answers": [gt],
        })
    return manifest


def sroie_plain(text):
    """Extract the annotated receipt fields into one GT string."""
    vals = re.findall(r"<s_(\w+)>(.*?)</s_\w+>", text)
    parts = [v.strip() for _, v in vals if v.strip()]
    return " ".join(parts)


def build_sroie(max_n=60, seed=42):
    fetch(SROIE_URL, SROIE_PQ)
    df = pd.read_parquet(SROIE_PQ)
    df = df.sample(n=min(max_n, len(df)), random_state=seed)
    manifest = []
    for i, (_, row) in enumerate(df.iterrows()):
        im = Image.open(io.BytesIO(row["image"]["bytes"]))
        gt = sroie_plain(row["text"])
        rel = save_image("sroie", i, im)
        manifest.append({
            "id": f"sroie-{i:03d}", "dataset": "sroie", "source": "SROIE train split",
            "prompt": PROMPT, "image": rel, "answers": [gt],
        })
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--funsd", type=int, default=50)
    ap.add_argument("--sroie", type=int, default=60)
    args = ap.parse_args()

    all_m = []
    all_m += build_funsd(args.funsd)
    all_m += build_sroie(args.sroie)
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(all_m, fh, ensure_ascii=False, indent=1)
    import collections
    print("wrote", len(all_m), "samples ->", OUT)
    print(collections.Counter(m["dataset"] for m in all_m), flush=True)
    lens = [len(m["answers"][0]) for m in all_m]
    print(f"GT len: min={min(lens)} max={max(lens)} mean={sum(lens)/len(lens):.0f}", flush=True)


if __name__ == "__main__":
    main()