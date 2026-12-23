#!/usr/bin/env python3
"""Build an authentic OCRBench sample for running against GGUF OCR variants.

Downloads echo840/OCRBench (single parquet, cached locally), extracts a
stratified sample of images + ground-truth answers into:
    artifacts/bench_ocrbench/img/<id>.<ext>
    artifacts/bench_ocrbench/manifest.json

Manifest entry:
    {id, task, dataset, question, image, answers: [str,...]}

Selection: up to --per-task samples per question_type (default 5),
deterministic via random.Random(42). Skips the two VQA-heavy task types so
the comparison stays OCR-focused (recognition / handwriting / HME / KIE).
"""
import argparse
import json
import os
import random
import sys

import pandas as pd
from PIL import Image
import io

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "artifacts", "bench_ocrbench")
IMG = os.path.join(OUT, "img")
PARQUET_URL = "https://huggingface.co/datasets/echo840/OCRBench/resolve/main/data/test-00000-of-00001.parquet"
PARQUET_CACHE = "/tmp/bench_scout/ocrbench.parquet"

# Keep the OCR-focused tasks; drop the two VQA-centric question types.
KEEP_TASKS = [
    "Regular Text Recognition",
    "Irregular Text Recognition",
    "Non-Semantic Text Recognition",
    "Digit String Recognition",
    "Artistic Text Recognition",
    "Handwriting Recognition",
    "Handwritten Mathematical Expression Recognition",
    "Key Information Extraction",
]


def download_parquet():
    if os.path.exists(PARQUET_CACHE):
        return PARQUET_CACHE
    os.makedirs(os.path.dirname(PARQUET_CACHE), exist_ok=True)
    import urllib.request
    print("downloading OCRBench parquet...", flush=True)
    urllib.request.urlretrieve(PARQUET_URL, PARQUET_CACHE)
    return PARQUET_CACHE


def save_image(idx: int, raw: bytes) -> str:
    ext = "png"
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format == "PNG":
            ext = "png"
        else:
            ext = "jpg"
        # normalize: ensure RGB and reasonable size (avoid gigantic images)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        im = im.convert("RGB")
        path = os.path.join(IMG, f"{idx:04d}.{ext}")
        im.save(path)
        return os.path.relpath(path, OUT)
    except Exception as e:
        print(f"  !! bad image idx {idx}: {e}", flush=True)
        return None


def norm_answer(a) -> str:
    if a is None:
        return ""
    if isinstance(a, (list, tuple)):
        return " ".join(str(x) for x in a)
    return str(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=5,
                    help="max samples per OCR question type (default 5)")
    args = ap.parse_args()

    parquet = download_parquet()
    df = pd.read_parquet(parquet)
    df = df[df["question_type"].isin(KEEP_TASKS)]
    print(f"candidates after task filter: {len(df)}", flush=True)

    rng = random.Random(42)
    os.makedirs(IMG, exist_ok=True)
    manifest = []
    idx = 0
    for qt, grp in df.groupby("question_type", sort=False):
        grp = grp.sample(n=min(args.per_task, len(grp)), random_state=rng.randrange(2**32))
        for _, row in grp.iterrows():
            rel = save_image(idx, row["image"]["bytes"])
            if rel is None:
                continue
            answers = row["answer"]
            if isinstance(answers, (list, tuple, pd.Series)):
                answers = [norm_answer(a) for a in answers]
            else:
                try:
                    import numpy as np
                    answers = [norm_answer(a) for a in np.asarray(answers).ravel()]
                except Exception:
                    answers = [norm_answer(answers)]
            manifest.append({
                "id": f"{qt.split()[0][:4].lower()}-{idx:03d}",
                "task": qt,
                "dataset": str(row["dataset"]),
                "question": str(row["question"]),
                "image": rel,
                "answers": [a for a in answers if a],
            })
            idx += 1

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    print(f"wrote {len(manifest)} samples to {OUT}", flush=True)
    from collections import Counter
    print(Counter(m["task"] for m in manifest), flush=True)


if __name__ == "__main__":
    main()