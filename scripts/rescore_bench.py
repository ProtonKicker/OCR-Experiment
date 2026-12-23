#!/usr/bin/env python3
"""Rescore cached bench outputs (artifacts/bench_evals/*.json) against the
corrected OCRBench manifest, using case-insensitive whitespace-normalized
metrics (closer to OCRBench official scoring than raw char_acc):

  - char_acc    best over GT answers of 1 - lev(max)      (casefolded)
  - word_recall fraction of GT words appearing in output  (casefolded)
  - exact       any GT answer matches output exactly (casefolded)

Usage: python scripts/rescore_bench.py [--out artifacts/bench_evals/bench_report.json]
"""
import argparse
import json
import os
import re
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVALS = os.path.join(ROOT, "artifacts", "bench_evals")
MANIFEST = os.path.join(ROOT, "artifacts", "bench_ocrbench", "manifest.json")
VARIANTS = ["bf16", "q8full", "1blk_tq1", "q4km"]


def lev(a, b):
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i]
        for j in range(1, lb + 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1])))
        prev = cur
    return prev[lb]


def norm(s):
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def words(s):
    return [w for w in re.split(r"[\s,;/|]+", norm(s)) if w]


def rescore(out_rows, manifest):
    byid = {m["id"]: m for m in manifest}
    per_task = defaultdict(lambda: {"char_acc": [], "word_recall": [], "exact": 0})
    exact_total = 0
    for s in out_rows:
        mm = byid.get(s["id"])
        if mm is None:
            continue
        o = norm(s["out"])
        gts = [norm(a) for a in mm["answers"] if a.strip()]
        best = {"char_acc": 0.0, "word_recall": 0.0, "exact": 0}
        for g in gts:
            ca = 1 - lev(o, g) / max(len(o), len(g)) if (o or g) else 1.0
            gws = set(words(g))
            wr = (len(gws & set(words(o))) / len(gws)) if gws else 1.0
            best["char_acc"] = max(best["char_acc"], ca)
            best["word_recall"] = max(best["word_recall"], wr)
            if o and o == g:
                best["exact"] = 1
        exact_total += best["exact"]
        rec = per_task[mm["task"]]
        rec["char_acc"].append(best["char_acc"])
        rec["word_recall"].append(best["word_recall"])
        rec["exact"] += best["exact"]
        rec["n"] = rec.get("n", 0) + 1
    return per_task, exact_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EVALS, "bench_report.json"))
    args = ap.parse_args()

    manifest = json.load(open(MANIFEST, encoding="utf-8"))
    report = {"manifest": MANIFEST, "source": "OCRBench (echo840/OCRBench) v1",
              "prompt": "manifest question per sample", "variants": {}}
    for v in VARIANTS:
        p = os.path.join(EVALS, v + ".json")
        if not os.path.exists(p):
            print(f"skip {v}: {p} missing", flush=True)
            continue
        ev = json.load(open(p, encoding="utf-8"))
        per_task, exact_total = rescore(ev["samples"], manifest)
        summary = {}
        tot = {"char_acc": 0.0, "word_recall": 0.0, "n": 0}
        for t, r in sorted(per_task.items()):
            summary[t] = {
                "n": r["n"],
                "char_acc": round(sum(r["char_acc"]) / r["n"], 4),
                "word_recall": round(sum(r["word_recall"]) / r["n"], 4),
                "exact": r["exact"],
            }
            tot["char_acc"] += sum(r["char_acc"])
            tot["word_recall"] += sum(r["word_recall"])
            tot["n"] += r["n"]
        report["variants"][v] = {
            "n": tot["n"],
            "mean_char_acc": round(tot["char_acc"] / tot["n"], 4),
            "mean_word_recall": round(tot["word_recall"] / tot["n"], 4),
            "exact_matchn": exact_total,
            "tasks": summary,
        }
        print(f"[{v}] mean_char_acc={report['variants'][v]['mean_char_acc']} "
              f"mean_word_rec={report['variants'][v]['mean_word_recall']} "
              f"exact={exact_total}/{tot['n']}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print("wrote ->", args.out, flush=True)


if __name__ == "__main__":
    main()