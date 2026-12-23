#!/usr/bin/env python3
"""Aggregate artifacts/bench_docs_evals/*.json vs artifacts/bench_docs/manifest.json
into a per-dataset summary table. Used for the authentic-document run.

Output: artifacts/bench_docs_evals/_summary.json
"""
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EV = os.path.join(ROOT, "artifacts", "bench_docs_evals")
MAN = os.path.join(ROOT, "artifacts", "bench_docs", "manifest.json")
NAMES = ["bf16", "q8full", "q4km", "1blk"]


def lev(a, b):
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    p = list(range(lb + 1))
    for i in range(1, la + 1):
        c = [i]
        for j in range(1, lb + 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (a[i - 1] != b[j - 1])))
        p = c
    return p[lb]


def norm(s):
    s = s.strip()
    if s.startswith("```"):
        s = "\n".join(s.splitlines()[1:])
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return " ".join(s.lower().split())


def words(s):
    return set(re.split(r"[\s,;:/|()\[\].-]+", norm(s)))


def main():
    manifest = json.load(open(MAN, encoding="utf-8"))
    byid = {m["id"]: m for m in manifest}
    summary = {"source": "FUNSD (nielsr/funsd) + SROIE (rajistics/sroie) authentic scans",
               "prompt": "Read all the text in this image...", "datasets": {}}
    for ds in sorted({m["dataset"] for m in manifest}):
        rows = {}
        for n in NAMES:
            p = os.path.join(EV, n + ".json")
            if not os.path.exists(p):
                continue
            ev = json.load(open(p, encoding="utf-8"))
            accs, recs = [], []
            for s in ev["samples"]:
                m = byid[s["id"]]
                if m["dataset"] != ds:
                    continue
                gt, out = norm(m["answers"][0]), norm(s["out"])
                accs.append(1 - lev(gt, out) / max(len(gt), len(out)) if (gt or out) else 1.0)
                gw, ow = words(gt), words(out)
                recs.append(len(gw & ow) / len(gw) if gw else 1.0)
            rows[n] = {"n": len(accs),
                       "mean_char_acc": round(sum(accs) / len(accs), 4),
                       "mean_word_recall": round(sum(recs) / len(recs), 4)}
        summary["datasets"][ds] = rows
        print(f"--- {ds} ---")
        for n, r in rows.items():
            print(f"  {n:8s} char_acc={r['mean_char_acc']:.3f} word_rec={r['mean_word_recall']:.3f} (n={r['n']})")
    with open(os.path.join(EV, "_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())