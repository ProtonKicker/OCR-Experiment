#!/usr/bin/env python3
"""Summarize looped-transformer eval results (synthetic 10-page + OCRBench + FUNSD/SROIE).

Reads artifacts/evals/*.json and artifacts/bench_evals/*.json for the loop tags and
prints a compact comparison table vs the q4km control.

Usage: python3 scripts/summarize_loop_evals.py [--out artifacts/evals/loop_summary.json]
"""
import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

PAGES = [
    "dense_small_font", "noisy_scan", "twocolumn_simple", "table", "mixed_layout",
    "clean_paragraphs", "receipt", "formulas", "numbers_and_ids",
]


def _group_mean(samples, key):
    groups = {}
    for s in samples:
        if "char_acc" not in s:
            continue
        g = s.get(key) or "?"
        groups.setdefault(g, []).append(s)
    return {g: round(sum(s["char_acc"] for s in ss) / len(ss), 4) for g, ss in groups.items()}


def row(tag):
    ev = os.path.join(ROOT, "artifacts", "evals", f"{tag}.json")
    oc = os.path.join(ROOT, "artifacts", "bench_evals", f"{tag}.ocrbench.json")
    dc = os.path.join(ROOT, "artifacts", "bench_evals", f"{tag}.docs.json")
    out = {"tag": tag}
    if os.path.exists(ev):
        j = json.load(open(ev))
        pages = {k: v for k, v in j["pages"].items() if k != "chinese_text"}
        out["pages"] = {k: round(v["char_acc"], 4) for k, v in pages.items()}
        out["avg_page_char_acc"] = round(sum(v["char_acc"] for v in pages.values()) / len(pages), 4)
    if os.path.exists(oc):
        j = json.load(open(oc))
        out["ocrbench_by_task"] = _group_mean(j.get("samples", []), "task")
        allacc = [s["char_acc"] for s in j.get("samples", []) if "char_acc" in s]
        out["ocrbench_mean"] = round(sum(allacc) / max(len(allacc), 1), 4)
        out["ocrbench_exact"] = sum(1 for s in j.get("samples", []) if s.get("exact"))
    if os.path.exists(dc):
        j = json.load(open(dc))
        samples = j.get("samples", [])
        out["docs_by_dataset"] = _group_mean(samples, "dataset")
        for g in out["docs_by_dataset"]:
            gs = [s for s in samples if s.get("dataset") == g]
            if gs:
                out[f"docs_wordrecall_{g}"] = round(
                    sum(s.get("sim", 0) for s in gs) / len(gs), 4)
        out["docs_n"] = len(samples)
    return out


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", action="store_true", help="dump raw JSON summary")
    args = ap.parse_args()
    tags = args.tags or ["ctrl_q4km", "loop16_blk0", "loop16_blk8", "loop16_blk15",
                         "loop2x8", "loop4x4", "loop_attn2x8", "loop_ffn2x8"]
    rows = [row(t) for t in tags]

    if args.json or args.out:
        payload = {"generated_for": "looped-transformer experiment (q4km base)", "models": rows}
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(payload, fh, indent=2)
            print("wrote", args.out)
        if args.json:
            print(json.dumps(payload, indent=2))
        return

    # synthetic 10-page table
    print("synthetic 10-page char_acc (avg excludes chinese_text)")
    header = ["page"] + tags
    print(f"{header[0]:<20}" + "".join(f"{t:>12}" for t in header[1:]))
    for p in PAGES:
        print(f"{p:<20}" + "".join(f"{r.get('pages', {}).get(p, -1):>12.3f}" for r in rows))
    print(f"{'AVG':<20}" + "".join(f"{r.get('avg_page_char_acc', -1):>12.3f}" for r in rows))

    # OCRBench table (task names discovered dynamically)
    task_names = []
    for r in rows:
        for t in r.get("ocrbench_by_task", {}):
            if t not in task_names:
                task_names.append(t)
    if task_names:
        print("\nOCRBench char_acc by task")
        print(f"{header[0]:<34}" + "".join(f"{t:>7}" for t in header[1:]))
        for task in sorted(task_names):
            print(f"{task:<34}" + "".join(f"{r.get('ocrbench_by_task', {}).get(task, -1):>7.3f}" for r in rows))
        print(f"{'MEAN':<34}" + "".join(f"{r.get('ocrbench_mean', -1):>7.3f}" for r in rows))

    # docs (FUNSD / SROIE)
    dset_names = []
    for r in rows:
        for t in r.get("docs_by_dataset", {}):
            if t not in dset_names:
                dset_names.append(t)
    if dset_names:
        print("\nFUNSD/SROIE char_acc by dataset")
        print(f"{header[0]:<34}" + "".join(f"{t:>7}" for t in header[1:]))
        for ds in sorted(dset_names):
            print(f"{ds:<34}" + "".join(f"{r.get('docs_by_dataset', {}).get(ds, -1):>7.3f}" for r in rows))


if __name__ == "__main__":
    main()