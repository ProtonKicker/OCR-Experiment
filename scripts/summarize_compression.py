#!/usr/bin/env python3
"""Aggregate Phase 1/2 eval + bench JSONs into a compact summary table.

Reads:
  artifacts/evals/<tag>.json          (synthetic 10 pages: char_acc/word_recall)
  artifacts/bench_evals/<tag>.json    (OCRBench 80: per-sample task char_acc/exact)
  artifacts/bench_docs_evals/<tag>.json (FUNSD/SROIE docs)

Prints a table over the given tags.
Usage: python scripts/summarize_compression.py TAG [TAG...]
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALS = os.path.join(ROOT, "artifacts", "evals")
BENCH = os.path.join(ROOT, "artifacts", "bench_evals")
DOCS = os.path.join(ROOT, "artifacts", "bench_docs_evals")


def load(jpath):
    if os.path.exists(jpath):
        return json.load(open(jpath))
    return None


def docs_summary(tag):
    # docs runs are named <tag>_docs and live in bench_evals (run_bench default)
    for base in (BENCH, DOCS):
        d = load(os.path.join(base, tag + ".json"))
        if d and "samples" in d:
            break
    if not d or "samples" not in d:
        return None
    out = {}
    for ds in ("funsd", "sroie"):
        sel = [s for s in d["samples"] if (s.get("dataset") or "").lower() == ds and "char_acc" in s]
        if sel:
            out[ds] = {
                "char": round(sum(s["char_acc"] for s in sel) / len(sel), 4),
                "n": len(sel),
            }
    return out or None


def synth_summary(tag):
    d = load(os.path.join(EVALS, tag + ".json"))
    if not d or "pages" not in d:
        return None
    pages = [p for p in d["pages"].values() if "char_acc" in p]
    if not pages:
        return None
    accs = [p["char_acc"] for p in pages]
    # skip Chinese (0.0 ceiling for all) to avoid diluting the avg, like prior work
    non_zh = [p["char_acc"] for page, p in d["pages"].items()
              if "char_acc" in p and page != "chinese_text"]
    return {
        "avg_char": round(sum(accs) / len(accs), 4),
        "avg_nonzh": round(sum(non_zh) / len(non_zh), 4) if non_zh else None,
        "n_pages": len(accs),
        "pages": {k: v["char_acc"] for k, v in d["pages"].items() if "char_acc" in v},
    }


def ocrbench_summary(tag):
    d = load(os.path.join(BENCH, tag + ".json"))
    if not d or "samples" not in d:
        return None
    ok = [s for s in d["samples"] if "char_acc" in s]
    exact = sum(s["exact"] for s in ok)
    # group by task
    tasks = {}
    for s in ok:
        t = s.get("task") or s.get("dataset") or "?"
        tasks.setdefault(t, []).append(s["char_acc"])
    tavg = {t: round(sum(v) / len(v), 3) for t, v in tasks.items()}
    mean = round(sum(s["char_acc"] for s in ok) / len(ok), 4) if ok else None
    return {"mean": mean, "exact": exact, "n": len(ok), "tasks": tavg}


def _docs_from(d):
    if not d or "samples" not in d:
        return None
    out = {}
    for ds in ("funsd", "sroie"):
        sel = [s for s in d["samples"] if (s.get("dataset") or "").lower() == ds and "char_acc" in s]
        if sel:
            out[ds] = {
                "char": round(sum(s["char_acc"] for s in sel) / len(sel), 4),
                "n": len(sel),
            }
    return out or None


def main():
    tags = sys.argv[1:]
    print(f"{'tag':22s} {'synth':>7s} {'synth_nz':>8s} {'ocrb':>6s} {'ocrb_ex':>7s} {'funsd':>6s} {'sroie':>6s}")
    for t in tags:
        s = synth_summary(t)
        o = ocrbench_summary(t)
        dm = docs_summary(t)
        funsd = f"{dm['funsd']['char']:.3f}" if dm and "funsd" in dm else "-"
        sroie = f"{dm['sroie']['char']:.3f}" if dm and "sroie" in dm else "-"
        print(f"{t:22s} "
              f"{('%.3f' % s['avg_char']) if s else '-':>7s} "
              f"{('%.3f' % s['avg_nonzh']) if s else '-':>8s} "
              f"{('%.3f' % o['mean']) if o else '-':>6s} "
              f"{(str(o['exact']) + '/' + str(o['n'])) if o else '-':>7s} "
              f"{funsd:>6s} {sroie:>6s}")


if __name__ == "__main__":
    main()