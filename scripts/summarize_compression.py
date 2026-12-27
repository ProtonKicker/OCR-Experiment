#!/usr/bin/env python3
"""Aggregate Phase 1/2 eval + bench JSONs into a compact summary table.

Matches the scoring used for the published baselines (case-insensitive,
whitespace-normalized char_acc / word_recall / exact) so numbers are directly
comparable to benchmarks/ocrbench_80_summary.json and the FUNSD/SROIE summary.

Usage: python scripts/summarize_compression.py TAG [TAG...]
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALS = os.path.join(ROOT, "artifacts", "evals")
BENCH = os.path.join(ROOT, "artifacts", "bench_evals")
DOCS = os.path.join(ROOT, "artifacts", "bench_docs_evals")


def load(jpath):
    if os.path.exists(jpath):
        return json.load(open(jpath))
    return None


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
    if s.startswith("```"):
        s = "\n".join(s.splitlines()[1:])
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return " ".join(s.lower().split())


def words(s):
    return [w for w in re.split(r"[\s,;:/|()\[\].-]+", norm(s)) if w]


def ocrbench_summary(tag):
    """Rescore OCRBench samples case-insensitively (matches rescore_bench.py)."""
    d = load(os.path.join(BENCH, tag + ".json"))
    if not d or "samples" not in d:
        return None
    tasks = {}
    exact_total, n = 0, 0
    ca_sum = 0.0
    for s in d["samples"]:
        if "out" not in s or "gt" not in s:
            continue
        gts = [norm(a) for a in s["gt"] if a.strip()]
        o = norm(s["out"])
        best_ca, best_exact = 0.0, 0
        for g in gts:
            ca = 1 - lev(o, g) / max(len(o), len(g)) if (o or g) else 1.0
            best_ca = max(best_ca, ca)
            if o and o == g:
                best_exact = 1
        exact_total += best_exact
        n += 1
        ca_sum += best_ca
        t = s.get("task") or s.get("dataset") or "?"
        tasks.setdefault(t, []).append(best_ca)
    tavg = {t: round(sum(v) / len(v), 3) for t, v in tasks.items()}
    return {"mean": round(ca_sum / n, 4) if n else None, "exact": exact_total, "n": n, "tasks": tavg}


def _docs_from(d):
    if not d or "samples" not in d:
        return None
    out = {}
    for ds in ("funsd", "sroie"):
        sel = [s for s in d["samples"] if (s.get("dataset") or "").lower() == ds and "out" in s]
        if not sel:
            continue
        accs, recs = [], []
        for s in sel:
            gts = [norm(a) for a in s.get("gt") or [] if a.strip()]
            if not gts:
                continue
            g, o = gts[0], norm(s["out"])
            accs.append(1 - lev(g, o) / max(len(g), len(o)) if (g or o) else 1.0)
            gw, ow = set(words(g)), set(words(o))
            recs.append(len(gw & ow) / len(gw) if gw else 1.0)
        if accs:
            out[ds] = {
                "char": round(sum(accs) / len(accs), 4),
                "word_r": round(sum(recs) / len(recs), 4),
                "n": len(accs),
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


def main():
    tags = sys.argv[1:]
    print(f"{'tag':22s} {'synth':>7s} {'synth_nz':>8s} {'ocrb':>6s} {'ocrb_ex':>7s} {'funsd':>6s} {'sroie':>6s}")
    for t in tags:
        s = synth_summary(t) if t.endswith("_synth") else None
        o = ocrbench_summary(t) if t.endswith("_ocrbench") else None
        dm = None
        if t.endswith("_docs"):
            for base in (BENCH, DOCS):
                d = load(os.path.join(base, t + ".json"))
                if d and "samples" in d:
                    dm = _docs_from(d)
                    break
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