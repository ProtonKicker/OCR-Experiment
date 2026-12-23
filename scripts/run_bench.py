#!/usr/bin/env python3
"""Run a GGUF OCR pair against an authentic benchmark manifest (OCRBench etc).

Usage:
  python scripts/run_bench.py TAG DECODER.gguf MMPROJ.gguf [--bench artifacts/bench_ocrbench] [--out x.json]

Scores each sample with:
  - best_answer: closest GT answer by Levenshtein char_acc (handles OCRBench's
    multiple acceptable answers)
  - char_acc    = best over answers of 1 - editdist/maxlen
  - exact       = 1 if normalized output equals any normalized GT answer else 0

The question text from the manifest is used as the prompt (OCRBench style).
"""
import argparse
import base64
import difflib
import json
import os
import subprocess
import sys
import time
import urllib.request

SERVER = os.path.expanduser("~/.unsloth/llama.cpp/build/bin/llama-server")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PORT = int(os.environ.get("SF_PORT", "8314"))
LOG = "/tmp/bench_server.log"
MAX_TOK = 1024  # document transcription can be long
DEFAULT_BENCH = os.path.join(ROOT, "artifacts", "bench_ocrbench")


def levenshtein(a, b):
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


def normalize(s):
    s = s.strip()
    if s.startswith("```"):
        s = "\n".join(s.splitlines()[1:])
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()


def norm_compare(s):
    """Light normalization for exact-match comparison."""
    return " ".join(s.lower().split())


def base64url(path):
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


def start_server(decoder, mmproj):
    subprocess.run(["pkill", "-f", f"llama-server.*{PORT}"], capture_output=True)
    time.sleep(1)
    srv = subprocess.Popen(
        [SERVER, "-m", decoder, "--mmproj", mmproj, "--port", str(PORT),
         "--override-kv", "glm4.block_count=int:16,glm4.nextn_predict_layers=int:0",
         "-ngl", "99", "--ctx-size", "8192", "--image-max-tokens", "4096",
         "-fa", "1", "--parallel", "1"],
        stdout=open(LOG, "ab", buffering=0),
        stderr=subprocess.STDOUT,
    )
    ready = False
    for _ in range(240):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(1)
    if not ready:
        srv.kill()
        sys.exit(f"server failed to start; log tail: {open(LOG).read()[-2000:]}")
    return srv


def query(png_path, prompt):
    payload = {
        "model": "glm-ocr",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": base64url(png_path)}},
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0.0,
        "max_tokens": MAX_TOK,
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("decoder")
    ap.add_argument("mmproj")
    ap.add_argument("--bench", default=DEFAULT_BENCH)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bench = os.path.abspath(args.bench)
    with open(os.path.join(bench, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)

    out_path = os.path.abspath(args.out or os.path.join(
        ROOT, "artifacts", "bench_evals", args.tag + ".json"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    srv = start_server(os.path.abspath(args.decoder), os.path.abspath(args.mmproj))
    print(f"[{args.tag}] server up; {len(manifest)} samples", flush=True)

    results = []
    for m in manifest:
        png = os.path.join(bench, m["image"])
        prompt = m.get("prompt") or m["question"]
        t0 = time.time()
        try:
            out_raw = query(png, prompt)
            out = normalize(out_raw)
            answers = [a.strip() for a in m["answers"] if a.strip()]
            # best char_acc over all acceptable answers
            best_acc, best_exact, best_sim = 0.0, 0, 0.0
            out_norm = norm_compare(out)
            for a in answers:
                acc = 1 - levenshtein(a, out) / max(len(a), len(out)) if (a or out) else 1.0
                best_acc = max(best_acc, acc)
                best_sim = max(best_sim, difflib.SequenceMatcher(None, a, out).ratio())
                if out_norm == norm_compare(a):
                    best_exact = 1
            results.append({
                "id": m["id"], "task": m.get("task", m.get("dataset", "")),
                "dataset": m.get("dataset", ""),
                "gt": answers, "out": out,
                "char_acc": round(best_acc, 4), "exact": best_exact,
                "sim": round(best_sim, 4),
            })
            tlabel = (m.get("task") or m.get("dataset") or "")[:28]
            print(f"[{m['id']}] {tlabel:28s} acc={best_acc:.3f} "
                  f"exact={best_exact} {time.time()-t0:.0f}s | {out[:60]!r}", flush=True)
        except Exception as e:
            results.append({"id": m["id"], "task": m.get("task", m.get("dataset", "")),
                            "dataset": m.get("dataset", ""),
                            "error": f"{type(e).__name__}: {str(e)[:200]}"})
            print(f"[{m['id']}] FAILED {e}", flush=True)

    srv.kill()
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"tag": args.tag, "decoder": os.path.abspath(args.decoder),
                   "mmproj": os.path.abspath(args.mmproj),
                   "bench": bench, "n": len(results), "samples": results},
                  fh, ensure_ascii=False, indent=1)
    print(f"wrote -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())