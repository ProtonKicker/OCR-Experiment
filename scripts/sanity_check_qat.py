#!/usr/bin/env python3
"""Runtime sanity check: OCR eval pages with the QAT TQ1_0 + q8_0 vision model.

Spawns llama-server, then sends one request per eval page with the image
embedded as a base64 data URL (avoids file-path/media-path resolution issues).
"""
import base64
import json
import os
import subprocess
import time
import urllib.request


SERVER = os.path.expanduser("~/.unsloth/llama.cpp/build/bin/llama-server")
ROOT = "/home/tovi/Documents/GitHub/OCR-Experiment"
MODEL = os.environ.get("SF_MODEL",
    os.path.join(ROOT, "artifacts/gguf_quant/GLM-OCR.QAT.TQ1_0.nomtp.gguf"))
MMPROJ = os.environ.get("SF_MMPROJ",
    os.path.join(ROOT, "artifacts/gguf_quant/GLM-OCR.q8_0-mmproj.gguf"))
EVAL = os.path.join(ROOT, "artifacts/eval")
PORT = 8311
LOG = "/tmp/qat_sanity_server.log"
PAGES = ["clean_paragraphs", "receipt", "table", "numbers_and_ids", "noisy_scan"]


def base64url(path):
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


def post(payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def main():
    subprocess.run(["pkill", "-f", f"llama-server.*{PORT}"], capture_output=True)
    time.sleep(1)
    srv = subprocess.Popen(
        [SERVER, "-m", MODEL, "--mmproj", MMPROJ, "--port", str(PORT),
         "--override-kv", "glm4.block_count=int:16,glm4.nextn_predict_layers=int:0",
         "-ngl", "99", "--ctx-size", "8192", "--image-max-tokens", "4096",
         "-fa", "1", "--parallel", "1"],
        stdout=open(LOG, "ab", buffering=0),
        stderr=subprocess.STDOUT,
    )
    print(f"server pid {srv.pid}, waiting for ready...")
    ready = False
    for _ in range(180):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(1)
    print("ready:", ready)
    if not ready:
        srv.kill()
        return
    try:
        for page in PAGES:
            png = os.path.join(EVAL, page + ".png")
            if not os.path.exists(png):
                continue
            print("=" * 22, page, "=" * 22)
            t0 = time.time()
            payload = {
                "model": "glm-ocr",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": base64url(png)}},
                    {"type": "text", "text":
                     "Read all the text in this image. Output only the transcribed text exactly as written."},
                ]}],
                "temperature": 0.0,
                "max_tokens": 512,
            }
            try:
                d = post(payload)
                content = d.get("choices", [{}])[0].get("message", {}).get("content", "NO CHOICE")
                print(f"[{time.time()-t0:.1f}s] {content}")
            except Exception as e:
                print(f"REQUEST FAILED: {type(e).__name__}: {str(e)[:300]}")
    finally:
        srv.kill()
    print("=" * 22, "server log tail", "=" * 22)
    with open(LOG) as fh:
        print("".join(fh.readlines()[-5:]))


if __name__ == "__main__":
    main()