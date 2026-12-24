#!/usr/bin/env python3
"""GGUF weight-tying ("looped transformer") tool.

Copies the raw quantized data of one source block's tensors onto one or more
destination blocks, producing a weight-tied GGUF. Tensor NAMES are left intact,
so llama.cpp loads the file as a normal 16-block model; tied blocks just compute
the same function (equivalent to looping the source layer N times).

Requirement: source and destination tensors must be identical in shape and
quant type (true here — all 16 decoder blocks share dimensions and the file is
the q4_k_m build), so a byte-for-byte copy is always valid.

Relies on the gguf-py reader bundled with llama.cpp (uses numpy; set
GGUF_PY_DIR if it lives elsewhere).

Usage:
  python scripts/tie_gguf_blocks.py IN.gguf --list
  python scripts/tie_gguf_blocks.py IN.gguf OUT.gguf --tie SRC DST [DST ...] [--scope all|attn|ffn]

Examples:
  # loop block 8 sixteen times (all 16 blocks share block 8's weights)
  python scripts/tie_gguf_blocks.py GLM-OCR.Q4_K_M.nomtp.gguf loop16_blk8.gguf \
      --tie 8 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15

  # 4x4 macro loop: blocks {0-3},{4-7},{8-11},{12-15} each tied to their leader
  python scripts/tie_gguf_blocks.py IN OUT --tie 0 0 1 2 3 --tie 4 4 5 6 7 \
      --tie 8 8 9 10 11 --tie 12 12 13 14 15

  # attention-only ties (FFN weights stay distinct)
  python scripts/tie_gguf_blocks.py IN OUT --tie 8 0 1 2 3 4 5 6 7 9 10 11 12 13 14 15 --scope attn
"""
import argparse
import os
import sys

try:
    from gguf import GGUFReader
except ImportError:
    sys.path.insert(0, os.environ.get("GGUF_PY_DIR", os.path.expanduser("~/.unsloth/llama.cpp/gguf-py")))
    try:
        from gguf import GGUFReader
    except ImportError as e:
        sys.exit(f"need gguf-py on PYTHONPATH (e.g. GGUF_PY_DIR=~/.unsloth/llama.cpp/gguf-py): {e}")


def scope_match(name, scope):
    if scope == "all":
        return True
    if scope == "attn":
        return any(s in name for s in (".attn_q.", ".attn_k.", ".attn_v.", ".attn_output.", ".attn_q_norm.", ".attn_k_norm."))
    if scope == "ffn":
        return any(s in name for s in (".ffn_", ".mlp."))
    return False


def load_tensor_map(path):
    reader = GGUFReader(path, "r")
    return reader


def list_tensors(path):
    reader = load_tensor_map(path)
    print(f"# GGUF {path}")
    print(f"# {len(reader.tensors)} tensors, data_offset={reader.data_offset}")
    for t in reader.tensors:
        shape = "x".join(str(d) for d in t.shape.tolist())
        print(f"{t.name:<52} type={int(t.tensor_type):<4} dims={shape:<14} off={t.data_offset:<10} n_bytes={t.n_bytes}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_gguf")
    ap.add_argument("out_gguf", nargs="?")
    ap.add_argument("--tie", action="append", default=[],
                    help="SRC DST [DST ...]: copy SRC block's tensors onto DST blocks (repeatable)")
    ap.add_argument("--scope", choices=["all", "attn", "ffn"], default="all")
    ap.add_argument("--list", action="store_true", help="print tensor table and exit")
    args = ap.parse_args()

    if args.list:
        list_tensors(args.in_gguf)
        return
    if not args.out_gguf:
        ap.error("OUT.gguf required (or --list)")

    ties = []
    for spec in args.tie:
        nums = [int(x) for x in spec.split()]
        if len(nums) < 2:
            ap.error(f"--tie needs SRC plus >=1 DST block: {spec!r}")
        ties.append((nums[0], nums[1:]))

    reader = load_tensor_map(args.in_gguf)
    by_name = {t.name: t for t in reader.tensors}
    # Copy the raw file so patching never mutates the source.
    buf = bytearray(reader.data)

    total_changed = 0
    for src_block, dst_blocks in ties:
        src_names = [n for n in by_name if n.startswith(f"blk.{src_block}.")]
        if not src_names:
            sys.exit(f"no tensors found for blk.{src_block}")
        for dst in dst_blocks:
            if dst == src_block:
                continue
            copied = 0
            for name in src_names:
                if not scope_match(name, args.scope):
                    continue
                st = by_name[name]
                dt = by_name.get(name.replace(f"blk.{src_block}.", f"blk.{dst}.", 1))
                if dt is None:
                    sys.exit(f"block {dst} missing tensor {name}")
                if st.n_bytes != dt.n_bytes:
                    sys.exit(f"size mismatch on {name}: blk.{src_block}={st.n_bytes} blk.{dst}={dt.n_bytes}")
                src_abs = st.data_offset
                dst_abs = dt.data_offset
                if dst_abs + st.n_bytes > len(buf):
                    sys.exit(f"copy would overflow buffer for {name}")
                buf[dst_abs : dst_abs + st.n_bytes] = buf[src_abs : src_abs + st.n_bytes]
                copied += 1
            if copied == 0:
                sys.exit(f"--scope {args.scope} matched no tensors for blk.{src_block} -> blk.{dst}")
            total_changed += copied
            print(f"blk.{src_block} -> blk.{dst}: {copied} tensors tied ({args.scope})")

    with open(args.out_gguf, "wb") as fh:
        fh.write(buf)
    print(f"wrote {args.out_gguf} with {total_changed} tensor copies")


if __name__ == "__main__":
    main()