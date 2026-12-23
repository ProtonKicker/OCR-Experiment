"""Build llama-quantize --tensor-type-file for the hybrid TQ1_0 model.

The hybrid QAT checkpoint wraps decoder blocks 1..12 at TQ1_0 and keeps
blocks 0, 13..15 + lm_head as plain BF16. This script maps the tensors of the
exported BF16 GGUF to those same precisions at serve time:

  - blk.1..blk.12 weight matrices (attn_*, ffn_*)  -> tq1_0 (exactly like training)
  - blk.0 / blk.13..15 weight matrices             -> q8_0
  - norms + token_embd + output (lm_head)          -> q8_0 (small, keep decent)

The output file is formatted as "tensor_name=ggml_type" lines, which
llama-quantize reads via --tensor-type-file.

Usage:
  python scripts/build_mixed_quant.py <bf16.gguf> <out.txt> [keep_first] [keep_last]
"""
import re
import sys
from collections import Counter

from gguf import GGUFReader

# weight matrices inside a decoder block (everything except the norms)
WEIGHT_SUFFIXES = (".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                   ".attn_output.weight", ".ffn_up.weight", ".ffn_down.weight")
NORM_SUFFIXES = (".attn_norm.weight", ".ffn_norm.weight",
                 ".post_attention_norm.weight", ".post_ffw_norm.weight")


def main():
    gguf_path = sys.argv[1]
    out_path = sys.argv[2]
    keep_first = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    keep_last = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    bin_type = sys.argv[5] if len(sys.argv) > 5 else "tq1_0"
    edge_type = sys.argv[6] if len(sys.argv) > 6 else "q8_0"

    reader = GGUFReader(gguf_path)
    names = [t.name for t in reader.tensors]
    block_ids = {int(m.group(1)) for n in names if (m := re.match(r"blk\.(\d+)\.", n))}
    if not block_ids:
        raise SystemExit(f"no blk.* tensors found in {gguf_path}")
    bid_max = max(block_ids)
    wrapped = list(range(keep_first, bid_max - keep_last + 1))

    lines = []
    for n in names:
        m = re.match(r"blk\.(\d+)\.", n)
        if m:
            bid = int(m.group(1))
            if n.endswith(WEIGHT_SUFFIXES):
                typ = bin_type if bid in wrapped else edge_type
            elif n.endswith(NORM_SUFFIXES):
                typ = "q8_0"
            else:
                continue
        elif n in ("token_embd.weight", "output.weight"):
            typ = edge_type
        else:
            continue
        lines.append(f"^{n}$={typ}")

    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"blocks: {sorted(block_ids)} | max={bid_max} | {bin_type} blocks: {wrapped} | edge {edge_type}")
    print(f"wrote {len(lines)} overrides -> {out_path}")
    print(Counter(l.rsplit('=', 1)[1] for l in lines))


if __name__ == "__main__":
    main()