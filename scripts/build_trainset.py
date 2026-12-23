"""Build a small synthetic training set for GLM-OCR QAT recovery fine-tune.

Each sample = (rendered page PNG, exact plain-text label). We know the ground
truth because we render the text ourselves (no network, no manual labeling).
Outputs under artifacts/train/  (pairs: {name}.png + {name}.txt).

Reuses the same rendering technique as artifacts/eval (150dpi print-like),
but with different content so the eval set stays a held-out sanity check.
"""
import os
import random
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts", "train"))
os.makedirs(OUT, exist_ok=True)

_FONT = {
    "sans": "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "sans_b": "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "serif": "/usr/share/fonts/TTF/DejaVuSerif.ttf",
    "serif_b": "/usr/share/fonts/TTF/DejaVuSerif-Bold.ttf",
    "mono": "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "mono_b": "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
    "cond": "/usr/share/fonts/TTF/DejaVuSansCondensed.ttf",
    "cond_b": "/usr/share/fonts/TTF/DejaVuSansCondensed-Bold.ttf",
    "cjk": "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
}


def _pick(key):
    p = _FONT.get(key)
    return p if p and os.path.exists(p) else _FONT["sans"]


FONT = _pick("sans")
FONT_BOLD = _pick("sans_b")
FONT_SERIF = _pick("serif")
FONT_SERIF_B = _pick("serif_b")
FONT_MONO = _pick("mono")
FONT_MONO_B = _pick("mono_b")
FONT_COND = _pick("cond")
FONT_COND_B = _pick("cond_b")
FONT_CJK = _pick("cjk")

rng = random.Random(20261223)


def new_page(scale=3, w=780, h=1040, bg=255):
    im = Image.new("RGB", (w * scale, h * scale), (bg, bg, bg))
    return im, ImageDraw.Draw(im), scale


def put(draw, x, y, text, size, scale, bold=False, cjk=False, fam="sans"):
    fmap = {
        "serif": (FONT_SERIF_B if bold else FONT_SERIF),
        "mono": (FONT_MONO_B if bold else FONT_MONO),
        "cond": (FONT_COND_B if bold else FONT_COND),
    }
    if cjk:
        f = FONT_CJK
    else:
        f = fmap.get(fam, FONT_BOLD if bold else FONT)
    try:
        if isinstance(f, str) and f.endswith(".ttc"):
            font = ImageFont.truetype(f, size * scale, index=2)  # SC face
        else:
            font = ImageFont.truetype(f, size * scale) if isinstance(f, str) else f
    except Exception:
        font = f
    draw.text((x * scale, y * scale), text, font=font, fill=(0, 0, 0))
    return y


def save(im, name):
    im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
    im.save(os.path.join(OUT, f"{name}.png"))


def write_label(name, text):
    with open(os.path.join(OUT, f"{name}.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)


# small word bank for varied-but-known content
WORDS = [
    "algorithm", "dataset", "gradient", "parameter", "inference", "quantization",
    "encoder", "decoder", "attention", "tokenizer", "embedding", "regression",
    "variance", "sampling", "bayesian", "logistic", "convolution", "backprop",
    "benchmark", "overfitting", "regularization", "sparsity", "throughput",
    "latency", "precision", "recall", "fine tuning", "prompt", "cache",
    "optimizer", "learning rate", "weight decay", "momentum", "feature map",
    "kernel", "stride", "padding", "bottleneck", "residual", "layer norm",
    "softmax", "dropout", "augmentation", "checkpoint", "epoch", "batch size",
    "vocabulary", "beam search", "top-k", "temperature", "logits", "loss curve",
    "metric", "accuracy", "f1 score", "learning schedule", "warmup", "annealing",
    "alpha", "beta", "gamma", "delta", "epsilon", "threshold", "coefficient",
    "segment", "region", "cluster", "bounding box", "anchor", "detection",
    "segmentation", "caption", "retrieval", "ranking", "relevance", "similarity",
    "compression", "distillation", "pruning", "ternary", "binary", "int8",
    "fp16", "bf16", "gguf", "bitnet", "spiking", "neuron", "synapse",
    "batch", "device", "memory", "bandwidth", "cache line", "vector",
    "server", "response", "request", "throughput", "socket", "protocol",
    "authentication", "authorization", "payload", "schema", "endpoint",
    "config", "log file", "debug", "release", "production", "latency",
]


def number(minv=0, maxv=9999):
    return str(rng.randint(minv, maxv))


def money():
    return f"{rng.randint(0, 9999):,}.{rng.randint(0, 99):02d}"


def pct():
    return f"{rng.randint(0, 100)}.{rng.randint(0, 9)}%"


def date_short():
    return f"{rng.randint(1,12)}/{rng.randint(1,28)}/{rng.randint(2020, 2026)}"


def sentence(lo=8, hi=14, numbers=0):
    """One line of words, optionally sprinkling in numbers."""
    n = rng.randint(lo, hi)
    toks = []
    for _ in range(n):
        if numbers and rng.random() < 0.25:
            toks.append(rng.choice([number(), money(), pct(), date_short()]))
        else:
            toks.append(rng.choice(WORDS))
    return " ".join(toks) + "."


def paragraph(n_lines=4, words_per_line=9, numbers=0, mingle=None):
    """mingle: list of sentence types to interleave; else all prose."""
    lines = []
    for _ in range(n_lines):
        if mingle is None:
            lines.append(sentence(words_per_line, words_per_line + 3, numbers))
        else:
            t = rng.choice(mingle)
            if t == "prose":
                lines.append(sentence(words_per_line, words_per_line + 3, numbers))
            elif t == "bullet":
                lines.append(f"- {sentence(4, 8, numbers)}")
            elif t == "num":
                lines.append(sentence(6, 10, 3))
            elif t == "kv":
                lines.append(f"{rng.choice(WORDS).title()}: {sentence(3, 6, 2)}")
    return "\n".join(lines)


N = 0
# 1-6: plain paragraphs (varied)
for i in range(6):
    im, d, s = new_page()
    y = 40
    txt = paragraph()
    for line in txt.split("\n"):
        y = put(d, 30, y, line, 19, s)
        y += 34
    name = f"para_{i:02d}"
    save(im, name)
    write_label(name, txt)

# 7-9: numbered list / bullet list
for i in range(3):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Operations Checklist {i}", 24, s, bold=True)
    y += 80
    items = [f"{j+1}. {rng.choice(WORDS)} {rng.choice(WORDS)} {rng.choice(WORDS)}" for j in range(7)]
    txt_lines = []
    for it in items:
        y = put(d, 30, y, it, 18, s)
        y += 36
        txt_lines.append(it)
    name = f"list_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(txt_lines))

# 10-12: small data tables (label = header line + rows as pipe text)
for i in range(3):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Metrics Table {i}", 24, s, bold=True)
    y += 90
    header = ("metric", "value", "unit")
    rows = [
        (rng.choice(WORDS), str(1000 + rng.randint(1, 999)), "ms"),
        (rng.choice(WORDS), str(rng.randint(1, 99)) + "." + str(rng.randint(1, 9)), "%"),
        (rng.choice(WORDS), str(rng.randint(100, 999)), "MB"),
        (rng.choice(WORDS), str(rng.randint(1, 9)) + "." + str(rng.randint(1, 9)), "x"),
        (rng.choice(WORDS), str(rng.randint(1, 9)), "GB/s"),
    ]
    txt_lines = [" | ".join(header)]
    cells = []
    for row in rows:
        for j, c in enumerate(row):
            cells.append((c, j))
        line = " | ".join(row)
        txt_lines.append(line)
        x = 40
        for c in row:
            x = put(d, x, y, f"{c:<14}", 18, s) + 22
        y += 40
    name = f"table_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(txt_lines))

# 13-15: key-value / receipt style
for i in range(3):
    im, d, s = new_page()
    y = 50
    put(d, 30, y, f"Store Receipt {i}", 24, s, bold=True)
    y += 70
    put(d, 30, y, "12/20/2026 15:00", 14, s)
    y += 40
    items = [
        (rng.choice(WORDS), f"{rng.randint(1, 99)}.00"),
        (rng.choice(WORDS), f"{rng.randint(1, 99)}.00"),
        (rng.choice(WORDS), f"{rng.randint(1, 99)}.00"),
    ]
    txt_lines = []
    for name_p, price in items:
        y = put(d, 30, y, f"{name_p:<20}{'$' + price:>12}", 16, s)
        y += 36
        txt_lines.append(f"{name_p} ${price}")
    total = sum(int(float(p)) for _, p in items)
    y += 8
    put(d, 30, y, f"TOTAL  ${total}.00", 18, s, bold=True)
    txt_lines.append(f"TOTAL ${total}.00")
    name = f"receipt_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(txt_lines))

# 16-18: short Chinese samples
if FONT_CJK != FONT:
    for i in range(3):
        im, d, s = new_page()
        y = 60
        put(d, 30, y, "中文文档测试", 24, s, bold=True, cjk=True)
        y += 90
        lines = [
            "深度学习模型在文档理解任务上表现优异。",
            "该模型支持中英文混合排版识别。",
            "量化压缩可以减少内存占用并提升推理速度。",
        ]
        txt_lines = []
        for line in lines:
            y = put(d, 30, y, line, 18, s, cjk=True)
            y += 40
            txt_lines.append(line)
        name = f"zh_{i:02d}"
        save(im, name)
        write_label(name, "\n".join(txt_lines))

# 19-24: paragraphs with slightly smaller font (denser)
for i in range(6):
    im, d, s = new_page()
    y = 30
    txt = paragraph(n_lines=8, words_per_line=12)
    for line in txt.split("\n"):
        y = put(d, 24, y, line, 12, s)
        y += 20
    name = f"dense_{i:02d}"
    save(im, name)
    write_label(name, txt)

# ---- bigger corpus: ~92 more pages of varied layouts ----

# A: two-column paragraphs
for i in range(6):
    im, d, s = new_page()
    y = 40
    put(d, 240, y, f"Two Column Document {i}", 22, s, bold=True)
    y += 70
    lines = [f"Two Column Document {i}"]
    col_y = y
    col_a = paragraph(n_lines=8, words_per_line=8)
    col_b = paragraph(n_lines=8, words_per_line=8)
    for line in col_a.split("\n"):
        col_y = put(d, 30, col_y, line, 15, s) + 30
        lines.append(line)
    col_y = y
    for line in col_b.split("\n"):
        col_y = put(d, 420, col_y, line, 15, s) + 30
        lines.append(line)
    name = f"twocol_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# B: heading + section bullets + numeric wrap-up
for i in range(8):
    im, d, s = new_page()
    y = 40
    title = f"Experiment Report {i}"
    put(d, 30, y, title, 22, s, bold=True)
    y += 70
    lines = [title]
    put(d, 30, y, "1. Setup", 18, s, bold=True)
    lines.append("1. Setup")
    y += 36
    for line in paragraph(n_lines=3, words_per_line=9).split("\n"):
        y = put(d, 50, y, line, 15, s) + 28
        lines.append(line)
    y += 8
    put(d, 30, y, "2. Results", 18, s, bold=True)
    lines.append("2. Results")
    y += 36
    for _ in range(5):
        b = f"- {sentence(5, 8, 1)}"
        y = put(d, 50, y, b, 15, s) + 28
        lines.append(b)
    y += 8
    put(d, 30, y, "3. Conclusion", 18, s, bold=True)
    lines.append("3. Conclusion")
    y += 36
    for line in paragraph(n_lines=2, words_per_line=10, numbers=2).split("\n"):
        y = put(d, 50, y, line, 16, s) + 30
        lines.append(line)
    name = f"report_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# C: key-value forms
for i in range(8):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Configuration Form {i}", 22, s, bold=True)
    lines = [f"Configuration Form {i}"]
    y += 70
    pairs = [
        ("Model Name", f"glm-ocr-v{i}"),
        ("Batch Size", number(1, 64)),
        ("Learning Rate", f"{rng.randint(1,9)}e-{rng.randint(2,6)}"),
        ("Epochs", number(1, 50)),
        ("Max Length", f"{rng.choice([1024, 2048, 4096, 8192])}"),
        ("Weight File", f"checkpoint_{i:04d}.safetensors"),
        ("Device", rng.choice(["cuda:0", "cuda:1", "cpu"])),
        ("Precision", rng.choice(["bf16", "fp16", "int8", "tq1_0"])),
    ]
    for k, v in pairs:
        line = f"{k}: {v}"
        y = put(d, 60, y, line, 16, s, fam="mono")
        y += 38
        lines.append(line)
    name = f"form_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# D: prose with embedded numbers
for i in range(8):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Numerical Notes {i}", 20, s, bold=True)
    y += 70
    lines = [f"Numerical Notes {i}"]
    txt = paragraph(n_lines=7, words_per_line=10, numbers=3)
    for line in txt.split("\n"):
        y = put(d, 40, y, line, 16, s) + 32
        lines.append(line)
    name = f"num_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# E: Q&A pages
for i in range(6):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Frequently Asked Questions {i}", 20, s, bold=True)
    y += 70
    lines = [f"Frequently Asked Questions {i}"]
    for j in range(4):
        q = f"Q{j+1}: {sentence(8, 12, 2)}"
        y = put(d, 30, y, q, 15, s, bold=True) + 20
        lines.append(q)
        a = f"A: {sentence(8, 12, 2)}"
        y = put(d, 40, y, a, 15, s) + 34
        lines.append(a)
        y += 6
    name = f"qa_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# F: bigger data tables (4 cols)
for i in range(6):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Benchmark Results {i}", 22, s, bold=True)
    y += 80
    lines = ["model | dataset | score | latency"]
    hdr = ("model", "dataset", "score", "latency")
    x = 40
    for c in hdr:
        x = put(d, x, y, f"{c:<14}", 16, s, bold=True) + 26
    y += 44
    for _ in range(6):
        row = (
            f"v{i}-{rng.randint(0,9)}",
            rng.choice(["ocr-set", "doc-qa", "ft-bench"]),
            f"{rng.randint(50,99)}.{rng.randint(0,9)}",
            f"{rng.randint(1,5000)} ms",
        )
        x = 40
        for c in row:
            x = put(d, x, y, f"{c:<14}", 16, s) + 26
        y += 40
        lines.append(" | ".join(row))
    name = f"bench_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# G: invoices with tax + totals
for i in range(6):
    im, d, s = new_page()
    y = 50
    put(d, 30, y, f"Invoice {i}0{0}+{i}", 22, s, bold=True)
    y += 60
    lines = [f"Invoice {i}0{0}+{i}"]
    put(d, 30, y, f"Date: {date_short()}", 15, s)
    lines.append(f"Date: {date_short()}")
    y += 44
    for _ in range(5):
        it = f"{rng.choice(WORDS).title()}  x{rng.randint(1,9)}  ${money()}"
        y = put(d, 40, y, it, 16, s, fam="cond") + 34
        lines.append(it)
    y += 6
    sub = money()
    put(d, 40, y, f"Subtotal: ${sub}", 16, s)
    lines.append(f"Subtotal: ${sub}")
    y += 34
    tax = money()
    put(d, 40, y, f"Tax: ${tax}", 16, s)
    lines.append(f"Tax: ${tax}")
    y += 34
    tot = f"{float(float(sub.replace(',', '')) + float(tax.replace(',', ''))):,.2f}"
    put(d, 40, y, f"Total: ${tot}", 18, s, bold=True)
    lines.append(f"Total: ${tot}")
    name = f"inv_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# H: memos
for i in range(6):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"MEMORANDUM {i}", 24, s, bold=True)
    y += 80
    lines = [f"MEMORANDUM {i}"]
    meta = [
        f"To: team-{rng.randint(0,9)}",
        f"From: owner-{rng.randint(0,9)}",
        f"Date: {date_short()}",
        f"Re: {sentence(3, 6, 1)}",
    ]
    for m in meta:
        y = put(d, 40, y, m, 15, s) + 30
        lines.append(m)
    y += 8
    body = paragraph(n_lines=5, words_per_line=9, numbers=1)
    for line in body.split("\n"):
        y = put(d, 40, y, line, 15, s) + 28
        lines.append(line)
    name = f"memo_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# I: config-style blocks (mono)
for i in range(6):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"runner_config_v{i}.yaml", 20, s, bold=True, fam="mono")
    y += 70
    lines = [f"runner_config_v{i}.yaml"]
    cfg = [
        f"model: glm-ocr-v{i}",
        f"quantization: {rng.choice(['tq1_0', 'int8', 'bf16', 'q4_k_m'])}",
        f"batch_size: {number(1, 32)}",
        f"learning_rate: {rng.randint(1,9)}e-{rng.randint(2,6)}",
        f"warmup_steps: {number(100, 2000)}",
        f"gradient_accumulation: {rng.choice([2, 4, 8])}",
        f"seq_len: {rng.choice([2048, 4096, 8192])}",
        f"precision: {rng.choice(['bf16', 'fp16'])}",
        f"max_steps: {number(1000, 90000)}",
        f"eval_interval: {number(50, 500)}",
        f"output_dir: ./checkpoints/v{i}",
    ]
    for c in cfg:
        y = put(d, 40, y, c, 16, s, fam="mono") + 34
        lines.append(c)
    name = f"config_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# J: more Chinese pages w/ numbers and lists
if FONT_CJK != FONT:
    for i in range(6):
        im, d, s = new_page()
        y = 50
        put(d, 30, y, "实验记录", 24, s, bold=True, cjk=True)
        y += 80
        lines = ["实验记录"]
        zh_lines = [
            f"第 {i+1} 组实验使用了 4 块 GPU，总时长 {number(10, 99)} 分钟。",
            f"训练损失从 {number(10,99)}.{number(0,9)} 下降到 {number(1,9)}.{number(0,99)}。",
            f"验证集准确率为 {rng.randint(70,99)}.{rng.randint(0,9)}%，召回率与此相当。",
            f"模型参数量约为 0.9B，量化后体积降至约 150 MB。",
            "推理速度提升明显，延迟由 1200ms 降至 300ms。",
            f"下一步计划调整学习率至 {rng.randint(1,9)}e-{rng.randint(2,5)} 并增加训练轮次。",
        ]
        for line in zh_lines:
            y = put(d, 40, y, line, 18, s, cjk=True) + 42
            lines.append(line)
        y += 10
        put(d, 40, y, "关键指标:", 18, s, bold=True, cjk=True)
        lines.append("关键指标:")
        y += 40
        for _ in range(4):
            b = f"- 指标{_+1}: {number(1, 999)}"
            y = put(d, 60, y, b, 16, s, cjk=True) + 34
            lines.append(b)
        name = f"zh_extra_{i:02d}"
        save(im, name)
        write_label(name, "\n".join(lines))

# K: grade-sheet tables
for i in range(6):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Course Grade Sheet {i}", 22, s, bold=True)
    y += 80
    lines = ["student | project | exam | grade"]
    hdr = ("student", "project", "exam", "grade")
    x = 40
    for c in hdr:
        x = put(d, x, y, f"{c:<14}", 16, s, bold=True) + 26
    y += 44
    grades = ["A", "B", "C", "A", "B"]
    for j in range(5):
        row = (
            f"student{i}{j}",
            f"{rng.randint(50,100)}",
            f"{rng.randint(50,100)}",
            grades[j],
        )
        x = 40
        for c in row:
            x = put(d, x, y, f"{c:<14}", 16, s) + 26
        y += 40
        lines.append(" | ".join(row))
    name = f"grade_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# L: checklists
for i in range(4):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Release Checklist {i}", 22, s, bold=True)
    y += 80
    lines = [f"Release Checklist {i}"]
    for j in range(8):
        done = "[x]" if j % 2 == 0 else "[ ]"
        it = f"{done} {rng.choice(WORDS).title()} {rng.choice(WORDS)} {rng.choice(WORDS)}"
        y = put(d, 50, y, it, 16, s) + 36
        lines.append(it)
    name = f"check_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# M: phase + numbered steps
for i in range(6):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Pipeline Phase {i}", 22, s, bold=True)
    y += 70
    lines = [f"Pipeline Phase {i}"]
    body = paragraph(n_lines=2, words_per_line=9, numbers=1)
    for line in body.split("\n"):
        y = put(d, 40, y, line, 15, s) + 28
        lines.append(line)
    y += 8
    put(d, 30, y, "Steps:", 18, s, bold=True)
    lines.append("Steps:")
    y += 36
    for j in range(6):
        st = f"{j+1}. {sentence(5, 9, 1)}"
        y = put(d, 50, y, st, 16, s) + 30
        lines.append(st)
    name = f"steps_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# N: serif-styled paragraphs
for i in range(6):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Serif Reading Sample {i}", 22, s, bold=True, fam="serif")
    y += 70
    lines = [f"Serif Reading Sample {i}"]
    txt = paragraph(n_lines=7, words_per_line=9, numbers=1)
    for line in txt.split("\n"):
        y = put(d, 40, y, line, 16, s, fam="serif") + 32
        lines.append(line)
    name = f"serif_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

# O: schedule lists
for i in range(4):
    im, d, s = new_page()
    y = 40
    put(d, 30, y, f"Schedule Week {i+1}", 22, s, bold=True)
    y += 80
    lines = [f"Schedule Week {i+1}"]
    for day in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]:
        ev = f"{day}: {sentence(4, 7, 2)}"
        y = put(d, 50, y, ev, 15, s) + 32
        lines.append(ev)
    name = f"sched_{i:02d}"
    save(im, name)
    write_label(name, "\n".join(lines))

import glob
files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(OUT, "*.png")))
print(f"training set written to {os.path.abspath(OUT)}: {len(files)} pages")
print(files)