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

try:
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if not os.path.exists(FONT):
        FONT = ImageFont.load_default()
        FONT_BOLD = FONT
except Exception:
    FONT = ImageFont.load_default()
    FONT_BOLD = FONT
try:
    CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    FONT_CJK = CJK if os.path.exists(CJK) else FONT
except Exception:
    FONT_CJK = FONT

rng = random.Random(20261223)


def new_page(scale=3, w=780, h=1040, bg=255):
    im = Image.new("RGB", (w * scale, h * scale), (bg, bg, bg))
    return im, ImageDraw.Draw(im), scale


def put(draw, x, y, text, size, scale, bold=False, cjk=False):
    f = FONT_BOLD if bold else FONT
    if cjk:
        f = FONT_CJK
    try:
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
]


def paragraph(n_lines=4, words_per_line=9):
    lines = []
    for _ in range(n_lines):
        w = [rng.choice(WORDS) for _ in range(words_per_line)]
        lines.append(" ".join(w) + ".")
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

import glob
files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(OUT, "*.png")))
print(f"training set written to {os.path.abspath(OUT)}: {len(files)} pages")
print(files)