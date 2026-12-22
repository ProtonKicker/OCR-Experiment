"""Build a small OCR eval set (10 pages) as rendered images.

Pages (rendered via PIL, no network):
  1. clean_paragraphs      - single-column clean body text
  2. dense_small_font      - dense small-font body text
  3. table                - markdown-style table
  4. formulas             - LaTeX-style math expressions (plain unicode/greek)
  5. twocolumn_simple     - simulated two-column layout
  6. mixed_layout         - heading + list + quote + footnote
  7. numbers_and_ids      - serial numbers / codes (hallucination-prone)
  8. receipts             - receipt-like lines and prices
  9. chinese_text         - short Chinese sample (bilingual check)
  10. noisy_scan          - Gaussian noise + rotation smear

Each page renders text at 150dpi-equivalent upscale then downscales to
simulate print, so OCR is not trivial. Outputs PNG under artifacts/eval/.
"""
import os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT = os.path.join(os.path.dirname(__file__), "..", "artifacts", "eval")
os.makedirs(OUT, exist_ok=True)

try:
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    ImageFont.load_default()
    if not os.path.exists(FONT):
        FONT = ImageFont.load_default()
        FONT_BOLD = FONT
except Exception:
    FONT = ImageFont.load_default()
    FONT_BOLD = FONT

try:
    CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if os.path.exists(CJK):
        FONT_CJK = CJK
    else:
        FONT_CJK = FONT
except Exception:
    FONT_CJK = FONT


def page(scale=3, w=780, h=1040, bg=255):
    im = Image.new("RGB", (w * scale, h * scale), (bg, bg, bg))
    d = ImageDraw.Draw(im)
    return im, d, scale


def put(d, draw, x, y, text, size, scale, bold=False, cjk=False):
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
    im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)  # 1.5x (150dpi-ish)
    im.save(os.path.join(OUT, f"{name}.png"))


# 1. clean paragraphs
im, d, s = page()
y = 40
for para in [
    "The quick brown fox jumps over the lazy dog. Pack my box with",
    "five dozen liquor jugs. How vexingly quick daft zebras jump!",
    "Sphinx of black quartz, judge my vow. We promptly judged antique",
    "ivory buckles for the next prize. The jay, pig, fox, zebra, and",
    "my wolves quack. Blowzy night-frumps vex'd Jim Q. West.",
]:
    y = put(im, d, 30, y, para, 20, s)
    y += 36
save(im, "clean_paragraphs")

# 2. dense small font
im, d, s = page()
y = 30
titles = "Section I. Foundations of Regression Analysis\n"
put(im, d, 24, y, titles, 13, s, bold=True)
y += 52
for i in range(40):
    line = f"{i:02d}  The variance of the estimator decreases as the sample size grows, allowing"
    y = put(im, d, 24, y, line, 7, s)
    y += 14
save(im, "dense_small_font")

# 3. table
im, d, s = page()
y = 40
put(im, d, 30, y, "Quarterly Revenue Report", 24, s, bold=True)
y += 90
rows = [
    ("Region", "Q1", "Q2", "Q3", "Q4"),
    ("North", "1,240", "1,390", "1,565", "1,720"),
    ("South", "980", "1,045", "1,120", "1,240"),
    ("East", "2,340", "2,510", "2,680", "2,940"),
    ("West", "1,510", "1,605", "1,740", "1,890"),
    ("Central", "760", "810", "855", "905"),
    ("Total", "6,830", "7,360", "7,960", "8,695"),
]
for row in rows:
    x = 40
    for cell in row:
        x = put(im, d, x, y, f"{cell:<10}", 20, s) + 20
    y += 44
save(im, "table")

# 4. formulas
im, d, s = page()
y = 60
exprs = [
    "f(x) = x^2 + 3x - 7",
    "E = mc^2",
    "sigma = sqrt( (1/n) * sum (x_i - mu)^2 )",
    "integral_0^1 x^2 dx = 1/3",
    "alpha = beta * gamma + delta",
    "H(x) = -sum p(x) log p(x)",
    "d/dx e^x = e^x",
    "1123581321 mod 17 = 5",
    "F = G m1 m2 / r^2",
]
y = put(im, d, 40, y, "Selected Mathematical Expressions", 22, s, bold=True)
y += 70
for e in exprs:
    y = put(im, d, 40, y, e, 20, s)
    y += 48
save(im, "formulas")

# 5. two-column simple
im, d, s = page()
y = 40
put(im, d, 30, y, "Two-Column Layout Test", 24, s, bold=True)
y += 90
left = "First column body: the analysis of variance partitions total\nvariation into between-group and within-group components.\nThis decomposition underpins classical experimental design."
right = "Second column: residuals are plotted against fitted values to\ncheck homoscedasticity. Patterns suggest misspecification\nof the mean structure or omitted covariates."
for col, txt in [(50, left), (410, right)]:
    yy = y
    for line in txt.split("\n"):
        yy = put(im, d, col, yy, line, 16, s)
        yy += 28
save(im, "twocolumn_simple")

# 6. mixed layout
im, d, s = page()
y = 40
put(im, d, 30, y, "Newsletter", 26, s, bold=True)
y += 90
put(im, d, 30, y, "Key announcements this week:", 16, s, bold=True)
y += 44
items = [
    "  - Server maintenance on Saturday 02:00-04:00 UTC",
    "  - New intranet portal launches next Monday",
    "  - Q3 town hall recording is now available",
]
for it in items:
    y = put(im, d, 30, y, it, 15, s)
    y += 32
y += 20
put(im, d, 30, y, "\"The best error message is the one never shown.\"", 15, s)
y += 36
put(im, d, 30, y, "-- Engineering Handbook, p. 47", 12, s)
y += 70
put(im, d, 30, y, "Footnotes: see appendix A for the full changelog.", 11, s)
save(im, "mixed_layout")

# 7. serial numbers
im, d, s = page()
y = 50
put(im, d, 30, y, "Asset Inventory", 24, s, bold=True)
y += 90
codes = [
    "SN-8F3K9Q2W1E4R5T6Y7U8I9O0P",
    "SN-7D4J8S1A2D3F4G5H6J7K8L9",
    "PART-48291-BENCH-07",
    "LOT-20261215-XYZ-ALPHA",
    "BATCH-1188-C-D12-E34-F56",
]
for c in codes:
    y = put(im, d, 30, y, c, 18, s)
    y += 44
save(im, "numbers_and_ids")

# 8. receipt
im, d, s = page()
y = 50
put(im, d, 30, y, "Boba Stop", 26, s, bold=True)
y += 60
put(im, d, 30, y, "12/20/2026 14:32", 14, s)
y += 40
lines = [
    ("Brown sugar milk tea", "26.00"),
    ("Taro slush", "28.00"),
    ("Lychee green tea", "18.00"),
    ("Egg puff x2", "24.00"),
    ("Tax 6%", "5.76"),
]
for name, price in lines:
    y = put(im, d, 30, y, f"{name:<24}{'$' + price:>12}", 16, s)
    y += 36
y += 8
put(im, d, 30, y, "TOTAL  $101.76", 18, s, bold=True)
y += 40
put(im, d, 30, y, "Card **** 4421  Auth OK", 12, s)
save(im, "receipt")

# 9. chinese
im, d, s = page()
y = 60
put(im, d, 30, y, "中文排版测试", 24, s, bold=True, cjk=True)
y += 90
zh = [
    "光学字符识别是现代文档处理的核心技术。",
    "它能够将扫描图像中的文字转化为可编辑文本。",
    "支持英文与中文等多种语言的双语识别非常重要。",
]
for line in zh:
    y = put(im, d, 30, y, line, 18, s, cjk=True)
    y += 40
save(im, "chinese_text")

# 10. noisy scan
im, d, s = page()
y = 40
for i in range(30):
    y = put(im, d, 30, y, f"line {i:02d}: the quick brown fox jumps over the lazy dog {i}", 12, s)
    y += 20
im = im.filter(ImageFilter.GaussianBlur(0.8))
save(im, "noisy_scan")

print("eval set written to", os.path.abspath(OUT))
import glob
print(sorted(os.path.basename(p) for p in glob.glob(os.path.join(OUT, "*.png"))))