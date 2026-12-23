"""Emit ground-truth reference text for each eval page.

The pages in artifacts/eval/*.png were generated deterministically by
scripts/build_evalset.py. This script reconstructs the exact text that was
rendered into each image and writes artifacts/eval/{name}.txt so we can score
OCR output against true ground truth.
"""
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "artifacts", "eval")
os.makedirs(OUT, exist_ok=True)

REFS = {}

REFS["clean_paragraphs"] = "\n".join([
    "The quick brown fox jumps over the lazy dog. Pack my box with",
    "five dozen liquor jugs. How vexingly quick daft zebras jump!",
    "Sphinx of black quartz, judge my vow. We promptly judged antique",
    "ivory buckles for the next prize. The jay, pig, fox, zebra, and",
    "my wolves quack. Blowzy night-frumps vex'd Jim Q. West.",
])

REFS["dense_small_font"] = "\n".join(
    ["Section I. Foundations of Regression Analysis"]
    + [f"{i:02d}  The variance of the estimator decreases as the sample size grows, allowing"
       for i in range(40)]
)

REFS["table"] = "\n".join([
    "Quarterly Revenue Report",
    "Region     Q1        Q2        Q3        Q4",
    "North      1,240     1,390     1,565     1,720",
    "South      980       1,045     1,120     1,240",
    "East       2,340     2,510     2,680     2,940",
    "West       1,510     1,605     1,740     1,890",
    "Central    760       810       855       905",
    "Total      6,830     7,360     7,960     8,695",
])

REFS["formulas"] = "\n".join([
    "Selected Mathematical Expressions",
    "f(x) = x^2 + 3x - 7",
    "E = mc^2",
    "sigma = sqrt( (1/n) * sum (x_i - mu)^2 )",
    "integral_0^1 x^2 dx = 1/3",
    "alpha = beta * gamma + delta",
    "H(x) = -sum p(x) log p(x)",
    "d/dx e^x = e^x",
    "1123581321 mod 17 = 5",
    "F = G m1 m2 / r^2",
])

REFS["twocolumn_simple"] = "\n".join([
    "Two-Column Layout Test",
    "First column body: the analysis of variance partitions total",
    "variation into between-group and within-group components.",
    "This decomposition underpins classical experimental design.",
    "Second column: residuals are plotted against fitted values to",
    "check homoscedasticity. Patterns suggest misspecification",
    "of the mean structure or omitted covariates.",
])

REFS["mixed_layout"] = "\n".join([
    "Newsletter",
    "Key announcements this week:",
    "  - Server maintenance on Saturday 02:00-04:00 UTC",
    "  - New intranet portal launches next Monday",
    "  - Q3 town hall recording is now available",
    '"The best error message is the one never shown."',
    "-- Engineering Handbook, p. 47",
    "Footnotes: see appendix A for the full changelog.",
])

REFS["numbers_and_ids"] = "\n".join([
    "Asset Inventory",
    "SN-8F3K9Q2W1E4R5T6Y7U8I9O0P",
    "SN-7D4J8S1A2D3F4G5H6J7K8L9",
    "PART-48291-BENCH-07",
    "LOT-20261215-XYZ-ALPHA",
    "BATCH-1188-C-D12-E34-F56",
])

REFS["receipt"] = "\n".join([
    "Boba Stop",
    "12/20/2026 14:32",
    "Brown sugar milk tea            $26.00",
    "Taro slush                      $28.00",
    "Lychee green tea                $18.00",
    "Egg puff x2                     $24.00",
    "Tax 6%                           $5.76",
    "TOTAL  $101.76",
    "Card **** 4421  Auth OK",
])

REFS["chinese_text"] = "\n".join([
    "中文排版测试",
    "光学字符识别是现代文档处理的核心技术。",
    "它能够将扫描图像中的文字转化为可编辑文本。",
    "支持英文与中文等多种语言的双语识别非常重要。",
])

REFS["noisy_scan"] = "\n".join(
    [f"line {i:02d}: the quick brown fox jumps over the lazy dog {i}" for i in range(30)]
)

n = 0
for name, text in REFS.items():
    p = os.path.join(OUT, name + ".txt")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    n += 1
print(f"wrote {n} reference files to {os.path.abspath(OUT)}")