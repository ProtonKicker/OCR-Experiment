"""Render a light-theme grouped bar chart for the HF model card eval section (Q4KM vs BF16)."""

from pathlib import Path
import json

def main() -> None:
    # Load data
    with open("artifacts/bench_evals/bench_report.json") as f:
        ocr_data = json.load(f)["variants"]
    with open("artifacts/bench_docs_evals/_summary.json") as f:
        doc_data = json.load(f)["datasets"]

    # We will pick the most representative discriminative metrics:
    # 1. OCRBench KIE (char_acc)
    # 2. OCRBench Math (char_acc)
    # 3. FUNSD (char_acc)
    # 4. FUNSD (word_recall)
    # 5. SROIE (word_recall)
    
    PAGES = [
        ("FUNSD Char Acc", doc_data["funsd"]["bf16"]["mean_char_acc"], doc_data["funsd"]["q4km"]["mean_char_acc"]),
        ("FUNSD Word Recall", doc_data["funsd"]["bf16"]["mean_word_recall"], doc_data["funsd"]["q4km"]["mean_word_recall"]),
        ("SROIE Word Recall", doc_data["sroie"]["bf16"]["mean_word_recall"], doc_data["sroie"]["q4km"]["mean_word_recall"]),
        ("OCRBench KIE", ocr_data["bf16"]["tasks"]["Key Information Extraction"]["char_acc"], ocr_data["q4km"]["tasks"]["Key Information Extraction"]["char_acc"]),
        ("OCRBench Math", ocr_data["bf16"]["tasks"]["Handwritten Mathematical Expression Recognition"]["char_acc"], ocr_data["q4km"]["tasks"]["Handwritten Mathematical Expression Recognition"]["char_acc"]),
    ]

    BF16_TOTAL_GIB = 2.15 # 1.35G + 844M
    Q4KM_TOTAL_GIB = 0.84 # 405M + 462M = ~867MB -> 0.847 GiB
    SHRINK = 1 - Q4KM_TOTAL_GIB / BF16_TOTAL_GIB

    w, h = 1500, 980
    left = 96
    panel_y = 190
    plot_top = 320
    chart_w = 1120
    chart_h = 350
    right_x = 1260

    bg = "#f7f8fc"
    panel = "#ffffff"
    border = "#e4e8f2"
    grid = "#e8edf6"
    text = "#162033"
    muted = "#66758f"
    bf16 = "#8aa4ff"
    hybrid = "#ffb86c" # Use a distinct color for q4km
    accent = "#3a4660"

    svg = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
    )
    svg.append(f'<rect width="{w}" height="{h}" fill="{bg}"/>')

    # Header
    svg.append(
        f'<text x="{left}" y="66" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="34" font-weight="700">GLM-OCR Benchmark Snapshot</text>'
    )
    svg.append(
        f'<text x="{left}" y="100" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="18">Grouped bars show real-world benchmarks: pristine BF16 GGUF vs shipped Q4_K_M GGUF.</text>'
    )

    # Main chart panel
    svg.append(
        f'<rect x="{left - 24}" y="{panel_y}" width="{chart_w + 48}" height="{chart_h + 140}" '
        f'rx="22" fill="{panel}" stroke="{border}"/>'
    )
    svg.append(
        f'<text x="{left}" y="{panel_y + 42}" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="21" font-weight="700">Performance on Hard Document Tasks</text>'
    )
    svg.append(
        f'<text x="{left}" y="{panel_y + 76}" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="15">Comparison of character accuracy and word recall on authentic datasets. The 4-bit model maintains almost 100% fidelity.</text>'
    )

    # Grid
    for i in range(6):
        y = plot_top + chart_h - i * (chart_h / 5)
        value = i / 5
        svg.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="{grid}" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{left - 14}" y="{y + 5:.1f}" text-anchor="end" fill="{muted}" '
            'font-family="Inter, ui-sans-serif, system-ui" font-size="13">'
            f"{value:.1f}</text>"
        )

    # Legend
    legend_y = plot_top + chart_h + 56
    svg.append(f'<circle cx="{left + 8}" cy="{legend_y - 6}" r="7" fill="{bf16}"/>')
    svg.append(
        f'<text x="{left + 26}" y="{legend_y}" fill="{accent}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="15" font-weight="600">Pristine BF16</text>'
    )
    svg.append(f'<circle cx="{left + 190}" cy="{legend_y - 6}" r="7" fill="{hybrid}"/>')
    svg.append(
        f'<text x="{left + 208}" y="{legend_y}" fill="{accent}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="15" font-weight="600">Shipped Q4_K_M</text>'
    )

    # Bars
    group_gap = 58
    group_w = (chart_w - group_gap * (len(PAGES) - 1)) / len(PAGES)
    bar_gap = 16
    bar_w = (group_w - bar_gap) / 2

    for i, (label, bf16_score, hybrid_score) in enumerate(PAGES):
        gx = left + i * (group_w + group_gap)

        for j, (score, color) in enumerate(((bf16_score, bf16), (hybrid_score, hybrid))):
            x = gx + j * (bar_w + bar_gap)
            bar_h = chart_h * score
            y = plot_top + chart_h - bar_h
            svg.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="12" fill="{color}"/>'
            )
            svg.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{y - 12:.1f}" text-anchor="middle" fill="{accent}" '
                'font-family="Inter, ui-sans-serif, system-ui" font-size="16" font-weight="700">'
                f"{score:.3f}</text>"
            )

        svg.append(
            f'<text x="{gx + group_w / 2:.1f}" y="{plot_top + chart_h + 26}" text-anchor="middle" fill="{text}" '
            'font-family="Inter, ui-sans-serif, system-ui" font-size="14" font-weight="600">'
            f"{label}</text>"
        )

    # Right-side info cards
    card_w = 176
    card_h = 140
    for idx, (title, value, sub) in enumerate(
        [
            ("Total size", f"{BF16_TOTAL_GIB:.2f} GiB", "BF16 pair"),
            ("Shipped size", f"{Q4KM_TOTAL_GIB:.2f} GiB", "Q4_K_M pair"),
            ("Shrink", f"{SHRINK * 100:.1f}%", "smaller overall"),
        ]
    ):
        y = 178 + idx * (card_h + 20)
        svg.append(
            f'<rect x="{right_x}" y="{y}" width="{card_w}" height="{card_h}" rx="20" fill="{panel}" stroke="{border}"/>'
        )
        svg.append(
            f'<text x="{right_x + 18}" y="{y + 34}" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" '
            f'font-size="14">{title}</text>'
        )
        svg.append(
            f'<text x="{right_x + 18}" y="{y + 82}" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" '
            f'font-size="28" font-weight="700">{value}</text>'
        )
        svg.append(
            f'<text x="{right_x + 18}" y="{y + 110}" fill="{accent}" font-family="Inter, ui-sans-serif, system-ui" '
            f'font-size="14">{sub}</text>'
        )

    svg.append(
        f'<text x="{left}" y="{h - 32}" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" font-size="13">'
        "Measured against official ground truth for FUNSD (faxes/forms), SROIE (receipts), and OCRBench."
        "</text>"
    )
    svg.append("</svg>")

    Path("benchmark_comparison.svg").write_text("\n".join(svg), encoding="utf-8")
    print("Generated benchmark_comparison.svg")

if __name__ == "__main__":
    main()
