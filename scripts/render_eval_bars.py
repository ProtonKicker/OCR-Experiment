"""Render a light-theme grouped bar chart for the HF model card eval section."""

from pathlib import Path


PAGES = [
    ("receipt", 1.000, 0.945),
    ("numbers_and_ids", 1.000, 0.847),
    ("clean_paragraphs", 1.000, 0.811),
    ("twocolumn_simple", 1.000, 0.702),
    ("table", 1.000, 0.613),
]

BF16_TOTAL_GIB = 2.23
HYBRID_TOTAL_GIB = 1.09
SHRINK = 1 - HYBRID_TOTAL_GIB / BF16_TOTAL_GIB


def main() -> None:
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
    hybrid = "#59c9b6"
    accent = "#3a4660"

    svg = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
    )
    svg.append(f'<rect width="{w}" height="{h}" fill="{bg}"/>')

    # Header
    svg.append(
        f'<text x="{left}" y="66" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="34" font-weight="700">GLM-OCR Eval Snapshot</text>'
    )
    svg.append(
        f'<text x="{left}" y="100" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="18">Grouped bars show each page side by side: pristine BF16 GGUF vs shipped hybrid GGUF.</text>'
    )

    # Main chart panel
    svg.append(
        f'<rect x="{left - 24}" y="{panel_y}" width="{chart_w + 48}" height="{chart_h + 140}" '
        f'rx="22" fill="{panel}" stroke="{border}"/>'
    )
    svg.append(
        f'<text x="{left}" y="{panel_y + 42}" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="21" font-weight="700">Output similarity vs pristine BF16</text>'
    )
    svg.append(
        f'<text x="{left}" y="{panel_y + 76}" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" '
        'font-size="15">BF16 is the reference baseline at 1.000 for every page. Hybrid bars show how closely the shipped model tracks it.</text>'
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
        'font-size="15" font-weight="600">Shipped hybrid</text>'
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
            ("Shipped size", f"{HYBRID_TOTAL_GIB:.2f} GiB", "hybrid pair"),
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
        "Measured from the same llama.cpp OCR prompt. Hybrid match scores compare shipped model text against pristine BF16 output."
        "</text>"
    )
    svg.append("</svg>")

    Path("/tmp/eval_side_by_side.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    main()
