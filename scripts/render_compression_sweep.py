"""Render a light-theme two-panel grouped bar chart for the GLM-OCR compression sweep.

Panel A: vision mmproj quantization (decoder fixed = Q4_K_M).
Panel B: decoder low-bit quantization (vision fixed = q8_0), collapsed variants in red.

Both panels plot FUNSD char_acc (the discriminating authentic-document metric),
with BF16 and shipped baselines as reference markers.
"""
from html import escape
from pathlib import Path

# ---- data ----
VISION = [
    ("q8_0\n(shipped)", 462, 0.629, "baseline"),
    ("Q6_K", 363, 0.623, "ok"),
    ("Q5_K_M", 327, 0.644, "ok"),
    ("Q4_K_M", 293, 0.627, "ok"),
    ("Q4_0", 259, 0.590, "bad"),
]
DECODER = [
    ("BF16", 1350, 0.637, "ref"),
    ("Q4_K_M\n(shipped)", 401, 0.629, "baseline"),
    ("Q4_K_S", 389, 0.624, "ok"),
    ("Q4_0", 388, 0.633, "ok"),
    ("Q3_K_S", 313, 0.638, "ok"),
    ("IQ3_M", 325, 0.628, "ok"),
    ("IQ3_XXS", 278, 0.604, "ok"),
    ("Q2_K", 275, 0.599, "ok"),
    ("IQ2_XS+\nlmhead8", 325, 0.509, "bad"),
    ("IQ2_XS", 229, 0.453, "bad"),
    ("IQ2_XXS", 215, 0.188, "collapsed"),
    ("IQ1_S", 191, 0.112, "collapsed"),
]

w, h = 1500, 1280
bg = "#f7f8fc"
panel = "#ffffff"
border = "#e4e8f2"
grid = "#e8edf6"
text = "#162033"
muted = "#66758f"
ref_col = "#b9c2d4"      # BF16 reference (grey)
base_col = "#3d5afe"     # shipped baseline (indigo)
ok_col = "#2fb380"       # holds (teal)
bad_col = "#ff8a3d"      # degraded (orange)
collapsed_col = "#d95f6e"  # collapsed (red)

left, right = 120, 1380
plot_w = right - left
YMAX = 0.70


def wrap_lines(text, max_chars):
    """Wrap text for SVG labels without depending on browser text layout."""
    chunks = []
    for raw_line in text.split("\n"):
        words = raw_line.split()
        if not words:
            chunks.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = word
        chunks.append(current)
    return chunks


def add_text_block(svg, x, y, lines, *, size, weight="400", fill=text, line_gap=6):
    """Draw a left-aligned multi-line text block and return the next y position."""
    step = size + line_gap
    for idx, line in enumerate(lines):
        svg.append(
            f'<text x="{x}" y="{y + idx * step}" fill="{fill}" '
            f'font-family="Inter, ui-sans-serif, system-ui" font-size="{size}" '
            f'font-weight="{weight}">{escape(line)}</text>'
        )
    return y + len(lines) * step


def bar_positions(n):
    """Return (x, w, step) for n bars across [left, right]."""
    gapx = 16
    total_inner = plot_w - gapx * (n - 1)
    w = total_inner / n
    step = w + gapx
    return w, step


def add_panel(svg, y0, panel_h, title, sub, data, ylabel):
    title_lines = wrap_lines(title, 58)
    sub_lines = wrap_lines(sub, 110)
    header_y = y0 + 34
    after_title = add_text_block(svg, left, header_y, title_lines, size=22, weight="700")
    after_sub = add_text_block(
        svg,
        left,
        after_title + 4,
        sub_lines,
        size=14,
        fill=muted,
    )
    top = after_sub + 18
    plot_bottom = y0 + panel_h - 56
    plot_h = plot_bottom - top
    # panel bg
    svg.append(
        f'<rect x="{left - 26}" y="{y0 - 10}" width="{plot_w + 52}" '
        f'height="{panel_h + 30}" rx="22" fill="{panel}" stroke="{border}"/>'
    )
    # gridlines
    n = len(data)
    w, step = bar_positions(n)
    for i in range(8):
        acc = YMAX * i / 7
        yy = plot_bottom - plot_h * (acc / YMAX)
        svg.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="{grid}" stroke-width="1"/>')
        svg.append(f'<text x="{left - 12}" y="{yy + 5:.1f}" text-anchor="end" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" font-size="12">{acc:.2f}</text>')
    svg.append(f'<text x="{left - 70}" y="{top + plot_h / 2:.0f}" text-anchor="middle" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="14" font-weight="600" transform="rotate(-90 {left - 70} {top + plot_h / 2:.0f})">{ylabel}</text>')
    # bars
    for i, (label, mib, acc, kind) in enumerate(data):
        gx = left + i * step
        bw = w
        bar_h = plot_h * (acc / YMAX)
        yy = plot_bottom - bar_h
        col = {"ref": ref_col, "baseline": base_col, "ok": ok_col, "bad": bad_col, "collapsed": collapsed_col}[kind]
        svg.append(f'<rect x="{gx:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="10" fill="{col}"/>')
        svg.append(f'<text x="{gx + bw / 2:.1f}" y="{yy - 10:.1f}" text-anchor="middle" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="15" font-weight="700">{acc:.3f}</text>')
        parts = wrap_lines(label, 11)
        ty = plot_bottom + 24
        for p in parts:
            svg.append(f'<text x="{gx + bw / 2:.1f}" y="{ty}" text-anchor="middle" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="13" font-weight="600">{escape(p)}</text>')
            ty += 16
        svg.append(f'<text x="{gx + bw / 2:.1f}" y="{ty + 6}" text-anchor="middle" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" font-size="11">{mib} MiB</text>')
    return plot_bottom


svg = []
svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">')
svg.append(f'<rect width="{w}" height="{h}" fill="{bg}"/>')

svg.append(f'<text x="{left}" y="62" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="34" font-weight="700">GLM-OCR Compression Sweep</text>')
svg.append(f'<text x="{left}" y="96" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" font-size="18">FUNSD character accuracy after vision and decoder quantization sweeps on 21 real scanned forms.</text>')

# Panel A
pb_a = add_panel(svg, 150, 420, "Vision encoder (mmproj) quantization - decoder fixed at Q4_K_M",
                 "Vision tolerates q5_k_m for free; only q4_0 meaningfully hurts documents.",
                 VISION, "FUNSD char acc")

# Panel B
pb_b = add_panel(svg, 650, 470, "Decoder low-bit quantization - vision fixed at q8_0",
                 "Sub-2.3 bpw collapses from residual-stream error compounding. Q3_K_S and IQ3_M are the smallest coherent points.",
                 DECODER, "FUNSD char acc")

# Legend (shared)
ly = h - 96
svg.append(f'<circle cx="{left + 10}" cy="{ly - 6}" r="7" fill="{base_col}"/>')
svg.append(f'<text x="{left + 26}" y="{ly}" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="14">Shipped / baseline</text>')
svg.append(f'<circle cx="{left + 240}" cy="{ly - 6}" r="7" fill="{ok_col}"/>')
svg.append(f'<text x="{left + 256}" y="{ly}" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="14">Holds quality</text>')
svg.append(f'<circle cx="{left + 420}" cy="{ly - 6}" r="7" fill="{bad_col}"/>')
svg.append(f'<text x="{left + 436}" y="{ly}" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="14">Degraded</text>')
svg.append(f'<circle cx="{left + 580}" cy="{ly - 6}" r="7" fill="{collapsed_col}"/>')
svg.append(f'<text x="{left + 596}" y="{ly}" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="14">Collapsed</text>')
svg.append(f'<circle cx="{left + 770}" cy="{ly - 6}" r="7" fill="{ref_col}"/>')
svg.append(f'<text x="{left + 786}" y="{ly}" fill="{text}" font-family="Inter, ui-sans-serif, system-ui" font-size="14">BF16 reference</text>')
svg.append(f'<text x="{right}" y="{ly + 22}" text-anchor="end" fill="{muted}" font-family="Inter, ui-sans-serif, system-ui" font-size="13">Bar labels = FUNSD char_acc; below each bar = model size (MiB)</text>')

svg.append("</svg>")

out = Path("benchmarks/compression_sweep.svg")
out.write_text("\n".join(svg), encoding="utf-8")
print("wrote", out)
