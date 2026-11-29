#!/usr/bin/env python3
"""Build the PNAS main and SI figures from authoritative retained artifacts."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cairosvg
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, FancyArrow, FancyArrowPatch, FancyBboxPatch, Polygon
import paper_sources as sources
from paper_licensed_art import embed_licensed_art
from paper_vector_diagrams import context as draw_context_art
from paper_vector_diagrams import draw_motif
from paper_vector_diagrams import duplex as draw_duplex_art

ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = ["Artery", "Brain", "Liver", "MuscleSkeletal", "Combined"]
CONTEXT_LABELS = {
    "Artery": "Artery",
    "Brain": "Brain",
    "Liver": "Liver",
    "MuscleSkeletal": "Skeletal muscle",
    "Combined": "Combined",
}
COLORS = {
    "navy": "#143642",
    "blue": "#2166AC",
    "sky": "#67A9CF",
    "teal": "#138D90",
    "green": "#2A9D67",
    "amber": "#D99000",
    "red": "#C64242",
    "purple": "#7562A8",
    "gray": "#68737D",
    "light": "#E8EEF1",
    "pale_blue": "#E7F1F7",
    "pale_green": "#E9F5EE",
    "pale_amber": "#FFF4D9",
    "pale_red": "#FAE9E8",
    "ink": "#172126",
    # Figure 1: one colour per searched scale (biology in blues, analytical axes in berry reds), kept clear of the
    # outcome colours green / amber / red / gray.
    "scale_substrate": "#1F3F8F",
    "scale_context": "#2A7FD4",
    "scale_target": "#4CB8E4",
    "scale_dependence": "#8A2D7F",
    "scale_modeling": "#E0609C",
    "text": "#222222",
    "text_muted": "#666666",
    "step": "#F1F2F3",
    "flow_arrow": "#D5D9DD",
    "rule": "#8A8A8A",
    "edge_light": "#C9CFD4",
    # Figure 2: validation split (a lighter step of the development teal) and the held-out test.
    "teal_light": "#5FB0B2",
    "held_out": "#2E3338",
    # Figure 3: lineage marks and status bands.
    "lineage_nonhuman": "#E69F00",
    "lineage_cross": "#8C8C8C",
    "band_human": "#EAF1F7",
    "band_nonhuman": "#F4F4F4",
    "grid": "#E3E3E3",
    # Figure 4: one colour per human endpoint and the development band.
    "tissue_artery": "#D55E00",
    "tissue_brain": "#7E57C2",
    "tissue_liver": "#8C510A",
    "tissue_muscle": "#009E73",
    "tissue_combined": "#3B3E46",
    "band_development": "#F4F4F4",
    # Figure 5: one colour per metric, paired with a marker shape (AUROC circle, AUPRC square,
    # F1 diamond); the small arrows under panel A's step notes; the neutral marker of panel D's tissue key.
    "metric_auroc": "#222222",
    "metric_auprc": "#E69F00",
    "metric_f1": "#CC79A7",
    "step_note_arrow": "#9A9A9A",
    "key_marker": "#555555",
    # Figure 6: AdarEdit's mark in panel E (the selected predictor uses the green of panel B), one icon colour per animal, the
    # icons' eyes and the line joining the two models.
    "model_adaredit": "#8C8C8C",
    "species_octopus": "#D55E00",
    "species_acorn_worm": "#0072B2",
    "species_sea_urchin": "#009E73",
    "icon_eye": "#333333",
    "dumbbell_line": "#D4D4D4",
    # Figure 4A: the fixed 10-N separator, DNA/RNA backbones and their base ticks, and the wedge from the genomic
    # spacing to the separator.
    "separator": "#5B6168",
    "strand": "#A9B8C2",
    "strand_rung": "#C9D3DA",
    "spacing_wedge": "#FBEFD6",
}


def configure() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "sans-serif"],
            "font.cursive": ["Nimbus Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Nimbus Sans",
            "mathtext.it": "Nimbus Sans:italic",
            "mathtext.bf": "Nimbus Sans:bold",
            "font.size": 8.2,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.hashsalt": "ADARPro-2026",
            "svg.fonttype": "none",
            "savefig.dpi": 450,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def add_asset(axis, name, bounds, **kwargs):
    """Place a credited SVG illustration or a native scientific diagram."""
    return draw_motif(axis, name, bounds, **kwargs)


def section_rule(
    axis: plt.Axes,
    x: float,
    y: float,
    width: float,
    title: str,
    color: str,
    detail: str | None = None,
) -> None:
    """Draw a compact editorial label with a colored hierarchy rule."""
    axis.plot([x, x + width], [y, y], color=color, lw=2.1, solid_capstyle="round")
    axis.text(
        x,
        y - 0.025,
        title,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color=COLORS["ink"],
    )
    if detail:
        axis.text(
            x,
            y - 0.075,
            detail,
            ha="left",
            va="top",
            fontsize=6.2,
            color=COLORS["gray"],
            linespacing=1.25,
        )


def panel_label(axis: plt.Axes, value: str) -> None:
    axis.text(
        -0.07,
        1.04,
        value,
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="right",
        va="bottom",
    )


def clean_axis(axis: plt.Axes, grid_axis: str | None = "x") -> None:
    axis.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        axis.grid(axis=grid_axis, color="#D8DEE2", linewidth=0.55, zorder=0)
    axis.set_axisbelow(True)


def draw_rna_duplex(
    axis: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    height: float,
    color: str,
    *,
    target_color: str | None = None,
    partner_color: str | None = None,
    n_pairs: int = 11,
    linewidth: float = 1.0,
) -> tuple[float, float]:
    """Draw a compact, explicitly paired RNA duplex in axis coordinates."""
    x = np.linspace(x0, x1, n_pairs)
    phase = np.linspace(0, 2 * np.pi, n_pairs)
    top = y + height / 2 + 0.06 * height * np.sin(phase)
    bottom = y - height / 2 + 0.06 * height * np.sin(phase)
    axis.plot(x, top, color=color, lw=linewidth, solid_capstyle="round", zorder=3)
    axis.plot(x, bottom, color=color, lw=linewidth, solid_capstyle="round", zorder=3)
    target_index = n_pairs // 2
    for index, (xpos, y_top, y_bottom) in enumerate(zip(x, top, bottom)):
        axis.plot(
            [xpos, xpos],
            [y_bottom, y_top],
            color="#9AAAB2",
            lw=max(0.45, linewidth * 0.55),
            zorder=2,
        )
        radius = 0.007 if index == target_index else 0.0046
        axis.add_patch(
            Circle(
                (xpos, y_top),
                radius,
                facecolor=(
                    target_color
                    if index == target_index and target_color is not None
                    else "white"
                ),
                edgecolor=color,
                lw=0.65,
                zorder=4,
            )
        )
        axis.add_patch(
            Circle(
                (xpos, y_bottom),
                radius,
                facecolor=(
                    partner_color
                    if index == target_index and partner_color is not None
                    else "white"
                ),
                edgecolor=color,
                lw=0.65,
                zorder=4,
            )
        )
    return x[target_index], top[target_index]


def _verify_vector_only(svg_path: Path) -> None:
    # Preserve the established SVG serialization for unchanged quantitative
    # panels; this parses native vectors and does not import or trace artwork.
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(svg_path)
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)
    markup = svg_path.read_text(encoding="utf-8")
    if "<image" in markup or "data:image" in markup:
        raise RuntimeError(f"Embedded raster content in {svg_path}")


# PNAS: "Numbers, letters, and symbols should be no smaller than 6 points". Main figures print at these widths
# (main.tex \includesvg width as a fraction of \textwidth = 512 TeX pt); bbox_inches="tight" pads each side.
MAIN_FIGURE_PRINT_FRACTION = {
    "figure0_search_space": 1.0,
    "figure1_systematic_dissection": 1.0,
    "figure2_sequence_scope": 1.0,
    "figure2_evidence_map": 0.98,
    "figure3_organizing_principles": 1.0,
    "figure4_locked_validation": 1.0,
}
TEXTWIDTH_IN = 512.0 / 72.27
MIN_PRINTED_PT = 6.05


def enforce_printed_font_floor(figure: plt.Figure, stem: str) -> None:
    """Raise every visible text of a main figure so that it prints at no less than MIN_PRINTED_PT."""
    fraction = MAIN_FIGURE_PRINT_FRACTION.get(stem)
    if fraction is None:
        return
    def floor_in_figure_units() -> float:
        renderer = figure.canvas.get_renderer()
        svg_width_in = figure.get_tightbbox(renderer).width + 2 * float(plt.rcParams["savefig.pad_inches"])
        return MIN_PRINTED_PT * svg_width_in / (TEXTWIDTH_IN * fraction)

    def visible_texts() -> list[mtext.Text]:
        return [text for text in figure.findobj(mtext.Text) if text.get_visible() and text.get_text().strip()]

    # Enlarging text can widen the tight box (lowering the print scale), so raise with 1% headroom and repeat.
    for _ in range(5):
        floor = floor_in_figure_units()
        small = [text for text in visible_texts() if text.get_fontsize() < floor]
        if not small:
            break
        for text in small:
            text.set_fontsize(1.01 * floor)
    # Hard check: every visible text prints at 6 pt or more (MIN_PRINTED_PT keeps a small margin above it).
    smallest = min(text.get_fontsize() for text in visible_texts())
    if smallest * MIN_PRINTED_PT / floor_in_figure_units() < 6.0:
        raise RuntimeError(f"{stem}: smallest text would print below 6 pt")


def save(figure: plt.Figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    enforce_printed_font_floor(figure, stem)
    svg_path = output / f"{stem}.svg"
    figure.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
        metadata={"Creator": "A-to-I editing figure pipeline", "Date": "2026-09-10"},
    )
    plt.close(figure)
    embed_licensed_art(svg_path)
    _verify_vector_only(svg_path)
    pdf_bytes = cairosvg.svg2pdf(bytestring=svg_path.read_bytes())
    (output / f"{stem}.pdf").write_bytes(pdf_bytes)
    # svg.sty uses this deterministic cache name when Inkscape invocation is disabled.
    (output / f"{stem}_svg-raw.pdf").write_bytes(pdf_bytes)


def copy_source(frame: pd.DataFrame, source: Path, name: str) -> Path:
    source.mkdir(parents=True, exist_ok=True)
    path = source / name
    frame.to_csv(path, index=False)
    return path


def read_ci(path: str, metric: str, **selectors: str) -> pd.Series:
    frame = pd.read_csv(ROOT / path)
    subset = frame[frame["metric"] == metric]
    for column, value in selectors.items():
        subset = subset[subset[column] == value]
    if len(subset) != 1:
        raise RuntimeError(
            f"Expected one row in {path}: {metric}, {selectors}; got {len(subset)}"
        )
    return subset.iloc[0]


def rounded_box(
    axis: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 8,
    weight: str = "normal",
) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.9,
    )
    axis.add_patch(patch)
    axis.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=COLORS["ink"],
    )


def benchmark_split_table(source: Path) -> pd.DataFrame:
    records = []
    for split, filename in (
        ("Train", "train"),
        ("Validation", "valid"),
        ("Test", "test"),
    ):
        path = ROOT / f"data/human/Combined/{filename}.metadata.csv"
        frame = pd.read_csv(path, usecols=["pair_id"])
        records.append(
            {
                "split": split,
                "pair_count": int(frame["pair_id"].nunique()),
                "source": path.relative_to(ROOT).as_posix(),
            }
        )
    result = pd.DataFrame(records)
    copy_source(result, source, "figure1_benchmark_split.csv")
    return result


# Figure 1 (search space). Panel A: the five questions the search asks, as cards. Panel B: the test protocol every
# idea went through, the tested ideas per scale with their outcome, and the verdict. Scale colours are chosen to stay
# clear of the outcome colours (green / amber / red / gray), which keep their meaning across the paper.
SEARCH_SCALES = ["substrate", "context", "target", "dependence", "modeling"]
SEARCH_OUTCOME_COLORS = {
    "positive": COLORS["green"],
    "limited": COLORS["amber"],
    "unsupported": COLORS["red"],
    "deferred": COLORS["gray"],
}
SEARCH_CARDS = {  # card title (two lines), question
    "substrate": ("INTRINSIC\nSUBSTRATE", "Can this transcript form\na suitable duplex?"),
    "context": ("CONTEXT /\nREALIZATION", "Does that substrate exist\nin the relevant state?"),
    "target": ("TARGET-LOCAL\nSELECTION", "Which adenosine is selected\nwithin the duplex?"),
    "dependence": ("STATISTICAL\nDEPENDENCE", "Sites in one duplex\nare not independent"),
    "modeling": ("MODELING\nSEARCH", "Does a bigger or richer\nmodel help?"),
}
SEARCH_TESTS = [
    "Sequence–structure\nreference",
    "Pair-disjoint\ndevelopment",
    "Same-fold +\nmatched controls",
    "Effect +\nuncertainty",
]
SEARCH_LANES = {  # tested ideas per scale, ordered by outcome; * = exploratory screen
    "substrate": [
        ("positive", "Sequence +\npredicted fold"),
        ("positive", "Pair geometry →\nburden, site rank"),
        ("limited", "Burden gate"),
    ],
    "context": [
        ("positive", "Same-site\ntissue variation"),
        ("limited", "Bulk\nH3K36me3*"),
        ("unsupported", "RBP × bulk\nabundance*"),
        ("unsupported", "Broad repeat /\ntranscript panel*"),
        ("deferred", "Matched donor / cell\nin vivo state"),
    ],
    "target": [
        ("positive", "Aligned local\nrepresentation"),
        ("limited", "Target-contact*"),
        ("limited", "Focal node"),
    ],
    "dependence": [
        ("positive", "Additional valid\nhigh / low labels"),
        ("positive", "Pair-first\nweighting"),
    ],
    "modeling": [
        ("positive", "Two-view\nintegration"),
        ("limited", "Graded objectives +\nshared tissues"),
        ("unsupported", "Foundation\nrepresentations"),
        ("unsupported", "All-A + joint\nintegration"),
    ],
}
SEARCH_VERDICTS = [  # title, colour key, lines
    (
        "RECOVERABLE",
        "positive",
        [
            "Whole-duplex sequence–structure",
            "Pair geometry and spacing",
            "Aligned target-local information",
            "Pair-aware statistical weighting",
        ],
    ),
    (
        "PARTIALLY RESOLVED",
        "limited",
        [
            "Tissue-associated variation is visible",
            "Bulk-context screens lack consistent gains",
            "Tested model extensions yield limited returns",
        ],
    ),
    (
        "MEASURE NEXT",
        "deferred",
        [
            "Editing paired to donor and cell state",
            "Transcript processing and regulator occupancy",
            "ADAR state and in vivo RNA conformation",
        ],
    ),
]
SEARCH_LEGEND = [
    ("positive", "supported / selected"),
    ("limited", "limited"),
    ("unsupported", "unsupported formulation"),
    ("deferred", "matched data unavailable"),
]


def _mix_white(color: str, amount: float) -> str:
    """The colour laid at `amount` opacity over white, as a solid hex."""
    return "#" + "".join(
        f"{round(255 - amount * (255 - int(color[k:k + 2], 16))):02X}" for k in (1, 3, 5)
    )


def _darken(color: str, fraction: float) -> str:
    return "#" + "".join(f"{round(int(color[k:k + 2], 16) * (1 - fraction)):02X}" for k in (1, 3, 5))


def _contrast(fg: str, bg: str) -> float:
    def luminance(value: str) -> float:
        channels = [int(value[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    high, low = sorted([luminance(fg), luminance(bg)], reverse=True)
    return (high + 0.05) / (low + 0.05)


def _readable(color: str, background: str, target: float = 4.5) -> str:
    """The same hue, darkened in small steps until text in it reaches `target` contrast on `background`."""
    for step in range(61):
        shade = _darken(color, step / 100)
        if _contrast(shade, background) >= target:
            return shade
    return _darken(color, 0.6)


def figure_search_space(output: Path, source: Path) -> None:
    """Render the searched information scales (A) and the tested ideas with their outcomes and verdicts (B)."""
    coverage = pd.read_csv(source / "search_space_coverage.csv")
    required_scales = {
        "Intrinsic substrate",
        "Context / realization",
        "Target-local selection",
        "Statistical dependence",
        "Model sufficiency",
        "Final synthesis",
    }
    if not required_scales.issubset(set(coverage["scale"])):
        raise RuntimeError("Search-space coverage table is missing a required scale")

    width = TEXTWIDTH_IN
    ink, muted = COLORS["text"], COLORS["text_muted"]
    scale_color = {key: COLORS[f"scale_{key}"] for key in SEARCH_SCALES}
    card_fill = {key: _mix_white(color, 0.13) for key, color in scale_color.items()}
    title_color = {key: _readable(scale_color[key], card_fill[key]) for key in SEARCH_SCALES}

    # Geometry in inches; the figure is drawn at print width so font sizes are printed sizes.
    margin, card_gap, group_gap = 0.04, 0.07, 0.17
    card_w = (width - 2 * margin - 3 * card_gap - group_gap) / 5
    a_head, art_h, b_head = 0.52, 0.66, 0.58
    col_x, col_w, arrow_w = 0.04, 1.06, 0.20
    lane_x = col_x + col_w + 0.04 + arrow_w + 0.04
    end_x = 5.40
    lane_w = end_x - 0.04 - arrow_w - 0.04 - lane_x
    end_w = width - 0.04 - end_x
    lane_title_w, per_row, row_h = 0.86, 3, 0.29
    chip_size, test_size, verdict_size, lane_title_size = 6.2, 6.9, 6.1, 6.4
    box_gap, panel_gap = 0.13, 0.14
    group_label_size, card_title_size, question_size = 8.2, 7.1, 6.6

    def line_height(size: float, lines: int, spacing: float) -> float:
        return lines * size * spacing / 72

    def card_x(index: int) -> float:
        return margin + index * (card_w + card_gap) + (group_gap - card_gap if index >= 3 else 0)

    card_h = (
        0.10
        + line_height(card_title_size, 2, 1.2)
        + 0.05
        + line_height(question_size, 2, 1.22)
        + 0.06
        + art_h
        + 0.11
    )
    a_height = a_head + card_h + 0.04

    # Panel B layout needs wrapped text heights before the figure exists.
    probe = plt.figure(figsize=(width, 2))
    renderer = probe.canvas.get_renderer()

    def text_width(value: str, size: float) -> float:
        item = probe.text(0, 0, value, fontsize=size)
        result = item.get_window_extent(renderer).width / probe.dpi
        item.remove()
        return result

    def wrap(value: str, size: float, max_width: float) -> list[str]:
        lines, current = [], ""
        for word in value.split():
            trial = f"{current} {word}".strip()
            if current and text_width(trial, size) > max_width:
                lines.append(current)
                current = word
            else:
                current = trial
        return lines + [current]

    lane_h = {key: (len(SEARCH_LANES[key]) + per_row - 1) // per_row * row_h + 0.08 for key in SEARCH_SCALES}
    verdict_lines = [[wrap(line, verdict_size, end_w - 0.18) for line in lines] for _, _, lines in SEARCH_VERDICTS]
    verdict_h = [
        0.30 + sum(len(item) for item in wrapped) * 0.112 + 0.035 * (len(wrapped) - 1) + 0.06
        for wrapped in verdict_lines
    ]
    body = max(sum(lane_h.values()) + 0.06 * 4, sum(verdict_h) + 2 * box_gap)
    lane_gap = (body - sum(lane_h.values())) / 4
    legend_widths = [text_width(label, 6.2) for _, label in SEARCH_LEGEND]
    plt.close(probe)
    b_height = b_head + body + 0.30
    height = a_height + panel_gap + b_height

    figure = plt.figure(figsize=(width, height))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()

    def rounded(x: float, y: float, w: float, h: float, color: str, zorder: int = 0) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", facecolor=color, edgecolor="none",
                zorder=zorder,
            )
        )

    def outcome_mark(x: float, y: float, kind: str, size: float = 4.3) -> None:
        color = SEARCH_OUTCOME_COLORS[kind]
        if kind == "positive":
            ax.plot(x, y, marker="o", ms=size, mfc=color, mec=color, mew=0.5, zorder=5)
        elif kind == "limited":
            ax.plot(x, y, marker="^", ms=size + 0.7, mfc=color, mec=color, mew=0.5, zorder=5)
        elif kind == "unsupported":
            ax.plot(x, y, marker="x", ms=size, mec=color, mew=1.15, zorder=5)
        else:
            ax.plot(x, y, marker="o", ms=size, mfc="white", mec=color, mew=0.9, zorder=5)

    def flow_arrow(x: float, y_top: float, y_bottom: float, notch: float = 0.45) -> None:
        y_mid = (y_top + y_bottom) / 2
        ax.add_patch(
            Polygon(
                [
                    (x, y_top),
                    (x + arrow_w * (1 - notch), y_top),
                    (x + arrow_w, y_mid),
                    (x + arrow_w * (1 - notch), y_bottom),
                    (x, y_bottom),
                    (x + arrow_w * notch, y_mid),
                ],
                closed=True,
                facecolor=COLORS["flow_arrow"],
                edgecolor="none",
                zorder=0,
            )
        )

    def group_label(x0: float, x1: float, y_rule: float, text: str, size: float) -> None:
        ax.text((x0 + x1) / 2, y_rule + 0.05, text, ha="center", va="bottom", fontsize=size, fontweight="bold",
                color=ink)
        ax.plot([x0, x1], [y_rule, y_rule], color=COLORS["rule"], lw=0.9)

    def heading(y_top: float, letter: str, title: str) -> None:
        ax.text(0.02, y_top - 0.05, letter, fontsize=11, fontweight="bold", ha="left", va="top", color=ink)
        ax.text(0.26, y_top - 0.07, title, fontsize=8.8, ha="left", va="top", color=ink)

    def model_glyph(axis: plt.Axes, color: str) -> None:
        """A small feed-forward network ('a model'); the wider middle layers stand for added capacity."""
        layers = [3, 5, 6, 5, 2]
        xs = np.linspace(0.14, 0.86, len(layers))
        points = [np.c_[np.full(n, x), 0.5 + (np.arange(n) - (n - 1) / 2) * 0.15] for x, n in zip(xs, layers)]
        for left, right in zip(points[:-1], points[1:]):
            for p in left:
                for q in right:
                    axis.plot([p[0], q[0]], [p[1], q[1]], color=COLORS["edge_light"], lw=0.35, zorder=1)
        for p in points:
            axis.scatter(p[:, 0], p[:, 1], s=11, facecolor=color, edgecolor="white", lw=0.45, zorder=2)

    def picture(key: str, x: float, y: float, w: float, h: float) -> None:
        axis = ax.inset_axes((x / width, y / height, w / width, h / height), transform=ax.transAxes, zorder=2)
        axis.set(xlim=(0, 1), ylim=(0, 1))
        axis.set_axis_off()
        if key == "substrate":
            draw_duplex_art(axis, labels=True)
        elif key == "context":
            draw_context_art(axis, labels=False)
        elif key == "target":
            draw_duplex_art(axis, local=True, labels=True)
        elif key == "dependence":  # the Figure 2A duplex with its site marks; the bracket groups them as one unit
            draw_duplex_art(axis, sites=True)
            axis.plot([0.06, 0.06, 0.94, 0.94], [0.80, 0.87, 0.87, 0.80], color=scale_color[key], lw=0.8)
        else:
            model_glyph(axis, scale_color[key])

    # Panel A: the five questions.
    heading(height, "A", "The selection problem defines biological and analytical axes")
    top = height - a_head
    for label, first, last in [("Biological scales", 0, 2), ("Analytical axes", 3, 4)]:
        group_label(card_x(first), card_x(last) + card_w, top + 0.05, label, group_label_size)
    for index, key in enumerate(SEARCH_SCALES):
        x = card_x(index)
        rounded(x, top - card_h, card_w, card_h, card_fill[key])
        ax.plot([x + 0.07, x + card_w - 0.07], [top - 0.06] * 2, color=scale_color[key], lw=2.0,
                solid_capstyle="round", zorder=1)
        title, question = SEARCH_CARDS[key]
        pad, y = 0.075, top - 0.13
        ax.text(x + pad, y, title, ha="left", va="top", fontsize=card_title_size, fontweight="bold",
                color=title_color[key], linespacing=1.12)
        y -= line_height(card_title_size, 2, 1.2) + 0.05
        ax.text(x + pad, y, question, ha="left", va="top", fontsize=question_size, color=ink, linespacing=1.22)
        y -= line_height(question_size, 2, 1.22) + 0.06
        picture(key, x + pad, y - art_h, card_w - 2 * pad, art_h)

    # Panel B: test protocol -> findings per scale -> verdict.
    b_top = height - a_height - panel_gap
    heading(b_top, "B", "Controlled comparisons organize the retained evidence")
    top, bottom = b_top - b_head, b_top - b_head - body
    rule = b_top - b_head + 0.12
    group_label(col_x, col_x + col_w, rule, "Test protocol", group_label_size - 0.6)
    group_label(lane_x, lane_x + lane_w, rule, "Findings", group_label_size - 0.6)
    group_label(end_x, width - 0.04, rule, "Verdict", group_label_size - 0.6)

    step_h = 0.46
    step_gap = (body - 4 * step_h) / 3
    y = top
    for index, name in enumerate(SEARCH_TESTS):
        rounded(col_x, y - step_h, col_w, step_h, COLORS["step"])
        ax.text(col_x + col_w / 2, y - step_h / 2, name, ha="center", va="center", fontsize=test_size,
                fontweight="bold", color=ink, linespacing=1.18)
        if index < len(SEARCH_TESTS) - 1:
            ax.annotate(
                "",
                xy=(col_x + col_w / 2, y - step_h - step_gap + 0.015),
                xytext=(col_x + col_w / 2, y - step_h - 0.015),
                arrowprops=dict(arrowstyle="-|>", color=COLORS["rule"], lw=0.8, mutation_scale=6),
            )
        y -= step_h + step_gap
    flow_arrow(col_x + col_w + 0.04, top, bottom)

    y = top
    for key in SEARCH_SCALES:
        h = lane_h[key]
        rounded(lane_x, y - h, lane_w, h, card_fill[key])
        ax.plot([lane_x + 0.045] * 2, [y - 0.06, y - h + 0.06], color=scale_color[key], lw=2.0,
                solid_capstyle="round", zorder=1)
        ax.text(lane_x + 0.10, y - h / 2, SEARCH_CARDS[key][0], ha="left", va="center", fontsize=lane_title_size,
                fontweight="bold", color=title_color[key], linespacing=1.12)
        x0 = lane_x + lane_title_w + 0.10
        slot = (lane_x + lane_w - 0.06 - x0) / per_row
        for n, (kind, label) in enumerate(SEARCH_LANES[key]):
            row, column = divmod(n, per_row)
            x, yc = x0 + column * slot, y - 0.04 - row_h * (row + 0.5)
            outcome_mark(x + 0.05, yc, kind)
            ax.text(x + 0.12, yc, label, ha="left", va="center", fontsize=chip_size, color=ink, linespacing=1.12)
        y -= h + lane_gap
    flow_arrow(lane_x + lane_w + 0.04, top, bottom)

    y = top
    for (title, kind, _), wrapped, h in zip(SEARCH_VERDICTS, verdict_lines, verdict_h):
        color = SEARCH_OUTCOME_COLORS[kind]
        fill = _mix_white(color, 0.12)
        rounded(end_x, y - h, end_w, h, fill)
        ax.plot([end_x + 0.07, end_x + end_w - 0.07], [y - 0.055] * 2, color=color, lw=2.0, solid_capstyle="round")
        ax.text(end_x + 0.10, y - 0.165, title, ha="left", va="center", fontsize=card_title_size - 0.3,
                fontweight="bold", color=_readable(color, fill))
        y_line = y - 0.30
        for item in wrapped:
            ax.text(end_x + 0.10, y_line, "\n".join(item), ha="left", va="top", fontsize=verdict_size, color=ink,
                    linespacing=1.18)
            y_line -= len(item) * 0.112 + 0.035
        y -= h + box_gap

    x, y_legend = lane_x, b_top - b_height + 0.13
    for (kind, label), label_w in zip(SEARCH_LEGEND, legend_widths):
        outcome_mark(x + 0.05, y_legend, kind)
        ax.text(x + 0.12, y_legend, label, ha="left", va="center", fontsize=6.2, color=muted)
        x += 0.12 + label_w + 0.20
    ax.text(x, y_legend, "* exploratory screen", ha="left", va="center", fontsize=6.2, color=muted)

    save(figure, output, "figure0_search_space")


def figure1(output: Path, source: Path) -> None:
    """Benchmark structure: sites within substrates (A), development comparisons (B), frozen held-out evaluation (C)."""
    counts = benchmark_split_table(source).set_index("split")["pair_count"]
    n_train, n_valid, n_test = (int(counts[name]) for name in ("Train", "Validation", "Test"))
    n_dev, n_all = n_train + n_valid, n_train + n_valid + n_test
    width = TEXTWIDTH_IN
    ink, muted = COLORS["text"], COLORS["text_muted"]
    navy, teal, held_out = COLORS["scale_substrate"], COLORS["teal"], COLORS["held_out"]
    step, arrow_color, rule = COLORS["step"], COLORS["rule"], COLORS["edge_light"]
    body, small, card_title, pad, head = 6.9, 6.6, 7.1, 0.075, 0.30
    title_drop = 0.24  # title band inside a card
    margin = 0.04
    splits = [
        ("Train", "fit weights", teal, n_train),
        ("Validation", "pick checkpoint and threshold", COLORS["teal_light"], n_valid),
        ("Test", "final evaluation", held_out, n_test),
    ]

    class Canvas:
        """Inches with y running down from the top; tracks the lowest drawn point so the height can be fitted."""

        def __init__(self, height: float) -> None:
            self.height = height
            self.figure = plt.figure(figsize=(width, height))
            self.ax = self.figure.add_axes((0, 0, 1, 1))
            self.ax.set(xlim=(0, width), ylim=(height, 0))
            self.ax.set_axis_off()
            self.renderer = self.figure.canvas.get_renderer()
            self.low = 0.0

        def mark_low(self, y: float) -> None:
            self.low = max(self.low, y)

        def text(self, x, y, value, size, color=None, weight="normal", ha="left", va="top", ls=1.18):
            self.ax.text(x, y, value, fontsize=size, color=color or ink, fontweight=weight, ha=ha, va=va,
                         linespacing=ls, zorder=6)

        def width(self, value: str, size: float, weight: str = "normal") -> float:
            item = self.ax.text(0, 0, value, fontsize=size, fontweight=weight)
            result = item.get_window_extent(self.renderer).width / self.figure.dpi
            item.remove()
            return result

        def wrap(self, value: str, size: float, max_width: float, weight: str = "normal") -> str:
            lines, current = [], ""
            for word in value.split():
                trial = f"{current} {word}".strip()
                if current and self.width(trial, size, weight) > max_width:
                    lines.append(current)
                    current = word
                else:
                    current = trial
            return "\n".join(lines + [current])

        def box(self, x, y, w, h, color, rounding=0.05, zorder=1):
            self.ax.add_patch(
                FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}", facecolor=color,
                               edgecolor="none", zorder=zorder)
            )
            self.mark_low(y + h)

        def line(self, xs, ys, color, lw):
            self.ax.plot(xs, ys, color=color, lw=lw, zorder=3, solid_capstyle="butt")

        def arrow(self, start, end, color=arrow_color, lw=0.8):
            self.ax.add_patch(
                FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=6.5, color=color, lw=lw, zorder=4,
                                shrinkA=0, shrinkB=0)
            )

        def bracket(self, x0, x1, y, tick, color, lw=0.8):
            """Square bracket; tick > 0 points the ends down, tick < 0 up."""
            self.line([x0, x0, x1, x1], [y + tick, y, y, y + tick], color, lw)

        def duplex(self, x, y, w):
            """The shared duplex drawing with its site marks; returns the art's left, right and bottom."""
            h = 0.95 * w / (0.86 * 400 / 96)
            axis = self.ax.inset_axes((x / width, 1 - (y + h) / self.height, w / width, h / self.height),
                                      transform=self.ax.transAxes, zorder=3)
            axis.set(xlim=(0, 1), ylim=(0, 1))
            axis.set_axis_off()
            draw_duplex_art(axis, labels=True, sites=True)
            self.mark_low(y + h)
            return x + 0.025 * w, x + 0.975 * w, y + 0.93 * h

    def heading(cv, x, y, letter, title):
        cv.text(x, y, letter, 11, weight="bold")
        cv.text(x + 0.24, y + 0.025, title, 8.8)

    def card(cv, x, y, w, h, color, title, zorder=1):
        fill = _mix_white(color, 0.13)
        cv.box(x, y, w, h, fill, zorder=zorder)
        cv.text(x + pad, y + 0.105, title, card_title, color=_readable(color, fill), weight="bold")

    # Panel A: the pair as the unit, and the site labels.
    def panel_a(cv, x, y0, w):
        heading(cv, x, y0, "A", "Sites within substrates")
        y = y0 + head
        left, right, bottom = cv.duplex(x + pad + 0.07, y + title_drop, w - (2 * pad + 0.09))
        yb = bottom + 0.06
        x0, x1 = left + 0.025 * (right - left), right - 0.015 * (right - left)
        cv.bracket(x0, x1, yb, -0.045, navy, lw=0.8)
        cv.text((x0 + x1) / 2, yb + 0.035, "one partition / resampling unit", body - 0.2, ha="center")
        y_card = yb + 0.035 + 0.115 + pad
        card(cv, x, y, w, y_card - y, navy, "COMPLETE INVERTED-Alu PAIR", zorder=0)
        cv.mark_low(y_card)
        kx, kw, ky = x + 0.02, w - 0.02, y_card + 0.11
        cv.text(kx, ky, "Labels at individual adenosines", 7.1, weight="bold")
        ky += 0.205
        for label, face, edge, threshold in [
            ("Edited", COLORS["green"], COLORS["green"], "≥15%"),
            ("Nonedited", "white", COLORS["blue"], "<1%"),
            ("Intermediate", "white", COLORS["gray"], "excluded"),
        ]:
            cv.ax.scatter([kx + 0.055], [ky], s=27, facecolor=face, edgecolor=edge, lw=1.0, zorder=5)
            cv.text(kx + 0.15, ky, label, body, color=_readable(edge, "#FFFFFF"), va="center")
            cv.text(kx + kw - 0.03, ky, threshold, body, va="center", ha="right")
            ky += 0.165
        ky -= 0.055
        cv.line([kx, kx + kw], [ky, ky], rule, 0.7)
        ky += 0.055
        for value, size, color in [
            (f"{n_all} pairs · four individual tissues", 6.9, ink),
            ("Combined is a pooled endpoint", 6.6, muted),
            ("Structure and site marks are schematic.", 6.3, muted),
        ]:
            cv.text(kx, ky, value, size, color=color)
            ky += 0.14 if size > 6.5 else 0.13
        cv.mark_low(ky)

    # Panel B: five pair-disjoint folds, then reference and candidate scored on the same held-out pairs.
    def panel_b(cv, x, y0, w):
        heading(cv, x, y0, "B", "Development comparisons")
        y = y0 + head
        inner_x, inner_w = x + pad, w - 2 * pad
        yg = y + title_drop + 0.02
        label_w, gx, gy, cell_h = 0.21, 0.035, 0.028, 0.092
        cell_w = (inner_w - label_w - 4 * gx) / 5
        for row in range(5):
            yy = yg + row * (cell_h + gy)
            cv.text(inner_x + 0.02, yy + cell_h / 2, f"F{row + 1}", 6.4, color=muted, va="center")
            for col in range(5):
                cv.ax.add_patch(
                    plt.Rectangle((inner_x + label_w + col * (cell_w + gx), yy), cell_w, cell_h,
                                  facecolor=teal if row == col else "white", edgecolor="none", zorder=2)
                )
        yl = yg + 5 * cell_h + 4 * gy + 0.10
        swatch_w, swatch_h = 0.17, 0.075
        items = [(teal, "outer-held pairs"), ("white", "remaining development pairs")]
        one_row = (2 * (swatch_w + 0.06) + sum(cv.width(s, 6.5) for _, s in items) + 0.16
                   <= inner_w - label_w + 0.02)
        fits = swatch_w + 0.06 + max(cv.width(s, 6.5) for _, s in items) <= inner_w - label_w
        lx = inner_x + (label_w if fits else 0.02)
        x_start = lx
        for k, (face, value) in enumerate(items):
            cv.ax.add_patch(plt.Rectangle((lx, yl - swatch_h / 2), swatch_w, swatch_h, facecolor=face,
                                          edgecolor="none", zorder=2))
            cv.text(lx + swatch_w + 0.06, yl, value, 6.5, va="center")
            if one_row:
                lx += swatch_w + 0.06 + cv.width(value, 6.5) + 0.16
            elif k == 0:
                yl += 0.135
                lx = x_start
        y_card = yl + 0.06 + pad
        card(cv, x, y, w, y_card - y, teal, f"{n_dev} DEVELOPMENT PAIRS", zorder=0)
        cv.mark_low(y_card)

        y = y_card + 0.11
        chip_h = 0.20
        chips = [("Common reference", COLORS["blue"]), ("Candidate", COLORS["purple"])]
        widths = [cv.width(value, 7.0, "bold") + 0.15 for value, _ in chips]
        free = max(w - sum(widths), 0.0)
        centers = [x + free / 3 + widths[0] / 2, x + 2 * free / 3 + widths[0] + widths[1] / 2]
        for (value, color), cx, cw in zip(chips, centers, widths):
            fill = _mix_white(color, 0.13)
            cv.box(cx - cw / 2, y, cw, chip_h, fill, rounding=0.04)
            cv.text(cx, y + chip_h / 2, value, 7.0, color=_readable(color, fill), weight="bold", ha="center",
                    va="center")
        y_box = y + chip_h + 0.13
        same, effect = "Same held-out pairs", "Effect + pair-clustered interval"
        box_w = min(w - 0.02, max(cv.width(effect, small), cv.width(same, 7.1, "bold")) + 0.30)
        mid = x + w / 2
        for cx in centers:
            cv.arrow((cx, y + chip_h + 0.02), (mid - 0.22 if cx < mid else mid + 0.22, y_box - 0.012), lw=0.85)
        cv.box(x + (w - box_w) / 2, y_box, box_w, 0.34, step)
        cv.text(mid, y_box + 0.07, same, 7.1, weight="bold", ha="center")
        cv.text(mid, y_box + 0.205, effect, small, ha="center")
        y = y_box + 0.34 + 0.08
        for value, size in [("Matched / falsification controls", 6.6),
                            ("Adaptive discovery; screen exceptions in SI.", 6.3)]:
            value = cv.wrap(value, size, w)
            cv.text(x, y, value, size, color=muted, ls=1.12)
            y += 0.14 + 0.105 * value.count("\n")
        cv.mark_low(y)

    # Panel C: the published split's roles; everything is frozen before the test is scored.
    def split_height(cv, w, purpose):
        lines = cv.wrap(purpose, small, w - 2 * pad).count("\n") + 1
        return 0.10 + 0.145 + lines * 0.112 + 0.03 + 0.13 + 0.035

    def panel_c(cv, x, y0, w):
        heading(cv, x, y0, "C", "Frozen held-out evaluation")
        gap = 0.05
        need_v = max(cv.width("VALIDATION", card_title, "bold") + 0.12, cv.width("pick checkpoint", small) + 2 * pad + 0.03)
        rest = (w - 2 * gap - need_v) / 2
        ws = [rest, need_v, rest]
        xs = [x, x + rest + gap, x + rest + gap + need_v + gap]
        yt = y0 + head
        cv.text((xs[0] + xs[1] + ws[1]) / 2, yt, f"together = B’s {n_dev} development pairs", 6.5,
                color=_readable(teal, "#FFFFFF"), ha="center")
        cv.bracket(xs[0] + 0.02, xs[1] + ws[1] - 0.02, yt + 0.165, 0.045, teal, lw=0.85)
        y = yt + 0.165 + 0.075
        h = max(split_height(cv, ww, purpose) for (_, purpose, _, _), ww in zip(splits, ws))
        for (name, purpose, color, n), xx, ww in zip(splits, xs, ws):
            fill = _mix_white(color, 0.13)
            cv.box(xx, y, ww, h, fill)
            cv.text(xx + ww / 2, y + 0.10, name.upper(), card_title, color=_readable(color, fill), weight="bold",
                    ha="center")
            cv.text(xx + ww / 2, y + 0.245, cv.wrap(purpose, small, ww - 2 * pad), small, ha="center", ls=1.12)
            cv.text(xx + ww / 2, y + h - 0.055, f"{n} pairs", body, ha="center", va="bottom")
        yf = y + h + 0.17
        fw = xs[1] + ws[1] - xs[0]
        for k in (0, 1):
            cv.arrow((xs[k] + ws[k] / 2, y + h + 0.02), (xs[0] + fw / 2 + (-0.25 if k == 0 else 0.25), yf - 0.012))
        items = cv.wrap("weights, preprocessing, thresholds, second stage", small, fw - 0.16)
        fh = 0.21 + (items.count("\n") + 1) * 0.11
        cv.box(xs[0], yf, fw, fh, step)
        cv.text(xs[0] + fw / 2, yf + 0.07, "FROZEN SPECIFICATION", card_title, weight="bold", ha="center")
        cv.text(xs[0] + fw / 2, yf + 0.20, items, small, ha="center", ls=1.12)
        ye = yf + fh + 0.15
        cv.arrow((xs[0] + fw / 2, yf + fh + 0.015), (xs[0] + fw / 2, ye - 0.012))
        cv.arrow((xs[2] + ws[2] / 2, y + h + 0.02), (xs[2] + ws[2] / 2, ye - 0.012), color=held_out, lw=0.9)
        eh = 0.36
        cv.box(x, ye, w, eh, held_out)
        cv.text(x + w / 2, ye + 0.115, "Final evaluation", 7.4, color="white", weight="bold", ha="center",
                va="center")
        cv.text(x + w / 2, ye + 0.255, "Selected predictor and comparators", 6.4, color="white", ha="center",
                va="center")
        y = ye + eh + 0.10
        cv.text(x, y, "Every choice was fixed before the test was scored.", 6.3, color=muted)
        cv.mark_low(y + 0.12)

    def draw(cv):
        wa, wb, gap = 2.06, 2.30, 0.17
        wc = width - 2 * margin - wa - wb - 2 * gap
        panel_a(cv, margin, 0.03, wa)
        panel_b(cv, margin + wa + gap, 0.03, wb)
        panel_c(cv, margin + wa + gap + wb + gap, 0.03, wc)

    probe = Canvas(12.0)
    draw(probe)
    height = round(probe.low + 0.03, 3)
    plt.close(probe.figure)
    canvas = Canvas(height)
    draw(canvas)
    save(canvas.figure, output, "figure1_systematic_dissection")


def scope_tables(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recover retained within-context and transfer results for the scope map."""
    within = pd.read_csv(ROOT / "results/table1_within_context.csv")
    baseline = pd.read_csv(ROOT / "results/matrix_baseline_auroc.csv", index_col=0)
    bioaware = pd.read_csv(ROOT / "results/matrix_bioaware_auroc.csv", index_col=0)
    baseline.index.name = "train_context"
    bioaware.index.name = "train_context"

    human = set(CONTEXTS)
    transfer_rows = []
    for train_context in baseline.index:
        for eval_context in baseline.columns:
            if train_context == eval_context:
                group = "Matched context"
            elif train_context in human and eval_context in human:
                group = "Across human endpoints"
            elif train_context not in human and eval_context not in human:
                group = "Across nonhuman datasets"
            else:
                group = "Across human/nonhuman"
            transfer_rows.append(
                {
                    "train_context": train_context,
                    "eval_context": eval_context,
                    "transfer_group": group,
                    "baseline_auroc": baseline.loc[train_context, eval_context],
                    "bioaware_auroc": bioaware.loc[train_context, eval_context],
                    "source": "results/matrix_baseline_auroc.csv; "
                    "results/matrix_bioaware_auroc.csv",
                }
            )
    transfer = pd.DataFrame(transfer_rows)
    diagonal = within[within.train_context == within.eval_context].copy()
    pivot = baseline.reset_index()
    copy_source(diagonal, source, "figure2_within_context_metrics.csv")
    copy_source(transfer, source, "figure2_transfer_groups.csv")
    copy_source(pivot, source, "figure2_baseline_transfer_auroc.csv")
    return diagonal, baseline, transfer


def _scope_swarm(values: np.ndarray, diameter: float) -> np.ndarray:
    """Deterministic one-dimensional beeswarm; returns each dot's side offset.

    `values` are positions along the value axis and `diameter` is the marker diameter, both in inches. Taken in value
    order, each dot goes to the free side offset closest to the centre line (ties alternate sides), so no two markers
    overlap.
    """
    spacing = diameter * 1.06
    order = np.argsort(values, kind="stable")
    placed, offsets, balance = [], np.zeros(len(values)), 0
    for index in order:
        y = values[index]
        blocked = [
            (
                px - np.sqrt(spacing * spacing - (y - py) ** 2),
                px + np.sqrt(spacing * spacing - (y - py) ** 2),
            )
            for px, py in placed
            if abs(y - py) < spacing
        ]
        candidates = [0.0] + [a for a, _ in blocked] + [b for _, b in blocked]
        free = [c for c in candidates if all(not (a + 1e-9 < c < b - 1e-9) for a, b in blocked)]
        best = min(abs(c) for c in free)
        ties = sorted({round(c, 9) for c in free if abs(abs(c) - best) < 1e-9})
        offset = ties[0] if (balance > 0 and len(ties) > 1) else ties[-1]
        balance += int(np.sign(offset))
        offsets[index] = offset
        placed.append((offset, y))
    return offsets


def figure_scope(output: Path, source: Path) -> None:
    """Transfer of AdarEdit's compact model across contexts (A) and the same cells grouped by transfer type (B)."""
    from matplotlib import patheffects

    within, baseline, transfer = scope_tables(source)
    contexts = [
        "Artery",
        "Brain",
        "Liver",
        "MuscleSkeletal",
        "Combined",
        "Octopus",
        "Ptychodera",
        "Strongylocentrotus",
    ]
    labels = [
        "Artery",
        "Brain",
        "Liver",
        "Skeletal muscle",
        "Combined",
        "Octopus",
        "Acorn worm",
        "Sea urchin",
    ]
    human_n = len(CONTEXTS)
    human, tissues = set(CONTEXTS), set(CONTEXTS[:4])

    width = TEXTWIDTH_IN
    ink, muted = COLORS["text"], COLORS["text_muted"]
    # Colour and shape code the lineage: human circles, nonhuman diamonds, cross-lineage triangles.
    lineage_color = {"human": COLORS["blue"], "nonhuman": COLORS["lineage_nonhuman"], "cross": COLORS["lineage_cross"]}
    lineage_marker = {"human": "o", "nonhuman": "D", "cross": "^"}
    marker_area = {"o": 1.0, "D": 0.62, "^": 0.85}  # equalizes the visual size of the three shapes
    band_color = {"human": COLORS["band_human"], "nonhuman": COLORS["band_nonhuman"]}
    sizes = dict(letter=11, title=8.6, sub=6.6, tick=7.0, label=7.4, cell=6.3, cbar=6.6, key=6.8, legend=6.6)
    cmap = plt.get_cmap("YlGnBu")
    norm = Normalize(0.65, 0.94)
    colorbar_ticks = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    auroc_ticks = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    dot, mean_half = 0.055, 0.085  # marker diameter and half-width of a group-mean bar, inches
    halo = [patheffects.Stroke(linewidth=3.0, foreground="white"), patheffects.Normal()]

    # Panel B groups. Matched contexts are split by lineage; the Combined<->tissue cells share data and are drawn
    # hollow inside the human-transfer group, whose mean still covers all of its cells.
    heatmap_values = baseline.loc[contexts, contexts].to_numpy()
    cells = transfer.copy()
    cells["combined_tissue"] = ((cells.train_context == "Combined") & cells.eval_context.isin(tissues)) | (
        (cells.eval_context == "Combined") & cells.train_context.isin(tissues)
    )
    if cells.combined_tissue.sum() != 8 or not (
        cells.loc[cells.combined_tissue, "transfer_group"] == "Across human endpoints"
    ).all():
        raise RuntimeError("Expected eight Combined-tissue cells, all among the human-endpoint transfers")
    matched = cells.transfer_group == "Matched context"
    groups = []
    for lineage, tick, rows in [
        ("human", "Matched", cells[matched & cells.train_context.isin(human)]),
        ("human", "Transfer", cells[cells.transfer_group == "Across human endpoints"]),
        ("nonhuman", "Matched", cells[matched & ~cells.train_context.isin(human)]),
        ("nonhuman", "Transfer", cells[cells.transfer_group == "Across nonhuman datasets"]),
        ("cross", "Cross-\nlineage", cells[cells.transfer_group == "Across human/nonhuman"]),
    ]:
        values = rows.baseline_auroc.to_numpy()
        groups.append(
            dict(
                lineage=lineage,
                tick=tick,
                values=values,
                hollow=rows.combined_tissue.to_numpy(),
                mean=float(np.mean(values)),
            )
        )
    if [len(group["values"]) for group in groups] != [5, 20, 3, 6, 30]:
        raise RuntimeError("Unexpected transfer-group sizes")

    # Geometry in inches; the figure is drawn at print width so font sizes are printed sizes.
    cell = 0.27
    n = len(contexts)
    mx, my = 1.16, 1.02  # lower-left corner of the matrix
    top = my + 8 * cell
    height = top + 0.66
    figure = plt.figure(figsize=(width, height))

    def axes_at(x, y, w, h):
        return figure.add_axes([x / width, y / height, w / width, h / height])

    def text(x, y, value, **kwargs):
        kwargs.setdefault("color", ink)
        return figure.text(x / width, y / height, value, **kwargs)

    def heading(x, y, letter, title):
        text(x, y, letter, fontsize=sizes["letter"], fontweight="bold", va="baseline")
        text(x + 0.21, y, title, fontsize=sizes["title"], va="baseline")

    def key_horizontal(x0, x1, y, lineage, label):
        """Lineage key: a short coloured rule with its word centred above it."""
        figure.add_artist(
            plt.Line2D(
                [x0 / width, x1 / width],
                [y / height, y / height],
                color=lineage_color[lineage],
                lw=1.5,
                solid_capstyle="butt",
            )
        )
        text(
            (x0 + x1) / 2,
            y + 0.035,
            label,
            fontsize=sizes["key"],
            color=_readable(lineage_color[lineage], "#FFFFFF"),
            va="bottom",
            ha="center",
        )

    def key_vertical(x, y0, y1, lineage, label):
        figure.add_artist(
            plt.Line2D(
                [x / width, x / width],
                [y0 / height, y1 / height],
                color=lineage_color[lineage],
                lw=1.5,
                solid_capstyle="butt",
            )
        )
        text(
            x - 0.045,
            (y0 + y1) / 2,
            label,
            fontsize=sizes["key"],
            color=_readable(lineage_color[lineage], "#FFFFFF"),
            rotation=90,
            ha="center",
            va="bottom",
            rotation_mode="anchor",
        )

    # Panel A: training context (rows) x evaluation context (columns).
    ax_a = axes_at(mx, my, n * cell, n * cell)
    ax_a.pcolormesh(
        np.arange(n + 1) - 0.5,
        np.arange(n + 1) - 0.5,
        heatmap_values,
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors="none",
        rasterized=False,
    )
    ax_a.set_xlim(-0.5, n - 0.5)
    ax_a.set_ylim(n - 0.5, -0.5)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    ax_a.set_xticks(range(n), labels)
    ax_a.set_yticks(range(n), labels)
    ax_a.tick_params(length=2.5, width=0.6, colors=ink, labelsize=sizes["tick"], pad=2)
    for label in ax_a.get_xticklabels():
        label.set(rotation=45, ha="right", va="center", rotation_mode="anchor")
    # White lines separate the human and nonhuman blocks, and Combined from the four tissues.
    ax_a.axhline(human_n - 0.5, color="white", lw=1.4)
    ax_a.axvline(human_n - 0.5, color="white", lw=1.4)
    ax_a.axhline(human_n - 1.5, color="white", lw=0.6)
    ax_a.axvline(human_n - 1.5, color="white", lw=0.6)
    for index in range(n):  # outlined diagonal = matched contexts
        ax_a.add_patch(
            plt.Rectangle((index - 0.46, index - 0.46), 0.92, 0.92, fill=False, edgecolor="white", lw=1.0, zorder=3)
        )
    for row in range(n):
        for column in range(n):
            value = heatmap_values[row, column]
            red, green, blue, _ = cmap(norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            ax_a.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=sizes["cell"],
                color="white" if luminance < 0.5 else ink,
                zorder=4,
                fontweight="bold" if row == column else "normal",
            )
    ax_a.set_xlabel("Evaluation context", fontsize=sizes["label"], color=ink, labelpad=3)
    colorbar_axis = axes_at(mx + 8 * cell + 0.11, my, 0.085, 8 * cell)
    colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=colorbar_axis, ticks=colorbar_ticks)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.tick_params(labelsize=sizes["cbar"], length=2.5, width=0.6, colors=ink)
    colorbar.ax.set_yticklabels([f"{tick:.2f}" for tick in colorbar_ticks])
    colorbar.ax.set_title("AUROC", fontsize=sizes["key"], color=ink, loc="left", pad=4)
    matrix_top = my + n * cell
    key_horizontal(mx + 0.03, mx + 5 * cell - 0.03, matrix_top + 0.07, "human", "Human")
    key_horizontal(mx + 5 * cell + 0.03, mx + n * cell - 0.03, matrix_top + 0.07, "nonhuman", "Nonhuman")
    key_vertical(0.14, matrix_top - 5 * cell + 0.03, matrix_top - 0.03, "human", "Human")
    key_vertical(0.14, my + 0.03, my + 3 * cell - 0.03, "nonhuman", "Nonhuman")
    heading(0.0, top + 0.47, "A", "Transfer exposes lineage and context boundaries")
    text(0.21, top + 0.27, "rows = training · columns = evaluation", fontsize=sizes["sub"], color=muted, va="baseline")

    # Panel B: every cell of A as a dot in its transfer group; bars are group means.
    bx = mx + 8 * cell + 1.0
    bw = width - bx - 0.03
    by = 0.66
    bh = top - by
    ax_b = axes_at(bx, by, bw, bh)
    ylim = (0.65, 0.95)
    ky = bh / (ylim[1] - ylim[0])
    # Each column is as wide as its swarm; spare width is spread evenly before every column and after the last.
    columns = []
    for group in groups:
        offsets = _scope_swarm(group["values"] * ky, dot)
        left = max(mean_half, -offsets.min() + dot / 2)
        right = max(offsets.max() + dot / 2, mean_half)
        columns.append(dict(offsets=offsets, left=left, right=right))
    gaps = [0.05, 0.14, 0.05, 0.14]  # within a lineage pair, between groups
    need = 0.06 + sum(column["left"] + column["right"] for column in columns) + sum(gaps) + 0.02
    if need > bw:
        raise RuntimeError(f"Panel B needs {need:.2f} in but has {bw:.2f} in")
    spare = (bw - need) / 6
    xpos, cursor = [], 0.06
    for index, column in enumerate(columns):
        cursor += spare + column["left"]
        xpos.append(cursor)
        cursor += column["right"] + (gaps[index] if index < 4 else 0)
    ax_b.set_xlim(0, bw)
    ax_b.set_ylim(*ylim)
    ax_b.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax_b.spines[side].set_color(ink)
        ax_b.spines[side].set_linewidth(0.7)
    ax_b.tick_params(colors=ink, width=0.7, length=3)
    ax_b.grid(axis="y", color=COLORS["grid"], lw=0.8)
    ax_b.set_axisbelow(True)
    ax_b.tick_params(axis="x", length=0, pad=3)
    ax_b.tick_params(labelsize=sizes["tick"])
    ax_b.set_yticks(auroc_ticks, [f"{tick:.2f}" for tick in auroc_ticks])
    # Each lineage band (and its key rule) spans its two columns and their tick labels, never touching the other.
    spans = {
        "human": (xpos[0] - columns[0]["left"] - 0.05, xpos[1] + columns[1]["right"] + 0.05),
        "nonhuman": (xpos[2] - columns[2]["left"] - 0.05, xpos[3] + columns[3]["right"] + 0.05),
    }
    renderer = figure.canvas.get_renderer()

    def half_label(value):
        item = ax_b.text(0, 0, value, fontsize=sizes["tick"])
        half = item.get_window_extent(renderer).width / figure.dpi / 2
        item.remove()
        return half

    for lineage, (i, j) in {"human": (0, 1), "nonhuman": (2, 3)}.items():
        a = min(spans[lineage][0], xpos[i] - half_label(groups[i]["tick"]) - 0.04)
        b = max(spans[lineage][1], xpos[j] + half_label(groups[j]["tick"]) + 0.04)
        spans[lineage] = (a, b)
    middle = (spans["human"][1] + spans["nonhuman"][0]) / 2
    if spans["human"][1] > middle - 0.03:
        spans["human"] = (spans["human"][0], middle - 0.03)
        spans["nonhuman"] = (middle + 0.03, spans["nonhuman"][1])
    for lineage, (a, b) in spans.items():
        ax_b.axvspan(a, b, color=band_color[lineage], lw=0, zorder=0)
    for x0, group, column in zip(xpos, groups, columns):
        color, marker = lineage_color[group["lineage"]], lineage_marker[group["lineage"]]
        offsets = column["offsets"]
        area = (dot * 72) ** 2 * marker_area[marker]
        solid, hollow = ~group["hollow"], group["hollow"]
        ax_b.scatter(
            x0 + offsets[solid],
            group["values"][solid],
            s=area,
            marker=marker,
            facecolor=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        if hollow.any():
            ax_b.scatter(
                x0 + offsets[hollow],
                group["values"][hollow],
                s=area * 0.85,
                marker=marker,
                facecolor="white",
                edgecolor=color,
                linewidth=0.9,
                zorder=3,
            )
        ax_b.plot(
            [x0 - mean_half, x0 + mean_half],
            [group["mean"]] * 2,
            color=ink,
            lw=1.6,
            solid_capstyle="butt",
            zorder=4,
            path_effects=halo,
        )
    ax_b.set_xticks(xpos, [group["tick"] for group in groups])
    for label in ax_b.get_xticklabels():
        label.set_va("top")
    ax_b.set_ylabel("Transfer AUROC", fontsize=sizes["label"], color=ink, labelpad=4)
    for lineage, (a, b) in spans.items():
        key_horizontal(bx + a, bx + b, by + bh + 0.07, lineage, "Human" if lineage == "human" else "Nonhuman")
    heading(bx - 0.52, top + 0.47, "B", "Generalization is structured, not universal")
    figure.legend(
        handles=[
            plt.Line2D([0], [0], color=ink, lw=1.6, label="group mean"),
            plt.Line2D(
                [0],
                [0],
                marker="o",
                ls="none",
                markerfacecolor="white",
                markeredgecolor=lineage_color["human"],
                markeredgewidth=0.9,
                markersize=4.0,
                label="Combined ↔ tissue (shared data)",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=((bx - 0.02) / width, 0.27 / height),
        ncol=2,
        frameon=False,
        fontsize=sizes["legend"],
        handlelength=1.5,
        handletextpad=0.5,
        columnspacing=1.4,
        borderaxespad=0,
        borderpad=0,
        labelcolor=ink,
    )
    save(figure, output, "figure2_sequence_scope")


def substrate_realization_tables(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    gap_rows = []
    model_rows = []
    for context in CONTEXTS[:4]:
        pair_path = (
            ROOT
            / f"experiments/runs/pair_engagement/{context}/oof_pair_predictions.parquet"
        )
        pairs = pd.read_parquet(pair_path)
        pairs = pairs[pairs["model"] == "training_mean"]
        pairs = pairs[
            ["pair_id", "edited_fraction", "geometry__genomic_gap"]
        ].drop_duplicates("pair_id")
        pairs["gap_log10"] = np.log10(1 + pairs["geometry__genomic_gap"])
        pairs["gap_bin"] = pd.qcut(
            pairs["gap_log10"], 8, labels=False, duplicates="drop"
        )
        summary = (
            pairs.groupby("gap_bin", observed=True)
            .agg(
                gap_log10=("gap_log10", "mean"),
                edited_fraction=("edited_fraction", "mean"),
                n_pairs=("pair_id", "nunique"),
            )
            .reset_index()
        )
        summary["context"] = context
        summary["spearman"] = (
            pairs[["geometry__genomic_gap", "edited_fraction"]]
            .corr(method="spearman")
            .iloc[0, 1]
        )
        summary["source"] = pair_path.relative_to(ROOT).as_posix()
        gap_rows.append(summary)

        metrics_path = (
            ROOT / f"experiments/runs/pair_engagement_ablation/{context}/metrics.csv"
        )
        ci_path = (
            ROOT
            / f"experiments/runs/pair_engagement_ablation/{context}/pair_bootstrap_ci.csv"
        )
        metrics = pd.read_csv(metrics_path).set_index("model")
        ci = pd.read_csv(ci_path)
        delta = ci[
            (ci.model == "combined_16")
            & (ci.reference == "graph_intrinsic")
            & (ci.metric == "r2")
        ].iloc[0]
        model_rows.append(
            {
                "context": context,
                "graph_only_r2": metrics.loc["graph_intrinsic", "r2"],
                "geometry_plus_graph_r2": metrics.loc["combined_16", "r2"],
                "delta_r2_lower": delta["lower"],
                "delta_r2_median": delta["median"],
                "delta_r2_upper": delta["upper"],
                "any_high_auroc": metrics.loc["combined_16", "any_edited_auroc"],
                "source": metrics_path.relative_to(ROOT).as_posix(),
            }
        )
    gap = pd.concat(gap_rows, ignore_index=True)
    models = pd.DataFrame(model_rows)
    copy_source(gap, source, "figure2_gap_editing_burden.csv")
    copy_source(models, source, "figure2_pair_engagement.csv")
    return gap, models


def _spacing_stage_gain(source: Path) -> pd.DataFrame:
    """AUROC gain of the selected predictor's spacing stage over its two matched controls, for every endpoint.

    The same rows that render_paper_tables.py gap_controls() prints (table_s11_gap_controls.tex): candidate gap_stage
    against the same second stage without spacing (no_gap_stage) and the same stage with shuffled spacing
    (shuffled_gap_stage), on development out-of-fold predictions. Percentage points, as in that table: the bootstrap
    median (estimate) and the 95% pair-clustered interval (ci_low, ci_high).
    """
    rows = []
    for context in CONTEXTS:
        path = f"experiments/runs/step11b/gap_controls/{context}/pair_bootstrap_ci.csv"
        for comparator in ("no_gap_stage", "shuffled_gap_stage"):
            row = read_ci(path, "auroc", candidate="gap_stage", reference=comparator)
            rows.append(
                {
                    "context": context,
                    "comparator": comparator,
                    "metric": "auroc",
                    "estimate": 100.0 * row["median"],
                    "ci_low": 100.0 * row["lower"],
                    "ci_high": 100.0 * row["upper"],
                }
            )
    frame = pd.DataFrame(rows)
    copy_source(frame, source, "figure2_spacing_stage_gain.csv")
    return frame


def _spacing_spread(values: list[float], min_gap: float, low: float, high: float) -> np.ndarray:
    """Positions for labels at the ends of lines: same order as `values`, neighbours at least `min_gap` apart, kept
    inside [low, high]."""
    order = np.argsort(values)[::-1]  # top first
    positions = np.array(values, float)[order]
    for index in range(1, len(positions)):
        positions[index] = min(positions[index], positions[index - 1] - min_gap)
    positions += max(0.0, low - positions[-1])
    for index in range(len(positions) - 2, -1, -1):
        positions[index] = max(positions[index], positions[index + 1] + min_gap)
    positions = np.minimum(positions, high)
    placed = np.empty_like(positions)
    placed[order] = positions
    return placed


def spacing_schematic(canvas: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    """Fig. 4A, schematic, not to scale: an inverted Alu pair in the genome with the genomic spacing between the arms;
    the transcript of the + strand, with the spacing marked again; the model input, in which a fixed 10-N separator
    replaces the spacing; and its fold, the paper's licensed RNA drawing, with the arms named and the loop = the 10 N.
    Drawn on the figure canvas (inches) inside the rectangle (x, y, w, h)."""
    blue, teal, amber, separator = COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["separator"]
    ink, muted, arrow = COLORS["text"], COLORS["text_muted"], COLORS["rule"]
    strand, rung, wedge = COLORS["strand"], COLORS["strand_rung"], COLORS["spacing_wedge"]
    label_pt, note_pt, row_pt = 7.2, 6.4, 7.0
    top = y + h
    stretch = h / 2.24  # rows are laid out for a 2.24-in slot; a taller slot spreads them (sizes unchanged)

    def X(u: float) -> float:
        return x + u

    def Y(v: float) -> float:
        return top - v * stretch

    def line(u0, u1, v, color, lw, z=3, **kw):
        canvas.plot([X(u0), X(u1)], [Y(v), Y(v)], color=color, lw=lw, solid_capstyle="butt", zorder=z, **kw)

    def text(u, v, value, size=note_pt, color=muted, **kw):
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        canvas.text(X(u), Y(v), value, fontsize=size, color=color, zorder=6, **kw)

    def bracket(u0, u1, v, color, lw, tick=0.04, down=True):
        d = tick if down else -tick
        canvas.plot([X(u0), X(u0), X(u1), X(u1)], [Y(v + d), Y(v), Y(v), Y(v + d)], color=color, lw=lw,
                    solid_joinstyle="miter", zorder=4)

    def rna(u0, u1, v, color, lw=2.6):
        line(u0, u1, v, color, lw, z=4)
        k = max(2, int(round((u1 - u0) / 0.045)))
        for i in range(k):
            u = u0 + (i + 0.5) * (u1 - u0) / k
            canvas.plot([X(u), X(u)], [Y(v), Y(v - 0.045)], color=color, lw=0.6, zorder=3)

    # Shared x layout: arm 1 sits at the same place in every row.
    l0, l1 = 0.30, 3.12  # strand and transcript extent
    arm1, arm2 = (0.48, 1.08), (2.36, 2.96)
    spacing = (arm1[1], arm2[0])
    mid = (spacing[0] + spacing[1]) / 2

    # Genome: double-stranded DNA with the inverted pair. Blue = the Alu sequence, teal = its complement.
    v_span, v_lab, v_br, v_p, v_m = 0.05, 0.17, 0.26, 0.35, 0.44
    for u0, u1 in [(arm1[0], mid - 0.16), (mid + 0.16, arm2[1])]:
        line(u0, u1, v_span, rung, 0.6)
    for u in (arm1[0], arm2[1]):
        canvas.plot([X(u), X(u)], [Y(v_span - 0.03), Y(v_span + 0.03)], color=rung, lw=0.6, zorder=3)
    text(mid, v_span, "span")
    text(mid, v_lab, "genomic spacing", size=label_pt, color=amber, fontweight="bold")
    bracket(spacing[0], spacing[1], v_br, amber, 1.0)
    n_rungs = 46
    for i in range(n_rungs + 1):
        u = l0 + 0.03 + i * (l1 - l0 - 0.06) / n_rungs
        canvas.plot([X(u), X(u)], [Y(v_p), Y(v_m)], color=rung, lw=0.5, zorder=2)
    line(l0, l1, v_p, strand, 1.0)
    line(l0, l1, v_m, strand, 1.0)
    for (u0, u1), plus, minus in [(arm1, blue, teal), (arm2, teal, blue)]:
        line(u0, u1, v_p, plus, 2.6, z=4)
        line(u0, u1, v_m, minus, 2.6, z=4)
    text(l0 - 0.05, v_p, "+", ha="right")
    text(l0 - 0.05, v_m, "−", ha="right")
    text(0.0, v_lab, "Genome", size=row_pt, color=ink, ha="left", fontweight="bold")
    for (u0, u1), v_arrow, v_text, name in [(arm1, v_p - 0.09, v_p - 0.18, "Alu (+)"),
                                            (arm2, v_m + 0.09, v_m + 0.18, "Alu (−)")]:
        a, b = (u0 + 0.06, u1 - 0.06) if name.endswith("+)") else (u1 - 0.06, u0 + 0.06)
        canvas.add_patch(FancyArrow(X(a), Y(v_arrow), X(b) - X(a), 0, width=0.022, head_width=0.065,
                                    head_length=0.07, length_includes_head=True, color=arrow, lw=0, zorder=4))
        text((u0 + u1) / 2, v_text, name, color=ink)

    # Transcription of the + strand.
    v_rna = 0.94
    canvas.add_patch(FancyArrow(X(mid), Y(0.49), 0, -0.175, width=0.012, head_width=0.05, head_length=0.055,
                                length_includes_head=True, color=arrow, lw=0, zorder=4))
    text(mid - 0.06, 0.575, "transcription", ha="right")

    # RNA: 5' -> 3', arm 1, the genomic spacing, arm 2.
    rna(l0, arm1[0], v_rna, strand, 1.0)
    rna(*arm1, v_rna, blue)
    rna(*spacing, v_rna, strand, 1.0)
    rna(*arm2, v_rna, teal)
    rna(arm2[1], l1, v_rna, strand, 1.0)
    text(l0 - 0.05, v_rna, "5′", color=ink, ha="right")
    text(l1 + 0.05, v_rna, "3′", color=ink, ha="left")
    text(0.0, v_rna - 0.16, "RNA", size=row_pt, color=ink, ha="left", fontweight="bold")
    v_br2 = v_rna - 0.09
    bracket(spacing[0], spacing[1], v_br2, amber, 1.0)
    text(mid, v_br2 - 0.09, "genomic spacing", size=label_pt, color=amber)
    for (u0, u1), name, color in [(arm1, "arm 1", blue), (arm2, "arm 2", teal)]:
        bracket(u0, u1, v_rna + 0.07, rung, 0.6, tick=0.03, down=False)
        text((u0 + u1) / 2, v_rna + 0.15, name, color=color)

    # Model input: arm 1 + 10 N + arm 2. Dashed guides run from the ends of the spacing to the separator's edges.
    v_in = 1.42
    sep = (arm1[1], arm1[1] + 0.30)
    arm2_in = (sep[1], sep[1] + (arm2[1] - arm2[0]))
    g0, g1 = v_rna + 0.03, v_in - 0.065
    canvas.add_patch(Polygon([(X(spacing[0]), Y(g0)), (X(spacing[1]), Y(g0)), (X(sep[1]), Y(g1)),
                              (X(sep[0]), Y(g1))], closed=True, facecolor=wedge, edgecolor="none", zorder=1))
    for u_from, u_to in [(spacing[0], sep[0]), (spacing[1], sep[1])]:
        canvas.plot([X(u_from), X(u_to)], [Y(g0), Y(g1)], color=arrow, lw=0.7, linestyle=(0, (2.2, 1.6)), zorder=2)
    text(spacing[0] + 0.30, g0 + 0.10, "replaced")
    rna(*arm1, v_in, blue)
    canvas.add_patch(plt.Rectangle((X(sep[0]), Y(v_in) - 0.055), sep[1] - sep[0], 0.11, facecolor=separator,
                                   edgecolor="none", zorder=4))
    text((sep[0] + sep[1]) / 2, v_in, "10 N", color="white")
    rna(*arm2_in, v_in, teal)
    text(arm1[0] - 0.05, v_in, "5′", color=ink, ha="right")
    text(arm2_in[1] + 0.05, v_in, "3′", color=ink, ha="left")
    text(0.0, v_in - 0.14, "Model input", size=row_pt, color=ink, ha="left", fontweight="bold")

    # Fold: the licensed RNA drawing; arm 1 runs from the 5' end to the loop, arm 2 from the loop to the 3' end.
    ix0, ix1, v_fold = 1.42, 3.16, 1.885
    ih = 0.56 * stretch
    iy = Y(v_fold) - ih / 2
    page_w, page_h = canvas.get_xlim()[1], canvas.get_ylim()[1]
    sub = canvas.inset_axes((X(ix0) / page_w, iy / page_h, (ix1 - ix0) / page_w, ih / page_h),
                            transform=canvas.transAxes, zorder=2)
    sub.set(xlim=(0, 1), ylim=(0, 1))
    sub.set_axis_off()
    draw_duplex_art(sub)
    art = [p for p in sub.patches if (p.get_gid() or "").startswith("licensed_art__rna__")]
    if len(art) != 1:
        raise RuntimeError("figure2: panel A expects one licensed RNA drawing")
    iw = ix1 - ix0
    ax0, ay0 = X(ix0) + art[0].get_x() * iw, iy + art[0].get_y() * ih
    aw, ah = art[0].get_width() * iw, art[0].get_height() * ih

    def art_point(sx: float, sy: float) -> tuple[float, float]:  # the drawing's viewBox (0 150 400 96) -> inches
        return ax0 + aw * sx / 400, ay0 + ah * (1 - (sy - 150) / 96)

    for sy, name, color, out in [(150.0, "arm 1", blue, +1), (246.0, "arm 2", teal, -1)]:
        (p0, q), (p1, _) = art_point(36, sy), art_point(323, sy)
        q += out * 0.03
        canvas.plot([p0, p0, p1, p1], [q - out * 0.03, q, q, q - out * 0.03], color=color, lw=0.9,
                    solid_joinstyle="miter", zorder=5)
        canvas.text((p0 + p1) / 2, q + out * 0.065, name, fontsize=note_pt, color=color, ha="center", va="center",
                    zorder=6)
    ex, ey = art_point(8, 199)
    canvas.annotate("", xy=(ex - 0.20, ey), xytext=(X(0.70), Y(1.53)), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=arrow, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0,
                                    connectionstyle="arc3,rad=0.35"))
    text(0.70, v_fold + 0.07, "Fold", size=row_pt, color=ink, fontweight="bold")
    lx, ly = art_point(394, 198)
    canvas.text(lx + 0.03, ly, "10 N", fontsize=note_pt, color=separator, ha="left", va="center", zorder=6)
    for sy, end in [(160, "5′"), (239, "3′")]:
        px, py = art_point(8, sy)
        canvas.text(px - 0.02, py, end, fontsize=note_pt, color=ink, ha="right", va="center", zorder=6)


def figure2(output: Path, source: Path) -> None:
    """Genomic spacing: the schematic from the genome to the model input (A), substrate-level editing burden by
    spacing (B), the gain from geometry in pair-level burden models (C) and the spacing stage's site-ranking gain
    over matched controls (D)."""
    gap, engagement = substrate_realization_tables(source)
    gain = _spacing_stage_gain(source)
    tissues = CONTEXTS[:4]
    ordered = engagement.set_index("context").loc[tissues]

    width = MAIN_FIGURE_PRINT_FRACTION["figure2_evidence_map"] * TEXTWIDTH_IN
    ink, muted, grid = COLORS["text"], COLORS["text_muted"], COLORS["grid"]
    tissue_color = {
        "Artery": COLORS["tissue_artery"],
        "Brain": COLORS["tissue_brain"],
        "Liver": COLORS["tissue_liver"],
        "MuscleSkeletal": COLORS["tissue_muscle"],
        "Combined": COLORS["tissue_combined"],
    }
    key_ink = "#3B3E46"  # neutral dark grey for D's comparator key (no endpoint)
    sizes = dict(letter=11, title=8.8, label=7.2, tick=6.7, note=6.4)
    comparator_id = {"no_gap_stage": "nospacing", "shuffled_gap_stage": "shuffled"}  # SVG ids of D's marks
    tick_names = {context: CONTEXT_LABELS[context].replace("Skeletal muscle", "Skeletal\nmuscle") for context in CONTEXTS}

    # Layout in inches: A | B on top, C | D below.
    column = (width - 0.10) / 2
    top_h = 2.70
    title_h, axes_h, below_h = 0.42, 1.18, 0.50
    height = 0.02 + top_h + 0.20 + title_h + axes_h + below_h + 0.02
    figure = plt.figure(figsize=(width, height))
    canvas = figure.add_axes((0, 0, 1, 1), zorder=-1)
    canvas.set(xlim=(0, width), ylim=(0, height))
    canvas.set_axis_off()

    def letter(x: float, y_top: float, value: str) -> None:
        canvas.text(x, y_top, value, fontsize=sizes["letter"], fontweight="bold", ha="left", va="top", color=ink)

    def heading(x: float, y_top: float, value: str, title: str) -> None:
        letter(x, y_top, value)
        canvas.text(
            x + 0.24, y_top - 0.02, title, fontsize=sizes["title"], ha="left", va="top", color=ink, linespacing=1.15
        )

    def data_axes(x: float, y: float, w: float, h: float, grid_axis: str) -> plt.Axes:
        axis = figure.add_axes((x / width, y / height, w / width, h / height))
        axis.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(ink)
            axis.spines[side].set_linewidth(0.7)
        axis.tick_params(colors=ink, width=0.7, length=3)
        axis.grid(axis=grid_axis, color=grid, lw=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=sizes["tick"], length=2.5, pad=2)
        return axis

    def gain_marker(axis: plt.Axes, x: float, y: float, comparator: str, color: str, gid: str) -> None:
        """Filled: gain over the same stage without spacing. Open: gain over the same stage with shuffled spacing."""
        if comparator == "no_gap_stage":
            axis.plot(x, y, marker="o", ms=4.4, color=color, mec="white", mew=0.5, zorder=4, gid=gid)
        else:
            axis.plot(x, y, marker="o", ms=4.0, mfc="white", mec=color, mew=1.1, zorder=4, gid=gid)

    # A: genomic spacing, from the genome to the model input (one-line title; the drawing fills the slot under it).
    y0 = height - 0.02
    heading(0.02, y0, "A", "Genomic spacing, from genome to model input")
    a_bottom = y0 - top_h + 0.02
    spacing_schematic(canvas, 0.02, a_bottom, column - 0.02, y0 - 0.30 - a_bottom)

    # B: mean edited-site fraction by spacing octile, one line per tissue, labelled at its end.
    x_right = 0.04 + column + 0.08
    heading(x_right, y0, "B", "Genomic spacing tracks\nsubstrate-level editing burden")
    b_x, b_y, b_h = x_right + 0.45, y0 - top_h + 0.50, top_h - 0.44 - 0.50
    b_w = width - b_x - 1.26  # the right margin holds the line labels
    ax_b = data_axes(b_x, b_y, b_w, b_h, "y")
    ends = []
    for context in tissues:
        subset = gap[gap.context == context].sort_values("gap_log10")
        color = tissue_color[context]
        ax_b.plot(
            subset.gap_log10,
            subset.edited_fraction,
            color=color,
            lw=1.2,
            marker="o",
            ms=3.0,
            mec="white",
            mew=0.4,
            zorder=3,
            gid=f"B|{context}",
        )
        ends.append((context, subset.gap_log10.iloc[-1], subset.edited_fraction.iloc[-1], subset.spearman.iloc[0]))
    x_low, x_high, y_high = 1.45, 3.52, 0.42
    ax_b.set_xlim(x_low, x_high)
    ax_b.set_ylim(0, y_high)
    ax_b.set_xticks([1.5, 2.0, 2.5, 3.0, 3.5])
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_b.set_xlabel("Mean log10(genomic spacing + 1) within octile", fontsize=sizes["label"], color=ink, labelpad=3)
    ax_b.set_ylabel("Mean edited-site fraction", fontsize=sizes["label"], color=ink, labelpad=3)
    unit_y = y_high / b_h  # data units per inch
    unit_x = (x_high - x_low) / b_w
    line_h = sizes["note"] * 1.2 / 72 * unit_y
    label_y = _spacing_spread([end[2] for end in ends], line_h + 0.006, 0.02, 0.40)
    x_label = x_high + 0.16 * unit_x
    for (context, x_end, y_end, rho), y_text in zip(ends, label_y):
        color = tissue_color[context]
        rho_text = f"ρ = {rho:.2f}".replace("-", "−")
        ax_b.plot(
            [x_end + 0.05 * unit_x, x_label - 0.03 * unit_x],
            [y_end, y_text],
            color=color,
            lw=0.6,
            clip_on=False,
            zorder=2,
        )
        ax_b.text(
            x_label,
            y_text,
            f"{CONTEXT_LABELS[context]}  {rho_text}",
            ha="left",
            va="center",
            fontsize=sizes["note"],
            color=_readable(color, "#FFFFFF"),
            linespacing=1.1,
            clip_on=False,
        )

    # C: geometry + graph minus graph-only R^2 with 95% intervals, R^2 of the combined model beside each.
    y_row = y0 - top_h - 0.20
    y_axes = y_row - title_h - axes_h
    heading(0.02, y_row, "C", "Geometry improves\npair-level burden models")
    ax_c = data_axes(0.52, y_axes, column - 0.50, axes_h, "x")
    for index, context in enumerate(tissues):
        row = ordered.loc[context]
        color = tissue_color[context]
        ax_c.plot(
            [row.delta_r2_lower, row.delta_r2_upper],
            [index, index],
            color=color,
            lw=1.4,
            solid_capstyle="butt",
            zorder=3,
            gid=f"C|{context}|ci",
        )
        ax_c.plot(
            row.delta_r2_median,
            index,
            marker="o",
            ms=4.6,
            color=color,
            mec="white",
            mew=0.5,
            zorder=4,
            gid=f"C|{context}|median",
        )
        ax_c.text(
            row.delta_r2_upper + 0.012,
            index,
            f"R² = {row.geometry_plus_graph_r2:.2f}",
            va="center",
            ha="left",
            fontsize=sizes["note"],
            color=ink,
        )
    ax_c.axvline(0, color=ink, lw=0.7, zorder=2)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_yticks(range(4), [tick_names[context] for context in tissues])
    ax_c.tick_params(axis="y", length=0)
    ax_c.set_ylim(3.55, -0.55)
    ax_c.set_xlim(-0.015, 0.39)
    ax_c.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax_c.set_xticklabels(["0.0", "0.1", "0.2", "0.3"])
    ax_c.set_xlabel(
        "Geometry + graph − graph-only ΔR²\n(95% pair-clustered interval)",
        fontsize=sizes["label"],
        color=ink,
        labelpad=3,
        linespacing=1.15,
    )
    for label in ax_c.get_yticklabels():
        label.set_linespacing(1.0)

    # D: AUROC gain of the spacing stage over its two controls, 95% intervals, on a development band.
    heading(x_right, y_row, "D", "Spacing improves\nsite ranking")
    ax_d = data_axes(x_right + 0.58, y_axes, width - (x_right + 0.58) - 0.04, axes_h, "x")
    offset = {"no_gap_stage": -0.17, "shuffled_gap_stage": 0.17}
    for index, context in enumerate(CONTEXTS):
        color = tissue_color[context]
        for comparator in ("no_gap_stage", "shuffled_gap_stage"):
            row = gain[(gain.context == context) & (gain.comparator == comparator)].iloc[0]
            y = index + offset[comparator]
            mark = f"D|{context}|{comparator_id[comparator]}"
            ax_d.plot(
                [row["ci_low"], row["ci_high"]],
                [y, y],
                color=color,
                lw=1.2,
                solid_capstyle="butt",
                zorder=3,
                gid=f"{mark}|ci",
            )
            gain_marker(ax_d, row["estimate"], y, comparator, color, f"{mark}|median")
    ax_d.axvline(0, color=ink, lw=0.7, zorder=2)
    ax_d.spines["left"].set_visible(False)
    ax_d.set_yticks(range(5), [tick_names[context] for context in CONTEXTS])
    for label in ax_d.get_yticklabels():
        label.set_linespacing(1.0)
    ax_d.tick_params(axis="y", length=0)
    ax_d.set_ylim(4.55, -1.25)  # room above the first row for the status note
    ax_d.set_xlim(-0.05, 1.35)
    ax_d.set_xticks([0.0, 0.5, 1.0])
    ax_d.set_xticklabels(["0.0", "0.5", "1.0"])
    ax_d.set_xlabel(
        "AUROC gain, percentage points\n(95% pair-clustered interval)",
        fontsize=sizes["label"],
        color=ink,
        labelpad=3,
        linespacing=1.15,
    )
    ax_d.set_facecolor(COLORS["band_development"])
    ax_d.text(
        0.5, 0.985, "development", transform=ax_d.transAxes, ha="center", va="top", fontsize=sizes["note"], color=muted
    )
    key_x, key_y = x_right + 1.62, y_row - 0.08
    key_step = sizes["note"] * 1.35 / 72
    for k, (comparator, words) in enumerate(
        [("no_gap_stage", "vs. same stage without spacing"), ("shuffled_gap_stage", "vs. same stage, shuffled spacing")]
    ):
        y = key_y - k * key_step
        gain_marker(canvas, key_x + 0.04, y, comparator, key_ink, f"key|{comparator_id[comparator]}")
        canvas.text(key_x + 0.11, y, words, ha="left", va="center", fontsize=sizes["note"], color=ink)
    save(figure, output, "figure2_evidence_map")


def pair_balance_table() -> pd.DataFrame:
    rows = []
    for context in CONTEXTS:
        frame = sources.read_csv(  # candidate=pair_balanced; reference=development_reference
            ROOT
            / f"experiments/runs/richer_supervision/binary_pair_balanced/{context}/pair_bootstrap_ci.csv"
        )
        frame = frame[frame.metric.isin(["auroc", "auprc", "f1"])].copy()
        frame["context"] = context
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def local_integration_table() -> pd.DataFrame:
    rows = []
    for context in ["MuscleSkeletal", "Liver"]:
        path = sources.path(
            ROOT
            / f"experiments/runs/richer_supervision/pair_local_ensemble_comparison/{context}/pair_bootstrap_ci.csv"
        )
        frame = pd.read_csv(path)
        selected = frame[
            (frame.candidate == "pair_balanced")
            & (frame.reference == "pair_local_ensemble")
            & frame.metric.isin(["auroc", "auprc", "f1"])
        ].copy()
        selected[["lower", "median", "upper"]] = -selected[
            ["upper", "median", "lower"]
        ].to_numpy()
        selected[["candidate", "reference"]] = selected[["reference", "candidate"]].to_numpy()
        selected["context"] = context
        rows.append(selected)
    return pd.concat(rows, ignore_index=True)


GAP_STAGE_COLUMNS = ["graph_logit", "cnn_logit", "gap"]  # whole-duplex graph, local predictor, log(1 + spacing)


def final_predictor_specification() -> dict:
    """The selected predictor as frozen in models/final_v2/gap_stage/<endpoint>/frozen_gap_stage.json: the
    second stage's input columns and the number of seeds averaged per component, identical in every endpoint."""
    per_endpoint = {}
    for context in CONTEXTS:
        path = ROOT / f"models/final_v2/gap_stage/{context}/frozen_gap_stage.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec["columns"] != GAP_STAGE_COLUMNS:
            raise RuntimeError(f"{path}: second-stage columns {spec['columns']} != {GAP_STAGE_COLUMNS}")
        models = [Path(m) for m in spec["final_models"]]
        graph = {m.parents[1].name for m in models if m.name == "binary_pair_balanced"}
        local = {m.parents[1].name for m in models if m.name == "binary_pair_balanced_cnn"}
        if len(graph) + len(local) != len(models):
            raise RuntimeError(f"{path}: unexpected component in final_models")
        per_endpoint[context] = (len(graph), len(local))
    if len(set(per_endpoint.values())) != 1:
        raise RuntimeError(f"seed counts differ between endpoints: {per_endpoint}")
    graph_seeds, local_seeds = next(iter(per_endpoint.values()))
    return {
        "columns": GAP_STAGE_COLUMNS,
        "graph_seeds": graph_seeds,
        "local_seeds": local_seeds,
        "endpoints": len(per_endpoint),
        "source": "models/final_v2/gap_stage/{" + ",".join(CONTEXTS) + "}/frozen_gap_stage.json",
    }


def architecture_panel(axis: plt.Axes, spec: dict) -> None:
    """Two independently trained components, each averaged over seeds, and a logistic second stage with spacing."""
    axis.set_axis_off()
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_title(
        "Two independently trained views, combined with genomic spacing",
        loc="left",
        fontweight="bold",
    )

    def arrow(start, end, color):
        axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=8,
                color=color,
                lw=0.95,
                shrinkA=0,
                shrinkB=0,
            )
        )

    def text(x, y, label, size=7, color=COLORS["ink"], **kw):
        axis.text(
            x, y, label, fontsize=size, color=color, ha="center", va="center", **kw
        )

    for x, label in [
        (0.105, "LEARNING"),
        (0.33, "REPRESENTATION"),
        (0.545, "COMPUTATION"),
        (0.700, "SEED MEAN"),
        (0.850, "SECOND STAGE"),
    ]:
        text(x, 0.925, label, 6.1, COLORS["gray"], fontweight="bold")
    text(0.105, 0.70, "Pair-first", 7.5, COLORS["green"], fontweight="bold")
    add_asset(axis, "pair_weighting_editorial", (0.025, 0.40, 0.15, 0.23))
    text(0.105, 0.33, "all valid high/low sites", 6.5)
    text(0.105, 0.235, "equal pair weights\nwithin each class", 6.3, COLORS["gray"])

    junction = (0.217, 0.525)
    axis.plot([0.180, 0.217], [0.525, 0.525], color=COLORS["green"], lw=1)
    axis.scatter([junction[0]], [junction[1]], s=12, color=COLORS["green"], zorder=4)

    stage_left, stage_right, stage_bottom, stage_top = 0.778, 0.922, 0.385, 0.645
    for y, color, title, motif, computation, detail, logit, seeds in [
        (
            0.71,
            COLORS["blue"],
            "Whole duplex",
            "whole_duplex_graph_view",
            "Graph message passing",
            "whole-duplex pooling",
            "z1",
            spec["graph_seeds"],
        ),
        (
            0.34,
            COLORS["purple"],
            "Target aligned",
            "target_local_editorial",
            "Local convolution",
            "target/partner windows",
            "z2",
            spec["local_seeds"],
        ),
    ]:
        axis.plot(
            [0.260, 0.640], [y - 0.135, y - 0.135], color=color, lw=0.55, alpha=0.28
        )
        text(0.33, y + 0.117, title, 7.1, color, fontweight="bold")
        add_asset(axis, motif, (0.257, y - 0.107, 0.15, 0.165))
        # Route to the illustrated representation, including the narrower local
        # enlargement; the branch must not terminate in its surrounding space.
        local_view = motif == "target_local_editorial"
        arrow(junction, (0.291 if local_view else 0.25, y - 0.02), color)
        arrow((0.381 if local_view else 0.415, y - 0.02), (0.450, y - 0.02), color)
        # Text names the operations; braces define scope, without decorative nodes.
        text(0.545, y + 0.022, computation, 6.7, color)
        text(0.545, y - 0.074, detail, 6.25, COLORS["gray"])
        axis.plot(
            [0.455, 0.455, 0.635, 0.635],
            [y + 0.065, y - 0.115, y - 0.115, y + 0.065],
            color=color,
            lw=0.65,
        )
        arrow((0.643, y - 0.02), (0.678, y - 0.02), color)
        text(0.700, y - 0.02, logit, 10, color)
        text(0.700, y - 0.115, f"{seeds} training runs,\naveraged", 5.9, COLORS["gray"], linespacing=1.1)
        # each seed-averaged logit enters the second stage
        arrow((0.722, y - 0.02), (stage_left, 0.585 if y > 0.5 else 0.445), color)
    # The second stage: a logistic model on the two averaged logits and the log spacing.
    axis.plot(
        [stage_left, stage_right, stage_right, stage_left, stage_left],
        [stage_bottom, stage_bottom, stage_top, stage_top, stage_bottom],
        color=COLORS["navy"],
        lw=0.8,
    )
    text(0.850, 0.555, "Logistic", 7.2, COLORS["navy"], fontweight="bold")
    text(0.850, 0.465, f"{len(spec['columns'])} standardized\ninputs, L2 penalty", 5.9, COLORS["gray"],
         linespacing=1.1)
    text(0.850, 0.835, "Genomic spacing", 6.7, COLORS["amber"], fontweight="bold")
    text(0.850, 0.770, r"$s=\log(1+\mathrm{spacing})$", 6.6, COLORS["amber"])
    arrow((0.850, 0.735), (0.850, stage_top), COLORS["amber"])
    arrow((stage_right, 0.515), (0.948, 0.515), COLORS["navy"])
    text(0.968, 0.535, r"$p$", 10, COLORS["navy"])
    text(0.968, 0.455, "probability", 5.9, COLORS["gray"])
    text(0.850, 0.165, "p = σ(w1z1 + w2z2 + w3s + b)", 7.3)
    axis.plot([0, 1], [0.07, 0.07], color="#D3DCE0", lw=0.65)
    text(
        0.5,
        0.007,
        "Components trained independently · second stage fitted on training rows; "
        "penalty and threshold chosen on validation rows",
        6.6,
        COLORS["gray"],
    )


# Figure 5, panels A-D: positions in inches (origin bottom-left) on a TEXTWIDTH_IN x 7.10 in canvas, drawn at print
# size; type in points. Figure-level texts and key marks are placed in figure fractions, not inch offsets, so that
# save()'s tight crop moves them together with the axes.
_PRINCIPLES_HEIGHT_IN = 7.10
_PRINCIPLES_AXES_IN = (2.62, 1.55)  # width, height of each of A-D
_PRINCIPLES_COLUMNS_IN = (0.56, 4.38)  # left edge of the left (A, C) and right (B, D) axes
_PRINCIPLES_LETTERS_IN = (0.02, 3.56)  # panel letters of the left and right column
_PRINCIPLES_ROWS_IN = (7.10, 4.62)  # top of each row (letter line); the axes start 0.42 in lower
_PRINCIPLES_E_TOP_IN = 2.00  # top of panel E (its letter and title)
_PRINCIPLES_TYPE = {"tick": 6.9, "label": 7.2, "key": 6.6, "note": 6.4, "title": 8.8, "letter": 11}
_PRINCIPLES_METRICS = {  # metric: printed name, colour, marker; colour and shape both code the metric
    "auroc": ("AUROC", "metric_auroc", "o"),
    "auprc": ("AUPRC", "metric_auprc", "s"),
    "f1": ("F1", "metric_f1", "D"),
}
_PRINCIPLES_MARKER_PT = 3.9  # circle size; squares and diamonds are drawn smaller so the three read as equal
# Panel E's printed geometry, in inches and points on the page: architecture_panel() is drawn on an axes that prints
# at 5.0941 x 1.4401 in (the shape its two illustrations are fitted to), the axes is then widened to print at
# 5.8500 x 1.7020 in, and every point size inside E (type, lines, dots, arrow heads) prints at 0.939 of its nominal
# value. figure3() converts these to figure inches with the figure's print scale.
_PRINCIPLES_E_FITTED_PRINT_IN = (5.0941, 1.4401)
_PRINCIPLES_E_PRINT_IN = (5.8500, 1.7020)
_PRINCIPLES_E_POINT_PRINT = 0.939


def _principles_metric_style(metric: str) -> tuple[str, str, float]:
    _, key, marker = _PRINCIPLES_METRICS[metric]
    return COLORS[key], marker, _PRINCIPLES_MARKER_PT * {"o": 1.0, "s": 0.88, "D": 0.80}[marker]


def _principles_data_axes(axis: plt.Axes) -> None:
    """Left and bottom spines only, ink ticks and labels, no grid."""
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(COLORS["text"])
        axis.spines[side].set_linewidth(0.7)
    axis.tick_params(colors=COLORS["text"], width=0.7, length=3)
    axis.set_axisbelow(True)
    axis.patch.set_visible(False)
    axis.tick_params(labelsize=_PRINCIPLES_TYPE["tick"])
    for label in (axis.xaxis.label, axis.yaxis.label):
        label.set_size(_PRINCIPLES_TYPE["label"])
        label.set_color(COLORS["text"])


def _principles_rect_in(axis: plt.Axes) -> tuple[float, float, float, float]:
    """An axes' left, bottom, width and height in inches."""
    box = axis.get_position()
    width, height = axis.figure.get_size_inches()
    return box.x0 * width, box.y0 * height, box.width * width, box.height * height


def _principles_heading(figure: plt.Figure, x: float, y_top: float, letter: str, title: str) -> None:
    """Panel letter and title; (x, y_top) in inches, placed in figure fractions."""
    width, height = figure.get_size_inches()
    figure.text(x / width, (y_top - 0.05) / height, letter, fontsize=_PRINCIPLES_TYPE["letter"], fontweight="bold",
                ha="left", va="top", color=COLORS["text"])
    figure.text((x + 0.24) / width, (y_top - 0.07) / height, title, fontsize=_PRINCIPLES_TYPE["title"], ha="left",
                va="top", color=COLORS["text"])


def _principles_key_row(figure: plt.Figure, x: float, y: float,
                        items: list[tuple[str, str, str, float, str]]) -> None:
    """A one-line key without a frame; (x, y) in inches, placed in figure fractions: items = (marker, face, edge,
    size, label)."""
    width, height = figure.get_size_inches()
    renderer = figure.canvas.get_renderer()
    for marker, face, edge, size, label in items:
        figure.add_artist(plt.Line2D([(x + 0.05) / width], [y / height], transform=figure.transFigure, marker=marker,
                                    ms=size, mfc=face, mec=edge, mew=0.9, ls="none", zorder=5))
        text = figure.text((x + 0.12) / width, y / height, label, ha="left", va="center",
                           fontsize=_PRINCIPLES_TYPE["key"], color=COLORS["text"])
        x += 0.12 + text.get_window_extent(renderer).width / figure.dpi + 0.17


def _principles_key_above(axis: plt.Axes, items: list[tuple[str, str, str, float, str]]) -> None:
    x0, y0, _, height = _principles_rect_in(axis)
    _principles_key_row(axis.figure, x0 - 0.04, y0 + height + 0.13, items)


def _principles_metric_key(axis: plt.Axes) -> None:
    items = []
    for metric, (name, _, _) in _PRINCIPLES_METRICS.items():
        color, marker, size = _principles_metric_style(metric)
        items.append((marker, color, color, size, name))
    _principles_key_above(axis, items)


def _principles_arrow(axis: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    axis.annotate("", xy=(x1, y1), xytext=(x0, y0),
                  arrowprops=dict(arrowstyle="-|>", color=COLORS["step_note_arrow"], lw=0.6, mutation_scale=5,
                                  shrinkA=0, shrinkB=0))


def _principles_check_range(values, low: float, high: float, panel: str) -> None:
    """The A-D axes have fixed ranges; refuse to draw a value outside them."""
    values = np.asarray(values, dtype=float)
    if values.min() < low or values.max() > high:
        raise RuntimeError(f"figure3 panel {panel}: values {values.min():.4g}..{values.max():.4g} outside the axis "
                           f"range {low}..{high}")


def _principles_print_scale(figure: plt.Figure, stem: str) -> float:
    """Printed inches per figure inch, as save() sizes the figure: tight bounding box plus padding at print width."""
    renderer = figure.canvas.get_renderer()
    svg_width_in = figure.get_tightbbox(renderer).width + 2 * float(plt.rcParams["savefig.pad_inches"])
    return TEXTWIDTH_IN * MAIN_FIGURE_PRINT_FRACTION[stem] / svg_width_in


def _principles_scale_points(axis: plt.Axes, factor: float) -> None:
    """Multiply every size in points inside `axis` and its insets (type, line widths, marker, dot and arrow-head
    sizes) by `factor`, so the panel keeps its proportions when its axes are scaled by the same factor."""
    for artist in axis.findobj(include_self=False):
        if isinstance(artist, mtext.Text):
            artist.set_fontsize(factor * artist.get_fontsize())
        elif isinstance(artist, plt.Line2D):
            artist.set_linewidth(factor * artist.get_linewidth())
            artist.set_markersize(factor * artist.get_markersize())
            artist.set_markeredgewidth(factor * artist.get_markeredgewidth())
        elif hasattr(artist, "get_sizes"):  # dots drawn with scatter
            artist.set_sizes(factor**2 * np.asarray(artist.get_sizes()))
            artist.set_linewidths(factor * np.asarray(artist.get_linewidths()))
        elif hasattr(artist, "get_linewidth"):  # patches and arrows
            artist.set_linewidth(factor * artist.get_linewidth())
            if isinstance(artist, FancyArrowPatch):
                artist.set_mutation_scale(factor * artist.get_mutation_scale())


def _principles_panel_a(axis: plt.Axes, supervision: pd.DataFrame) -> None:
    """Muscle development OOF along the supervision steps; the last step is the pair-first whole-duplex model."""
    type_ = _PRINCIPLES_TYPE
    _principles_data_axes(axis)
    x = np.arange(3)
    axis.set(xlim=(-0.32, 2.80), ylim=(0.75, 0.905))
    ticks = np.round(np.arange(0.76, 0.901, 0.02), 2)
    axis.set_yticks(ticks)
    axis.set_yticklabels([f"{tick:.2f}" for tick in ticks])
    axis.set_xticks(
        x,
        ["Internal reference\n(original labels)", "+ all high/low\nlabels", "+ pair-first\nweighting"],
        fontsize=type_["tick"],
        linespacing=1.1,
    )
    axis.tick_params(axis="x", length=0, pad=4)
    axis.set_ylabel("Muscle development OOF")
    models = ["development_reference", "expanded_site", "expanded_pair"]
    for metric, (name, _, _) in _PRINCIPLES_METRICS.items():
        color, marker, size = _principles_metric_style(metric)
        values = supervision.loc[models, metric].to_numpy()
        _principles_check_range(values, 0.75, 0.905, "A")
        axis.plot(x, values, color=color, lw=1.0, marker=marker, ms=size, mfc=color, mec=color, zorder=3,
                  clip_on=False)
        axis.text(2.16, values[-1], name, color=_readable(color, "#FFFFFF"), fontsize=type_["key"], ha="left",
                  va="center")
    for x0, x1, note in [(0, 1, "+ valid labels"), (1, 2, "+ pair-aware weighting")]:
        _principles_arrow(axis, x0 + 0.12, 0.7555, x1 - 0.12, 0.7555)
        axis.text((x0 + x1) / 2, 0.7585, note, ha="center", va="bottom", fontsize=type_["note"],
                  color=COLORS["text"])
    axis.annotate("= Pair-first whole-duplex", xy=(2.0, -0.19), xycoords=("data", "axes fraction"), ha="center",
                  va="top", fontsize=type_["note"], color=COLORS["text"])


def _principles_panel_b(axis: plt.Axes, pair: pd.DataFrame) -> None:
    """Pair-first minus internal reference, per endpoint, with 95% intervals."""
    _principles_data_axes(axis)
    positions = np.arange(len(CONTEXTS))
    for index, metric in enumerate(_PRINCIPLES_METRICS):
        color, marker, size = _principles_metric_style(metric)
        subset = pair[pair.metric == metric].set_index("context").loc[CONTEXTS]
        _principles_check_range(100 * subset[["lower", "upper"]].to_numpy(), -0.3, 6.3, "B")
        axis.errorbar(
            100 * subset["median"],
            positions + (index - 1) * 0.22,
            xerr=np.vstack([100 * (subset["median"] - subset["lower"]), 100 * (subset["upper"] - subset["median"])]),
            fmt=marker, ms=size, color=color, mfc=color, mec=color, elinewidth=0.9, capsize=0.0, capthick=0.9,
            zorder=3,
        )
    axis.axvline(0, color=COLORS["text"], lw=0.7, zorder=2)
    axis.set_ylim(len(CONTEXTS) - 0.5, -0.5)
    axis.set_yticks(positions, [CONTEXT_LABELS[context] for context in CONTEXTS])
    axis.tick_params(axis="y", length=0, pad=4)
    axis.set_xlim(-0.3, 6.3)
    axis.set_xticks(range(7), [str(tick) for tick in range(7)])
    axis.set_xlabel("Pair-first − internal reference (points)", labelpad=3)
    _principles_metric_key(axis)


def _principles_panel_c(axis: plt.Axes, representations: pd.DataFrame, shift_nt: int) -> None:
    """Muscle development OOF per representation; open marks and dashed lines = the pair-first start."""
    type_ = _PRINCIPLES_TYPE
    _principles_data_axes(axis)
    x = np.arange(4)
    axis.set(xlim=(-0.45, 3.45), ylim=(0.64, 0.945))
    ticks = np.round(np.arange(0.65, 0.901, 0.05), 2)
    axis.set_yticks(ticks)
    axis.set_yticklabels([f"{tick:.2f}" for tick in ticks])
    labels = ["Pair-first\nwhole-duplex", "Focal-node\ngraph", "Aligned\nlocal", f"Shifted {shift_nt} nt\n(control)"]
    axis.set_xticks(x, labels, fontsize=type_["tick"], linespacing=1.1)
    axis.tick_params(axis="x", length=0, pad=4)
    axis.set_ylabel("Muscle development OOF")
    for index, metric in enumerate(_PRINCIPLES_METRICS):
        color, marker, size = _principles_metric_style(metric)
        values = representations[metric].to_numpy()
        _principles_check_range(values, 0.64, 0.945, "C")
        axis.axhline(values[0], color=color, lw=0.8, ls=(0, (3.5, 2.5)), zorder=1, alpha=0.9)
        positions = x + (index - 1) * 0.22
        axis.plot(positions[:1], values[:1], ls="none", marker=marker, ms=size, mfc="white", mec=color, mew=1.1,
                  zorder=4)
        axis.plot(positions[1:], values[1:], ls="none", marker=marker, ms=size, mfc=color, mec=color, mew=0.8,
                  zorder=4)
    axis.text(-0.40, 0.9235, "start = end of A", ha="left", va="bottom", fontsize=type_["note"],
              color=COLORS["text"])
    _principles_metric_key(axis)


def _principles_panel_d(axis: plt.Axes, integration: pd.DataFrame) -> None:
    """Equal-weight average minus pair-first whole-duplex, per metric; filled = skeletal muscle, open = liver."""
    _principles_data_axes(axis)
    for row_index, metric in enumerate(_PRINCIPLES_METRICS):
        color, marker, size = _principles_metric_style(metric)
        for offset, (context, filled) in zip([-0.13, 0.13], [("MuscleSkeletal", True), ("Liver", False)]):
            row = integration[(integration.context == context) & (integration.metric == metric)].iloc[0]
            _principles_check_range(100 * row[["lower", "upper"]].to_numpy(), -0.3, 6.3, "D")
            axis.errorbar(
                [100 * row["median"]],
                [row_index + offset],
                xerr=[[100 * (row["median"] - row["lower"])], [100 * (row["upper"] - row["median"])]],
                fmt=marker, ms=size, color=color, mfc=color if filled else "white", mec=color, mew=1.0,
                elinewidth=0.9, capsize=0.0, capthick=0.9, zorder=3,
            )
    axis.set_ylim(2.5, -0.5)
    axis.set_yticks(range(3), [name for name, _, _ in _PRINCIPLES_METRICS.values()])
    axis.tick_params(axis="y", length=0, pad=4)
    axis.axvline(0, color=COLORS["text"], lw=0.7, zorder=2)
    axis.set_xlim(-0.3, 6.3)
    axis.set_xticks(range(7), [str(tick) for tick in range(7)])
    axis.set_xlabel("Equal-weight average − pair-first whole-duplex\n(points; 95% pair-clustered CI)", labelpad=3,
                    linespacing=1.15)
    gray = COLORS["key_marker"]
    _principles_key_above(axis, [("o", gray, gray, 4.4, "Skeletal muscle"), ("o", "white", gray, 4.4, "Liver")])


def figure3(output: Path, source: Path) -> None:
    final_spec = final_predictor_specification()
    control_path = sources.path(
        ROOT / "experiments/runs/richer_supervision/local_alignment_control/"
        "MuscleSkeletal/summary.json"
    )
    control = json.loads(control_path.read_text(encoding="utf-8"))
    shift_match = re.search(r"(\d+)-nt-shifted", control["scope"])
    if shift_match is None:
        raise RuntimeError("Could not recover shifted-window control offset")
    shift_nt = int(shift_match.group(1))

    pair = pair_balance_table()
    integration = local_integration_table()
    supervision = sources.read_csv(
        ROOT / "experiments/runs/richer_supervision/pair_balance_comparison/metrics.csv"
    )
    focal_metrics = sources.read_csv(
        ROOT / "experiments/runs/richer_supervision/pooling_comparison/metrics.csv"
    )
    alignment_metrics = sources.read_csv(
        ROOT
        / "experiments/runs/richer_supervision/local_alignment_control/MuscleSkeletal/metrics.csv"
    )
    copy_source(pair, source, "figure3_pair_balance_ci.csv")
    copy_source(integration, source, "figure3_integration_ci.csv")
    copy_source(supervision, source, "figure3_supervision_decomposition.csv")
    copy_source(focal_metrics, source, "figure3_focal_metrics.csv")
    copy_source(alignment_metrics, source, "figure3_alignment_metrics.csv")
    copy_source(
        pd.DataFrame(
            [
                {
                    "quantity": "second_stage_inputs",
                    "value": "; ".join(final_spec["columns"]),
                    "source": f"{final_spec['source']}: columns",
                },
                {
                    "quantity": "whole_duplex_graph_seeds_averaged",
                    "value": final_spec["graph_seeds"],
                    "source": f"{final_spec['source']}: final_models (binary_pair_balanced)",
                },
                {
                    "quantity": "local_predictor_seeds_averaged",
                    "value": final_spec["local_seeds"],
                    "source": f"{final_spec['source']}: final_models (binary_pair_balanced_cnn)",
                },
                {
                    "quantity": "second_stage_endpoints",
                    "value": final_spec["endpoints"],
                    "source": final_spec["source"],
                },
                {
                    "quantity": "shifted_control_offset_nt",
                    "value": shift_nt,
                    "source": control_path.relative_to(ROOT).as_posix(),
                },
            ]
        ),
        source,
        "figure3_model_specification.csv",
    )

    representation_rows = []
    for label, frame, model in [
        ("Whole-duplex\nonly", alignment_metrics, "pair_balanced"),
        ("Focal-node\ngraph", focal_metrics, "focal"),
        ("Aligned\nlocal", alignment_metrics, "aligned_local"),
        (f"Shifted\n{shift_nt} nt", alignment_metrics, "shifted_local"),
    ]:
        row = frame[frame.model == model].iloc[0]
        representation_rows.append(
            {
                "representation": label,
                **{metric: row[metric] for metric in ["auroc", "auprc", "f1"]},
            }
        )
    representations = pd.DataFrame(representation_rows)
    copy_source(representations, source, "figure3_representation_metrics.csv")
    # A's last model is C's first column: the figure names both "pair-first whole-duplex".
    end_of_a = supervision.set_index("model").loc["expanded_pair", ["auroc", "auprc", "f1"]].to_numpy(float)
    if not np.array_equal(end_of_a, representations.loc[0, ["auroc", "auprc", "f1"]].to_numpy(float)):
        raise RuntimeError("figure3: panel C's first column must be panel A's last model")

    stem = "figure3_organizing_principles"
    width, height = TEXTWIDTH_IN, _PRINCIPLES_HEIGHT_IN
    axes_w, axes_h = _PRINCIPLES_AXES_IN
    figure = plt.figure(figsize=(width, height))
    panels = {}
    for key, column, row in [("A", 0, 0), ("B", 1, 0), ("C", 0, 1), ("D", 1, 1)]:
        bottom = _PRINCIPLES_ROWS_IN[row] - 0.42 - axes_h
        panels[key] = figure.add_axes(
            (_PRINCIPLES_COLUMNS_IN[column] / width, bottom / height, axes_w / width, axes_h / height), zorder=2
        )
    for key, column, row, title in [
        ("A", 0, 0, "Label expansion and pair weighting both help"),
        ("B", 1, 0, "Pair-first gains replicate"),
        ("C", 0, 1, "Target-centered context adds signal"),
        ("D", 1, 1, "Independently optimized views are complementary"),
    ]:
        _principles_heading(figure, _PRINCIPLES_LETTERS_IN[column], _PRINCIPLES_ROWS_IN[row] + 0.01, key, title)
    _principles_panel_a(panels["A"], supervision.set_index("model"))
    _principles_panel_b(panels["B"], pair)
    _principles_panel_c(panels["C"], representations, shift_nt)
    _principles_panel_d(panels["D"], integration)

    # E: architecture_panel() at its printed size, its letter under A's and C's, its top at _PRINCIPLES_E_TOP_IN.
    scale = _principles_print_scale(figure, stem)
    factor = _PRINCIPLES_E_POINT_PRINT / scale
    drawn_w, drawn_h = (size / scale for size in _PRINCIPLES_E_FITTED_PRINT_IN)
    e_width, e_height = (size / scale for size in _PRINCIPLES_E_PRINT_IN)
    e_left = _PRINCIPLES_COLUMNS_IN[0] / width
    ax_e = figure.add_axes((e_left, 0.0, drawn_w / width, drawn_h / height))
    panel_label(ax_e, "E")
    with plt.rc_context({"axes.titlepad": factor * float(plt.rcParams["axes.titlepad"])}):
        architecture_panel(ax_e, final_spec)
    ax_e.set_position((e_left, 0.0, e_width / width, e_height / height))
    _principles_scale_points(ax_e, factor)
    renderer = figure.canvas.get_renderer()
    letter_a = next(text for text in figure.texts if text.get_text() == "A")
    letter_e = next(text for text in ax_e.texts if text.get_text() == "E")
    shift_x = (letter_a.get_window_extent(renderer).x0 - letter_e.get_window_extent(renderer).x0) / figure.dpi
    shift_y = _PRINCIPLES_E_TOP_IN - ax_e.get_tightbbox(renderer).y1 / figure.dpi
    left, bottom, _, _ = _principles_rect_in(ax_e)
    ax_e.set_position(((left + shift_x) / width, (bottom + shift_y) / height, e_width / width, e_height / height))
    if abs(_principles_print_scale(figure, stem) - scale) > 1e-9:
        raise RuntimeError("figure3: panel E must lie within the width of panels A-D")
    save(figure, output, "figure3_organizing_principles")


def final_tables(
    source: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Test set: evaluation 3 through paper_sources; AdarEdit and the selected predictor (gap stage) only.
    metrics = sources.read_csv(ROOT / "results/adarpro/final_locked_test/metrics.csv")
    rows = []
    for context in CONTEXTS:
        ci = sources.read_csv(
            ROOT / f"results/adarpro/final_locked_test/{context}_pair_bootstrap_ci.csv"
        )
        ci["context"] = context
        rows.append(ci)
    confidence = pd.concat(rows, ignore_index=True)
    transitions = sources.read_csv(
        ROOT / "figures/final/source_tables/final_error_transitions.csv"
    )
    matched = sources.read_csv(ROOT / "figures/final/source_tables/final_matched_recall.csv")
    matched_ci = sources.read_csv(
        ROOT / "figures/final/source_tables/final_matched_recall_pair_bootstrap_ci.csv"
    )
    copy_source(metrics, source, "figure4_locked_metrics.csv")
    copy_source(confidence, source, "figure4_locked_metric_ci.csv")
    copy_source(transitions, source, "figure4_error_transitions.csv")
    merged = matched.merge(
        matched_ci[matched_ci.metric == "false_positives"], on="context", how="left"
    )
    copy_source(merged, source, "figure4_matched_recall.csv")
    return metrics, confidence, transitions, merged


NONHUMAN_ANIMALS = ["Octopus", "Ptychodera", "Strongylocentrotus"]  # labelled as in Fig. 3
# Genus names print in italics, as in the captions and the SI table; "Octopus" is read as the common name.
ITALIC_GENERA = {"Ptychodera", "Strongylocentrotus"}


def genus_in_text(name: str) -> str:
    """A genus name inside a longer label, in italics (mathtext, Nimbus Sans italic)."""
    return rf"$\mathit{{{name}}}$" if name in ITALIC_GENERA else name


def nonhuman_transfer_table(source: Path) -> pd.DataFrame:
    """Fig. 6E: the artery-trained selected predictor on AdarEdit's nonhuman test sets, without retraining, against
    the stronger of AdarEdit's two supplied artery checkpoints and AdarEdit trained on that animal's own data."""
    contrasts = pd.read_csv(ROOT / "results/adarpro/nonhuman_transfer/contrasts.csv")
    artery = contrasts[contrasts.endpoint == "Artery"]
    rows = []
    for species in NONHUMAN_ANIMALS:
        human = artery[(artery.contrast == "selected_minus_adaredit_human_stronger") & (artery.species == species)]
        own = artery[(artery.contrast == "selected_minus_adaredit_animal_stronger") & (artery.species == species)]
        if len(human) != 1 or len(own) != 1:
            raise RuntimeError(f"nonhuman transfer: Artery {species} contrast rows")
        human, own = human.iloc[0], own.iloc[0]
        if human.auroc_a != own.auroc_a or human.b_column != "adaredit_bioaware_Artery":
            raise RuntimeError(f"nonhuman transfer: Artery {species}: predictor AUROC or AdarEdit checkpoint differs")
        rows.append({"species": species, "selected_auroc": human.auroc_a, "adaredit_human_auroc": human.auroc_b,
                     "adaredit_human_checkpoint": human.b_column, "adaredit_own_auroc": own.auroc_b,
                     "adaredit_own_checkpoint": own.b_column, "delta": human.delta, "lower": human.L95,
                     "upper": human.U95, "verdict": human.word.split(" (")[0], "n_sites": int(human.n_sites),
                     "n_regions": int(human.n_regions)})
    table = pd.DataFrame(rows)
    copy_source(table, source, "figure4_nonhuman_transfer.csv")
    return table


_TRANSFER_SPECIES_COLOR = {  # one colour per animal: its icon in panel E
    "Octopus": "species_octopus",
    "Ptychodera": "species_acorn_worm",
    "Strongylocentrotus": "species_sea_urchin",
}
_TRANSFER_COMMON_NAME = {"Octopus": "Octopus", "Ptychodera": "Acorn worm", "Strongylocentrotus": "Sea urchin"}


def _transfer_stroke(axis: plt.Axes) -> float:
    """Line width in points for about 1% of an icon's box, so strokes keep their proportion at any icon size."""
    width_in = axis.get_position().width * axis.figure.get_figwidth()
    return max(width_in * 1.25, 0.3 / 1.1)


def _transfer_octopus(axis: plt.Axes, color: str) -> None:
    """Octopus: mantle with two eyes over eight wavy arms."""
    from matplotlib.patches import Ellipse

    k = _transfer_stroke(axis)
    for index, x0 in enumerate(np.linspace(0.30, 0.70, 8)):
        t = np.linspace(0, 1, 40)
        spread = (x0 - 0.5) * 0.9
        x = x0 + spread * t + 0.04 * np.sin(6 * t + index)
        y = 0.46 - 0.40 * t
        axis.plot(x, y, color=color, lw=3.2 * k, solid_capstyle="round", zorder=1)
    axis.add_patch(Ellipse((0.5, 0.66), 0.50, 0.56, color=color, zorder=2))
    for eye_x in (0.41, 0.59):
        axis.add_patch(Circle((eye_x, 0.60), 0.065, color="white", zorder=3))
        axis.add_patch(Circle((eye_x, 0.59), 0.03, color=COLORS["icon_eye"], zorder=4))


def _transfer_acorn_worm(axis: plt.Axes, color: str) -> None:
    """Acorn worm: proboscis, collar and a tapering trunk with gill slits."""
    from matplotlib.patches import Ellipse

    k = _transfer_stroke(axis)
    t = np.linspace(0, 1, 120)
    x = 0.34 + 0.62 * t
    y = 0.5 + 0.10 * np.sin(2.6 * np.pi * t) * t
    for index in range(len(t) - 1):
        axis.plot(x[index:index + 2], y[index:index + 2], color=color, lw=(7.5 - 5.5 * t[index]) * k,
                  solid_capstyle="round", zorder=1)
    axis.add_patch(FancyBboxPatch((0.22, 0.42), 0.12, 0.16, boxstyle="round,pad=0.01,rounding_size=0.04",
                                  color=color, alpha=0.75, zorder=2))
    axis.add_patch(Ellipse((0.13, 0.5), 0.20, 0.15, color=color, zorder=3))
    for gill_x in (0.40, 0.45, 0.50):
        axis.plot([gill_x, gill_x], [0.455, 0.545], color="white", lw=0.8 * k, zorder=4)


def _transfer_sea_urchin(axis: plt.Axes, color: str) -> None:
    """Sea urchin: round test with spines and five-fold rows of dots."""
    k = _transfer_stroke(axis)
    for angle in np.linspace(0, 2 * np.pi, 30, endpoint=False):
        r1, r2 = 0.20, 0.46 if int(angle * 10) % 2 else 0.40
        axis.plot([0.5 + r1 * np.cos(angle), 0.5 + r2 * np.cos(angle)],
                  [0.5 + r1 * np.sin(angle), 0.5 + r2 * np.sin(angle)],
                  color=color, lw=1.1 * k, solid_capstyle="round", zorder=1)
    axis.add_patch(Circle((0.5, 0.5), 0.23, color=color, zorder=2))
    for angle in np.linspace(0, 2 * np.pi, 5, endpoint=False):
        for radius in (0.07, 0.14):
            axis.add_patch(Circle((0.5 + radius * np.cos(angle + np.pi / 2), 0.5 + radius * np.sin(angle + np.pi / 2)),
                                  0.018, color="white", alpha=0.85, zorder=3))


def _transfer_icon(
    figure: plt.Figure, species: str, x_in: float, y_in: float, width_in: float, color: str | None = None
) -> plt.Axes:
    """The animal's icon centred at (x_in, y_in) inches from the figure's lower left corner, width_in wide; drawn in
    the animal's colour unless `color` is given."""
    fig_w, fig_h = figure.get_figwidth(), figure.get_figheight()
    axis = figure.add_axes([(x_in - width_in / 2) / fig_w, (y_in - width_in / 2) / fig_h, width_in / fig_w,
                            width_in / fig_h])
    axis.set_zorder(5)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_aspect("equal")
    axis.axis("off")
    draw = {"Octopus": _transfer_octopus, "Ptychodera": _transfer_acorn_worm,
            "Strongylocentrotus": _transfer_sea_urchin}[species]
    draw(axis, color or COLORS[_TRANSFER_SPECIES_COLOR[species]])
    return axis


def figure4(output: Path, source: Path) -> None:
    """Held-out test of the selected predictor against AdarEdit (A-D) and its transfer to other animals without
    retraining (E)."""
    metrics, confidence, transitions, _matched = final_tables(source)
    nonhuman = nonhuman_transfer_table(source)

    width = MAIN_FIGURE_PRINT_FRACTION["figure4_locked_validation"] * TEXTWIDTH_IN
    ink = COLORS["text"]
    selected, gray = COLORS["green"], COLORS["model_adaredit"]  # the selected predictor is green, as in panel B
    gray_text = _readable(gray, "#FFFFFF")
    sizes = dict(title=8.8, letter=11, tick=7.0, category=7.3, label=7.5, key=7.0, delta=7.3, header=7.0)
    model_ms, metric_ms = 5.3, 4.3
    metric_style = {  # colour and marker both code the metric; squares and diamonds drawn smaller to read as equal
        "auroc": ("AUROC", COLORS["metric_auroc"], "o", metric_ms),
        "auprc": ("AUPRC", COLORS["metric_auprc"], "s", metric_ms * 0.9),
        "f1": ("F1", COLORS["metric_f1"], "D", metric_ms * 0.8),
    }
    own_icon_in = 0.21  # AdarEdit trained on that animal: the animal drawn in AdarEdit's grey

    # Layout in inches from the top: A | B, C | D, then E at full width. Rows: heading, key, axes.
    row1_title = 0.06 + 0.15
    row1_key = row1_title + 0.20
    row1_top = row1_key + 0.13
    row1_bottom = row1_top + 1.70
    row2_title = row1_bottom + 0.50 + 0.24
    row2_bottom = row2_title + 0.20 + 0.13 + 1.42
    row3_title = row2_bottom + 0.36 + 0.24
    row3_key = row3_title + 0.20
    row3_top = row3_key + 0.15
    row3_bottom = row3_top + 1.02
    height = row3_bottom + 0.38
    left_x, left_w, right_x, right_w = 0.98, 2.40, 4.56, 2.42  # axes of A, C | B, D
    letter_x, title_x = 0.03, 0.27  # headings of the left column (A, C) and of E
    right_letter_x, right_title_x = 3.66, 3.90  # headings of the right column (B, D)
    e_x, e_w = 1.62, 6.20 - 1.62  # E's axes
    e_icon_x, e_name_x, e_delta_x = 0.19, 0.37, 6.64

    figure = plt.figure(figsize=(width, height))
    canvas = figure.add_axes((0, 0, 1, 1), zorder=-1)
    canvas.set_xlim(0, width)
    canvas.set_ylim(0, height)
    canvas.axis("off")

    def axes_at(x: float, top: float, w: float, bottom: float) -> plt.Axes:
        return figure.add_axes([x / width, (height - bottom) / height, w / width, (bottom - top) / height])

    def to_in(axis: plt.Axes, x: float, y: float) -> tuple[float, float]:
        px = axis.transData.transform((x, y))
        return px[0] / figure.dpi, px[1] / figure.dpi

    def heading(y_top: float, letter: str, title: str, at: tuple[float, float] = (letter_x, title_x)) -> None:
        canvas.text(at[0], height - y_top, letter, fontsize=sizes["letter"], fontweight="bold", ha="left",
                    va="baseline", color=ink)
        canvas.text(at[1], height - y_top, title, fontsize=sizes["title"], ha="left", va="baseline", color=ink)

    def key_row(y_top: float, items: list) -> None:
        """One unframed row of key entries, left to right: each item draws its handle and returns its width."""
        x, y = title_x, height - y_top
        for handle, label in items:
            handle_w = handle(x, y)
            text = canvas.text(x + handle_w + 0.05, y, label, ha="left", va="center", fontsize=sizes["key"], color=ink)
            x += handle_w + 0.05 + text.get_window_extent().width / figure.dpi + 0.24

    def metric_handle(metric: str):
        _, color, marker, size = metric_style[metric]

        def draw(x: float, y: float) -> float:
            canvas.plot([x, x + 0.17], [y, y], color=color, lw=0.9, solid_capstyle="butt")
            canvas.plot(x + 0.085, y, ls="none", marker=marker, ms=size, color=color)
            return 0.17

        return draw

    def model_mark(axis: plt.Axes, x, y, model: str) -> None:
        """AdarEdit: hollow grey circle (white face hides the line), under the selected predictor's green dot, so
        both stay visible where they nearly coincide."""
        if model == "adaredit":
            axis.plot(x, y, ls="none", marker="o", ms=model_ms, mfc="white", mec=gray, mew=1.15, zorder=3)
        else:
            # the same dot as panel B's scatter (s=24 points squared, edge 1 pt in the face colour)
            axis.plot(x, y, ls="none", marker="o", ms=np.sqrt(24), mfc=selected, mec=selected, mew=1.0, zorder=4)

    def model_handle(model: str):
        def draw(x: float, y: float) -> float:
            model_mark(canvas, x + 0.05, y, model)
            return 0.10

        return draw

    def own_handle(x: float, y: float) -> float:
        for index, species in enumerate(NONHUMAN_ANIMALS):
            _transfer_icon(figure, species, x + 0.075 + 0.155 * index, y, 0.145, color=gray)
        return 0.455

    def data_axes(axis: plt.Axes) -> None:
        """Bottom spine only, light vertical grid behind the data, ink ticks."""
        axis.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(ink)
            axis.spines[side].set_linewidth(0.7)
        axis.tick_params(colors=ink, width=0.7, length=3)
        axis.grid(axis="x", color=COLORS["grid"], lw=0.8)
        axis.set_axisbelow(True)
        axis.patch.set_visible(False)  # the bands drawn behind E's rows show through
        axis.spines["left"].set_visible(False)

    def check_range(values, low: float, high: float, panel: str) -> None:
        values = np.asarray(values, float)
        if values.min() < low or values.max() > high:
            raise RuntimeError(f"figure4 panel {panel}: values outside the axis range [{low}, {high}]")

    ax_a = axes_at(left_x, row1_top, left_w, row1_bottom)
    row2_top = row2_title + 0.18  # C and D have no key row
    ax_b = axes_at(right_x, row1_top, right_w, row1_bottom)
    ax_c = axes_at(left_x, row2_top, left_w, row2_bottom)
    ax_d = axes_at(right_x, row2_top, right_w, row2_bottom)
    ax_e = axes_at(e_x, row3_top, e_w, row3_bottom)

    # A: selected predictor minus AdarEdit per endpoint (median, 95% pair-clustered interval), one mark per metric.
    positions = np.arange(len(CONTEXTS))
    for offset, metric in zip((-0.24, 0.0, 0.24), ("auroc", "auprc", "f1")):
        _, color, marker, size = metric_style[metric]
        subset = confidence[confidence.metric == metric].set_index("context").loc[CONTEXTS]
        check_range(100 * subset[["lower", "upper"]].to_numpy(), -0.5, 10.8, "A")
        ax_a.errorbar(
            100 * subset["median"],
            positions + offset,
            xerr=np.vstack([100 * (subset["median"] - subset["lower"]), 100 * (subset["upper"] - subset["median"])]),
            fmt=marker, ms=size, color=color, ecolor=color, elinewidth=0.9, capsize=1.6, capthick=0.9, zorder=3,
        )
    ax_a.axvline(0, color=ink, lw=0.8, zorder=2)
    data_axes(ax_a)
    ax_a.set_yticks(positions, [CONTEXT_LABELS[x] for x in CONTEXTS])
    ax_a.tick_params(axis="y", length=0, pad=4, labelsize=sizes["category"], labelcolor=ink)
    ax_a.tick_params(axis="x", labelsize=sizes["tick"])
    ax_a.set_ylim(4.55, -0.55)
    ax_a.set_xlim(-0.5, 10.8)
    ax_a.set_xticks([0, 2, 4, 6, 8, 10])
    ax_a.set_xlabel("Selected predictor − AdarEdit\n(points; 95% pair-clustered CI)", fontsize=sizes["label"],
                    color=ink, labelpad=3)

    base = (
        metrics[metrics.model == sources.TEST_BASELINE]
        .set_index("context")
        .loc[CONTEXTS]
    )
    cand = (
        metrics[metrics.model == sources.TEST_CANDIDATE]
        .set_index("context")
        .loc[CONTEXTS]
    )
    y = np.arange(len(CONTEXTS))
    for index, context in enumerate(CONTEXTS):
        ax_b.plot(
            [base.loc[context, "f1"], cand.loc[context, "f1"]],
            [index, index],
            color="#CBD3D8",
            lw=2,
            zorder=1,
        )
    ax_b.scatter(base.f1, y, color=COLORS["gray"], s=24, label="AdarEdit", zorder=2)
    ax_b.scatter(
        cand.f1,
        y,
        color=COLORS["green"],
        s=24,
        label="Selected predictor",
        zorder=3,
    )
    ax_b.set_yticks(y, [CONTEXT_LABELS[x] for x in CONTEXTS])
    ax_b.invert_yaxis()
    f1_values = np.concatenate([base.f1.to_numpy(), cand.f1.to_numpy()])  # limits follow the data
    ax_b.set_xlim(np.floor(100 * f1_values.min() - 1.0) / 100, f1_values.max() + 0.008)
    ax_b.set_xlabel("F1")
    ax_b.set_ylim(4.3, -0.85)
    ax_b.legend(
        frameon=False,
        ncol=2,
        fontsize=6.2,
        loc="upper left",
        borderaxespad=0.35,
        columnspacing=0.9,
        handletextpad=0.3,
    )
    clean_axis(ax_b)

    brier = confidence[confidence.metric == "brier"].set_index("context").loc[CONTEXTS]
    reduction = -brier["median"]
    ax_c.errorbar(
        reduction,
        y,
        xerr=np.vstack([reduction + brier["upper"], -brier["lower"] - reduction]),
        fmt="o",
        ms=4.5,
        capsize=2,
        color=COLORS["purple"],
    )
    ax_c.axvline(0, color=COLORS["ink"], lw=0.7)
    ax_c.set_yticks(y, [CONTEXT_LABELS[x] for x in CONTEXTS])
    ax_c.invert_yaxis()
    brier_high = float((-brier["lower"]).max())  # right end of the widest reduction interval (data-driven)
    step = 0.02 if brier_high > 0.04 else 0.01
    top = (np.floor(brier_high / step) + 1) * step
    ax_c.set_xticks(np.arange(0.0, top + step / 2, step))
    ax_c.set_xlim(-0.1 * step, top)
    ax_c.set_xlabel("Brier-score reduction (95% pair-clustered CI)")
    ax_c.set_ylim(4.3, -0.85)
    clean_axis(ax_c)

    transitions = transitions.set_index("context").loc[CONTEXTS]
    ax_d.barh(
        y - 0.15,
        100 * transitions.fp_rescue_rate,
        height=0.27,
        color=COLORS["teal"],
        label="FP rescued",
    )
    ax_d.barh(
        y + 0.15,
        100 * transitions.tp_damage_rate,
        height=0.27,
        color=COLORS["red"],
        label="TP damaged",
    )
    ax_d.set_yticks(y, [CONTEXT_LABELS[x] for x in CONTEXTS])
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Sites (%) at frozen threshold")
    ax_d.legend(
        frameon=False,
        loc="lower right",
        ncol=1,
        fontsize=5.7,
        borderaxespad=0.4,
    )
    clean_axis(ax_d)
    d_high = 100 * float(max(transitions.fp_rescue_rate.max(), transitions.tp_damage_rate.max()))
    ax_d.set_xlim(0, 10 * np.ceil(d_high / 10) + 20)  # room for the lower-right legend beside the bottom bars
    ax_d.set_xticks(np.arange(0, ax_d.get_xlim()[1] + 5, 10))  # a tick every 10 points at any panel width

    heading(row1_title, "A", "Frozen canonical held-out evaluation")
    heading(row1_title, "B", "Absolute held-out F1", at=(right_letter_x, right_title_x))
    heading(row2_title, "C", "Probability error decreases")
    heading(row2_title, "D", "FP rescue exceeds TP damage", at=(right_letter_x, right_title_x))
    heading(row3_title, "E", "Transfer to other animals without retraining")
    key_row(row1_key, [(metric_handle(m), metric_style[m][0]) for m in ("auroc", "auprc", "f1")])
    key_row(row3_key, [(model_handle("adaredit"), "AdarEdit (Bio-aware)"),
                       (model_handle("selected"), "Selected predictor"),
                       (own_handle, "AdarEdit trained on that animal")])

    # E: the artery-trained selected predictor and AdarEdit on each animal's test set; the animal's own AdarEdit is
    # the animal's icon in grey; right column = difference from AdarEdit in AUROC points (bold: the 95%
    # region-bootstrap interval excludes zero).
    low = np.floor(100 * min(nonhuman.adaredit_human_auroc.min(), nonhuman.selected_auroc.min(),
                             nonhuman.adaredit_own_auroc.min()) - 1.0) / 100
    high = 0.905
    check_range(nonhuman[["adaredit_human_auroc", "selected_auroc", "adaredit_own_auroc"]].to_numpy(), low, high, "E")
    per_in = (high - low) / e_w  # AUROC per inch
    for index, row in nonhuman.iterrows():
        a, b, own = row.adaredit_human_auroc, row.selected_auroc, row.adaredit_own_auroc
        gap = (own_icon_in / 2 + 0.03) * per_in
        if min(a, b) < own < max(a, b):  # the line leaves the grey icon a clear gap
            segments = [(min(a, b), own - gap), (own + gap, max(a, b))]
        else:
            segments = [(a, b)]
        for x0, x1 in segments:
            ax_e.plot([x0, x1], [index, index], color=COLORS["dumbbell_line"], lw=1.8, zorder=1, solid_capstyle="butt")
        model_mark(ax_e, row.selected_auroc, index, "selected")
        model_mark(ax_e, row.adaredit_human_auroc, index, "adaredit")
    data_axes(ax_e)
    ax_e.set_xlim(low, high)
    ax_e.set_ylim(len(nonhuman) - 0.5, -0.62)
    ax_e.set_yticks([])
    ax_e.set_xticks(list(np.arange(np.ceil(low * 50) / 50, high, 0.02)))
    ax_e.tick_params(axis="x", labelsize=sizes["tick"])
    ax_e.spines["bottom"].set_bounds(low, high)
    ax_e.set_xlabel("AUROC on nonhuman test sets", fontsize=sizes["label"], color=ink, labelpad=3)

    row_h = abs(to_in(ax_e, low, 1)[1] - to_in(ax_e, low, 0)[1])
    for index, row in nonhuman.iterrows():
        _, y_row = to_in(ax_e, low, index)
        canvas.add_patch(plt.Rectangle((0.03, y_row - 0.39 * row_h), width - 0.06, 0.78 * row_h,
                                       facecolor=COLORS["band_nonhuman"], edgecolor="none", zorder=0))
        _transfer_icon(figure, row.species, e_icon_x, y_row, 0.25)
        canvas.text(e_name_x, y_row, _TRANSFER_COMMON_NAME[row.species], ha="left", va="center",
                    fontsize=sizes["category"], color=ink)
        x_own, _ = to_in(ax_e, row.adaredit_own_auroc, index)
        _transfer_icon(figure, row.species, x_own, y_row, own_icon_in, color=gray)
        better = row.verdict == "BEATS"
        canvas.text(e_delta_x, y_row, f"{100 * row.delta:+.1f}", ha="center", va="center", fontsize=sizes["delta"],
                    color=_readable(selected, COLORS["band_nonhuman"]) if better else gray_text,
                    fontweight="bold" if better else "normal")
    _, y_first = to_in(ax_e, low, 0)
    canvas.text(e_delta_x, y_first + 0.39 * row_h + 0.085, "Δ points", ha="center", va="bottom",
                fontsize=sizes["header"], color=ink)
    save(figure, output, "figure4_locked_validation")


def supplementary_figures(output: Path, source: Path) -> None:
    # S1: internal development scores make the evaluation regime explicit.
    frames = []
    for context in ["MuscleSkeletal", "Liver"]:
        frame = sources.read_csv(
            ROOT
            / f"experiments/runs/richer_supervision/pair_local_ensemble_comparison/{context}/metrics.csv"
        )
        frame["context"] = context
        frames.append(frame)
    dev = pd.concat(frames, ignore_index=True)
    copy_source(dev, source, "figureS1_development_metrics.csv")
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), sharey=True)
    models = ["development_reference", "pair_balanced", "local", "pair_local_ensemble"]
    labels = [
        "Internal\nreference",
        "Pair-first",
        "Local\npredictor",
        "Equal-weight\naverage",
    ]
    for axis, metric in zip(axes, ["auroc", "auprc", "f1"]):
        for j, context in enumerate(["MuscleSkeletal", "Liver"]):
            subset = dev[dev.context == context].set_index("model").loc[models]
            axis.plot(
                np.arange(4),
                subset[metric],
                marker="o",
                color=COLORS["amber"] if j == 0 else COLORS["teal"],
                alpha=1 if j == 0 else 0.8,
                label=CONTEXT_LABELS[context],
            )
        axis.set_xticks(range(4), labels, rotation=30, ha="right")
        axis.set_title(metric.upper())
        clean_axis(axis, "y")
    axes[0].set_ylabel("Pair-disjoint development OOF")
    axes[-1].legend(frameon=False)
    figure.suptitle(
        "Development comparisons use an identical-fold internal reference",
        fontweight="bold",
        fontsize=10,
    )
    figure.tight_layout()
    save(figure, output, "figureS1_development_regime")

    # S2: negative biological feature formulations and matched controls.
    selected = []
    specs = [
        (
            "ILF2/ILF3/STRBP panel, muscle",
            "experiments/runs/residual_pilot/MuscleSkeletal/pair_bootstrap_ci.csv",
            {"model": "baseline_plus_biological_suppressors"},
        ),
        (
            "All predicted RBP binding, muscle",
            "experiments/runs/residual_pilot/MuscleSkeletal/pair_bootstrap_ci.csv",
            {"model": "baseline_plus_all_predicted_binding"},
        ),
        (
            "Matched random features, muscle",
            "experiments/runs/residual_pilot/MuscleSkeletal/pair_bootstrap_ci.csv",
            {"model": "baseline_plus_matched_random"},
        ),
        (
            "Inverted-Alu geometry, muscle",
            "experiments/runs/genomic_residual_v2/MuscleSkeletal/pair_bootstrap_ci.csv",
            {"model": "baseline_plus_geometry"},
        ),
        (
            "H3K36me3, liver",
            "experiments/runs/chromatin_residual/Liver/pair_bootstrap_ci.csv",
            {"model": "baseline_plus_h3k36me3_multiscale_occupancy"},
        ),
        (
            "H3K36me3 +1 Mb control, liver",
            "experiments/runs/chromatin_residual/Liver/pair_bootstrap_ci.csv",
            {"model": "baseline_plus_shift1mb_control"},
        ),
    ]
    for label, path, selectors in specs:
        for metric in ["auroc", "auprc", "f1"]:
            row = read_ci(path, metric, **selectors)
            selected.append(
                {
                    "feature": label,
                    "metric": metric,
                    "lower": row["lower"],
                    "median": row["median"],
                    "upper": row["upper"],
                    "source": path,
                }
            )
    negative = pd.DataFrame(selected)
    copy_source(negative, source, "figureS2_biological_features_ci.csv")
    figure, axis = plt.subplots(figsize=(7.0, 3.7))
    feature_order = [spec[0] for spec in specs][::-1]
    y = np.arange(len(feature_order))
    for offset, metric in zip([-0.16, 0, 0.16], ["auroc", "auprc", "f1"]):
        subset = (
            negative[negative.metric == metric].set_index("feature").loc[feature_order]
        )
        axis.errorbar(
            100 * subset["median"],
            y + offset,
            xerr=np.vstack(
                [
                    100 * (subset["median"] - subset["lower"]),
                    100 * (subset["upper"] - subset["median"]),
                ]
            ),
            fmt="o",
            ms=4,
            capsize=2,
            color={
                "auroc": COLORS["blue"],
                "auprc": COLORS["teal"],
                "f1": COLORS["green"],
            }[metric],
            label=metric.upper(),
        )
    axis.axvline(0, color=COLORS["ink"], lw=0.7)
    axis.set_xlabel("Candidate − same-fold reference (percentage points)")
    axis.set_yticks(y, feature_order)
    axis.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.68, -0.18),
    )
    clean_axis(axis)
    figure.suptitle(
        "Exploratory screens of contextual annotations",
        fontweight="bold",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.95))
    save(figure, output, "figureS2_biological_feature_controls")

    # S3: natural-prevalence robustness.
    natural_frames = []
    for context in ["MuscleSkeletal", "Liver"]:
        frame = sources.read_csv(  # PNAS's four models and the selected predictor (gap_stage)
            ROOT
            / f"experiments/runs/richer_supervision/natural_prevalence/pair_local_comparison/{context}/metrics.csv"
        )
        frame["context"] = context
        natural_frames.append(frame)
    natural = pd.concat(natural_frames, ignore_index=True)
    copy_source(natural, source, "figureS3_natural_prevalence_metrics.csv")
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    model_order = [
        "development_reference",
        "pair_balanced",
        "local",
        "pair_local_ensemble",
        "gap_stage",
    ]
    model_labels = [
        "Internal ref.",
        "Pair-first",
        "Local predictor",
        "Equal-weight average",
        "Selected predictor",
    ]
    for axis, context in zip(axes, ["MuscleSkeletal", "Liver"]):
        subset = natural[natural.context == context].set_index("model").loc[model_order]
        x = np.arange(len(model_order))
        axis.bar(
            x - 0.17, subset.auprc, width=0.34, color=COLORS["teal"], label="AUPRC"
        )
        axis.bar(x + 0.17, subset.f1, width=0.34, color=COLORS["green"], label="F1")
        axis.set_xticks(x, model_labels, rotation=18, ha="right")
        axis.set_title(CONTEXT_LABELS[context], fontweight="bold")
        axis.set_ylabel("Natural-prevalence performance")
        clean_axis(axis, "y")
    axes[-1].legend(frameon=False)
    figure.tight_layout()
    save(figure, output, "figureS3_natural_prevalence")

    # S4: unified comparison (preregistered decision rules).
    unified = sources.read_csv(
        ROOT
        / "experiments/runs/unified/comparison_primary/MuscleSkeletal/pair_bootstrap_ci.csv"
    )
    unified = unified[
        (unified.candidate == "unified") & (unified.reference == "frozen_ensemble")
    ].copy()
    copy_source(unified, source, "figureS4_unified_vs_ensemble_ci.csv")
    shown = unified[
        unified.metric.isin(
            ["auroc", "auprc", "f1", "precision", "recall", "specificity", "brier"]
        )
    ].copy()
    order = ["auroc", "auprc", "f1", "precision", "recall", "specificity", "brier"]
    shown["order"] = shown.metric.map({x: i for i, x in enumerate(order)})
    shown = shown.sort_values("order", ascending=False)
    figure, axis = plt.subplots(figsize=(5.7, 3.0))
    y = np.arange(len(shown))
    # Red only when the whole 95% interval is on the adverse side; gray when it includes zero.
    colors = [
        COLORS["red"]
        if (row.metric != "brier" and row["upper"] < 0)
        or (row.metric == "brier" and row["lower"] > 0)
        else COLORS["gray"]
        for _, row in shown.iterrows()
    ]
    for i, (_, row) in enumerate(shown.iterrows()):
        axis.errorbar(
            100 * row["median"],
            i,
            xerr=np.array(
                [
                    [100 * (row["median"] - row["lower"])],
                    [100 * (row["upper"] - row["median"])],
                ]
            ),
            fmt="o",
            color=colors[i],
            capsize=2.2,
        )
    axis.axvline(0, color=COLORS["ink"], lw=0.8)
    axis.set_yticks(
        y,
        [
            "Brier (increase)" if x == "brier" else {"auroc": "AUROC", "auprc": "AUPRC", "f1": "F1",
                                                    "precision": "Precision", "recall": "Recall",
                                                    "specificity": "Specificity"}.get(x, x.upper())
            for x in shown.metric
        ],
    )
    axis.set_xlabel("Unified − two-model combination (percentage points)")
    axis.set_title(
        "Unified model did not surpass the two-model combination",
        loc="left",
        fontweight="bold",
    )
    clean_axis(axis)
    figure.tight_layout()
    save(figure, output, "figureS4_unified_negative_result")

    # S5: canonical ROC and PR curves from saved curve source table.
    curves = sources.read_csv(ROOT / "figures/final/source_tables/final_roc_pr_curves.csv")
    copy_source(curves, source, "figureS5_locked_roc_pr_curves.csv")
    figure, axes = plt.subplots(2, 5, figsize=(7.0, 3.1), sharex="row", sharey="row")
    for column, context in enumerate(CONTEXTS):
        for row_index, curve in enumerate(["ROC", "PR"]):
            axis = axes[row_index, column]
            subset = curves[(curves.context == context) & (curves.curve == curve)]
            for model, color, style in [
                (sources.TEST_CURVE_BASELINE, COLORS["gray"], "--"),
                (sources.TEST_CANDIDATE, COLORS["green"], "-"),
            ]:
                values = subset[subset.model == model]
                axis.plot(values.x, values.y, color=color, linestyle=style, lw=1.1)
            if curve == "ROC":
                axis.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.5, linestyle=":")
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            clean_axis(axis, None)
            if row_index == 0:
                axis.set_title(CONTEXT_LABELS[context], fontsize=7.5, fontweight="bold")
            if column == 0:
                axis.set_ylabel("TPR" if curve == "ROC" else "Precision")
            if row_index == 1:
                axis.set_xlabel("Recall")
            elif row_index == 0:
                axis.set_xlabel("FPR")
    figure.legend(
        [
            plt.Line2D([0], [0], color=COLORS["gray"], linestyle="--"),
            plt.Line2D([0], [0], color=COLORS["green"]),
        ],
        ["AdarEdit", "Selected predictor"],
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
    )
    figure.suptitle(
        "Canonical held-out ROC and precision–recall curves",
        fontsize=10,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(figure, output, "figureS5_locked_curves")

    # S6: final calibration.
    calibration = sources.read_csv(
        ROOT / "figures/final/source_tables/final_calibration.csv"
    )
    copy_source(calibration, source, "figureS6_locked_calibration.csv")
    figure, axes = plt.subplots(1, 5, figsize=(7.0, 2.05), sharex=True, sharey=True)
    for axis, context in zip(axes, CONTEXTS):
        subset = calibration[calibration.context == context]
        for model, color, style in [
            (sources.TEST_CURVE_BASELINE, COLORS["gray"], "--"),
            (sources.TEST_CANDIDATE, COLORS["green"], "-"),
        ]:
            values = subset[subset.model == model]
            axis.plot(
                values.mean_predicted_probability,
                values.observed_fraction,
                color=color,
                linestyle=style,
                marker="o",
                ms=2,
                lw=0.9,
            )
        axis.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.5, linestyle=":")
        axis.set_title(CONTEXT_LABELS[context], fontsize=7.3)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        clean_axis(axis, None)
    axes[0].set_ylabel("Observed")
    for axis in axes:
        axis.set_xlabel("Predicted")
    figure.suptitle("Canonical held-out calibration", fontsize=9.5, fontweight="bold")
    figure.legend(
        [
            plt.Line2D([0], [0], color=COLORS["gray"], linestyle="--"),
            plt.Line2D([0], [0], color=COLORS["green"]),
        ],
        ["AdarEdit", "Selected predictor"],
        frameon=False,
        ncol=2,
        loc="lower center",
        fontsize=7,
    )
    figure.tight_layout(rect=(0, 0.16, 1, 0.92))
    save(figure, output, "figureS6_locked_calibration")

    # S7: tissue-dependent site changes over stable substrate rankings.
    variation_path = (
        ROOT
        / "experiments/runs/post_analysis/tissue_variation/per_site_variation.parquet"
    )
    switch_path = (
        ROOT
        / "experiments/runs/post_analysis/tissue_variation/strict_switch_matrix.csv"
    )
    stability_path = (
        ROOT
        / "experiments/runs/post_analysis/pair_stability/cross_tissue_pair_stability.csv"
    )
    variation = pd.read_parquet(variation_path)
    variation = variation[variation.observed_tissues == 4].copy()
    switches = pd.read_csv(switch_path)
    stability = pd.read_csv(stability_path)
    copy_source(
        pd.DataFrame(
            {
                "editing_index_range": np.sort(variation.editing_index_range),
                "fraction_at_or_above": 1
                - np.arange(len(variation), dtype=float) / len(variation),
            }
        ),
        source,
        "figureS7_editing_range_survival.csv",
    )

    figure = plt.figure(figsize=(7.0, 5.0))
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 1.1],
        width_ratios=[1.05, 0.95],
        hspace=0.56,
        wspace=0.42,
    )
    ax_a = figure.add_subplot(grid[0, 0])
    ax_b = figure.add_subplot(grid[0, 1])
    ax_c = figure.add_subplot(grid[1, :])

    ordered_range = np.sort(variation.editing_index_range.to_numpy(dtype=float))
    survival = 100 * (1 - np.arange(len(ordered_range)) / len(ordered_range))
    ax_a.plot(ordered_range, survival, color=COLORS["purple"], lw=1.7)
    for threshold in (1, 5, 10, 15):
        fraction = 100 * variation.editing_index_range.ge(threshold).mean()
        ax_a.scatter(threshold, fraction, s=24, color=COLORS["purple"], zorder=3)
        ax_a.text(
            threshold + 0.8,
            fraction + 1.5,
            f"{fraction:.1f}%",
            fontsize=6.7,
            color=COLORS["purple"],
            va="bottom",
        )
    ax_a.set_xlim(0, 50)
    ax_a.set_ylim(0, 102)
    ax_a.set_xlabel("Within-site EditingIndex range (percentage points)")
    ax_a.set_ylabel("Sites at or above range (%)")
    ax_a.set_title(
        "Editing differs at matched sites",
        loc="left",
        fontweight="bold",
    )
    ax_a.text(
        0.99,
        0.95,
        f"{len(variation):,} sites observed in all four tissues",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        color=COLORS["gray"],
    )
    panel_label(ax_a, "A")
    clean_axis(ax_a, "both")

    tissues = ["Artery", "Brain", "Liver", "MuscleSkeletal"]
    tissue_labels = ["Artery", "Brain", "Liver", "Skeletal\nmuscle"]
    matrix = np.full((4, 4), np.nan)
    counts = np.zeros((4, 4), dtype=int)
    for row in switches.itertuples(index=False):
        i = tissues.index(row.edited_tissue)
        j = tissues.index(row.nonedited_tissue)
        matrix[i, j] = row.strict_switch_per_10000_shared
        counts[i, j] = row.strict_switch_sites
    matrix_max = float(np.nanmax(matrix))
    switch_norm = Normalize(vmin=0, vmax=matrix_max)
    switch_cmap = plt.get_cmap("YlOrRd")
    ax_b.set_xlim(-0.5, 3.5)
    ax_b.set_ylim(3.5, -0.5)
    for i in range(4):
        for j in range(4):
            facecolor = (
                "#F1F3F4"
                if i == j or np.isnan(matrix[i, j])
                else switch_cmap(switch_norm(matrix[i, j]))
            )
            ax_b.add_patch(
                plt.Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor=facecolor,
                    edgecolor="white",
                    lw=1,
                )
            )
            if i == j:
                continue
            color = "white" if matrix[i, j] > 0.48 * matrix_max else COLORS["ink"]
            ax_b.text(
                j,
                i,
                f"{counts[i, j]:,}\n({matrix[i, j]:.1f})",
                ha="center",
                va="center",
                fontsize=6.2,
                color=color,
                linespacing=1.0,
            )
    ax_b.set_xticks(range(4), tissue_labels)
    ax_b.set_yticks(range(4), tissue_labels)
    ax_b.set_xlabel("Nonedited tissue (<1%)")
    ax_b.set_ylabel("Edited tissue (≥15%)")
    ax_b.set_title(
        "Strict state switches are asymmetric", loc="left", fontweight="bold"
    )
    color_axis = ax_b.inset_axes([1.055, 0.0, 0.042, 1.0])
    color_steps = np.linspace(0, matrix_max, 49)
    for lower, upper in itertools.pairwise(color_steps):
        color_axis.add_patch(
            plt.Rectangle(
                (0, lower),
                1,
                upper - lower,
                facecolor=switch_cmap(switch_norm((lower + upper) / 2)),
                edgecolor="none",
            )
        )
    color_axis.set_xlim(0, 1)
    color_axis.set_ylim(0, matrix_max)
    color_axis.set_xticks([])
    color_axis.yaxis.tick_right()
    color_axis.yaxis.set_label_position("right")
    color_axis.set_ylabel("Switches per 10,000 shared sites", fontsize=6.8)
    color_axis.tick_params(axis="y", labelsize=6.4, width=0.6, length=2.5)
    color_axis.spines[["top", "bottom", "left"]].set_visible(False)
    color_axis.spines["right"].set_linewidth(0.6)
    panel_label(ax_b, "B")

    pairs = [
        ("Artery", "Brain"),
        ("Artery", "Liver"),
        ("Artery", "MuscleSkeletal"),
        ("Brain", "Liver"),
        ("Brain", "MuscleSkeletal"),
        ("Liver", "MuscleSkeletal"),
    ]
    pair_labels = [
        "Artery–Brain",
        "Artery–Liver",
        "Artery–Muscle",
        "Brain–Liver",
        "Brain–Muscle",
        "Liver–Muscle",
    ]
    y = np.arange(len(pairs))[::-1]
    metric_specs = [
        ("mean_editing_spearman", "Mean EditingIndex", COLORS["blue"], 0.11),
        ("high_fraction_spearman", "High-editing fraction", COLORS["teal"], -0.11),
    ]
    for metric, label, color, offset in metric_specs:
        ordered = []
        for first, second in pairs:
            row = stability[
                stability.first_tissue.eq(first)
                & stability.second_tissue.eq(second)
                & stability.metric.eq(metric)
            ]
            if len(row) != 1:
                raise RuntimeError(
                    f"missing pair-stability row: {first}, {second}, {metric}"
                )
            ordered.append(row.iloc[0])
        values = pd.DataFrame(ordered)
        ax_c.errorbar(
            values.spearman,
            y + offset,
            xerr=np.vstack(
                [values.spearman - values.lower, values.upper - values.spearman]
            ),
            fmt="o",
            ms=4.2,
            capsize=2,
            color=color,
            label=label,
        )
    ax_c.set_yticks(y, pair_labels)
    ax_c.set_xlim(0.5, 1.0)
    ax_c.axvline(0, color=COLORS["ink"], lw=0.6)
    ax_c.set_xlabel(
        "Spearman correlation across Alu pairs (95% pair-bootstrap interval)"
    )
    ax_c.set_title(
        "Substrate rankings remain correlated across tissues on identical site sets",
        loc="left",
        fontweight="bold",
    )
    ax_c.legend(frameon=False, ncol=2, loc="upper left")
    panel_label(ax_c, "C")
    clean_axis(ax_c)
    figure.suptitle(
        "Tissue-dependent editing overlays stable substrate rankings",
        fontsize=10.5,
        fontweight="bold",
        y=0.995,
    )
    figure.subplots_adjust(left=0.12, right=0.98, top=0.91, bottom=0.10)
    save(figure, output, "figureS7_tissue_context_and_pair_stability")

    # S8: post-hoc diagnostics of the selected statistical and local principles.
    within = sources.read_csv(
        ROOT / "experiments/runs/post_analysis/within_duplex/within_duplex_summary.csv"
    )
    pair_size = sources.read_csv(
        ROOT
        / "experiments/runs/richer_supervision/pair_balance_diagnostic/raw_site_count_quintiles.csv"
    )
    strata = sources.read_csv(
        ROOT
        / "experiments/runs/target_local_interpretation/MuscleSkeletal/geometry_strata.csv"
    )
    copy_source(within, source, "within_duplex_discrimination.csv")
    copy_source(
        sources.read_csv(ROOT / "experiments/runs/post_analysis/within_duplex/within_duplex_contrasts.csv"),
        source,
        "within_duplex_contrasts.csv",
    )
    copy_source(pair_size, source, "figureS8_pair_size_quintiles.csv")
    copy_source(strata, source, "figureS8_target_structure_strata.csv")

    figure, axes = plt.subplots(2, 2, figsize=(7.0, 5.2))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    models = [
        "development_reference",
        "pair_first",
        "focal",
        "target_local",
        "gap_stage",  # the selected predictor; the equal-weight average is in the source file
    ]
    model_labels = [
        "Internal\nreference",
        "Pair-first",
        "Focal\nnode",
        "Local\npredictor",
        "Selected\npredictor",
    ]
    x = np.arange(len(models))
    for context, color, marker in [
        ("Liver", COLORS["teal"], "o"),
        ("MuscleSkeletal", COLORS["amber"], "s"),
    ]:
        values = within[within.context.eq(context)].set_index("model").loc[models]
        ax_a.errorbar(
            x,
            values.mean_within_pair_auc,
            yerr=np.vstack(
                [
                    values.mean_within_pair_auc - values.lower,
                    values.upper - values.mean_within_pair_auc,
                ]
            ),
            marker=marker,
            ms=4,
            capsize=2,
            lw=1.1,
            color=color,
            label=CONTEXT_LABELS[context],
        )
    ax_a.set_xticks(x, model_labels)
    ax_a.set_ylim(0.87, 0.97)
    ax_a.set_ylabel("Mean within-pair AUROC")
    ax_a.set_title("Within-duplex discrimination", loc="left", fontweight="bold")
    ax_a.legend(frameon=False, loc="lower right")
    panel_label(ax_a, "A")
    clean_axis(ax_a, "y")

    ax_b.plot(
        pair_size.raw_site_count_median,
        pair_size.pair_gain_vs_site_balanced,
        color=COLORS["green"],
        marker="o",
        ms=5,
        lw=1.4,
    )
    ax_b.axhline(0, color=COLORS["ink"], lw=0.7)
    for row in pair_size.itertuples(index=False):
        ax_b.text(
            row.raw_site_count_median,
            row.pair_gain_vs_site_balanced
            + (0.006 if row.pair_gain_vs_site_balanced >= 0 else -0.009),
            f"Q{int(row.raw_site_count_quintile) + 1}",
            ha="center",
            va="center",
            fontsize=6.5,
            color=COLORS["green"],
        )
    gains = pair_size.pair_gain_vs_site_balanced
    ax_b.set_ylim(min(0.0, float(gains.min())) - 0.016, max(0.0, float(gains.max())) + 0.014)
    ax_b.set_xlabel("Median eligible sites per pair")
    ax_b.set_ylabel("Log-loss gain from pair-first\n(>0 favors pair-first)")
    ax_b.set_title(
        "Pair-first gain by pair size", loc="left", fontweight="bold"
    )
    panel_label(ax_b, "B")
    clean_axis(ax_b, "both")

    model_colors = {"local": COLORS["blue"], "gap_stage": COLORS["purple"]}
    strata_labels = {"local": "Local predictor", "gap_stage": "Selected predictor"}
    target = strata[strata.stratum.eq("target_paired")].copy()
    target["level"] = pd.Categorical(
        target["level"], categories=["unpaired", "paired"], ordered=True
    )
    target = target.sort_values(["level", "candidate"])
    levels = ["Unpaired", "Paired"]
    for index, candidate in enumerate(["local", "gap_stage"]):
        values = target[target.candidate.eq(candidate)].sort_values("level")
        if len(values) != 2:
            raise RuntimeError(f"target_paired strata for {candidate}: {len(values)} rows, expected 2")
        ax_c.scatter(
            np.arange(2) + (index - 0.5) * 0.12,
            values.mean_brier_difference,
            s=28,
            color=model_colors[candidate],
            label=strata_labels[candidate],
        )
    ax_c.axhline(0, color=COLORS["ink"], lw=0.7)
    ax_c.set_xticks(range(2), levels)
    ax_c.set_ylabel("Candidate − pair-first Brier")
    ax_c.set_title("Gains in both pairing strata", loc="left", fontweight="bold")
    ax_c.legend(frameon=False, loc="center")
    panel_label(ax_c, "C")
    clean_axis(ax_c, "y")

    stem = strata[strata.stratum.eq("stem_extent")].copy()
    order = ["0", "1-5", "6-10", "11-20", ">20"]
    stem["level"] = pd.Categorical(stem["level"], categories=order, ordered=True)
    for index, candidate in enumerate(["local", "gap_stage"]):
        values = stem[stem.candidate.eq(candidate)].sort_values("level")
        if len(values) != len(order):
            raise RuntimeError(f"stem_extent strata for {candidate}: {len(values)} rows, expected {len(order)}")
        ax_d.plot(
            np.arange(len(order)) + (index - 0.5) * 0.08,
            values.mean_brier_difference,
            marker="o",
            ms=4,
            lw=1.0,
            color=model_colors[candidate],
            label=strata_labels[candidate],
        )
    ax_d.axhline(0, color=COLORS["ink"], lw=0.7)
    ax_d.set_xticks(range(len(order)), order)
    ax_d.set_xlabel("Contiguous target stem extent (nt)")
    ax_d.set_ylabel("Candidate − pair-first Brier")
    ax_d.set_title("Benefit spans stem extents", loc="left", fontweight="bold")
    panel_label(ax_d, "D")
    clean_axis(ax_d, "y")
    figure.suptitle(
        "Post-hoc diagnostics support the selected learning and representation principles",
        fontsize=10.5,
        fontweight="bold",
        y=0.995,
    )
    figure.subplots_adjust(
        left=0.11, right=0.98, top=0.91, bottom=0.10, hspace=0.48, wspace=0.38
    )
    save(figure, output, "figureS8_post_analysis_diagnostics")


def figure_nonhuman_transfer_si(output: Path, source: Path) -> None:
    """SI figure: (A) the selected predictor minus the stronger AdarEdit checkpoint of the same human endpoint, all 15
    endpoint x animal transfers; (B) the genomic gap the spacing stage reads, at the nonhuman test sites and at the
    human artery training sites the stage was fitted on (results/adarpro/nonhuman_transfer)."""
    run = ROOT / "results/adarpro/nonhuman_transfer"
    contrasts = pd.read_csv(run / "contrasts.csv")
    r1 = contrasts[contrasts.contrast == "selected_minus_adaredit_human_stronger"]
    if len(r1) != 15:
        raise RuntimeError(f"nonhuman transfer: {len(r1)} transfers, expected 15")
    hist = pd.read_csv(run / "gap_histogram.csv")
    summary = pd.read_csv(run / "gap_summary.csv").set_index("species")
    copy_source(r1[["endpoint", "species", "b_column", "auroc_a", "auroc_b", "delta", "L95", "U95", "word",
                    "n_sites", "n_regions"]], source, "figureS_nonhuman_transfer_contrasts.csv")
    copy_source(hist, source, "figureS_nonhuman_transfer_gap_histogram.csv")
    copy_source(summary.reset_index(), source, "figureS_nonhuman_transfer_gap_summary.csv")
    r1 = r1.set_index(["species", "endpoint"])
    n_better = int((r1.word == "BEATS").sum())
    n_worse = int((r1.word == "WORSE").sum())

    figure = plt.figure(figsize=(7.0, 3.6))
    grid = figure.add_gridspec(3, 2, width_ratios=[0.84, 1.16], wspace=0.50, hspace=0.62)
    ax_a = figure.add_subplot(grid[:, 0])
    axes_b = [figure.add_subplot(grid[k, 1]) for k in range(3)]

    panel_label(ax_a, "A")
    ticks, labels, y, group_y = [], [], 0.0, {}
    for species in NONHUMAN_ANIMALS:
        group_y[species] = y
        y += 0.9
        for endpoint in CONTEXTS:
            row = r1.loc[(species, endpoint)]
            color = COLORS["green"] if row.word == "BEATS" else COLORS["gray"]
            ax_a.errorbar(100 * row.delta, y, xerr=[[100 * (row.delta - row.L95)], [100 * (row.U95 - row.delta)]],
                          fmt="o", ms=3.6, capsize=1.8, lw=1.0, color=color, zorder=3)
            ticks.append(y)
            labels.append(CONTEXT_LABELS.get(endpoint, endpoint))
            y += 1.0
        y += 0.35
    for species, y0 in group_y.items():
        ax_a.text(-0.02, y0 + 0.15, species, transform=ax_a.get_yaxis_transform(), ha="right", va="center",
                  fontsize=6.6, fontweight="bold", color=COLORS["ink"],
                  fontstyle="italic" if species in ITALIC_GENERA else "normal")
    ax_a.axvline(0, color=COLORS["ink"], lw=0.8)
    ax_a.set_yticks(ticks, labels)
    ax_a.set_ylim(y - 0.2, -0.5)
    ax_a.set_xlabel("Selected predictor − better AdarEdit\nhuman-trained model (AUROC points; 95% CI)")
    ax_a.set_title(f"Better in {n_better} of {len(r1)} transfers, worse in {'none' if n_worse == 0 else n_worse}",
                   loc="left", fontweight="bold")
    clean_axis(ax_a)

    human = hist[hist.group == "human artery training"]
    edges = np.r_[human.bin_left.to_numpy(), human.bin_right.to_numpy()[-1]]
    human_median = float(summary.human_median_gap_bp.iloc[0])
    human_p1 = float(np.log1p(summary.human_p1_gap_bp.iloc[0]))
    ticks_bp = [10, 100, 1_000, 10_000]
    for k, (ax, species) in enumerate(zip(axes_b, NONHUMAN_ANIMALS)):
        animal = hist[hist.group == species]
        if not np.array_equal(animal.bin_left.to_numpy(), human.bin_left.to_numpy()):
            raise RuntimeError(f"nonhuman transfer: {species} gap bins differ from the human bins")
        ax.hist(human.bin_left, bins=edges, weights=human.share_percent, color="#C9D2D8",
                label="Human artery training", zorder=1)
        ax.hist(animal.bin_left, bins=edges, weights=animal.share_percent, histtype="step", lw=1.2,
                color=COLORS["blue"], label="Nonhuman test", zorder=3)
        median = float(summary.loc[species, "median_gap_bp"])
        below = float(summary.loc[species, "share_below_human_p1"])
        ax.axvline(np.log1p(human_median), color=COLORS["gray"], ls="--", lw=0.9, zorder=2)
        ax.axvline(np.log1p(median), color=COLORS["blue"], ls="--", lw=0.9, zorder=4)
        ax.axvline(human_p1, color=COLORS["ink"], ls=":", lw=0.9, zorder=4)
        ax.text(0.0, 1.04,
                f"{genus_in_text(species)}: median {median:.0f} nt; {100 * below:.0f}% below the human 1st percentile",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=6.2, color=COLORS["ink"])
        ax.set_ylim(0, 1.75 * ax.get_ylim()[1])
        ax.set_xlim(edges[0], edges[-1])
        ax.set_xticks([np.log1p(t) for t in ticks_bp], [f"{t:,}" for t in ticks_bp] if k == 2 else [])
        ax.set_yticks([])
        clean_axis(ax)
        ax.spines["left"].set_visible(False)
    panel_label(axes_b[0], "B")
    axes_b[0].set_title("Arms lie closer than in human training", loc="left", fontweight="bold", pad=13)
    axes_b[0].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, loc="upper right",
                     fontsize=6.2, borderaxespad=0.0, borderpad=0.2, handlelength=1.4,
                     labels=[f"Human artery training (median {human_median:.0f} nt)", "Nonhuman test"])
    axes_b[2].set_xlabel("Genomic gap between the arms (nt, log scale)")
    axes_b[1].set_ylabel("Share of sites", labelpad=4)
    figure.subplots_adjust(left=0.17, right=0.98, top=0.91, bottom=0.17)
    # SI figures print at text width: every visible text at 6 pt or more there.
    renderer = figure.canvas.get_renderer()
    texts = [t for t in figure.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]
    for _ in range(5):
        width = figure.get_tightbbox(renderer).width + 2 * float(plt.rcParams["savefig.pad_inches"])
        scale = TEXTWIDTH_IN / width
        small = [t for t in texts if t.get_fontsize() * scale < 6.0]
        if not small:
            break
        for t in small:
            t.set_fontsize(1.01 * 6.0 / scale)
    width = figure.get_tightbbox(renderer).width + 2 * float(plt.rcParams["savefig.pad_inches"])
    if min(t.get_fontsize() for t in texts) * TEXTWIDTH_IN / width < 6.0:
        raise RuntimeError("figureS_nonhuman_transfer: smallest text would print below 6 pt")
    save(figure, output, "figureS_nonhuman_transfer")


def write_manifest(source: Path, output: Path) -> None:
    rows = []
    # Table sources have their own manifest and may be rebuilt after figures.
    # Track this renderer's sources, the manually curated coverage map, and the copies of the
    # post-analysis files that Fig. S8B/C read from experiments/runs/post_analysis/.
    # read from the repository itself (not ROOT, which a staging build may redirect)
    post_analysis = Path(__file__).resolve().parents[1] / "experiments/runs/post_analysis"
    s7_copies = {
        "matched_site_strict_switch_matrix.csv": post_analysis / "tissue_variation/strict_switch_matrix.csv",
        "cross_tissue_pair_stability.csv": post_analysis / "pair_stability/cross_tissue_pair_stability.csv",
        "matched_site_tissue_variation.csv": post_analysis / "tissue_variation/variation_summary.csv",
    }
    for name, original in s7_copies.items():
        if (source / name).read_bytes() != original.read_bytes():
            raise RuntimeError(f"{name} differs from {original.relative_to(ROOT).as_posix()}")
    roles = {
        "search_space_coverage.csv": "curated coverage map (the search-space figure checks only its scale names)",
        "matched_site_strict_switch_matrix.csv": "quantitative figure source table (Fig. S8B input; copy)",
        "cross_tissue_pair_stability.csv": "quantitative figure source table (Fig. S8C input; copy)",
        "matched_site_tissue_variation.csv": "quantitative source table (matched-site summary behind Fig. S8 text values; copy)",
    }
    figure_sources = [
        *source.glob("figure*.csv"),
        source / "search_space_coverage.csv",
        source / "within_duplex_discrimination.csv",
        source / "within_duplex_contrasts.csv",
        *(source / name for name in s7_copies),
    ]
    for path in sorted(figure_sources):
        if path.name == "figure_source_manifest.csv":
            continue
        rows.append(
            {
                "artifact": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "role": roles.get(path.name, "quantitative figure source table"),
            }
        )
    for path in sorted(output.glob("*.svg")):
        rows.append(
            {
                "artifact": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "role": "rendered publication figure (SVG; no embedded raster)",
            }
        )
    for name in (
        "render_paper_figures.py",
        "paper_vector_diagrams.py",
        "paper_licensed_art.py",
    ):
        path = ROOT / "scripts" / name
        rows.append(
            {
                "artifact": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "role": "vector composition and licensed-art adaptation; no image-model assets",
            }
        )
    for path in sorted((ROOT / "paper/illustration_sources").rglob("*")):
        if path.is_file():
            rows.append(
                {
                    "artifact": path.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "role": "licensed third-party illustration or source attribution",
                }
            )
    pd.DataFrame(rows).to_csv(source / "figure_source_manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("paper/figures"))
    parser.add_argument("--source", type=Path, default=Path("paper/source_tables"))
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    source = args.source if args.source.is_absolute() else ROOT / args.source
    configure()
    figure_search_space(output, source)
    figure1(output, source)
    figure_scope(output, source)
    figure2(output, source)
    figure3(output, source)
    figure4(output, source)
    supplementary_figures(output, source)
    figure_nonhuman_transfer_si(output, source)
    write_manifest(source, output)
    print(f"PASS: rendered {len(list(output.glob('*.pdf')))} vector figures")


if __name__ == "__main__":
    main()
