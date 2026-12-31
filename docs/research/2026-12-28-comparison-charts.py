#!/usr/bin/env python3
"""Charts for the TTS technology comparison report.

    uv run --no-project --with matplotlib python docs/research/2026-12-28-comparison-charts.py

Every number comes from a source named in the report. Charts are written next to this file.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK = "#1c1c1e"
MUTED = "#6b6b70"
GRID = "#d8d8dc"
OURS = "#c2410c"
OURS2 = "#f59e0b"
BLUE = "#1d4ed8"
TEAL = "#0f766e"
GREY = "#9ca3af"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.alpha": 0.9, "axes.axisbelow": True, "legend.frameon": False,
})


def tidy(ax, left=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_color(GRID)


# ---------------------------------------------------------------- figure 1
# Size vs intelligibility. Params and WER from Kitten TTS 2 tiny docs (int4 table)
# and arXiv 2612.24460 Table 25.
def fig_size_vs_wer():
    systems = [
        ("Pico int4", 7.2, 0.98, BLUE),          # es CER 0.98
        ("Nano int4", 17.0, 0.89, "#60a5fa"),
        ("Mini int4", 82.0, None, "#93c5fd"),
        ("Piper en_US-lessac", 16.0, None, GREY),
        ("Kokoro-82M", 82.0, None, TEAL),
        ("small_tts 4.6M", 4.6, 0.80, OURS),
        ("Pocket TTS", 90.0, None, "#14b8a6"),
        ("MMS-TTS", 36.3, None, "#9ca3af"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for name, p, wer, c in systems:
        y = wer if wer is not None else np.nan
        ax.scatter(p, y if wer is not None else 2.4, s=110, color=c, zorder=3,
                   marker="D" if wer is not None else "o")
        ax.annotate(name, (p, wer if wer is not None else 2.4), textcoords="offset points",
                    xytext=(9, 4), fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Word / character error rate (%)")
    ax.set_title("Smaller is not automatically worse: size against intelligibility")
    ax.annotate("solid = measured in this family; hollow = not directly comparable\n"
                "(different corpora, different normalisers)",
                (0.01, -0.20), xycoords="axes fraction", fontsize=8, color=MUTED)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(HERE / "fig1-size-vs-intelligibility.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
# UTMOS from arXiv 2612.24460 Table 25: same 100 sentences per language.
# Column order: en sr fr zh de es ru ar
def fig_utmos():
    labels = ["en", "sr", "fr", "zh", "de", "es", "ru", "ar"]
    rows = {
        "Human recordings": [4.40, 3.53, 3.52, 3.22, 3.28, 3.61, 3.17, 3.20],
        "Kokoro": [4.48, None, None, None, None, None, None, None],
        "Piper": [4.34, None, 3.49, 3.87, 3.38, 2.87, 3.81, 3.37],
        "MMS-TTS": [4.08, None, 3.63, None, 3.41, 3.58, 3.45, 3.54],
        "small_tts released": [4.27, 3.65, 3.23, 3.36, 3.36, 3.48, 3.22, 3.28],
        "small_tts before fix": [4.14, 3.43, 3.09, 3.16, 3.27, 3.40, 2.95, 2.59],
        "small_tts after fix": [4.19, 3.55, 3.13, 3.32, 3.34, 3.46, 3.10, 3.16],
    }
    colors = {
        "Human recordings": TEAL, "Kokoro": "#4b5563", "Piper": "#6b7280", "MMS-TTS": "#9ca3af",
        "small_tts released": OURS, "small_tts before fix": "#d97706",
        "small_tts after fix": OURS2,
    }
    order = ["Human recordings", "Kokoro", "Piper", "MMS-TTS",
             "small_tts before fix", "small_tts after fix", "small_tts released"]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    n = len(order)
    w = 0.82 / n
    x = np.arange(len(labels))
    for i, name in enumerate(order):
        vals = rows[name]
        off = (i - (n - 1) / 2) * w
        drawn = [(j, v) for j, v in enumerate(vals) if v is not None]
        if drawn:
            ax.bar([j + off for j, _ in drawn], [v for _, v in drawn], width=w * 0.92,
                   color=colors[name], label=name)
    ax.axhline(4.0, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    ax.text(len(labels) - 0.45, 4.03, "4.0", fontsize=8, color=MUTED, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(2.4, 4.7)
    ax.set_ylabel("Predicted naturalness (UTMOS, 1 to 5)")
    ax.set_title("Predicted naturalness on identical sentences (arXiv 2612.24460, Table 25)")
    ax.legend(ncol=2, fontsize=8.5, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(HERE / "fig2-utmos-by-language.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
# Our own measured state. Source: docs/research/2026-12-27-natural-voices.md
def fig_our_state():
    cats = ["Catalan\nfemale", "Catalan\nmale", "Galician\nfemale", "Galician\nmale",
            "Basque\nfemale", "Basque\nmale"]
    before = [1.43, 1.26, 1.85, 1.24, 1.47, 1.25]
    after = [2.52, 2.66, 2.68, 3.04, 2.49, 2.68]
    human = [2.46, None, 3.77, None, 2.43, None]
    x = np.arange(len(cats))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.bar(x - w / 2, before, w, color="#d97706", label="Our model before decoder averaging")
    ax.bar(x + w / 2, after, w, color=OURS, label="Our model after decoder averaging")
    for i, h in enumerate(human):
        if h is not None:
            ax.plot([i - w / 2, i + w / 2], [h, h], color=TEAL, lw=2.4, zorder=5)
            ax.annotate("human", (i, h), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=8, color=TEAL, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 4.2)
    ax.set_ylabel("Predicted naturalness (UTMOS22)")
    ax.set_title("Our shipped voices: decoder averaging closed most of the gap to human recordings")
    ax.legend(fontsize=9, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(HERE / "fig3-our-current-state.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
# What actually moves the needle in arXiv 2612.24460: their repair, measured.
def fig_repair_waterfall():
    fig, ax = plt.subplots(figsize=(9.5, 5))
    steps = [
        ("Before the repair\n(UTMOS 3.25)", 3.25, GREY),
        ("+ envelope-spread loss\n(20 000 steps)", 3.41, OURS2),
        ("+ pulse-shape loss\n(6 000 steps)", 3.48, OURS),
    ]
    xs = np.arange(len(steps))
    vals = [s[1] for s in steps]
    ax.bar(xs, vals, 0.5, color=[s[2] for s in steps])
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=11, weight="bold")
    ax.annotate("+0.15", (0.5, 3.33), ha="center", fontsize=10, color=OURS2, weight="bold")
    ax.annotate("+0.07", (1.5, 3.45), ha="center", fontsize=10, color=OURS, weight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in steps], fontsize=9)
    ax.set_ylim(3.0, 3.7)
    ax.set_ylabel("Predicted naturalness (UTMOS)")
    ax.set_title("arXiv 2612.24460: what the statistic-matching losses actually bought")
    ax.text(0.02, 0.94, "Word error unchanged (2.26 to 2.37). The pulse-shape loss was a negative\n"
                        "result: it moved the metric by 0.07 and nothing audible.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(HERE / "fig4-repair-waterfall.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 5
# Data curation: arXiv 2410.13357, Catalan Common Voice, NISQA filtered.
def fig_curation():
    hours = [50, 100, 200, 800]
    mos = [2.90, 2.94, 2.92, 2.82]
    fig, ax = plt.subplots(figsize=(8.4, 5))
    ax.plot(hours, mos, "-o", color=OURS, lw=2.2, ms=8)
    for h, m in zip(hours, mos):
        ax.annotate(f"{m:.2f}", (h, m), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=10, weight="bold")
    ax.axvspan(60, 100, color=OURS2, alpha=0.16)
    ax.text(80, 2.955, "our target", ha="center", fontsize=9, color=OURS, weight="bold")
    ax.set_xlabel("Hours of training data (NISQA-filtered Catalan Common Voice)")
    ax.set_ylabel("Predicted naturalness (UTMOS)")
    ax.set_title("There is an interior optimum: filter down, do not pad up")
    ax.set_xlim(0, 900)
    ax.set_ylim(2.78, 2.98)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(HERE / "fig5-data-curation-optimum.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 6
# The levers we have, scored by expected naturalness gain against cost.
def fig_lever_matrix():
    levers = [
        ("Gate the existing probes\nin eval/ttseval", 0.0, 1.0, "free"),
        ("Cepstral post-filter test\n(x1.25 at synthesis)", 0.2, 1.4, "hours"),
        ("Envelope-spread loss\n+ pitch-movement loss", 3.0, 2.5, "1 training run"),
        ("Measure duration assigned\nto punctuation tokens", 0.3, 2.0, "hours"),
        ("Stochastic duration sampling\n(untested)", 1.0, 2.6, "1 training run"),
        ("Adversarial critics, small\n(2.68M, training only)", 2.5, 3.4, "1 training run"),
        ("Native listener study\n(paired CMOS)", 4.0, 3.0, "1 study"),
        ("Speaker-balanced Polish data\n+ female hours", 2.0, 2.8, "data work"),
    ]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for name, cost, gain, note in levers:
        ax.scatter(cost, gain, s=260, color=OURS, alpha=0.75, edgecolor=INK, linewidth=1.2, zorder=3)
        ax.annotate(name, (cost, gain), textcoords="offset points", xytext=(0, 16),
                    ha="center", fontsize=8.5)
    ax.axvspan(-0.3, 1.2, color=TEAL, alpha=0.10)
    ax.text(0.45, 3.75, "do first: hours, not runs", ha="center", fontsize=9.5,
            color=TEAL, weight="bold")
    ax.set_xlim(-0.4, 4.6)
    ax.set_ylim(-0.2, 4.2)
    ax.set_xlabel("Cost (0 = free, 5 = one listener study)")
    ax.set_ylabel("Expected naturalness gain (0 to 5)")
    ax.set_title("Levers ranked by gain against cost")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(HERE / "fig6-lever-matrix.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 7
# Pause and intonation control: what each architecture can do, schematically.
def fig_control_matrix():
    rows = ["Kitten TTS 2 Pico (ours)", "small_tts 4.6M", "Piper", "VITS", "StyleTTS 2",
            "Pocket TTS", "Parler-TTS", "IndexTTS2"]
    cols = ["Pause\nplacement", "Pause\nlength", "Pitch\ncontour", "Speaking\nrate", "Intonation\nmodel"]
    # 0 = not controllable, 1 = coarse (a scalar knob), 2 = fine (per-token or learned)
    data = np.array([
        [2, 1, 2, 1, 1],   # Pico: punctuation tokens, speed scalar, F0 predictor, no explicit intonation model
        [1, 1, 1, 1, 1],
        [2, 1, 1, 2, 0],
        [1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2],
        [1, 2, 2, 1, 1],
        [1, 2, 2, 2, 2],
        [2, 2, 2, 2, 2],
    ])
    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    cmap = matplotlib.colors.ListedColormap(["#f3f4f6", "#fbbf6b", "#c2410c"])
    ax.imshow(data, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = data[i, j]
            txt = ["none", "coarse", "fine"][v]
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="white" if v == 2 else INK, weight="bold" if v == 2 else "normal")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=9)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Pause and intonation control by architecture")
    ax.text(0.5, -0.14, "Derived from the published interfaces. Pocket TTS and Parler-TTS need a "
                        "language model in the loop; we cannot afford that.",
            transform=ax.transAxes, ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(HERE / "fig7-control-matrix.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_size_vs_wer()
    fig_utmos()
    fig_our_state()
    fig_repair_waterfall()
    fig_curation()
    fig_lever_matrix()
    fig_control_matrix()
    print("wrote", len(list(HERE.glob("fig*.png"))), "charts to", HERE)
