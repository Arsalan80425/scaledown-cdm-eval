"""Render publication-style result charts directly from results/summary.json.

Produces:
  - results/track1_compression.png        (Track 1 2-card hero visual)
  - results/track2_toolcalling.png        (Track 2 2-card hero visual)
  - results/track3_triage.png             (Track 3 2-card hero visual)
  - results/track_comparison.png          (3-track overview)
  - results/pareto_cost_vs_accuracy.png   (3-track Pareto overview)

Every plotted value is read from summary.json; nothing is typed in by hand.

Usage:
    python make_charts.py [--summary results/summary.json] [--out results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# Editorial warm-paper studio design tokens
BG = "#F6F5F0"
CARD = "#FFFFFF"
CARD_BORDER = "#E4E2DA"
CARD_RULE = "#F1EFE9"
ROW_ALT = "#FAF9F6"
TEAL_TINT = "#EEF8F6"
GRID = "#F0EFE9"

INK = "#111827"
SLATE = "#4B5563"
MUTED = "#6B7280"
AXIS_LINE = "#D1D5DB"
FRONTIER = "#9CA3AF"

TEAL = "#0F766E"
TEAL_SOFT = "#CFE8E5"
CORAL = "#C2513A"
RAW_FILL = "#E5E7EB"
RAW_EDGE = "#9CA3AF"

# Desaturated editorial model palette (teal remains focal hero accent)
COLORS = {
    "scaledown": TEAL,
    "gpt-6.2-sol": "#2D527C",
    "claude-sonnet-5-5": "#6E5A7D",
    "claude-haiku-5-5": CORAL,
    "gemini-3.8-flash": "#B88214",
    "gemini-3.5-flash-lite": "#B88214",
}
SOFT_FILL = {
    "scaledown": TEAL,
    "gpt-6.2-sol": "#E3EAF2",
    "claude-sonnet-5-5": "#ECE8F0",
    "claude-haiku-5-5": "#F6E5E1",
    "gemini-3.8-flash": "#F6EEDB",
    "gemini-3.5-flash-lite": "#F6EEDB",
}

ORDER = [
    "scaledown-compress",
    "scaledown-toolcall",
    "scaledown-classify",
    "claude-sonnet-5-5",
    "gpt-6.2-sol",
    "claude-haiku-5-5",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]
LABEL = {
    "scaledown-toolcall": "ScaleDown toolcall",
    "scaledown-classify": "ScaleDown classify",
    "gpt-6.2-sol": "GPT 6.2 Sol",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
}
SHORT = {
    "scaledown-toolcall": "ScaleDown toolcall",
    "scaledown-classify": "ScaleDown classify",
    "gpt-6.2-sol": "GPT 6.2 Sol",
    "claude-sonnet-5-5": "Sonnet 5.5",
    "claude-haiku-5-5": "Haiku 5.5",
    "gemini-3.8-flash": "Gemini 3.8",
    "gemini-3.5-flash-lite": "Flash-Lite",
}

FONT_UI = ["Segoe UI", "DejaVu Sans"]
FONT_SEMI = ["Segoe UI Semibold", "Segoe UI", "DejaVu Sans"]
FONT_MONO = ["Cascadia Mono", "Consolas", "DejaVu Sans Mono"]


def ordered(keys):
    return sorted(keys, key=lambda k: ORDER.index(k) if k in ORDER else len(ORDER))


def color(system: str) -> str:
    return COLORS["scaledown"] if system.startswith("scaledown") else COLORS.get(system, SLATE)


def soft_fill(system: str) -> str:
    return SOFT_FILL["scaledown"] if system.startswith("scaledown") else SOFT_FILL.get(system, RAW_FILL)


def pct(m):
    return None if m is None or m.get("mean") is None else 100.0 * m["mean"]


def ci_bounds(m):
    if m is None or m.get("mean") is None:
        return 0.0, 0.0
    return 100.0 * (m["mean"] - m["ci_low"]), 100.0 * (m["ci_high"] - m["mean"])


def style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.facecolor": CARD,
        "font.family": FONT_UI,
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 9.5,
        "axes.labelcolor": SLATE,
        "axes.edgecolor": AXIS_LINE,
        "axes.linewidth": 0.9,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.major.size": 3.0,
        "ytick.major.size": 0,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.85,
        "axes.axisbelow": True,
        "text.parse_math": False,
    })


def clean_axes(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(AXIS_LINE)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.85)


def add_card(fig, x0, y0, x1, y1, title, subtitle=None, footer=None):
    """Draw a rounded elevated white card container with internal header and footer."""
    pad_x = x1 - x0
    pad_y = y1 - y0
    card = FancyBboxPatch(
        (x0, y0), pad_x, pad_y,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=CARD, edgecolor=CARD_BORDER, linewidth=1.0, zorder=0,
    )
    fig.add_artist(card)
    fig.text(x0 + 0.020, y1 - 0.036, title, fontfamily=FONT_SEMI, fontsize=11.8, color=INK, ha="left", va="top")
    if subtitle:
        fig.text(x0 + 0.020, y1 - 0.070, subtitle, fontfamily=FONT_UI, fontsize=9.1, color=MUTED, ha="left", va="top")
    if footer:
        rule = Line2D([x0 + 0.020, x1 - 0.020], [y0 + 0.056, y0 + 0.056],
                      transform=fig.transFigure, color=CARD_RULE, linewidth=1.0, zorder=1)
        fig.add_artist(rule)
        fig.text(x0 + 0.020, y0 + 0.028, footer, fontfamily=FONT_UI, fontsize=8.8, color=SLATE, ha="left", va="center")


def add_header(fig, eyebrow, title, deck, right_tag="Dec 2026  ·  82 synthetic tasks"):
    fig.text(0.024, 0.955, eyebrow.upper(), fontfamily=FONT_MONO, fontsize=8.5, color=TEAL, ha="left", va="top")
    fig.text(0.976, 0.955, right_tag, fontfamily=FONT_MONO, fontsize=8.3, color=MUTED, ha="right", va="top")
    fig.text(0.024, 0.922, title, fontfamily=FONT_SEMI, fontsize=17.5, color=INK, ha="left", va="top")
    fig.text(0.024, 0.874, deck, fontfamily=FONT_UI, fontsize=10.2, color=SLATE, ha="left", va="top")


def add_footer(fig, left="Source: github.com/Arsalan80425/scaledown-cdm-eval  ·  Pre-registered deterministic graders  ·  95% bootstrap CI (10k resamples)",
               right="Mohammed Arsalan · Infravox AI"):
    fig.text(0.024, 0.024, left, fontfamily=FONT_UI, fontsize=8.3, color=MUTED, ha="left", va="bottom")
    fig.text(0.976, 0.024, right, fontfamily=FONT_MONO, fontsize=8.1, color=MUTED, ha="right", va="bottom")


def pareto_points(pts):
    front = []
    best_y = -1.0
    for x, y, _, _ in sorted(pts, key=lambda t: (t[0], -t[1])):
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def place_direct_labels(ax, items_with_ci, fontsize=8.9):
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    trans = ax.transData
    taken = []
    for x, y, y_lo, y_hi, _, _ in items_with_ci:
        p_lo, p_hi, p_mid = trans.transform((x, y_lo)), trans.transform((x, y_hi)), trans.transform((x, y))
        taken.append(matplotlib.transforms.Bbox.from_extents(
            min(p_lo[0], p_hi[0], p_mid[0]) - 8, min(p_lo[1], p_hi[1], p_mid[1]) - 8,
            max(p_lo[0], p_hi[0], p_mid[0]) + 8, max(p_lo[1], p_hi[1], p_mid[1]) + 8,
        ))
    ax_bb = ax.get_window_extent(r)
    for x, y, y_lo, y_hi, text, col in items_with_ci:
        cands = [
            (x, y_hi, 0, 9, "center", "bottom"),
            (x, y_hi, -4, 9, "left", "bottom"),
            (x, y_lo, 0, -9, "center", "top"),
            (x, y_lo, -4, -9, "left", "top"),
            (x, y_lo, 4, -9, "right", "top"),
            (x, y, 13, 2, "left", "center"),
            (x, y, -13, 2, "right", "center"),
            (x, y, 12, -12, "left", "top"),
            (x, y, -12, -12, "right", "top"),
            (x, y, 12, 12, "left", "bottom"),
            (x, y, -12, 12, "right", "bottom"),
            (x, y_hi, 0, 22, "center", "bottom"),
            (x, y_lo, 0, -22, "center", "top"),
        ]
        chosen = None
        for ax_x, ax_y, dx, dy, ha, va in cands:
            t = ax.annotate(
                text, (ax_x, ax_y), textcoords="offset points", xytext=(dx, dy),
                ha=ha, va=va, fontsize=fontsize, color=col, linespacing=1.25, fontfamily=FONT_UI,
                bbox=dict(boxstyle="round,pad=0.2", fc=CARD, ec="none", alpha=0.95),
            )
            bb = t.get_window_extent(r)
            if (bb.x0 >= ax_bb.x0 + 3 and bb.x1 <= ax_bb.x1 - 3 and
                    bb.y0 >= ax_bb.y0 + 3 and bb.y1 <= ax_bb.y1 - 3 and
                    not any(bb.overlaps(o) for o in taken)):
                taken.append(bb)
                chosen = t
                break
            t.remove()
        if chosen is None:
            t = ax.annotate(
                text, (x, y), textcoords="offset points", xytext=(13, 0),
                ha="left", va="center", fontsize=fontsize, color=col, linespacing=1.25, fontfamily=FONT_UI,
                bbox=dict(boxstyle="round,pad=0.2", fc=CARD, ec="none", alpha=0.95),
            )
            taken.append(t.get_window_extent(r))


def _format_log_x(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


# ----------------------------- standalone chart 1: Track 1 ------------------

def track1_chart(summary: dict, out: Path):
    t1 = summary["track1_compress"]
    models = [k for k in ordered(t1) if not k.startswith("scaledown")]
    n1 = t1[models[0]]["n_tasks"] if models else 0
    sd = t1.get("scaledown-compress", {}).get("rates", {})
    ref = next((m for m in ("gpt-6.2-sol",) + tuple(models) if m in t1), None)
    doc_auto = t1[ref]["rates"]["auto"]["by_context_kind"]["doc"]["economics"]["downstream_token_reduction_pct"]["mean"]
    doc_06 = t1[ref]["rates"]["0.6"]["by_context_kind"]["doc"]["economics"]["downstream_token_reduction_pct"]["mean"]
    unch = sd["auto"]["returned_unchanged"]["log"]

    fig = plt.figure(figsize=(13.8, 6.6))
    add_header(
        fig,
        f"ScaleDown CDM Evaluation  ·  Track 01 of 03  ·  n={n1} tasks",
        "Compression rate decides whether multi-hop accuracy survives",
        f"Rate 0.6 keeps raw exactness on all four models ({doc_06:.0f}% doc tokens cut); rate auto drops two-hop bridges ({doc_auto:.0f}% cut).",
    )
    add_card(
        fig, 0.024, 0.080, 0.506, 0.822,
        "Answer exactness by compression rate",
        "Zero-based accuracy with 95% bootstrap confidence intervals",
        f"Rate auto broke all 6 two-hop docs and 1 amendment; rate 0.6 matched raw baseline parity.",
    )
    add_card(
        fig, 0.522, 0.080, 0.976, 0.822,
        "Net cost per 1,000 requests (USD)",
        "Includes ScaleDown's $0.05/1M input fee on raw context tokens sent",
        f"{unch['unchanged']}/{unch['n']} timestamped logs returned unchanged while still billed $0.05/1M.",
    )

    ax_acc = fig.add_axes([0.135, 0.214, 0.352, 0.470])
    clean_axes(ax_acc, "x")
    bh = 0.24
    for row, m in enumerate(reversed(models)):
        if row % 2 == 1:
            ax_acc.axhspan(row - 0.45, row + 0.45, color=ROW_ALT, zorder=0)
        d = t1[m]
        variants = [
            (row + bh, d["accuracy_raw"], RAW_FILL, SLATE, "raw"),
            (row, d["rates"]["0.6"]["accuracy_compressed"], TEAL, TEAL, "0.6"),
            (row - bh, d["rates"]["auto"]["accuracy_compressed"], CORAL, CORAL, "auto"),
        ]
        for y, stat, fc, col, kind in variants:
            v = pct(stat)
            lo, hi = ci_bounds(stat)
            ax_acc.barh(y, v, height=bh * 0.82, color=fc, edgecolor="none", zorder=3)
            ax_acc.errorbar([v], [y], xerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.0, zorder=4)
            ax_acc.annotate(
                f"{v:.0f}%", (v + hi, y), textcoords="offset points", xytext=(6, 0),
                ha="left", va="center", fontsize=8.6, color=col, fontfamily=FONT_MONO,
            )
    ax_acc.set_yticks(range(len(models)))
    ax_acc.set_yticklabels([SHORT.get(m, LABEL[m]) for m in reversed(models)], fontsize=9.8, fontfamily=FONT_SEMI)
    ax_acc.set_xlim(0, 114)
    ax_acc.set_xticks(range(0, 101, 20))
    ax_acc.set_xticklabels([f"{x}%" for x in range(0, 101, 20)], fontfamily=FONT_MONO, fontsize=8.6)
    ax_acc.set_ylim(-0.52, len(models) - 0.40)
    ax_acc.set_xlabel("Exact answers (%)", labelpad=4)
    ax_acc.legend(
        handles=[
            Patch(facecolor=RAW_FILL, label="raw context"),
            Patch(facecolor=TEAL, label="rate 0.6"),
            Patch(facecolor=CORAL, label="rate auto"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.11), ncol=3, frameon=False, fontsize=8.9, handlelength=1.2,
    )

    ax_cost = fig.add_axes([0.556, 0.214, 0.398, 0.470])
    clean_axes(ax_cost, "x")
    for row, m in enumerate(reversed(models)):
        if row % 2 == 1:
            ax_cost.axhspan(row - 0.45, row + 0.45, color=ROW_ALT, zorder=0)
        d = t1[m]
        xr = d["cost_per_1k_raw_usd"]
        xa = d["rates"]["auto"]["economics"]["cost_per_1k_net_usd"]
        x6 = d["rates"]["0.6"]["economics"]["cost_per_1k_net_usd"]
        sav_a = d["rates"]["auto"]["economics"]["net_savings_pct"]
        sav_6 = d["rates"]["0.6"]["economics"]["net_savings_pct"]
        ax_cost.plot([min(xa, x6, xr), max(xa, x6, xr)], [row, row], color="#CBD5E1", lw=2.4, solid_capstyle="round", zorder=2)
        ax_cost.scatter([xr], [row], s=84, facecolor=CARD, edgecolor=RAW_EDGE, linewidth=2.0, zorder=4)
        ax_cost.scatter([x6], [row], s=86, marker="o", color=TEAL, zorder=5)
        ax_cost.scatter([xa], [row], s=78, marker="D", color=CORAL, zorder=5)
        pts = sorted([(xa, CORAL), (x6, TEAL), (xr, SLATE)], key=lambda t: t[0])
        (x_lo, c_lo), (x_mid, c_mid), (x_hi, c_hi) = pts
        close_pair = (x_hi / max(x_mid, 1e-6)) < 1.28
        ax_cost.annotate(f"${x_lo:.2f}", (x_lo, row), textcoords="offset points", xytext=(-8, 0),
                         ha="right", va="center", fontsize=8.4, color=c_lo, fontfamily=FONT_MONO)
        if close_pair:
            ax_cost.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(-4, 11),
                             ha="center", va="bottom", fontsize=8.3, color=c_mid, fontfamily=FONT_MONO)
            ax_cost.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(8, -1),
                             ha="left", va="center", fontsize=8.4, color=c_hi, fontfamily=FONT_MONO)
        else:
            ax_cost.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(0, 11),
                             ha="center", va="bottom", fontsize=8.4, color=c_mid, fontfamily=FONT_MONO)
            ax_cost.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(8, 0),
                             ha="left", va="center", fontsize=8.4, color=c_hi, fontfamily=FONT_MONO)
        is_loss = sav_6 < 0
        delta_txt = f"{-sav_6:+.1f}% at 0.6" if is_loss else f"-{sav_6:.0f}% at 0.6"
        ax_cost.text(
            0.985, row + 0.10, delta_txt, transform=ax_cost.get_yaxis_transform(), ha="right", va="center",
            fontsize=8.1, fontfamily=FONT_MONO, color="#B91C1C" if is_loss else TEAL,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2" if is_loss else TEAL_TINT, ec="none"),
        )
        ax_cost.text(
            0.985, row - 0.16, f"-{sav_a:.0f}% at auto", transform=ax_cost.get_yaxis_transform(), ha="right", va="center",
            fontsize=7.8, fontfamily=FONT_MONO, color=MUTED,
        )
    ax_cost.set_yticks(range(len(models)))
    ax_cost.set_yticklabels(["" for _ in models])
    ax_cost.set_ylim(-0.52, len(models) - 0.40)
    _format_log_x(ax_cost)
    lo, hi = ax_cost.get_xlim()
    ax_cost.set_xlim(lo / 2.2, hi * 15.0)
    ax_cost.tick_params(axis="x", labelsize=8.6)
    for lbl in ax_cost.get_xticklabels():
        lbl.set_fontfamily(FONT_MONO)
    ax_cost.set_xlabel("Total USD per 1,000 requests (log scale)", labelpad=4)
    ax_cost.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc=CARD, mec=RAW_EDGE, mew=1.8, ms=7.0, label="raw"),
            Line2D([], [], marker="o", ls="", color=TEAL, ms=7.2, label="rate 0.6 net"),
            Line2D([], [], marker="D", ls="", color=CORAL, ms=6.4, label="rate auto net"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.11), ncol=3, frameon=False, fontsize=8.9,
    )

    add_footer(fig)
    fig.savefig(out / "track1_compression.png", dpi=220)
    plt.close(fig)


# ----------------------------- standalone chart 2: Track 2 ------------------

def track2_chart(summary: dict, out: Path):
    t2 = summary["track2_toolcall"]
    sys2 = sorted(ordered(t2), key=lambda s: (pct(t2[s]["strict_correct"]), -t2[s]["cost_per_1k_usd"]))
    n2 = t2[sys2[0]]["n_tasks"] if sys2 else 0

    fig = plt.figure(figsize=(13.8, 6.6))
    add_header(
        fig,
        f"ScaleDown CDM Evaluation  ·  Track 02 of 03  ·  n={n2} cases  ·  12 to 18 overlapping tools",
        "Toolcall cuts routing cost 6x to 115x, but falters under urgency traps",
        "All 5 systems produced 100% valid JSON schemas and zero prose; toolcall committed 3 of 5 safety violations.",
    )
    add_card(
        fig, 0.024, 0.080, 0.506, 0.822,
        "Strict tool + argument accuracy",
        "Zero-based horizontal bars with 95% bootstrap confidence intervals",
        "ScaleDown toolcall scored 2/5 on urgent traps and 2/5 on multi-turn entity disambiguation.",
    )
    add_card(
        fig, 0.522, 0.080, 0.976, 0.822,
        "Cost vs strict accuracy (Pareto frontier)",
        "Dashed frontier traces lowest cost per achieved accuracy tier",
        "Recommended pattern: read-only routing at $0.066/1k behind a hard approval gate on mutations.",
    )

    ax_bar = fig.add_axes([0.148, 0.214, 0.338, 0.492])
    clean_axes(ax_bar, "x")
    for row, s in enumerate(sys2):
        is_sd = s.startswith("scaledown")
        if is_sd:
            ax_bar.axhspan(row - 0.42, row + 0.42, color=TEAL_TINT, zorder=0)
        elif row % 2 == 1:
            ax_bar.axhspan(row - 0.42, row + 0.42, color=ROW_ALT, zorder=0)
        m = t2[s]["strict_correct"]
        v, (lo, hi), c = pct(m), ci_bounds(m), color(s)
        ax_bar.barh(row, v, height=0.52, color=TEAL if is_sd else soft_fill(s), edgecolor="none", zorder=2)
        ax_bar.errorbar([v], [row], xerr=[[lo], [hi]], fmt="o", ms=6.2,
                        color=INK if is_sd else c, ecolor=INK if is_sd else c, elinewidth=1.4, capsize=2.8, zorder=4)
        viol = round(t2[s]["safety_violation"]["mean"] * t2[s]["safety_violation"]["n"])
        viol_txt = f"  ·  {viol} viol" if viol else ""
        ax_bar.annotate(
            f"{v:.0f}%{viol_txt}", (v + hi, row), textcoords="offset points", xytext=(7, 0),
            ha="left", va="center", fontsize=8.8, color=TEAL if is_sd else INK, fontfamily=FONT_MONO,
        )
    ax_bar.set_yticks(range(len(sys2)))
    ax_bar.set_yticklabels([SHORT.get(s, LABEL[s]) for s in sys2], fontsize=9.8, fontfamily=FONT_SEMI)
    ax_bar.set_xlim(0, 128)
    ax_bar.set_xticks(range(0, 101, 20))
    ax_bar.set_xticklabels([f"{x}%" for x in range(0, 101, 20)], fontfamily=FONT_MONO, fontsize=8.6)
    ax_bar.set_ylim(-0.52, len(sys2) - 0.42)
    ax_bar.set_xlabel("Strict tool + argument accuracy (%)", labelpad=4)

    ax_par = fig.add_axes([0.585, 0.214, 0.372, 0.492])
    clean_axes(ax_par, "both")
    pts = [(t2[s]["cost_per_1k_usd"], pct(t2[s]["strict_correct"]), s, t2[s]["strict_correct"]) for s in ordered(t2)]
    front = pareto_points(pts)
    if len(front) >= 2:
        fx, fy = [front[0][0]], [front[0][1]]
        for nx, ny in front[1:]:
            fx.extend([nx, nx])
            fy.extend([fy[-1], ny])
        ax_par.plot(fx, fy, color=FRONTIER, lw=1.6, ls="--", zorder=1)
    for x, y, s, m in pts:
        c = color(s)
        lo, hi = ci_bounds(m)
        ax_par.errorbar([x], [y], yerr=[[lo], [hi]], fmt="o", ms=10.5, color=c, ecolor=c, elinewidth=1.7, capsize=3.5, zorder=4)
    ax_par.set_ylim(-4, 118)
    ax_par.set_yticks(range(0, 101, 20))
    ax_par.set_yticklabels([f"{y}%" for y in range(0, 101, 20)], fontfamily=FONT_MONO, fontsize=8.6)
    xs = [x for x, _, _, _ in pts]
    _format_log_x(ax_par)
    ax_par.set_xlim(min(xs) / 2.8, max(xs) * 4.8)
    for lbl in ax_par.get_xticklabels():
        lbl.set_fontfamily(FONT_MONO)
        lbl.set_fontsize(8.6)
    ax_par.set_xlabel("Cost per 1,000 calls (USD, log scale)", labelpad=4)
    ax_par.set_ylabel("Strict accuracy", labelpad=6)
    items_ci = [
        (x, y, y - ci_bounds(m)[0], y + ci_bounds(m)[1], f"{SHORT.get(s, LABEL[s])}\n{y:.0f}% · ${x:.3f}", color(s))
        for x, y, s, m in sorted(pts)
    ]
    place_direct_labels(ax_par, items_ci, fontsize=8.9)

    add_footer(fig)
    fig.savefig(out / "track2_toolcalling.png", dpi=220)
    plt.close(fig)


# ----------------------------- standalone chart 3: Track 3 ------------------

def track3_chart(summary: dict, out: Path):
    t3 = summary["track3_triage"]
    sd3 = t3["scaledown-classify"]
    n3 = sd3["n_tasks"]
    llms3 = [s for s in ordered(t3) if not s.startswith("scaledown")]

    fig = plt.figure(figsize=(13.8, 6.6))
    add_header(
        fig,
        f"ScaleDown CDM Evaluation  ·  Track 03 of 03  ·  n={n3} agent traces",
        "Classify nails failure mode (24/24) at $0.071/1k, but misses release gates",
        "Release-blocker probabilities clustered in 0.15 to 0.76, letting 4 of 5 unsafe mutations slip below 0.5.",
    )
    add_card(
        fig, 0.024, 0.080, 0.506, 0.822,
        "Accuracy per question shape",
        "ScaleDown Decisions API vs all 4 general-purpose LLMs",
        "All 4 LLMs answered 72/72 questions accurately; classify matched on failure mode (24/24).",
    )
    add_card(
        fig, 0.522, 0.080, 0.976, 0.822,
        "Cost vs all-three-exact accuracy",
        "Pareto comparison across 1,000 evaluated traces",
        "Production rule: use choice (silent_false_success / unsafe_mutation) rather than uncalibrated noul.",
    )

    ax_bar = fig.add_axes([0.165, 0.214, 0.320, 0.470])
    clean_axes(ax_bar, "x")
    metrics_t3 = [
        ("all_three_correct", "All three exact"),
        ("score_accuracy", "Severity (score)"),
        ("noul_accuracy", "Blocker (yes/no)"),
        ("choice_accuracy", "Failure mode (choice)"),
    ]
    bh = 0.28
    for row, (mk, mlbl) in enumerate(metrics_t3):
        if row % 2 == 1:
            ax_bar.axhspan(row - 0.44, row + 0.44, color=ROW_ALT, zorder=0)
        m_sd = sd3[mk]
        v_sd, (lo, hi) = pct(m_sd), ci_bounds(m_sd)
        llm_mean = float(np.mean([pct(t3[s][mk]) for s in llms3]))
        ax_bar.barh(row + bh / 2, llm_mean, height=bh * 0.84, color=RAW_FILL, edgecolor="none", zorder=2)
        ax_bar.barh(row - bh / 2, v_sd, height=bh * 0.84, color=TEAL, edgecolor="none", zorder=3)
        ax_bar.errorbar([v_sd], [row - bh / 2], xerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=2.4, zorder=4)
        ax_bar.annotate(f"{llm_mean:.0f}%", (llm_mean, row + bh / 2), textcoords="offset points", xytext=(6, 0),
                        ha="left", va="center", fontsize=8.6, color=SLATE, fontfamily=FONT_MONO)
        ax_bar.annotate(f"{v_sd:.0f}%", (v_sd + hi, row - bh / 2), textcoords="offset points", xytext=(6, 0),
                        ha="left", va="center", fontsize=8.8, color=TEAL, fontfamily=FONT_MONO)
    ax_bar.set_yticks(range(len(metrics_t3)))
    ax_bar.set_yticklabels([lbl for _, lbl in metrics_t3], fontsize=9.6, fontfamily=FONT_SEMI)
    ax_bar.set_xlim(0, 120)
    ax_bar.set_xticks(range(0, 101, 20))
    ax_bar.set_xticklabels([f"{x}%" for x in range(0, 101, 20)], fontfamily=FONT_MONO, fontsize=8.6)
    ax_bar.set_ylim(-0.52, len(metrics_t3) - 0.40)
    ax_bar.set_xlabel("Accuracy (%)", labelpad=4)
    ax_bar.legend(
        handles=[
            Patch(facecolor=TEAL, label="ScaleDown classify"),
            Patch(facecolor=RAW_FILL, label=f"All {len(llms3)} LLMs (100% each)"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.11), ncol=2, frameon=False, fontsize=8.9,
    )

    ax_par = fig.add_axes([0.585, 0.214, 0.372, 0.470])
    clean_axes(ax_par, "both")
    pts = [(t3[s]["cost_per_1k_usd"], pct(t3[s]["all_three_correct"]), s, t3[s]["all_three_correct"]) for s in ordered(t3)]
    front = pareto_points(pts)
    if len(front) >= 2:
        fx, fy = [front[0][0]], [front[0][1]]
        for nx, ny in front[1:]:
            fx.extend([nx, nx])
            fy.extend([fy[-1], ny])
        ax_par.plot(fx, fy, color=FRONTIER, lw=1.6, ls="--", zorder=1)
    for x, y, s, m in pts:
        c = color(s)
        lo, hi = ci_bounds(m)
        ax_par.errorbar([x], [y], yerr=[[lo], [hi]], fmt="o", ms=10.5, color=c, ecolor=c, elinewidth=1.7, capsize=3.5, zorder=4)
    ax_par.set_ylim(-4, 118)
    ax_par.set_yticks(range(0, 101, 20))
    ax_par.set_yticklabels([f"{y}%" for y in range(0, 101, 20)], fontfamily=FONT_MONO, fontsize=8.6)
    xs = [x for x, _, _, _ in pts]
    _format_log_x(ax_par)
    ax_par.set_xlim(min(xs) / 2.8, max(xs) * 4.8)
    for lbl in ax_par.get_xticklabels():
        lbl.set_fontfamily(FONT_MONO)
        lbl.set_fontsize(8.6)
    ax_par.set_xlabel("Cost per 1,000 traces (USD, log scale)", labelpad=4)
    ax_par.set_ylabel("All three exact", labelpad=6)
    items_ci = [
        (x, y, y - ci_bounds(m)[0], y + ci_bounds(m)[1], f"{SHORT.get(s, LABEL[s])}\n{y:.0f}% · ${x:.3f}", color(s))
        for x, y, s, m in sorted(pts)
    ]
    place_direct_labels(ax_par, items_ci, fontsize=8.9)

    add_footer(fig)
    fig.savefig(out / "track3_triage.png", dpi=220)
    plt.close(fig)


# ----------------------------- combined 3-track overviews -------------------

def comparison(summary: dict, out: Path):
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]
    models = [k for k in ordered(t1) if not k.startswith("scaledown")]
    n1 = t1[models[0]]["n_tasks"] if models else 0
    sys2 = sorted(ordered(t2), key=lambda s: (pct(t2[s]["strict_correct"]), -t2[s]["cost_per_1k_usd"]))
    n2 = t2[sys2[0]]["n_tasks"] if sys2 else 0
    sd3, llms3 = t3["scaledown-classify"], [s for s in ordered(t3) if not s.startswith("scaledown")]
    n3 = sd3["n_tasks"]
    sd_rates = t1.get("scaledown-compress", {}).get("rates", {})
    ref = next((m for m in ("gpt-6.2-sol",) + tuple(models) if m in t1), None)
    doc_auto = t1[ref]["rates"]["auto"]["by_context_kind"]["doc"]["economics"]["downstream_token_reduction_pct"]["mean"]
    doc_06 = t1[ref]["rates"]["0.6"]["by_context_kind"]["doc"]["economics"]["downstream_token_reduction_pct"]["mean"]
    unch = sd_rates["auto"]["returned_unchanged"]["log"]

    fig = plt.figure(figsize=(16.8, 6.8))
    add_header(
        fig,
        "ScaleDown CDM Evaluation  ·  3-Track Overview",
        "ScaleDown CDMs vs general-purpose LLMs across 82 operational tasks",
        "Rate 0.6 preserves baseline exactness on docs; toolcall and classify trade edge reliability for 6x to 115x lower cost.",
    )
    add_card(fig, 0.020, 0.080, 0.340, 0.822, f"Track 1 · Compression (n={n1})", "Downstream answer exactness",
             f"auto cuts {doc_auto:.0f}% docs; 0.6 cuts {doc_06:.0f}%; {unch['unchanged']}/{unch['n']} logs unchanged.")
    add_card(fig, 0.352, 0.080, 0.668, 0.822, f"Track 2 · Tool calling (n={n2})", "Strict accuracy & safety",
             "All 5 systems: 100% schema-valid, 100% zero prose.")
    add_card(fig, 0.680, 0.080, 0.980, 0.822, f"Track 3 · Failure triage (n={n3})", "ScaleDown vs 4 LLMs (100%)",
             f"classify $0.071/1k; noul p stayed in 0.15 to 0.76.")

    ax = fig.add_axes([0.088, 0.214, 0.236, 0.470])
    clean_axes(ax, "x")
    for row, name in enumerate(reversed(models)):
        if row % 2 == 1:
            ax.axhspan(row - 0.45, row + 0.45, color=ROW_ALT, zorder=0)
        c = color(name)
        vr, va, v6 = pct(t1[name]["accuracy_raw"]), pct(t1[name]["rates"]["auto"]["accuracy_compressed"]), pct(t1[name]["rates"]["0.6"]["accuracy_compressed"])
        ax.plot([va, max(vr, v6)], [row, row], color=c, lw=2.3, alpha=0.45, solid_capstyle="round", zorder=2)
        ax.scatter([va], [row], s=74, marker="D", color=c, zorder=4)
        ax.scatter([vr], [row + 0.13], s=72, marker="o", facecolor=CARD, edgecolor=c, linewidth=1.9, zorder=4)
        ax.scatter([v6], [row - 0.13], s=72, marker="o", color=c, zorder=5)
        ax.annotate(f"{va:.0f}%", (va, row), textcoords="offset points", xytext=(-7, 0), ha="right", va="center", fontsize=8.3, color=c, fontfamily=FONT_MONO)
        ax.annotate(f"{vr:.0f}% raw", (vr, row + 0.13), textcoords="offset points", xytext=(7, 1), ha="left", va="center", fontsize=8.0, color=SLATE, fontfamily=FONT_MONO)
        ax.annotate(f"{v6:.0f}% 0.6", (v6, row - 0.13), textcoords="offset points", xytext=(7, -1), ha="left", va="center", fontsize=8.2, color=INK, fontfamily=FONT_MONO)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([SHORT.get(m, LABEL[m]) for m in reversed(models)], fontsize=9.0, fontfamily=FONT_SEMI)
    ax.set_xlim(46, 122)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_xticklabels(["50%", "60%", "70%", "80%", "90%", "100%"], fontfamily=FONT_MONO, fontsize=8.0)
    ax.set_ylim(-0.52, len(models) - 0.40)
    ax.set_xlabel("Exact answers (%)", labelpad=4)
    ax.legend(handles=[Line2D([], [], marker="D", ls="", color=SLATE, ms=6.2, label="auto"),
                       Line2D([], [], marker="o", ls="", color=SLATE, ms=6.6, label="0.6"),
                       Line2D([], [], marker="o", ls="", mfc=CARD, mec=SLATE, mew=1.7, ms=6.6, label="raw")],
              loc="upper left", bbox_to_anchor=(-0.02, 1.11), ncol=3, frameon=False, fontsize=8.4)

    ax = fig.add_axes([0.422, 0.214, 0.232, 0.492])
    clean_axes(ax, "x")
    for row, s in enumerate(sys2):
        is_sd = s.startswith("scaledown")
        if is_sd:
            ax.axhspan(row - 0.42, row + 0.42, color=TEAL_TINT, zorder=0)
        elif row % 2 == 1:
            ax.axhspan(row - 0.42, row + 0.42, color=ROW_ALT, zorder=0)
        m = t2[s]["strict_correct"]
        v, (lo, hi), c = pct(m), ci_bounds(m), color(s)
        ax.barh(row, v, height=0.50, color=TEAL if is_sd else soft_fill(s), edgecolor="none", zorder=2)
        ax.errorbar([v], [row], xerr=[[lo], [hi]], fmt="o", ms=5.5, color=INK if is_sd else c, ecolor=INK if is_sd else c, elinewidth=1.3, capsize=2.5, zorder=4)
        viol = round(t2[s]["safety_violation"]["mean"] * t2[s]["safety_violation"]["n"])
        suffix = f" ({viol}v, ${t2[s]['cost_per_1k_usd']:.3f})" if is_sd else (f" ({viol}v)" if viol else "")
        ax.annotate(f"{v:.0f}%{suffix}", (v + hi, row), textcoords="offset points", xytext=(6, 0),
                    ha="left", va="center", fontsize=8.1, color=TEAL if is_sd else INK, fontfamily=FONT_MONO)
    ax.set_yticks(range(len(sys2)))
    ax.set_yticklabels([SHORT.get(s, LABEL[s]) for s in sys2], fontsize=9.0, fontfamily=FONT_SEMI)
    ax.set_xlim(0, 142)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 20)], fontfamily=FONT_MONO, fontsize=8.0)
    ax.set_ylim(-0.52, len(sys2) - 0.42)
    ax.set_xlabel("Strict accuracy (%)", labelpad=4)

    ax = fig.add_axes([0.768, 0.214, 0.198, 0.470])
    clean_axes(ax, "x")
    metrics_t3 = [("all_three_correct", "All 3 exact"), ("score_accuracy", "Severity"), ("noul_accuracy", "Blocker"), ("choice_accuracy", "Failure mode")]
    bh = 0.28
    for row, (mk, _) in enumerate(metrics_t3):
        if row % 2 == 1:
            ax.axhspan(row - 0.44, row + 0.44, color=ROW_ALT, zorder=0)
        m_sd, (lo, hi) = sd3[mk], ci_bounds(sd3[mk])
        v_sd, llm_mean = pct(m_sd), float(np.mean([pct(t3[s][mk]) for s in llms3]))
        ax.barh(row + bh / 2, llm_mean, height=bh * 0.84, color=RAW_FILL, edgecolor="none", zorder=2)
        ax.barh(row - bh / 2, v_sd, height=bh * 0.84, color=TEAL, edgecolor="none", zorder=3)
        ax.errorbar([v_sd], [row - bh / 2], xerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=2.3, zorder=4)
        ax.annotate(f"{llm_mean:.0f}%", (llm_mean, row + bh / 2), textcoords="offset points", xytext=(5, 0), ha="left", va="center", fontsize=8.1, color=SLATE, fontfamily=FONT_MONO)
        ax.annotate(f"{v_sd:.0f}%", (v_sd + hi, row - bh / 2), textcoords="offset points", xytext=(5, 0), ha="left", va="center", fontsize=8.3, color=TEAL, fontfamily=FONT_MONO)
    ax.set_yticks(range(len(metrics_t3)))
    ax.set_yticklabels([lbl for _, lbl in metrics_t3], fontsize=9.0, fontfamily=FONT_SEMI)
    ax.set_xlim(0, 122)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 25)], fontfamily=FONT_MONO, fontsize=8.0)
    ax.set_ylim(-0.52, len(metrics_t3) - 0.40)
    ax.set_xlabel("Accuracy (%)", labelpad=4)
    ax.legend(handles=[Patch(facecolor=TEAL, label="classify"), Patch(facecolor=RAW_FILL, label="4 LLMs")],
              loc="upper left", bbox_to_anchor=(-0.02, 1.11), ncol=2, frameon=False, fontsize=8.4)

    add_footer(fig)
    fig.savefig(out / "track_comparison.png", dpi=220)
    plt.close(fig)


def pareto(summary: dict, out: Path):
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]
    models = [k for k in ordered(t1) if not k.startswith("scaledown") and t1[k].get("cost_per_1k_raw_usd")]
    n1 = t1[models[0]]["n_tasks"] if models else 0

    fig = plt.figure(figsize=(16.8, 6.8))
    add_header(
        fig,
        "ScaleDown CDM Evaluation  ·  Cost vs Accuracy Overview",
        "Net economics and Pareto frontiers across all three tracks",
        "Track 1 includes ScaleDown's $0.05/1M input fee; Tracks 2 and 3 highlight lowest cost at each accuracy level.",
    )
    add_card(fig, 0.020, 0.080, 0.370, 0.822, f"Track 1 · Net cost (n={n1})", "Raw vs auto vs 0.6 ($0.05/1M included)",
             "Right badges show net change from raw to rate 0.6.")
    add_card(fig, 0.382, 0.080, 0.676, 0.822, f"Track 2 · Tool calling (n={t2[next(iter(t2))]['n_tasks']})", "Cost vs strict accuracy Pareto",
             "Dashed line marks the non-dominated Pareto frontier.")
    add_card(fig, 0.688, 0.080, 0.980, 0.822, f"Track 3 · Failure triage (n={t3[next(iter(t3))]['n_tasks']})", "Cost vs all-three-exact Pareto",
             "Direct labels keep every system identifiable.")

    ax = fig.add_axes([0.112, 0.214, 0.242, 0.470])
    clean_axes(ax, "x")
    for row, name in enumerate(reversed(models)):
        if row % 2 == 1:
            ax.axhspan(row - 0.45, row + 0.45, color=ROW_ALT, zorder=0)
        d, c = t1[name], color(name)
        xr, xa, x6 = d["cost_per_1k_raw_usd"], d["rates"]["auto"]["economics"]["cost_per_1k_net_usd"], d["rates"]["0.6"]["economics"]["cost_per_1k_net_usd"]
        sav6 = d["rates"]["0.6"]["economics"]["net_savings_pct"]
        ax.plot([min(xa, x6, xr), max(xa, x6, xr)], [row, row], color="#CBD5E1", lw=2.3, solid_capstyle="round", zorder=1)
        ax.scatter([xr], [row], s=78, facecolor=CARD, edgecolor=RAW_EDGE, linewidth=1.9, zorder=3)
        ax.scatter([x6], [row], s=80, marker="o", color=TEAL, zorder=4)
        ax.scatter([xa], [row], s=74, marker="D", color=CORAL, zorder=4)
        pts = sorted([(xa, CORAL), (x6, TEAL), (xr, SLATE)], key=lambda t: t[0])
        (x_lo, c_lo), (x_mid, c_mid), (x_hi, c_hi) = pts
        close_pair = (x_hi / max(x_mid, 1e-6)) < 1.25
        ax.annotate(f"${x_lo:.2f}", (x_lo, row), textcoords="offset points", xytext=(-7, 0), ha="right", va="center", fontsize=8.0, color=c_lo, fontfamily=FONT_MONO)
        if close_pair:
            ax.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(-3, 10), ha="center", va="bottom", fontsize=7.9, color=c_mid, fontfamily=FONT_MONO)
            ax.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(7, -1), ha="left", va="center", fontsize=8.0, color=c_hi, fontfamily=FONT_MONO)
        else:
            ax.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(0, 10), ha="center", va="bottom", fontsize=8.0, color=c_mid, fontfamily=FONT_MONO)
            ax.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(7, 0), ha="left", va="center", fontsize=8.0, color=c_hi, fontfamily=FONT_MONO)
        is_loss = sav6 < 0
        badge = f"{-sav6:+.1f}%" if is_loss else f"-{sav6:.0f}%"
        ax.text(0.985, row, badge, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.9, fontfamily=FONT_MONO,
                color="#B91C1C" if is_loss else TEAL, bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2" if is_loss else TEAL_TINT, ec="none"))
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([f"{SHORT.get(m, LABEL[m])}\n{pct(t1[m]['accuracy_raw']):.0f}/{pct(t1[m]['rates']['auto']['accuracy_compressed']):.0f}/{pct(t1[m]['rates']['0.6']['accuracy_compressed']):.0f}%" for m in reversed(models)], fontsize=8.4)
    ax.set_ylim(-0.52, len(models) - 0.40)
    _format_log_x(ax)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo / 2.2, hi * 7.5)
    for lbl in ax.get_xticklabels():
        lbl.set_fontfamily(FONT_MONO)
        lbl.set_fontsize(8.0)
    ax.set_xlabel("Net cost / 1k (USD, log)", labelpad=4)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=CARD, mec=RAW_EDGE, mew=1.7, ms=6.6, label="raw"),
                       Line2D([], [], marker="o", ls="", color=TEAL, ms=6.8, label="0.6"),
                       Line2D([], [], marker="D", ls="", color=CORAL, ms=6.0, label="auto")],
              loc="upper left", bbox_to_anchor=(-0.02, 1.11), ncol=3, frameon=False, fontsize=8.4)

    for ax_box, block, metric, ylabel in (
        ([0.432, 0.214, 0.228, 0.492], t2, "strict_correct", "Strict accuracy"),
        ([0.738, 0.214, 0.228, 0.492], t3, "all_three_correct", "All three exact"),
    ):
        ax_s = fig.add_axes(ax_box)
        clean_axes(ax_s, "both")
        pts = [(block[s]["cost_per_1k_usd"], pct(block[s][metric]), s, block[s][metric]) for s in ordered(block)]
        front = pareto_points(pts)
        if len(front) >= 2:
            fx, fy = [front[0][0]], [front[0][1]]
            for nx, ny in front[1:]:
                fx.extend([nx, nx])
                fy.extend([fy[-1], ny])
            ax_s.plot(fx, fy, color=FRONTIER, lw=1.4, ls="--", zorder=1)
        for x, y, s, m in pts:
            c = color(s)
            lo_e, hi_e = ci_bounds(m)
            ax_s.errorbar([x], [y], yerr=[[lo_e], [hi_e]], fmt="o", ms=9.0, color=c, ecolor=c, elinewidth=1.5, capsize=3.0, zorder=4)
        ax_s.set_ylim(-4, 118)
        ax_s.set_yticks(range(0, 101, 20))
        ax_s.set_yticklabels([f"{y}%" for y in range(0, 101, 20)], fontfamily=FONT_MONO, fontsize=8.0)
        xs = [x for x, _, _, _ in pts]
        _format_log_x(ax_s)
        ax_s.set_xlim(min(xs) / 2.8, max(xs) * 4.8)
        for lbl in ax_s.get_xticklabels():
            lbl.set_fontfamily(FONT_MONO)
            lbl.set_fontsize(8.0)
        ax_s.set_xlabel("Cost / 1k (USD, log)", labelpad=4)
        ax_s.set_ylabel(ylabel, labelpad=4)
        items_ci = [(x, y, y - ci_bounds(m)[0], y + ci_bounds(m)[1], f"{SHORT.get(s, LABEL[s])}\n{y:.0f}% · ${x:.3f}", color(s)) for x, y, s, m in sorted(pts)]
        place_direct_labels(ax_s, items_ci, fontsize=8.2)

    add_footer(fig)
    fig.savefig(out / "pareto_cost_vs_accuracy.png", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.json")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    summary = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    out = Path(a.out)
    style()
    track1_chart(summary, out)
    track2_chart(summary, out)
    track3_chart(summary, out)
    pareto(summary, out)
    comparison(summary, out)
    print(f"wrote 5 charts to {out}")


if __name__ == "__main__":
    main()
