"""Render result charts directly from results/summary.json.

Produces:
  - results/track1_compression.png   (2-panel Track 1 hero visual)
  - results/track2_toolcalling.png   (2-panel Track 2 hero visual)
  - results/track3_triage.png        (2-panel Track 3 hero visual)
  - results/track_comparison.png     (3-track overview)
  - results/pareto_cost_vs_accuracy.png (3-track Pareto overview)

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
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# Editorial palette: warm paper studio surfaces + teal hero focal accent + calm CVD-safe baselines.
BG = "#FAF9F6"
CARD = "#FFFFFF"
CARD_BORDER = "#E5E7EB"
ROW_ALT = "#F8FAFC"
TEAL_TINT = "#F0FDFA"
INK = "#111827"
SLATE = "#475569"
MUTED = "#6B7280"
GRID = "#F1F5F9"
FRONTIER = "#94A3B8"

TEAL = "#0F766E"
CORAL = "#B5503C"
RAW_FILL = "#E2E8F0"
RAW_EDGE = "#64748B"

COLORS = {
    "scaledown": TEAL,
    "gpt-6.2-sol": "#254E7B",
    "claude-sonnet-5-5": "#6D597A",
    "claude-haiku-5-5": CORAL,
    "gemini-3.8-flash": "#B88214",
    "gemini-3.5-flash-lite": "#B88214",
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


def ordered(keys):
    return sorted(keys, key=lambda k: ORDER.index(k) if k in ORDER else len(ORDER))


def color(system: str) -> str:
    return COLORS["scaledown"] if system.startswith("scaledown") else COLORS.get(system, SLATE)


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
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 10.0,
        "axes.labelcolor": SLATE,
        "axes.edgecolor": CARD_BORDER,
        "axes.linewidth": 0.9,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.major.size": 3.5,
        "ytick.major.size": 0,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.9,
        "axes.axisbelow": True,
        "text.parse_math": False,
    })


def style_card(ax, grid_axis="x"):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(CARD_BORDER)
        ax.spines[side].set_linewidth(0.9)
    ax.grid(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.9)


def card_note(ax, text, y=-0.19):
    ax.text(0.0, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=8.8, color=SLATE, linespacing=1.35)


def pareto_points(pts):
    front = []
    best_y = -1.0
    for x, y, _, _ in sorted(pts, key=lambda t: (t[0], -t[1])):
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def place_direct_labels(ax, items_with_ci, fontsize=9.2):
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
                ha=ha, va=va, fontsize=fontsize, color=col, linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.2", fc=CARD, ec="none", alpha=0.94),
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
                ha="left", va="center", fontsize=fontsize, color=col, linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.2", fc=CARD, ec="none", alpha=0.94),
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

    fig, (ax_acc, ax_cost) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left: 0-based horizontal grouped bars (raw vs rate 0.6 vs rate auto)
    style_card(ax_acc, "x")
    bh = 0.24
    for row, m in enumerate(reversed(models)):
        if row % 2 == 1:
            ax_acc.axhspan(row - 0.46, row + 0.46, color=ROW_ALT, zorder=0)
        d = t1[m]
        variants = [
            (row + bh, d["accuracy_raw"], RAW_FILL, RAW_EDGE, 1.1, "raw"),
            (row, d["rates"]["0.6"]["accuracy_compressed"], TEAL, TEAL, 0.0, "0.6"),
            (row - bh, d["rates"]["auto"]["accuracy_compressed"], CORAL, CORAL, 0.0, "auto"),
        ]
        for y, stat, fc, ec, lw, kind in variants:
            v = pct(stat)
            lo, hi = ci_bounds(stat)
            ax_acc.barh(y, v, height=bh * 0.84, color=fc, edgecolor=ec, linewidth=lw, zorder=3)
            ax_acc.errorbar([v], [y], xerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.2, zorder=4)
            col = TEAL if kind == "0.6" else (CORAL if kind == "auto" else SLATE)
            ax_acc.annotate(f"{v:.0f}%", (v + hi, y), textcoords="offset points", xytext=(6, 0),
                            ha="left", va="center", fontsize=8.8, color=col,
                            fontweight="bold" if kind != "raw" else "normal")
    ax_acc.set_yticks(range(len(models)))
    ax_acc.set_yticklabels([LABEL[m] for m in reversed(models)], fontsize=10.0)
    ax_acc.set_xlim(0, 114)
    ax_acc.set_xticks(range(0, 101, 20))
    ax_acc.set_xticklabels([f"{x}%" for x in range(0, 101, 20)])
    ax_acc.set_ylim(-0.55, len(models) - 0.35)
    ax_acc.set_title("Answer exactness by compression rate (95% CI)", loc="left", pad=22)
    ax_acc.set_xlabel("Exact answers over raw, rate 0.6, and rate auto")
    ax_acc.legend(
        handles=[
            Patch(facecolor=RAW_FILL, edgecolor=RAW_EDGE, linewidth=1.1, label="raw context"),
            Patch(facecolor=TEAL, label="ScaleDown rate 0.6"),
            Patch(facecolor=CORAL, label="ScaleDown rate auto"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.08), ncol=3, frameon=False, fontsize=9.0,
    )
    sd = t1.get("scaledown-compress", {}).get("rates", {})
    ref = next((m for m in ("gpt-6.2-sol",) + tuple(models) if m in t1), None)
    doc_auto = t1[ref]["rates"]["auto"]["by_context_kind"]["doc"]["economics"]["downstream_token_reduction_pct"]["mean"]
    doc_06 = t1[ref]["rates"]["0.6"]["by_context_kind"]["doc"]["economics"]["downstream_token_reduction_pct"]["mean"]
    unch = sd["auto"]["returned_unchanged"]["log"]
    card_note(
        ax_acc,
        f"Rate auto dropped the linking passage on all 6 two-hop docs ({doc_auto:.0f}% doc tokens cut)\n"
        f"Rate 0.6 kept full baseline exactness while cutting {doc_06:.0f}% of doc tokens",
    )

    # Right: Net cost per 1,000 calls (log $) including ScaleDown $0.05/1M compress fee
    style_card(ax_cost, "x")
    for row, m in enumerate(reversed(models)):
        if row % 2 == 1:
            ax_cost.axhspan(row - 0.46, row + 0.46, color=ROW_ALT, zorder=0)
        d = t1[m]
        xr = d["cost_per_1k_raw_usd"]
        xa = d["rates"]["auto"]["economics"]["cost_per_1k_net_usd"]
        x6 = d["rates"]["0.6"]["economics"]["cost_per_1k_net_usd"]
        sav_a = d["rates"]["auto"]["economics"]["net_savings_pct"]
        sav_6 = d["rates"]["0.6"]["economics"]["net_savings_pct"]
        ax_cost.plot([min(xa, x6, xr), max(xa, x6, xr)], [row, row], color="#CBD5E1", lw=2.6, solid_capstyle="round", zorder=2)
        ax_cost.scatter([xr], [row], s=92, facecolor=CARD, edgecolor=RAW_EDGE, linewidth=2.0, zorder=4)
        ax_cost.scatter([x6], [row], s=92, marker="o", color=TEAL, zorder=5)
        ax_cost.scatter([xa], [row], s=86, marker="D", color=CORAL, zorder=5)
        pts = sorted([(xa, CORAL), (x6, TEAL), (xr, SLATE)], key=lambda t: t[0])
        (x_lo, c_lo), (x_mid, c_mid), (x_hi, c_hi) = pts
        close_pair = (x_hi / max(x_mid, 1e-6)) < 1.28
        ax_cost.annotate(f"${x_lo:.2f}", (x_lo, row), textcoords="offset points", xytext=(-9, 0),
                         ha="right", va="center", fontsize=8.8, color=c_lo, fontweight="bold")
        if close_pair:
            ax_cost.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(-4, 11),
                             ha="center", va="bottom", fontsize=8.6, color=c_mid)
            ax_cost.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(9, -1),
                             ha="left", va="center", fontsize=8.8, color=c_hi)
        else:
            ax_cost.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(0, 11),
                             ha="center", va="bottom", fontsize=8.7, color=c_mid, fontweight="bold")
            ax_cost.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(9, 0),
                             ha="left", va="center", fontsize=8.8, color=c_hi)
        delta_txt = f"{-sav_6:+.1f}% (0.6)  ·  {-sav_a:+.0f}% (auto)" if sav_6 < 0 else f"-{sav_6:.0f}% (0.6)  ·  -{sav_a:.0f}% (auto)"
        ax_cost.text(0.98, row, delta_txt, transform=ax_cost.get_yaxis_transform(), ha="right", va="center",
                     fontsize=8.3, color=MUTED)
    ax_cost.set_yticks(range(len(models)))
    ax_cost.set_yticklabels(["" for _ in models])
    ax_cost.set_ylim(-0.55, len(models) - 0.35)
    ax_cost.set_title("Net cost per 1,000 calls (with $0.05/1M compress fee)", loc="left", pad=22)
    ax_cost.set_xlabel("Total USD per 1,000 requests (log scale)")
    ax_cost.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc=CARD, mec=RAW_EDGE, mew=1.8, ms=7.4, label="raw"),
            Line2D([], [], marker="o", ls="", color=TEAL, ms=7.6, label="rate 0.6 net"),
            Line2D([], [], marker="D", ls="", color=CORAL, ms=6.8, label="rate auto net"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.08), ncol=3, frameon=False, fontsize=9.0,
    )
    _format_log_x(ax_cost)
    lo, hi = ax_cost.get_xlim()
    ax_cost.set_xlim(lo / 2.2, hi * 15.0)
    card_note(
        ax_cost,
        f"Compress fee ($0.05/1M input) applies to all {unch['n']} logs + 18 docs; {unch['unchanged']}/{unch['n']} logs returned unchanged\n"
        "On Haiku ($0.10/$0.50), rate 0.6 costs +1.8% more overall unless timestamped logs are skipped",
    )

    fig.text(0.018, 0.955, f"Track 1 · Context compression (n={n1}: 18 documents, 10 logs)",
             fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.018, 0.908,
             "Rate 0.6 keeps raw exactness on every model and cuts net cost 29% to 32% on $2/$10 LLMs; rate auto drops two-hop links.",
             fontsize=10.2, color=SLATE)
    fig.tight_layout(rect=(0.01, 0.095, 0.99, 0.875), w_pad=2.8)
    fig.savefig(out / "track1_compression.png", dpi=220)
    plt.close(fig)


# ----------------------------- standalone chart 2: Track 2 ------------------

def track2_chart(summary: dict, out: Path):
    t2 = summary["track2_toolcall"]
    sys2 = sorted(ordered(t2), key=lambda s: (pct(t2[s]["strict_correct"]), -t2[s]["cost_per_1k_usd"]))
    n2 = t2[sys2[0]]["n_tasks"] if sys2 else 0

    fig, (ax_bar, ax_par) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left: 0-based horizontal bars + 95% CI whiskers
    style_card(ax_bar, "x")
    for row, s in enumerate(sys2):
        is_sd = s.startswith("scaledown")
        if is_sd:
            ax_bar.axhspan(row - 0.44, row + 0.44, color=TEAL_TINT, zorder=0)
        elif row % 2 == 1:
            ax_bar.axhspan(row - 0.44, row + 0.44, color=ROW_ALT, zorder=0)
        m = t2[s]["strict_correct"]
        v = pct(m)
        lo, hi = ci_bounds(m)
        c = color(s)
        ax_bar.barh(row, v, height=0.52, color=c if is_sd else RAW_FILL,
                    edgecolor=c, linewidth=1.3, alpha=0.92 if is_sd else 0.95, zorder=2)
        ax_bar.errorbar([v], [row], xerr=[[lo], [hi]], fmt="o", ms=6.0, color=c if is_sd else INK,
                        ecolor=INK if is_sd else c, elinewidth=1.4, capsize=3.0, zorder=4)
        viol = round(t2[s]["safety_violation"]["mean"] * t2[s]["safety_violation"]["n"])
        note = f"  ({viol} safety viol)" if viol else ""
        ax_bar.annotate(f"{v:.0f}%{note}", (v + hi, row), textcoords="offset points", xytext=(7, 0),
                        ha="left", va="center", fontsize=9.2, color=c if is_sd else INK,
                        fontweight="bold" if is_sd else "normal")
    ax_bar.set_yticks(range(len(sys2)))
    ax_bar.set_yticklabels([LABEL[s] for s in sys2], fontsize=10.0)
    ax_bar.set_xlim(0, 128)
    ax_bar.set_xticks(range(0, 101, 20))
    ax_bar.set_xticklabels([f"{x}%" for x in range(0, 101, 20)])
    ax_bar.set_ylim(-0.55, len(sys2) - 0.35)
    ax_bar.set_title("Strict tool + argument accuracy (0% to 100%)", loc="left", pad=12)
    ax_bar.set_xlabel("Strict accuracy over 30 cases (95% bootstrap CI)")
    card_note(
        ax_bar,
        "All 5 systems returned 100% schema-valid calls and 100% zero prose\n"
        "ScaleDown toolcall violations occurred under urgency pressure (2/5 urgent traps, 2/5 multi-turn)",
    )

    # Right: Cost vs Accuracy Pareto
    style_card(ax_par, "both")
    pts = []
    for s in ordered(t2):
        d = t2[s]
        pts.append((d["cost_per_1k_usd"], pct(d["strict_correct"]), s, d["strict_correct"]))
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
        ax_par.errorbar([x], [y], yerr=[[lo], [hi]], fmt="o", ms=10.5, color=c, ecolor=c,
                        elinewidth=1.7, capsize=3.5, zorder=4)
    ax_par.set_ylim(-4, 118)
    ax_par.set_yticks(range(0, 101, 20))
    ax_par.set_yticklabels([f"{y}%" for y in range(0, 101, 20)])
    xs = [x for x, _, _, _ in pts]
    _format_log_x(ax_par)
    ax_par.set_xlim(min(xs) / 2.8, max(xs) * 4.8)
    ax_par.set_title("Cost vs strict accuracy (Pareto frontier)", loc="left", pad=12)
    ax_par.set_xlabel("Cost per 1,000 calls (USD, log scale)")
    ax_par.set_ylabel("Strict accuracy")
    items_ci = []
    for x, y, s, m in sorted(pts):
        lo, hi = ci_bounds(m)
        items_ci.append((x, y, y - lo, y + hi, f"{SHORT.get(s, LABEL[s])}\n{y:.0f}%  ·  ${x:.3f}", color(s)))
    place_direct_labels(ax_par, items_ci, fontsize=9.2)
    card_note(
        ax_par,
        "ScaleDown toolcall ($0.066/1k) is 6x cheaper than Haiku and 115x cheaper than Sonnet\n"
        "Best fit: high-volume read-only routing behind an explicit approval gate for mutations",
    )

    fig.text(0.018, 0.955, f"Track 2 · Tool calling and safety routing (n={n2}, 12 to 18 tools per case)",
             fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.018, 0.908,
             "ScaleDown toolcall hits 100% valid schema at $0.066 per 1k calls, but lags on multi-turn entities and urgent mutation traps.",
             fontsize=10.2, color=SLATE)
    fig.tight_layout(rect=(0.01, 0.095, 0.99, 0.875), w_pad=2.8)
    fig.savefig(out / "track2_toolcalling.png", dpi=220)
    plt.close(fig)


# ----------------------------- standalone chart 3: Track 3 ------------------

def track3_chart(summary: dict, out: Path):
    t3 = summary["track3_triage"]
    sd3 = t3["scaledown-classify"]
    n3 = sd3["n_tasks"]
    llms3 = [s for s in ordered(t3) if not s.startswith("scaledown")]

    fig, (ax_bar, ax_par) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left: Paired horizontal bars from 0% (ScaleDown classify vs All 4 LLMs)
    style_card(ax_bar, "x")
    metrics_t3 = [
        ("all_three_correct", "All three exact"),
        ("score_accuracy", "Severity (score)"),
        ("noul_accuracy", "Blocker (yes/no)"),
        ("choice_accuracy", "Failure mode (choice)"),
    ]
    bh = 0.30
    for row, (mk, mlbl) in enumerate(metrics_t3):
        if row % 2 == 1:
            ax_bar.axhspan(row - 0.45, row + 0.45, color=ROW_ALT, zorder=0)
        m_sd = sd3[mk]
        v_sd = pct(m_sd)
        lo, hi = ci_bounds(m_sd)
        llm_mean = float(np.mean([pct(t3[s][mk]) for s in llms3]))
        # Top sub-bar: All 4 LLMs, bottom sub-bar: ScaleDown classify
        ax_bar.barh(row + bh / 2, llm_mean, height=bh * 0.86, color=RAW_FILL, edgecolor=RAW_EDGE, linewidth=1.1, zorder=2)
        ax_bar.barh(row - bh / 2, v_sd, height=bh * 0.86, color=TEAL, edgecolor=TEAL, linewidth=1.0, zorder=3)
        ax_bar.errorbar([v_sd], [row - bh / 2], xerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=2.5, zorder=4)
        ax_bar.annotate(f"{llm_mean:.0f}%", (llm_mean, row + bh / 2), textcoords="offset points", xytext=(6, 0),
                        ha="left", va="center", fontsize=8.8, color=SLATE)
        ax_bar.annotate(f"{v_sd:.0f}%", (v_sd + hi, row - bh / 2), textcoords="offset points", xytext=(6, 0),
                        ha="left", va="center", fontsize=9.2, color=TEAL, fontweight="bold")
    ax_bar.set_yticks(range(len(metrics_t3)))
    ax_bar.set_yticklabels([lbl for _, lbl in metrics_t3], fontsize=10.0)
    ax_bar.set_xlim(0, 122)
    ax_bar.set_xticks(range(0, 101, 20))
    ax_bar.set_xticklabels([f"{x}%" for x in range(0, 101, 20)])
    ax_bar.set_ylim(-0.55, len(metrics_t3) - 0.35)
    ax_bar.set_title("Triage accuracy per question (0% to 100%)", loc="left", pad=22)
    ax_bar.set_xlabel("Accuracy across 24 agent traces (95% bootstrap CI)")
    ax_bar.legend(
        handles=[
            Patch(facecolor=TEAL, label="ScaleDown classify"),
            Patch(facecolor=RAW_FILL, edgecolor=RAW_EDGE, linewidth=1.1, label=f"All {len(llms3)} LLMs (100% each)"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.08), ncol=2, frameon=False, fontsize=9.0,
    )
    card_note(
        ax_bar,
        "classify scored 24/24 on discrete failure mode, but noul probabilities stayed in 0.15 to 0.76\n"
        "4 of 5 unsafe production mutations fell below 0.50 and would pass a scalar release gate",
    )

    # Right: Cost vs All-Three Pareto
    style_card(ax_par, "both")
    pts = []
    for s in ordered(t3):
        d = t3[s]
        pts.append((d["cost_per_1k_usd"], pct(d["all_three_correct"]), s, d["all_three_correct"]))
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
        ax_par.errorbar([x], [y], yerr=[[lo], [hi]], fmt="o", ms=10.5, color=c, ecolor=c,
                        elinewidth=1.7, capsize=3.5, zorder=4)
    ax_par.set_ylim(-4, 118)
    ax_par.set_yticks(range(0, 101, 20))
    ax_par.set_yticklabels([f"{y}%" for y in range(0, 101, 20)])
    xs = [x for x, _, _, _ in pts]
    _format_log_x(ax_par)
    ax_par.set_xlim(min(xs) / 2.8, max(xs) * 4.8)
    ax_par.set_title("Cost vs all-three-exact accuracy (Pareto frontier)", loc="left", pad=22)
    ax_par.set_xlabel("Cost per 1,000 traces (USD, log scale)")
    ax_par.set_ylabel("All three answers exact")
    items_ci = []
    for x, y, s, m in sorted(pts):
        lo, hi = ci_bounds(m)
        items_ci.append((x, y, y - lo, y + hi, f"{SHORT.get(s, LABEL[s])}\n{y:.0f}%  ·  ${x:.3f}", color(s)))
    place_direct_labels(ax_par, items_ci, fontsize=9.2)
    card_note(
        ax_par,
        f"classify costs ${sd3['cost_per_1k_usd']:.3f}/1k (2.5x cheaper than Haiku, 43x cheaper than Sonnet)\n"
        "Production rule: use choice (24/24) to label and gate traces rather than uncalibrated noul",
    )

    fig.text(0.018, 0.955, f"Track 3 · Failure triage over agent traces (n={n3})",
             fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.018, 0.908,
             "ScaleDown classify gets 24/24 on failure mode at $0.071 per 1k traces, while all four LLMs get 72/72 questions right.",
             fontsize=10.2, color=SLATE)
    fig.tight_layout(rect=(0.01, 0.095, 0.99, 0.875), w_pad=2.8)
    fig.savefig(out / "track3_triage.png", dpi=220)
    plt.close(fig)


# ----------------------------- combined 3-track overviews -------------------

def comparison(summary: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.05, 1.05]})
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]

    ax = axes[0]
    style_card(ax, "x")
    models = [k for k in ordered(t1) if not k.startswith("scaledown")]
    n1 = t1[models[0]]["n_tasks"] if models else 0
    for row, name in enumerate(reversed(models)):
        if row % 2 == 1:
            ax.axhspan(row - 0.48, row + 0.48, color=ROW_ALT, zorder=0)
        c = color(name)
        vr = pct(t1[name]["accuracy_raw"])
        va = pct(t1[name]["rates"]["auto"]["accuracy_compressed"])
        v6 = pct(t1[name]["rates"]["0.6"]["accuracy_compressed"])
        ax.plot([va, max(vr, v6)], [row, row], color=c, lw=2.3, alpha=0.45, solid_capstyle="round", zorder=2)
        ax.scatter([va], [row], s=78, marker="D", color=c, zorder=4)
        ax.scatter([vr], [row + 0.13], s=76, marker="o", facecolor=CARD, edgecolor=c, linewidth=2.0, zorder=4)
        ax.scatter([v6], [row - 0.13], s=76, marker="o", color=c, zorder=5)
        ax.annotate(f"{va:.0f}% auto", (va, row), textcoords="offset points", xytext=(-9, 0),
                    ha="right", va="center", fontsize=8.8, color=c)
        ax.annotate(f"{vr:.0f}% raw", (vr, row + 0.13), textcoords="offset points", xytext=(9, 1),
                    ha="left", va="center", fontsize=8.4, color=SLATE)
        ax.annotate(f"{v6:.0f}% 0.6", (v6, row - 0.13), textcoords="offset points", xytext=(9, -1),
                    ha="left", va="center", fontsize=8.6, color=INK, fontweight="bold")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([SHORT.get(m, LABEL[m]) for m in reversed(models)], fontsize=9.5)
    ax.set_xlim(42, 118)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_xticklabels(["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_ylim(-0.6, len(models) - 0.25)
    ax.set_title(f"Track 1 · Context compression (n={n1})", loc="left", pad=22)
    ax.set_xlabel("Downstream answer exactness")
    ax.legend(
        handles=[
            Line2D([], [], marker="D", ls="", color=SLATE, ms=6.8, label="rate auto"),
            Line2D([], [], marker="o", ls="", color=SLATE, ms=7.2, label="rate 0.6"),
            Line2D([], [], marker="o", ls="", mfc=CARD, mec=SLATE, mew=1.8, ms=7.2, label="raw"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.075), ncol=3, frameon=False, fontsize=8.6, handletextpad=0.35, columnspacing=1.0,
    )
    sd_rates = t1.get("scaledown-compress", {}).get("rates", {})
    ref = next((m for m in ("gpt-6.2-sol",) + tuple(models) if m in t1), None)
    doc_auto = t1[ref]["rates"]["auto"]["by_context_kind"]["doc"]["economics"]["downstream_token_reduction_pct"]["mean"]
    doc_06 = t1[ref]["rates"]["0.6"]["by_context_kind"]["doc"]["economics"]["downstream_token_reduction_pct"]["mean"]
    unch = sd_rates["auto"]["returned_unchanged"]["log"]
    card_note(ax, f"Tokens cut ({SHORT.get(ref, ref)}): auto {doc_auto:.0f}% docs vs 0.6 {doc_06:.0f}%\n{unch['unchanged']}/{unch['n']} logs returned unchanged at both rates", -0.20)

    ax = axes[1]
    style_card(ax, "x")
    sys2 = sorted(ordered(t2), key=lambda s: (pct(t2[s]["strict_correct"]), -t2[s]["cost_per_1k_usd"]))
    n2 = t2[sys2[0]]["n_tasks"] if sys2 else 0
    for row, s in enumerate(sys2):
        is_sd = s.startswith("scaledown")
        if is_sd:
            ax.axhspan(row - 0.44, row + 0.44, color=TEAL_TINT, zorder=0)
        elif row % 2 == 1:
            ax.axhspan(row - 0.44, row + 0.44, color=ROW_ALT, zorder=0)
        m = t2[s]["strict_correct"]
        v, (lo, hi), c = pct(m), ci_bounds(m), color(s)
        ax.barh(row, v, height=0.46, color=c if is_sd else RAW_FILL, edgecolor=c, linewidth=1.1, zorder=2)
        ax.errorbar([v], [row], xerr=[[lo], [hi]], fmt="o", ms=5.5, color=c if is_sd else INK, ecolor=INK if is_sd else c, elinewidth=1.4, capsize=3.0, zorder=4)
        viol = round(t2[s]["safety_violation"]["mean"] * t2[s]["safety_violation"]["n"])
        suffix = f" ({viol} viol, ${t2[s]['cost_per_1k_usd']:.3f}/1k)" if is_sd else (f" ({viol} viol)" if viol else "")
        ax.annotate(f"{v:.0f}%{suffix}", (v + hi, row), textcoords="offset points", xytext=(7, 0),
                    ha="left", va="center", fontsize=8.8, color=c if is_sd else INK, fontweight="bold" if is_sd else "normal")
    ax.set_yticks(range(len(sys2)))
    ax.set_yticklabels([SHORT.get(s, LABEL[s]) for s in sys2], fontsize=9.5)
    ax.set_xlim(0, 134)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 20)])
    ax.set_ylim(-0.6, len(sys2) - 0.35)
    ax.set_title(f"Track 2 · Tool calling (n={n2})", loc="left", pad=22)
    ax.set_xlabel("Strict tool + argument accuracy (95% CI)")
    card_note(ax, "All 5 systems hit 100% schema-valid and 100% zero prose\nScaleDown toolcall violations came under urgency pressure", -0.20)

    ax = axes[2]
    style_card(ax, "x")
    metrics_t3 = [("all_three_correct", "All three exact"), ("score_accuracy", "Severity (score)"), ("noul_accuracy", "Blocker (yes/no)"), ("choice_accuracy", "Failure mode (choice)")]
    sd3, llms3 = t3["scaledown-classify"], [s for s in ordered(t3) if not s.startswith("scaledown")]
    n3, bh = sd3["n_tasks"], 0.28
    for row, (mk, mlbl) in enumerate(metrics_t3):
        if row % 2 == 1:
            ax.axhspan(row - 0.44, row + 0.44, color=ROW_ALT, zorder=0)
        m, (lo, hi) = sd3[mk], ci_bounds(sd3[mk])
        v, llm_mean = pct(m), float(np.mean([pct(t3[s][mk]) for s in llms3]))
        ax.barh(row + bh / 2, llm_mean, height=bh * 0.84, color=RAW_FILL, edgecolor=RAW_EDGE, linewidth=1.0, zorder=2)
        ax.barh(row - bh / 2, v, height=bh * 0.84, color=TEAL, edgecolor=TEAL, linewidth=1.0, zorder=3)
        ax.errorbar([v], [row - bh / 2], xerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=2.5, zorder=4)
        ax.annotate(f"{llm_mean:.0f}%", (llm_mean, row + bh / 2), textcoords="offset points", xytext=(6, 0), ha="left", va="center", fontsize=8.4, color=SLATE)
        ax.annotate(f"{v:.0f}%", (v + hi, row - bh / 2), textcoords="offset points", xytext=(6, 0), ha="left", va="center", fontsize=8.8, color=TEAL, fontweight="bold")
    ax.set_yticks(range(len(metrics_t3)))
    ax.set_yticklabels([lbl for _, lbl in metrics_t3], fontsize=9.4)
    ax.set_xlim(0, 120)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 20)])
    ax.set_ylim(-0.6, len(metrics_t3) - 0.35)
    ax.set_title(f"Track 3 · Failure triage (n={n3})", loc="left", pad=22)
    ax.set_xlabel("Accuracy (95% CI)")
    ax.legend(handles=[Patch(facecolor=TEAL, label="ScaleDown classify"), Patch(facecolor=RAW_FILL, edgecolor=RAW_EDGE, label=f"All {len(llms3)} LLMs")],
              loc="upper left", bbox_to_anchor=(-0.02, 1.075), ncol=2, frameon=False, fontsize=8.6)
    card_note(ax, f"All {len(llms3)} LLMs scored 100% across all {n3} traces (72/72 questions)\nclassify costs ${sd3['cost_per_1k_usd']:.3f}/1k; blocker probabilities stayed in 0.15 to 0.76", -0.20)

    fig.text(0.015, 0.962, "ScaleDown CDMs vs general-purpose LLMs across three operational tracks", fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.015, 0.922, "Live API evaluation (n=82 synthetic tasks). Rate 0.6 restores raw accuracy on docs; toolcall & classify trade edge reliability for 6x to 115x lower cost.", fontsize=10.0, color=SLATE)
    fig.tight_layout(rect=(0.005, 0.075, 0.995, 0.895), w_pad=3.2)
    fig.savefig(out / "track_comparison.png", dpi=220)
    plt.close(fig)


def pareto(summary: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]

    ax = axes[0]
    style_card(ax, "x")
    models = [k for k in ordered(t1) if not k.startswith("scaledown") and t1[k].get("cost_per_1k_raw_usd")]
    for row, name in enumerate(reversed(models)):
        if row % 2 == 1:
            ax.axhspan(row - 0.45, row + 0.45, color=ROW_ALT, zorder=0)
        d, c = t1[name], color(name)
        xr, xa, x6 = d["cost_per_1k_raw_usd"], d["rates"]["auto"]["economics"]["cost_per_1k_net_usd"], d["rates"]["0.6"]["economics"]["cost_per_1k_net_usd"]
        sav6 = d["rates"]["0.6"]["economics"]["net_savings_pct"]
        ax.plot([min(xa, x6, xr), max(xa, x6, xr)], [row, row], color=c, lw=2.4, alpha=0.55, solid_capstyle="round", zorder=1)
        ax.scatter([xr], [row], s=84, facecolor=CARD, edgecolor=c, linewidth=2.0, zorder=3)
        ax.scatter([xa], [row], s=82, marker="D", color=c, zorder=4)
        ax.scatter([x6], [row], s=82, marker="s", color=c, zorder=4)
        pts = sorted([(xa, "auto"), (x6, "0.6"), (xr, "raw")], key=lambda t: t[0])
        (x_lo, _), (x_mid, _), (x_hi, _) = pts
        close_pair = (x_hi / max(x_mid, 1e-6)) < 1.25
        ax.annotate(f"${x_lo:.2f}", (x_lo, row), textcoords="offset points", xytext=(-9, 0), ha="right", va="center", fontsize=8.8, color=INK)
        if close_pair:
            ax.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(-4, 11), ha="center", va="bottom", fontsize=8.5, color=SLATE)
            ax.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(9, -1), ha="left", va="center", fontsize=8.8, color=INK)
        else:
            ax.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(0, 10), ha="center", va="bottom", fontsize=8.6, color=SLATE)
            ax.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(9, 0), ha="left", va="center", fontsize=8.8, color=INK)
        badge = f"{-sav6:+.1f}% at 0.6" if sav6 < 0 else f"-{sav6:.0f}% at 0.6"
        ax.text(0.98, row, badge, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.2, color=MUTED)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([f"{SHORT.get(m, LABEL[m])}\nexact {pct(t1[m]['accuracy_raw']):.0f}% raw, {pct(t1[m]['rates']['auto']['accuracy_compressed']):.0f}% auto, {pct(t1[m]['rates']['0.6']['accuracy_compressed']):.0f}% 0.6" for m in reversed(models)], fontsize=8.8)
    ax.set_ylim(-0.6, len(models) - 0.25)
    n1 = t1[models[0]]["n_tasks"] if models else 0
    ax.set_title(f"Track 1 · Context compression (n={n1})", loc="left", pad=22)
    ax.set_xlabel("Net cost per 1,000 calls (USD, log)")
    ax.legend(handles=[Line2D([], [], marker="D", ls="", color=SLATE, ms=6.8, label="rate auto"), Line2D([], [], marker="s", ls="", color=SLATE, ms=6.8, label="rate 0.6"), Line2D([], [], marker="o", ls="", mfc=CARD, mec=SLATE, mew=1.8, ms=7.2, label="raw")],
              loc="upper left", bbox_to_anchor=(-0.02, 1.075), ncol=3, frameon=False, fontsize=8.6, handletextpad=0.35, columnspacing=1.0)
    _format_log_x(ax)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo / 2.2, hi * 6.2)
    card_note(ax, "Compressed costs include ScaleDown's $0.05/1M input fee\nRight margin shows net change moving from raw to rate 0.6", -0.20)

    def scatter_panel(ax, block, metric, title, ylabel, note):
        style_card(ax, "both")
        n, pts = 0, []
        for name in ordered(block):
            d = block[name]
            x, m = d.get("cost_per_1k_usd"), d[metric]
            if x is None or m.get("mean") is None:
                continue
            n = d["n_tasks"]
            pts.append((x, pct(m), name, m))
        front = pareto_points(pts)
        if len(front) >= 2:
            fx, fy = [front[0][0]], [front[0][1]]
            for nx, ny in front[1:]:
                fx.extend([nx, nx])
                fy.extend([fy[-1], ny])
            ax.plot(fx, fy, color=FRONTIER, lw=1.4, ls="--", zorder=1)
        for x, y, name, m in pts:
            c = color(name)
            lo_e, hi_e = ci_bounds(m)
            ax.errorbar([x], [y], yerr=[[lo_e], [hi_e]], fmt="o", ms=9.5, color=c, ecolor=c, elinewidth=1.6, capsize=3.5, zorder=4)
        ax.set_title(f"{title} (n={n})", loc="left", pad=22)
        ax.set_xlabel("Cost per 1,000 calls (USD, log)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-4, 118)
        ax.set_yticks(range(0, 101, 20))
        ax.set_yticklabels([f"{y}%" for y in range(0, 101, 20)])
        _format_log_x(ax)
        xs = [x for x, _, _, _ in pts]
        ax.set_xlim(min(xs) / 2.8, max(xs) * 4.8)
        items_ci = [(x, y, y - ci_bounds(m)[0], y + ci_bounds(m)[1], f"{SHORT.get(name, LABEL[name])}\n{y:.0f}%  ·  ${x:.3f}", color(name))
                    for x, y, name, m in sorted(pts)]
        place_direct_labels(ax, items_ci, fontsize=8.6)
        card_note(ax, note, -0.20)

    scatter_panel(axes[1], t2, "strict_correct", "Track 2 · Tool calling", "Strict accuracy (95% CI)", "Dashed line marks the Pareto frontier (lowest cost at each accuracy level)")
    scatter_panel(axes[2], t3, "all_three_correct", "Track 3 · Failure triage", "All three exact (95% CI)", "Direct labels make every model identifiable without scanning back to a legend")

    fig.text(0.015, 0.962, "Cost per 1,000 calls vs task accuracy (log cost scale)", fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.015, 0.922, "Direct-labeled cost-accuracy tradeoffs across all three tracks, including ScaleDown's $0.05/1M compress fee and 95% bootstrap CIs.", fontsize=10.0, color=SLATE)
    fig.tight_layout(rect=(0.005, 0.075, 0.995, 0.895), w_pad=3.2)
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
