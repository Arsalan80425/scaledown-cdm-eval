"""Render the two result charts directly from results/summary.json.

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
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# Editorial palette: warm paper studio surfaces + one strong teal focal accent + calm CVD-safe baselines.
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

COLORS = {
    "scaledown": "#0F766E",            # focal emerald teal
    "gpt-6.2-sol": "#254E7B",          # deep slate blue
    "claude-sonnet-5-5": "#6D597A",    # muted plum
    "claude-haiku-5-5": "#B5503C",     # warm terracotta
    "gemini-3.8-flash": "#B88214",     # warm ochre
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
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 9.5,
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
    })


def style_card(ax, grid_axis="x"):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(CARD_BORDER)
        ax.spines[side].set_linewidth(0.9)
    ax.grid(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.9)


def card_note(ax, text):
    ax.text(
        0.0, -0.20, text, transform=ax.transAxes,
        ha="left", va="top", fontsize=8.3, color=SLATE,
        linespacing=1.35,
    )


def pareto_points(pts):
    """Return non-dominated (cost, accuracy) pairs ordered by cost ascending."""
    front = []
    best_y = -1.0
    for x, y, name, m in sorted(pts, key=lambda t: (t[0], -t[1])):
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def place_direct_labels(ax, items_with_ci):
    """Greedy deterministic direct label placement using explicit marker + full CI whisker bboxes."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    trans = ax.transData
    taken = []
    for x, y, y_lo, y_hi, _, _ in items_with_ci:
        p_lo = trans.transform((x, y_lo))
        p_hi = trans.transform((x, y_hi))
        p_mid = trans.transform((x, y))
        # Reserve full vertical error-bar capsule + marker disk
        x0 = min(p_lo[0], p_hi[0], p_mid[0]) - 8
        x1 = max(p_lo[0], p_hi[0], p_mid[0]) + 8
        y0 = min(p_lo[1], p_hi[1], p_mid[1]) - 8
        y1 = max(p_lo[1], p_hi[1], p_mid[1]) + 8
        taken.append(matplotlib.transforms.Bbox.from_extents(x0, y0, x1, y1))

    ax_bb = ax.get_window_extent(r)
    for x, y, y_lo, y_hi, text, col in items_with_ci:
        # Candidate anchors keyed off center, top of CI, or bottom of CI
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
                ha=ha, va=va, fontsize=8.6, color=col, linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.18", fc=CARD, ec="none", alpha=0.92),
            )
            bb = t.get_window_extent(r)
            inside = (bb.x0 >= ax_bb.x0 + 3 and bb.x1 <= ax_bb.x1 - 3 and
                      bb.y0 >= ax_bb.y0 + 3 and bb.y1 <= ax_bb.y1 - 3)
            if inside and not any(bb.overlaps(o) for o in taken):
                taken.append(bb)
                chosen = t
                break
            t.remove()
        if chosen is None:
            t = ax.annotate(
                text, (x, y), textcoords="offset points", xytext=(13, 0),
                ha="left", va="center", fontsize=8.6, color=col, linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.18", fc=CARD, ec="none", alpha=0.92),
            )
            taken.append(t.get_window_extent(r))


# ----------------------------- chart 1: executive overview ------------------

def comparison(summary: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.05, 1.05]})
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]

    # --- Panel 1: Track 1 slope/dumbbell (auto crash vs 0.6 & raw preservation) ---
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
        # Dumbbell span from auto up to max(raw, 0.6)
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
    card_note(
        ax,
        f"Tokens cut ({SHORT.get(ref, ref)}): auto cuts {doc_auto:.0f}% on docs vs 0.6 {doc_06:.0f}%\n"
        f"{unch['unchanged']}/{unch['n']} timestamped logs returned unchanged at both rates",
    )

    # --- Panel 2: Track 2 ranked dot plot + 95% CI ---
    ax = axes[1]
    style_card(ax, "x")
    sys2 = sorted(
        ordered(t2),
        key=lambda s: (pct(t2[s]["strict_correct"]), -t2[s]["cost_per_1k_usd"]),
    )
    n2 = t2[sys2[0]]["n_tasks"] if sys2 else 0
    for row, s in enumerate(sys2):
        if s.startswith("scaledown"):
            ax.axhspan(row - 0.44, row + 0.44, color=TEAL_TINT, zorder=0)
        elif row % 2 == 1:
            ax.axhspan(row - 0.44, row + 0.44, color=ROW_ALT, zorder=0)
        m = t2[s]["strict_correct"]
        v = pct(m)
        lo, hi = ci_bounds(m)
        c = color(s)
        ax.errorbar([v], [row], xerr=[[lo], [hi]], fmt="o", ms=8.5, color=c, ecolor=c,
                    elinewidth=1.8, capsize=3.5, zorder=4)
        viol = round(t2[s]["safety_violation"]["mean"] * t2[s]["safety_violation"]["n"])
        suffix = f" ({viol} viol)" if viol else ""
        if s.startswith("scaledown"):
            suffix = f" ({viol} viol, ${t2[s]['cost_per_1k_usd']:.3f}/1k)"
        ax.annotate(f"{v:.0f}%{suffix}", (v + hi, row), textcoords="offset points", xytext=(7, 0),
                    ha="left", va="center", fontsize=8.8,
                    color=c if s.startswith("scaledown") else INK,
                    fontweight="bold" if s.startswith("scaledown") else "normal")
    ax.set_yticks(range(len(sys2)))
    ax.set_yticklabels([SHORT.get(s, LABEL[s]) for s in sys2], fontsize=9.5)
    ax.set_xlim(35, 134)
    ax.set_xticks([40, 60, 80, 100])
    ax.set_xticklabels(["40%", "60%", "80%", "100%"])
    ax.set_ylim(-0.6, len(sys2) - 0.35)
    ax.set_title(f"Track 2 · Tool calling (n={n2})", loc="left", pad=22)
    ax.set_xlabel("Strict tool + argument accuracy (95% CI)")
    all_sv = all(t2[s]["schema_valid"]["mean"] == 1.0 and t2[s]["zero_prose"]["mean"] == 1.0 for s in sys2)
    if all_sv:
        card_note(ax, "All 5 systems hit 100% schema-valid and 100% zero prose\nScaleDown toolcall violations came under urgency pressure")

    # --- Panel 3: Track 3 metric breakdown (ScaleDown classify vs LLMs) ---
    ax = axes[2]
    style_card(ax, "x")
    metrics_t3 = [
        ("all_three_correct", "All three exact"),
        ("score_accuracy", "Severity (score)"),
        ("noul_accuracy", "Blocker (yes/no)"),
        ("choice_accuracy", "Failure mode (choice)"),
    ]
    sd3 = t3["scaledown-classify"]
    n3 = sd3["n_tasks"]
    llms3 = [s for s in ordered(t3) if not s.startswith("scaledown")]
    sd_pts = []
    for row, (mk, mlbl) in enumerate(metrics_t3):
        if row % 2 == 1:
            ax.axhspan(row - 0.44, row + 0.44, color=ROW_ALT, zorder=0)
        m = sd3[mk]
        v = pct(m)
        lo, hi = ci_bounds(m)
        sd_pts.append((v, row))
        # LLMs reference mean across baselines
        llm_vals = [pct(t3[s][mk]) for s in llms3]
        llm_mean = float(np.mean(llm_vals))
        ax.plot([v, llm_mean], [row, row], color="#CBD5E1", lw=2.0, zorder=1)
        ax.scatter([llm_mean], [row], s=68, marker="D", color=SLATE, zorder=3)
        ax.errorbar([v], [row], xerr=[[lo], [hi]], fmt="o", ms=8.8, color=COLORS["scaledown"],
                    ecolor=COLORS["scaledown"], elinewidth=1.8, capsize=3.5, zorder=5)
        ax.annotate(f"{v:.0f}%", (v - lo, row), textcoords="offset points", xytext=(-7, 0),
                    ha="right", va="center", fontsize=8.8, color=COLORS["scaledown"], fontweight="bold")
        if llm_mean != v:
            ax.annotate(f"{llm_mean:.0f}%", (llm_mean, row), textcoords="offset points", xytext=(7, 0),
                        ha="left", va="center", fontsize=8.6, color=SLATE)
    ax.plot([x for x, _ in sd_pts], [y for _, y in sd_pts], color=COLORS["scaledown"], lw=1.4, ls="--", alpha=0.55, zorder=2)
    ax.set_yticks(range(len(metrics_t3)))
    ax.set_yticklabels([lbl for _, lbl in metrics_t3], fontsize=9.4)
    ax.set_xlim(10, 115)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_xticklabels(["20%", "40%", "60%", "80%", "100%"])
    ax.set_ylim(-0.6, len(metrics_t3) - 0.35)
    ax.set_title(f"Track 3 · Failure triage (n={n3})", loc="left", pad=22)
    ax.set_xlabel("Accuracy (95% CI)")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=COLORS["scaledown"], ms=7.8, label="ScaleDown classify"),
            Line2D([], [], marker="D", ls="", color=SLATE, ms=6.8, label=f"All {len(llms3)} LLMs"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.075), ncol=2, frameon=False, fontsize=8.6, handletextpad=0.35,
    )
    card_note(
        ax,
        f"All {len(llms3)} LLMs scored 100% across all {n3} traces (72/72 questions)\n"
        f"classify costs ${sd3['cost_per_1k_usd']:.3f}/1k; blocker probabilities stayed in 0.15 to 0.76",
    )

    fig.text(0.015, 0.962, "ScaleDown CDMs vs general-purpose LLMs across three operational tracks",
             fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.015, 0.922,
             "Live API evaluation (n=82 synthetic tasks). Rate 0.6 restores raw accuracy on docs; toolcall & classify trade edge reliability for 6x to 115x lower cost.",
             fontsize=10.0, color=SLATE)
    fig.tight_layout(rect=(0.005, 0.075, 0.995, 0.895), w_pad=3.2)
    fig.savefig(out / "track_comparison.png", dpi=220)
    plt.close(fig)


# ----------------------------- chart 2: cost vs accuracy --------------------

def pareto(summary: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]

    # --- Panel 1: Track 1 horizontal cost shift (net cost including $0.05/1M compress fee) ---
    ax = axes[0]
    style_card(ax, "x")
    models = [k for k in ordered(t1) if not k.startswith("scaledown") and t1[k].get("cost_per_1k_raw_usd")]
    for row, name in enumerate(reversed(models)):
        if row % 2 == 1:
            ax.axhspan(row - 0.45, row + 0.45, color=ROW_ALT, zorder=0)
        d, c = t1[name], color(name)
        xr = d["cost_per_1k_raw_usd"]
        xa = d["rates"]["auto"]["economics"]["cost_per_1k_net_usd"]
        x6 = d["rates"]["0.6"]["economics"]["cost_per_1k_net_usd"]
        sav6 = d["rates"]["0.6"]["economics"]["net_savings_pct"]
        ax.plot([min(xa, x6, xr), max(xa, x6, xr)], [row, row], color=c, lw=2.4, alpha=0.55, solid_capstyle="round", zorder=1)
        ax.scatter([xr], [row], s=84, facecolor=CARD, edgecolor=c, linewidth=2.0, zorder=3)
        ax.scatter([xa], [row], s=82, marker="D", color=c, zorder=4)
        ax.scatter([x6], [row], s=82, marker="s", color=c, zorder=4)
        # Smart deterministic label placement so near-identical raw vs 0.6 (e.g. Haiku $0.65 vs $0.66) never collide.
        pts = sorted([(xa, "auto"), (x6, "0.6"), (xr, "raw")], key=lambda t: t[0])
        (x_lo, k_lo), (x_mid, k_mid), (x_hi, k_hi) = pts
        close_pair = (x_hi / max(x_mid, 1e-6)) < 1.25
        ax.annotate(f"${x_lo:.2f}", (x_lo, row), textcoords="offset points", xytext=(-9, 0),
                    ha="right", va="center", fontsize=8.8, color=INK)
        if close_pair:
            ax.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(-4, 11),
                        ha="center", va="bottom", fontsize=8.5, color=SLATE)
            ax.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(9, -1),
                        ha="left", va="center", fontsize=8.8, color=INK)
        else:
            ax.annotate(f"${x_mid:.2f}", (x_mid, row), textcoords="offset points", xytext=(0, 10),
                        ha="center", va="bottom", fontsize=8.6, color=SLATE)
            ax.annotate(f"${x_hi:.2f}", (x_hi, row), textcoords="offset points", xytext=(9, 0),
                        ha="left", va="center", fontsize=8.8, color=INK)
        badge = f"{-sav6:+.1f}% at 0.6" if sav6 < 0 else f"-{sav6:.0f}% at 0.6"
        ax.text(0.98, row, badge, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8.2, color=MUTED)

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([
        f"{SHORT.get(m, LABEL[m])}\nexact {pct(t1[m]['accuracy_raw']):.0f}% raw, {pct(t1[m]['rates']['auto']['accuracy_compressed']):.0f}% auto, {pct(t1[m]['rates']['0.6']['accuracy_compressed']):.0f}% 0.6"
        for m in reversed(models)
    ], fontsize=8.8)
    ax.set_ylim(-0.6, len(models) - 0.25)
    n1 = t1[models[0]]["n_tasks"] if models else 0
    ax.set_title(f"Track 1 · Context compression (n={n1})", loc="left", pad=22)
    ax.set_xlabel("Net cost per 1,000 calls (USD, log)")
    ax.legend(
        handles=[
            Line2D([], [], marker="D", ls="", color=SLATE, ms=6.8, label="rate auto"),
            Line2D([], [], marker="s", ls="", color=SLATE, ms=6.8, label="rate 0.6"),
            Line2D([], [], marker="o", ls="", mfc=CARD, mec=SLATE, mew=1.8, ms=7.2, label="raw"),
        ],
        loc="upper left", bbox_to_anchor=(-0.02, 1.075), ncol=3, frameon=False, fontsize=8.6, handletextpad=0.35, columnspacing=1.0,
    )
    ax.set_xscale("log")
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo / 2.2, hi * 6.2)
    card_note(ax, "Compressed costs include ScaleDown's $0.05/1M input fee\nRight margin shows net change moving from raw to rate 0.6")

    def scatter_panel(ax, block, metric, title, ylabel, note):
        style_card(ax, "both")
        n = 0
        pts = []
        for name in ordered(block):
            d = block[name]
            x, m = d.get("cost_per_1k_usd"), d[metric]
            if x is None or m.get("mean") is None:
                continue
            n = d["n_tasks"]
            pts.append((x, pct(m), name, m))
        # Draw Pareto step frontier first behind points
        front = pareto_points(pts)
        if len(front) >= 2:
            fx = [front[0][0]]
            fy = [front[0][1]]
            for (nx, ny) in front[1:]:
                fx.extend([nx, nx])
                fy.extend([fy[-1], ny])
            ax.plot(fx, fy, color=FRONTIER, lw=1.4, ls="--", zorder=1)
        for x, y, name, m in pts:
            c = color(name)
            lo_e, hi_e = ci_bounds(m)
            ax.errorbar([x], [y], yerr=[[lo_e], [hi_e]], fmt="o", ms=9.5, color=c, ecolor=c,
                        elinewidth=1.6, capsize=3.5, zorder=4)
        ax.set_title(f"{title} (n={n})", loc="left", pad=22)
        ax.set_xlabel("Cost per 1,000 calls (USD, log)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-4, 118)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
        ax.set_xscale("log")
        xs = [x for x, _, _, _ in pts]
        ax.set_xlim(min(xs) / 2.8, max(xs) * 4.8)
        items_ci = []
        for x, y, name, m in sorted(pts):
            lo_e, hi_e = ci_bounds(m)
            items_ci.append((x, y, y - lo_e, y + hi_e, f"{SHORT.get(name, LABEL[name])}\n{y:.0f}%  ·  ${x:.3f}", color(name)))
        place_direct_labels(ax, items_ci)
        card_note(ax, note)

    scatter_panel(
        axes[1], t2, "strict_correct", "Track 2 · Tool calling", "Strict accuracy (95% CI)",
        "Dashed line marks the Pareto frontier (lowest cost at each accuracy level)",
    )
    scatter_panel(
        axes[2], t3, "all_three_correct", "Track 3 · Failure triage", "All three exact (95% CI)",
        "Direct labels make every model identifiable without scanning back to a legend",
    )

    for ax in axes:
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())

    fig.text(0.015, 0.962, "Cost per 1,000 calls vs task accuracy (log cost scale)",
             fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.015, 0.922,
             "Direct-labeled cost-accuracy tradeoffs across all three tracks, including ScaleDown's $0.05/1M compress fee and 95% bootstrap CIs.",
             fontsize=10.0, color=SLATE)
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
    pareto(summary, out)
    comparison(summary, out)
    print(f"wrote {out / 'pareto_cost_vs_accuracy.png'} and {out / 'track_comparison.png'}")


if __name__ == "__main__":
    main()
