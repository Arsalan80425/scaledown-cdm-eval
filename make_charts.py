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
from matplotlib.patches import Patch  # noqa: E402

# Validated with a CVD checker (5 colors: worst deutan dE 15.9, worst normal-vision dE 17.9).
COLORS = {
    "scaledown": "#119383",        # teal: ScaleDown CDMs
    "gpt-6.2-sol": "#3E5C9A",       # deep slate blue
    "claude-sonnet-5-5": "#7B5EA7", # muted purple
    "claude-haiku-5-5": "#B8432C",  # coral
    "gemini-3.8-flash": "#D9A12B",  # amber (low contrast on white, so always direct-labeled)
    "gemini-3.5-flash-lite": "#D9A12B",
}
ORDER = ["scaledown-compress", "scaledown-toolcall", "scaledown-classify", "gpt-6.2-sol", "claude-sonnet-5-5",
         "claude-haiku-5-5",
         "gemini-3.5-flash-lite", "gemini-3.8-flash"]


def ordered(keys):
    return sorted(keys, key=lambda k: ORDER.index(k) if k in ORDER else len(ORDER))


INK, MUTED, GRID = "#1E293B", "#475569", "#E2E8F0"
LABEL = {
    "scaledown-toolcall": "ScaleDown toolcall",
    "scaledown-classify": "ScaleDown classify",
    "gpt-6.2-sol": "GPT 6.2 Sol",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
}


def color(system: str) -> str:
    return COLORS["scaledown"] if system.startswith("scaledown") else COLORS.get(system, MUTED)


def style():
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold",
        "axes.labelsize": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    })


def pct(m):
    return None if m is None or m.get("mean") is None else 100 * m["mean"]


def err(m):
    if m is None or m.get("mean") is None:
        return [[0], [0]]
    return [[100 * (m["mean"] - m["ci_low"])], [100 * (m["ci_high"] - m["mean"])]]


def label_points(ax, items):
    """Greedy direct labeling: try candidate offsets per point and keep the first whose text box overlaps
    no earlier label, marker or error bar. Deterministic for a given input."""
    fig = ax.figure
    ax.set_xscale("log")
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    taken = [bb for bb in (art.get_window_extent(r) for art in list(ax.lines) + list(ax.collections))
             if np.isfinite(bb.bounds).all()]
    cands = [(9, 0, "left", "center"), (0, 12, "center", "bottom"), (0, -12, "center", "top"),
             (-9, 0, "right", "center"), (9, 14, "left", "bottom"), (9, -14, "left", "top"),
             (-9, 14, "right", "bottom"), (-9, -14, "right", "top"), (0, 26, "center", "bottom"),
             (0, -26, "center", "top")]
    for x, y, text in items:
        for dx, dy, ha, va in cands:
            t = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                            fontsize=9.5, color=INK)
            bb = t.get_window_extent(r)
            if not any(bb.overlaps(o) for o in taken):
                taken.append(bb)
                break
            t.remove()
        else:
            t = ax.annotate(text, (x, y), textcoords="offset points", xytext=(9, 0), fontsize=9.5, color=INK,
                            va="center")
            taken.append(t.get_window_extent(r))


# ----------------------------- chart 1 --------------------------------------

def pareto(summary: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]

    # Track 1: per downstream model, raw-context cost (hollow circle) against net cost with compression
    # (downstream + compress fee at $0.05/1M input tokens) at rate auto (solid circle) and 0.6 (solid square).
    ax = axes[0]
    models = [k for k in ordered(t1) if not k.startswith("scaledown") and t1[k].get("cost_per_1k_raw_usd")]
    for row, name in enumerate(reversed(models)):
        d, c = t1[name], color(name)
        xr = d["cost_per_1k_raw_usd"]
        xa = d["rates"]["auto"]["economics"]["cost_per_1k_net_usd"]
        x6 = d["rates"]["0.6"]["economics"]["cost_per_1k_net_usd"]
        ax.plot([min(xa, x6, xr), max(xa, x6, xr)], [row, row], color=c, lw=2, solid_capstyle="round", zorder=1)
        ax.scatter([xr], [row], s=90, facecolor="white", edgecolor=c, linewidth=2, zorder=2)
        ax.scatter([xa], [row], s=90, color=c, zorder=3)
        ax.scatter([x6], [row], s=80, color=c, marker="s", zorder=3)
        # Leftmost value labeled on the left, rightmost on the right, middle one above the row.
        pts = sorted([(xr, INK), (xa, INK), (x6, MUTED)])
        for (x, col), (dx, dy, ha, va) in zip(pts, [(-9, 0, "right", "center"), (0, 9, "center", "bottom"),
                                                     (9, 0, "left", "center")]):
            ax.annotate(f"${x:.2f}", (x, row), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                        fontsize=9.5, color=col)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([f"{LABEL[m]}\nexact {pct(t1[m]['accuracy_raw']):.0f}% raw, "
                        f"{pct(t1[m]['rates']['auto']['accuracy_compressed']):.0f}% auto, "
                        f"{pct(t1[m]['rates']['0.6']['accuracy_compressed']):.0f}% 0.6"
                        for m in reversed(models)], fontsize=9)
    ax.set_ylim(-0.7, len(models) - 0.1)
    ax.grid(axis="y", visible=False)
    n1 = t1[models[0]]["n_tasks"] if models else 0
    ax.set_title(f"Track 1: context compression (n={n1})", loc="left")
    ax.set_xlabel("Cost per 1,000 calls (USD, log)\ncompressed = downstream + compress fee ($0.05 per 1M input tokens)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=2, ms=8, label="raw"),
                       Line2D([], [], marker="o", ls="", color=MUTED, ms=8, label="rate auto"),
                       Line2D([], [], marker="s", ls="", color=MUTED, ms=7, label="rate 0.6")],
              loc="upper left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9.5)

    def scatter_panel(ax, block, metric, title, ylabel):
        n = 0
        pts = []
        for name in ordered(block):
            d = block[name]
            x, m = d.get("cost_per_1k_usd"), d[metric]
            if x is None or m.get("mean") is None:
                continue
            n = d["n_tasks"]
            pts.append((x, name, m))
            ax.errorbar([x], [pct(m)], yerr=err(m), fmt="o", ms=10, color=color(name), ecolor=color(name),
                        elinewidth=1.4, capsize=3)
        ax.set_title(f"{title} (n={n})", loc="left")
        ax.set_xlabel("Cost per 1,000 calls (USD, log)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-5, 125)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xscale("log")
        xs = [x for x, _, _ in pts]
        ax.set_xlim(min(xs) / 2.5, max(xs) * 5)
        label_points(ax, [(x, pct(m), f"{pct(m):.0f}%, ${x:.3f}") for x, name, m in sorted(pts)])

    scatter_panel(axes[1], t2, "strict_correct", "Track 2: tool calling", "Strict tool + argument accuracy (%)")
    scatter_panel(axes[2], t3, "all_three_correct", "Track 3: failure triage", "All three answers correct (%)")

    for ax in axes:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if ax is axes[0]:
            lo, hi = ax.get_xlim()
            ax.set_xlim(lo / 2.5, hi * 5)
    present = [s for s in ("gpt-6.2-sol", "claude-sonnet-5-5", "claude-haiku-5-5", "gemini-3.5-flash-lite",
                           "gemini-3.8-flash")
               if s in t2 or s in t3]
    fig.legend(handles=[Patch(color=COLORS["scaledown"], label="ScaleDown CDM")] +
               [Patch(color=color(s), label=LABEL[s]) for s in present],
               loc="upper right", ncol=1 + len(present), frameon=False, fontsize=10.5, bbox_to_anchor=(0.995, 0.985))
    fig.suptitle("Cost vs accuracy (error bars: 95% bootstrap CI)",
                 x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "pareto_cost_vs_accuracy.png", dpi=200)
    plt.close(fig)


# ----------------------------- chart 2 --------------------------------------

def bars(ax, groups, systems, block, title, n):
    width = 0.8 / max(1, len(systems))
    for j, s in enumerate(systems):
        for i, (metric, _) in enumerate(groups):
            m = block[s][metric] if isinstance(block[s][metric], dict) else None
            v = pct(m)
            if v is None:
                continue
            x = i + (j - (len(systems) - 1) / 2) * width
            ax.bar(x, v, width * 0.92, color=color(s), edgecolor="white", linewidth=2)
            ax.errorbar([x], [v], yerr=err(m), fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
            ax.text(x, m["ci_high"] * 100 + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK,
                    rotation=90 if len(systems) >= 4 else 0)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_title(f"{title} (n={n})", loc="left")
    ax.set_ylim(0, 122)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)


def comparison(summary: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]

    # Track 1: answer exactness per downstream model for raw, auto and 0.6 contexts.
    ax = axes[0]
    models = [k for k in ordered(t1) if not k.startswith("scaledown")]
    variants = [("raw", "raw"), ("auto", "auto"), ("0.6", "0.6")]
    width = 0.8 / len(variants)
    for i, name in enumerate(models):
        c = color(name)
        for j, (rk, _) in enumerate(variants):
            m = t1[name]["accuracy_raw"] if rk == "raw" else t1[name]["rates"][rk]["accuracy_compressed"]
            v = pct(m)
            x = i + (j - (len(variants) - 1) / 2) * width
            style_kw = ({"color": "white", "edgecolor": c, "linewidth": 1.8} if rk == "raw" else
                        {"color": c, "edgecolor": "white", "linewidth": 1.5, "hatch": "///" if rk == "0.6" else None})
            ax.bar(x, v, width * 0.9, **style_kw)
            ax.errorbar([x], [v], yerr=err(m), fmt="none", ecolor=INK, elinewidth=1, capsize=2)
            ax.text(x, m["ci_high"] * 100 + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([LABEL[m].replace("Claude ", "").replace("Gemini ", "") for m in models], fontsize=9.5)
    n1 = t1[models[0]]["n_tasks"] if models else 0
    ax.set_title(f"Track 1: answer exactness (n={n1})", loc="left")
    ax.set_ylabel("Percent (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(facecolor="white", edgecolor=MUTED, label="raw"),
                       Patch(facecolor=MUTED, label="rate auto"),
                       Patch(facecolor=MUTED, hatch="///", edgecolor="white", label="rate 0.6")],
              loc="upper left", ncol=3, frameon=False, fontsize=9)
    sd = t1.get("scaledown-compress", {}).get("rates", {})
    ref = next((m for m in ("gpt-6.2-sol",) + tuple(models) if m in t1), None)
    parts = []
    for rk in ("auto", "0.6"):
        bk = t1[ref]["rates"][rk]["by_context_kind"] if ref else {}
        unch = sd.get(rk, {}).get("returned_unchanged", {})
        for k, lbl in (("doc", "documents"), ("log", "logs")):
            e = bk.get(k, {}).get("economics", {})
            red = (e.get("downstream_token_reduction_pct") or {}).get("mean")
            u = unch.get(k, {})
            if red is not None:
                parts.append(f"rate {rk}, {lbl}: {red:.0f}% fewer tokens ({u.get('unchanged', 0)}/{u.get('n', 0)} returned unchanged)")
    fig.text(0.01, 0.012, f"Track 1 downstream input tokens removed, counted by {LABEL.get(ref, ref)}: " + "; ".join(parts) + ".",
             fontsize=9.5, color=MUTED, wrap=True)

    sys2 = ordered(t2)
    bars(axes[1], [("schema_valid", "Schema-valid\ncall"), ("strict_correct", "Strict tool +\nargs correct"),
                   ("zero_prose", "Zero prose")], sys2, t2, "Track 2: tool calling",
         t2[sys2[0]]["n_tasks"] if sys2 else 0)
    sys3 = ordered(t3)
    bars(axes[2], [("choice_accuracy", "Failure mode\n(choice)"), ("noul_accuracy", "Blocker\n(yes/no)"),
                   ("score_accuracy", "Severity\n(score)")], sys3, t3, "Track 3: failure triage",
         t3[sys3[0]]["n_tasks"] if sys3 else 0)
    handles = [Patch(color=color(s), label=LABEL.get(s, s)) for s in
               ["scaledown-toolcall"] + [s for s in sys2 if not s.startswith("scaledown")]]
    handles[0] = Patch(color=COLORS["scaledown"], label="ScaleDown CDM")
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.995, 0.985))
    fig.suptitle("Per-track results (error bars: 95% bootstrap CI over tasks)", x=0.01, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93), w_pad=3)
    fig.savefig(out / "track_comparison.png", dpi=200)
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
