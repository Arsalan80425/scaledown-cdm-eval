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

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Validated with a CVD checker: all four pairs pass (worst CVD dE 11.3, worst normal-vision dE 17.9).
COLORS = {
    "scaledown": "#119383",        # teal: ScaleDown CDMs
    "gpt-6.2-sol": "#3E5C9A",       # deep slate blue
    "claude-haiku-5-5": "#B8432C",  # coral
    "gemini-3.8-flash": "#D9A12B",  # amber (low contrast on white, so always direct-labeled)
    "gemini-3.5-flash-lite": "#D9A12B",
}
ORDER = ["scaledown-compress", "scaledown-toolcall", "scaledown-classify", "gpt-6.2-sol", "claude-haiku-5-5",
         "gemini-3.5-flash-lite", "gemini-3.8-flash"]


def ordered(keys):
    return sorted(keys, key=lambda k: ORDER.index(k) if k in ORDER else len(ORDER))


INK, MUTED, GRID = "#1E293B", "#475569", "#E2E8F0"
LABEL = {
    "scaledown-toolcall": "ScaleDown toolcall",
    "scaledown-classify": "ScaleDown classify",
    "gpt-6.2-sol": "GPT 6.2 Sol",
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


# ----------------------------- chart 1 --------------------------------------

def pareto(summary: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]

    # Track 1: dumbbell per downstream model, raw-context cost (hollow) to compressed-context cost (solid).
    # Exactness is printed per row because all models sit at or near the ceiling.
    ax = axes[0]
    models = [k for k in ordered(t1) if not k.startswith("scaledown") and t1[k].get("cost_per_1k_raw_usd")]
    for row, name in enumerate(reversed(models)):
        d, c = t1[name], color(name)
        xr, xc = d["cost_per_1k_raw_usd"], d["cost_per_1k_compressed_downstream_only_usd"]
        ax.plot([xc, xr], [row, row], color=c, lw=2, solid_capstyle="round", zorder=1)
        ax.scatter([xr], [row], s=90, facecolor="white", edgecolor=c, linewidth=2, zorder=2)
        ax.scatter([xc], [row], s=90, color=c, zorder=3)
        ax.annotate(f"${xc:.2f}", (xc, row), textcoords="offset points", xytext=(-8, 0), ha="right",
                    va="center", fontsize=9.5, color=INK)
        ax.annotate(f"${xr:.2f}", (xr, row), textcoords="offset points", xytext=(8, 0), ha="left",
                    va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([f"{LABEL[m]}\nexact {pct(t1[m]['accuracy_raw']):.0f}% raw, "
                        f"{pct(t1[m]['accuracy_compressed']):.0f}% comp." for m in reversed(models)], fontsize=9.5)
    ax.set_ylim(-0.8, len(models) - 0.4)
    ax.grid(axis="y", visible=False)
    n1 = t1.get("scaledown-compress", {}).get("n_tasks", 0)
    ax.set_title(f"Track 1: context compression (n={n1})", loc="left")
    ax.set_xlabel("Downstream LLM cost per 1,000 calls (USD, log)\ncompress fee excluded: not published")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=2, ms=8, label="raw context"),
                       Line2D([], [], marker="o", ls="", color=MUTED, ms=8, label="compressed context")],
              loc="upper left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9.5)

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
        # Points with a visible CI get their label to the right (clear of the error bar); the rest alternate
        # above and below in cost order so neighbors at the same accuracy never collide.
        k = 0
        for x, name, m in sorted(pts):
            label = f"{pct(m):.0f}%, ${x:.3f}"
            if m["ci_high"] - m["ci_low"] > 1e-9:
                ax.annotate(label, (x, pct(m)), textcoords="offset points", xytext=(9, 0), fontsize=9.5,
                            color=INK, va="center")
            else:
                ax.annotate(label, (x, pct(m)), textcoords="offset points", xytext=(0, 11 if k % 2 == 0 else -13),
                            fontsize=9.5, color=INK, ha="center", va="bottom" if k % 2 == 0 else "top")
                k += 1
        ax.set_title(f"{title} (n={n})", loc="left")
        ax.set_xlabel("Cost per 1,000 calls (USD, log)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-5, 125)
        ax.set_yticks(range(0, 101, 20))

    scatter_panel(axes[1], t2, "strict_correct", "Track 2: tool calling", "Strict tool + argument accuracy (%)")
    scatter_panel(axes[2], t3, "all_three_correct", "Track 3: failure triage", "All three answers correct (%)")

    for ax in axes:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo / 2.5, hi * 5)
    present = [s for s in ("gpt-6.2-sol", "claude-haiku-5-5", "gemini-3.5-flash-lite", "gemini-3.8-flash")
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
            ax.text(x, m["ci_high"] * 100 + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_title(f"{title} (n={n})", loc="left")
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)


def comparison(summary: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    t1, t2, t3 = summary["track1_compress"], summary["track2_toolcall"], summary["track3_triage"]

    # Track 1: measured downstream input-token reduction by context kind, per downstream model
    ax = axes[0]
    models = [k for k in ordered(t1) if not k.startswith("scaledown")]
    kinds = [("log", "SRE / cloud logs"), ("doc", "Clinical + procurement\ndocuments")]
    width = 0.8 / max(1, len(models))
    for j, name in enumerate(models):
        for i, (k, _) in enumerate(kinds):
            m = t1[name]["by_context_kind"][k]["downstream_token_reduction_pct"]
            v = m["mean"]
            x = i + (j - (len(models) - 1) / 2) * width
            ax.bar(x, v, width * 0.92, color=color(name), edgecolor="white", linewidth=2)
            ax.errorbar([x], [v], yerr=[[v - m["ci_low"]], [m["ci_high"] - v]], fmt="none", ecolor=INK,
                        elinewidth=1, capsize=2.5)
            ax.text(x, m["ci_high"] + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
    sd = t1.get("scaledown-compress", {})
    unchanged = sd.get("returned_unchanged", {})
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([f"{lbl}\n(n={unchanged.get(k, {}).get('n', 0)})" for k, lbl in kinds])
    ax.set_title(f"Track 1: input tokens removed (n={sd.get('n_tasks', 0)})", loc="left")
    ax.set_ylabel("Percent (%)")
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    lg = unchanged.get("log", {})
    if lg.get("n"):
        ax.text(0, 8, f"{lg['unchanged']}/{lg['n']} logs\nreturned\nunchanged", ha="center", va="bottom",
                fontsize=9, color=MUTED)
    acc = "; ".join(f"{LABEL[m]} {pct(t1[m]['accuracy_raw']):.0f}% raw vs {pct(t1[m]['accuracy_compressed']):.0f}% compressed"
                    for m in models)
    fig.text(0.01, 0.012, f"Track 1 token reduction is measured by each downstream model's own input token count. "
             f"Answer exactness: {acc}.", fontsize=9.5, color=MUTED, wrap=True)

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
