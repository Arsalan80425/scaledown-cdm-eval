"""Aggregate statistics: bootstrap confidence intervals, latency percentiles, cost."""

from __future__ import annotations

import numpy as np

# USD per 1M tokens (input, output). Verified against provider pricing pages on 2026-12-06:
#   gpt-6.2-sol       developers.openai.com/api/docs/pricing (standard tier; Azure list price assumed equal)
#   claude-haiku-5-5  anthropic.com/claude/haiku (prompts up to 100K tokens)
#   gemini-3.8-flash  ai.google.dev/gemini-api/docs/pricing (standard tier, through 2026-12-31;
#                     output price includes thinking tokens)
#   gemini-3.5-flash-lite  same page, standard paid tier
#   scaledown toolcall docs.scaledown.ai/api-reference/toolcall (output tokens free)
# ScaleDown classify returns its own per-request cost in usage.cost, which is used directly.
# ScaleDown compress pricing is not published; see break-even analysis instead.
PRICES = {
    "gpt-6.2-sol": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "scaledown-toolcall": (0.05, 0.00),
}

BOOT_N = 10_000
BOOT_SEED = 0


def token_cost(model: str, in_tok: int | None, out_tok: int | None) -> float | None:
    if in_tok is None or out_tok is None or model not in PRICES:
        return None
    pin, pout = PRICES[model]
    return (in_tok * pin + out_tok * pout) / 1e6


def bootstrap_mean(values, n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """Mean with a 95% percentile bootstrap CI over tasks. None values are excluded."""
    arr = np.array([float(v) for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n, arr.size))
    means = arr[idx].mean(axis=1)
    return {"mean": float(arr.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "n": int(arr.size)}


def bootstrap_ratio(num, den, n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """Ratio of means sum(num)/sum(den) with paired bootstrap over tasks."""
    a = np.array(num, dtype=float)
    b = np.array(den, dtype=float)
    if a.size == 0 or b.sum() == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": int(a.size)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n, a.size))
    bs = b[idx].sum(axis=1)
    ratios = np.where(bs > 0, a[idx].sum(axis=1) / np.where(bs > 0, bs, 1), np.nan)
    ratios = ratios[~np.isnan(ratios)]
    return {"mean": float(a.sum() / b.sum()), "ci_low": float(np.percentile(ratios, 2.5)),
            "ci_high": float(np.percentile(ratios, 97.5)), "n": int(a.size)}


def latency_stats(values) -> dict:
    arr = np.array([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"p50_ms": None, "p95_ms": None, "mean_ms": None, "n": 0}
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "mean_ms": float(arr.mean()), "n": int(arr.size)}
