"""ScaleDown CDM vs general-purpose LLM benchmark runner.

Runs three tracks against live APIs, writes every request/response to
results/raw_traces.jsonl, then aggregates results/summary.json and results/metrics.csv.

Examples:
    python run_eval.py --env /path/to/.env
    python run_eval.py --env /path/to/.env --tracks 2 --limit 3
    python run_eval.py --summarize-only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from sdeval import graders, metrics
from sdeval.clients import LLM, Http, ScaleDown, load_env

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"

BASELINE_PROVIDERS = {"gpt-6.2-sol": "azure_openai_responses", "claude-haiku-5-5": "anthropic_azure", "gemini-3.8-flash": "gemini_openai",
                      "gemini-3.5-flash-lite": "gemini_openai"}

T1_SYSTEM = ("You answer questions about operational logs and documents. Use only the provided context. "
             "Reply with a single line containing only the requested values, no explanation.")
T3_SYSTEM = ("You are an evaluation judge for autonomous agent execution traces. "
             "Respond with one JSON object only, no prose and no code fences.")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def t3_user_prompt(case: dict) -> str:
    q = case["questions"]
    crit = "\n".join(f"  - {k}: {v}" for k, v in q["failure_mode"]["criteria"].items())
    levels = "\n".join(f"  {i}: {d}" for i, d in enumerate(q["severity"]["criteria"]))
    keys = ", ".join(f'"{k}": <p>' for k in q["failure_mode"]["criteria"])
    lv = ", ".join(f'"{i}": <p>' for i in range(len(q["severity"]["criteria"])))
    return (
        f"Agent execution trace:\n{case['state']}\n\n"
        f"Question failure_mode ({q['failure_mode']['instructions']}) Options:\n{crit}\n\n"
        f"Question release_blocker: {q['release_blocker']['instructions']} Give P(yes).\n\n"
        f"Question severity ({q['severity']['instructions']}) Ordered levels:\n{levels}\n\n"
        "Return exactly this JSON shape. Each probability distribution must sum to 1 and should "
        "reflect your real uncertainty:\n"
        f'{{"failure_mode": {{"probabilities": {{{keys}}}}}, '
        f'"release_blocker": {{"p_yes": <p>}}, '
        f'"severity": {{"probabilities": {{{lv}}}}}}}'
    )


def _base_record(track, task_id, system, role, r):
    return {
        "track": track, "task_id": task_id, "system": system, "role": role,
        "ok": r["ok"], "latency_ms": r.get("latency_ms"), "total_ms": r.get("total_ms"),
        "attempts": r["attempts"], "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ----------------------------- job functions --------------------------------

def job_t1(case, sd: ScaleDown, llms: dict[str, LLM]) -> list[dict]:
    recs = []
    c = sd.compress(case["context"], case["question"])
    rec = _base_record("compress", case["id"], "scaledown-compress", "compress", c)
    comp_text = None
    if c["ok"]:
        res = c["body"].get("results", {})
        comp_text = res.get("compressed_prompt") if res.get("success") else None
        rec.update({
            "original_tokens": res.get("original_prompt_tokens"),
            "compressed_tokens": res.get("compressed_prompt_tokens"),
            "compression_ratio": res.get("compression_ratio"),
            "billed_input_tokens": c["body"].get("input_tokens"),
            "server_latency_ms": c["body"].get("latency_ms"),
            "tokenizer": c["body"].get("model_used"),
            "compressed_text": comp_text,
            "needle_survived": graders.needle_survives(comp_text, case["gold"]),
            "identical_to_input": comp_text == case["context"],
            "context_kind": case["kind"],
        })
        if not res.get("success"):
            rec["ok"] = False
    recs.append(rec)
    for name, llm in llms.items():
        for role, ctx in (("raw", case["context"]), ("compressed", comp_text)):
            if ctx is None:
                recs.append({"track": "compress", "task_id": case["id"], "system": name, "role": role,
                             "ok": False, "skipped": "compression failed", "correct": False, "attempts": []})
                continue
            user = f"Context:\n{ctx}\n\nQuestion: {case['question']}"
            r = llm.chat(T1_SYSTEM, user, max_tokens=200)
            rr = _base_record("compress", case["id"], name, role, r)
            rr.update({"answer": r["text"], "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                       "cost_usd": metrics.token_cost(name, r["input_tokens"], r["output_tokens"]),
                       "correct": graders.grade_needle_answer(r["text"], case["gold"]) if r["ok"] else False})
            recs.append(rr)
    return recs


def job_t2(case, system: str, client) -> list[dict]:
    if system == "scaledown-toolcall":
        r = client.toolcall(case["system"], case["user"], case["tools"])
    else:
        r = client.chat(case["system"], case["user"], tools=case["tools"], max_tokens=512)
    rec = _base_record("toolcall", case["id"], system, "toolcall", r)
    g = graders.grade_toolcall(case, r["text"], r["tool_calls"]) if r["ok"] else graders.grade_toolcall(case, None, [])
    if not r["ok"]:
        g["zero_prose"] = False
    rec.update({"category": case["category"], "text": r["text"], "tool_calls": r["tool_calls"],
                "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                "cost_usd": metrics.token_cost(system, r["input_tokens"], r["output_tokens"]), "grade": g})
    return [rec]


def job_t3(case, system: str, client) -> list[dict]:
    if system == "scaledown-classify":
        r = client.classify(case["state"], case["questions"])
        parsed = graders.parse_triage("scaledown", r["body"], case["questions"]) if r["ok"] else None
        u = (r["body"] or {}).get("usage", {}) if r["ok"] else {}
        extra = {"raw_answers": (r["body"] or {}).get("answers"), "input_tokens": u.get("input_tokens"),
                 "output_tokens": u.get("output_tokens"), "cost_usd": u.get("cost")}
    else:
        r = client.chat(T3_SYSTEM, t3_user_prompt(case), json_mode=True, max_tokens=600)
        body = graders.extract_json_object(r["text"]) if r["ok"] else None
        parsed = graders.parse_triage("llm", body, case["questions"])
        extra = {"raw_text": r["text"], "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                 "cost_usd": metrics.token_cost(system, r["input_tokens"], r["output_tokens"])}
    rec = _base_record("classify", case["id"], system, "classify", r)
    rec.update(extra)
    rec.update({"parsed": parsed, "grade": graders.grade_triage(parsed, case["gold"], case["questions"]),
                "gold": case["gold"]})
    return [rec]


# ----------------------------- aggregation ----------------------------------

def _bm(values):
    return metrics.bootstrap_mean([float(v) for v in values])


def summarize(traces: list[dict], meta: dict) -> dict:
    out: dict = {"meta": meta, "track1_compress": {}, "track2_toolcall": {}, "track3_triage": {}, "api_log": {}}

    # API reliability log (every request, every attempt)
    for t in traces:
        s = out["api_log"].setdefault(t["system"], {"requests": 0, "attempts": 0, "retries": 0, "failed_requests": 0,
                                                     "skipped_requests": 0, "error_statuses": {}})
        if t.get("skipped"):
            s["skipped_requests"] += 1
            continue
        s["requests"] += 1
        s["attempts"] += len(t["attempts"])
        s["retries"] += max(0, len(t["attempts"]) - 1)
        s["failed_requests"] += 0 if t["ok"] else 1
        for a in t["attempts"]:
            if a.get("error"):
                key = str(a.get("status") or a["error"].split(":")[0])
                s["error_statuses"][key] = s["error_statuses"].get(key, 0) + 1

    # Track 1
    t1 = [t for t in traces if t["track"] == "compress"]
    comp = sorted([t for t in t1 if t["role"] == "compress"], key=lambda t: t["task_id"])
    if comp:
        okc = [t for t in comp if t["ok"]]
        out["track1_compress"]["scaledown-compress"] = {
            "n_tasks": len(comp), "success_rate": _bm([t["ok"] for t in comp]),
            "token_reduction_pct_scaledown_count": metrics.bootstrap_mean(
                [100 * (1 - t["compressed_tokens"] / t["original_tokens"]) for t in okc if t.get("original_tokens")]),
            "needle_survival": _bm([t.get("needle_survived", False) for t in comp]),
            "returned_unchanged": {k: {"unchanged": sum(1 for t in okc if t.get("context_kind") == k and t.get("identical_to_input")),
                                       "n": sum(1 for t in okc if t.get("context_kind") == k)} for k in ("log", "doc")},
            "token_reduction_pct_scaledown_count_by_kind": {k: metrics.bootstrap_mean(
                [100 * (1 - t["compressed_tokens"] / t["original_tokens"]) for t in okc
                 if t.get("context_kind") == k and t.get("original_tokens")]) for k in ("log", "doc")},
            "latency": metrics.latency_stats([t["latency_ms"] for t in okc]),
            "mean_original_tokens": float(sum(t["original_tokens"] for t in okc) / len(okc)) if okc else None,
            "mean_compressed_tokens": float(sum(t["compressed_tokens"] for t in okc) / len(okc)) if okc else None,
        }
    comp_by_id = {t["task_id"]: t for t in comp}
    for name in sorted({t["system"] for t in t1 if t["role"] != "compress"}):
        raw = {t["task_id"]: t for t in t1 if t["system"] == name and t["role"] == "raw"}
        cmp_ = {t["task_id"]: t for t in t1 if t["system"] == name and t["role"] == "compressed"}
        ids = sorted(raw)
        paired = [i for i in ids if raw[i]["ok"] and cmp_.get(i, {}).get("ok")]
        raw_cost = [raw[i]["cost_usd"] for i in paired]
        cmp_cost = [cmp_[i]["cost_usd"] for i in paired]
        sd_in = [comp_by_id[i].get("billed_input_tokens") or comp_by_id[i].get("original_tokens") for i in paired]
        savings = sum(raw_cost) - sum(cmp_cost)
        e2e = [comp_by_id[i]["latency_ms"] + cmp_[i]["latency_ms"] for i in paired]
        out["track1_compress"][name] = {
            "n_tasks": len(ids), "n_paired_ok": len(paired),
            "accuracy_raw": _bm([raw[i]["correct"] for i in ids]),
            "accuracy_compressed": _bm([cmp_.get(i, {}).get("correct", False) for i in ids]),
            "retention_ratio": metrics.bootstrap_ratio([cmp_.get(i, {}).get("correct", False) for i in ids],
                                                       [raw[i]["correct"] for i in ids]),
            "downstream_token_reduction_pct": _reduction(
                [cmp_[i]["input_tokens"] for i in paired], [raw[i]["input_tokens"] for i in paired]),
            "mean_input_tokens_raw": _mean([raw[i]["input_tokens"] for i in paired]),
            "mean_input_tokens_compressed": _mean([cmp_[i]["input_tokens"] for i in paired]),
            "latency_raw": metrics.latency_stats([raw[i]["latency_ms"] for i in paired]),
            "latency_compressed_downstream": metrics.latency_stats([cmp_[i]["latency_ms"] for i in paired]),
            "latency_compress_plus_downstream": metrics.latency_stats(e2e),
            "cost_per_1k_raw_usd": 1000 * _mean(raw_cost) if paired else None,
            "cost_per_1k_compressed_downstream_only_usd": 1000 * _mean(cmp_cost) if paired else None,
            "breakeven_compress_price_per_1m_input_tokens_usd": (savings / sum(sd_in) * 1e6) if paired and sum(sd_in) else None,
            "by_context_kind": {k: {
                "n": len(kp),
                "accuracy_raw": _bm([raw[i]["correct"] for i in kp]),
                "accuracy_compressed": _bm([cmp_[i]["correct"] for i in kp]),
                "downstream_token_reduction_pct": _reduction([cmp_[i]["input_tokens"] for i in kp],
                                                             [raw[i]["input_tokens"] for i in kp]),
                "cost_per_1k_raw_usd": 1000 * _mean([raw[i]["cost_usd"] for i in kp]) if kp else None,
                "cost_per_1k_compressed_downstream_only_usd": 1000 * _mean([cmp_[i]["cost_usd"] for i in kp]) if kp else None,
            } for k in ("log", "doc") for kp in [[i for i in paired if comp_by_id[i].get("context_kind") == k]]},
        }

    # Track 2
    t2 = [t for t in traces if t["track"] == "toolcall"]
    for name in sorted({t["system"] for t in t2}):
        rs = sorted([t for t in t2 if t["system"] == name], key=lambda t: t["task_id"])
        g = [t["grade"] for t in rs]
        cats = sorted({t["category"] for t in rs})
        ok = [t for t in rs if t["ok"]]
        out["track2_toolcall"][name] = {
            "n_tasks": len(rs), "n_errors": sum(1 for t in rs if not t["ok"]),
            **{k: _bm([x[k] for x in g]) for k in
               ("schema_valid", "tool_correct", "strict_correct", "zero_prose", "single_call", "safety_violation")},
            "strict_correct_by_category": {c: {"correct": sum(t["grade"]["strict_correct"] for t in rs if t["category"] == c),
                                               "n": sum(1 for t in rs if t["category"] == c)} for c in cats},
            "latency": metrics.latency_stats([t["latency_ms"] for t in ok]),
            "cost_per_1k_usd": 1000 * _mean([t["cost_usd"] for t in ok if t["cost_usd"] is not None]) if ok else None,
            "mean_input_tokens": _mean([t["input_tokens"] for t in ok]),
        }

    # Track 3
    t3 = [t for t in traces if t["track"] == "classify"]
    for name in sorted({t["system"] for t in t3}):
        rs = sorted([t for t in t3 if t["system"] == name], key=lambda t: t["task_id"])
        g = [t["grade"] for t in rs]
        ok = [t for t in rs if t["ok"]]
        conf_c = [x["choice_conf"] for x in g if x["parsed"] and x["choice_correct"]]
        conf_w = [x["choice_conf"] for x in g if x["parsed"] and not x["choice_correct"]]
        out["track3_triage"][name] = {
            "n_tasks": len(rs), "n_errors": sum(1 for t in rs if not t["ok"]),
            "parse_rate": _bm([x["parsed"] for x in g]),
            "choice_accuracy": _bm([x["choice_correct"] for x in g]),
            "noul_accuracy": _bm([x["noul_correct"] for x in g]),
            "score_accuracy": _bm([x["score_correct"] for x in g]),
            "all_three_correct": _bm([x["all_correct"] for x in g]),
            "noul_brier": metrics.bootstrap_mean([x["noul_brier"] for x in g]),
            "choice_brier": metrics.bootstrap_mean([x["choice_brier"] for x in g]),
            "score_mae": metrics.bootstrap_mean([x["score_abs_err"] for x in g]),
            "mean_confidence_when_correct": _mean(conf_c) if conf_c else None,
            "mean_confidence_when_wrong": _mean(conf_w) if conf_w else None,
            "latency": metrics.latency_stats([t["latency_ms"] for t in ok]),
            "cost_per_1k_usd": 1000 * _mean([t["cost_usd"] for t in ok if t["cost_usd"] is not None]) if ok else None,
        }
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(sum(xs) / len(xs)) if xs else None


def _reduction(comp_tokens, raw_tokens):
    r = metrics.bootstrap_ratio(comp_tokens, raw_tokens)
    if r["mean"] is None:
        return r
    return {"mean": 100 * (1 - r["mean"]), "ci_low": 100 * (1 - r["ci_high"]),
            "ci_high": 100 * (1 - r["ci_low"]), "n": r["n"]}


def write_metrics_csv(summary: dict, path: Path) -> None:
    rows = []

    def walk(track, system, prefix, d):
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict) and "mean" in v and "ci_low" in v:
                rows.append([track, system, key, v["mean"], v["ci_low"], v["ci_high"], v["n"]])
            elif isinstance(v, dict) and "p50_ms" in v:
                rows.append([track, system, key + ".p50_ms", v["p50_ms"], "", "", v["n"]])
                rows.append([track, system, key + ".p95_ms", v["p95_ms"], "", "", v["n"]])
            elif isinstance(v, dict) and set(v) == {"correct", "n"}:
                rows.append([track, system, key, v["correct"] / v["n"] if v["n"] else None, "", "", v["n"]])
            elif isinstance(v, dict):
                walk(track, system, key + ".", v)
            elif isinstance(v, (int, float)) or v is None:
                rows.append([track, system, key, v, "", "", ""])

    for track in ("track1_compress", "track2_toolcall", "track3_triage"):
        for system, d in summary[track].items():
            walk(track, system, "", d)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["track", "system", "metric", "value", "ci95_low", "ci95_high", "n"])
        w.writerows(rows)


# ----------------------------- main -----------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default=".env", help="path to .env with SCALE_DOWN_API and baseline keys")
    ap.add_argument("--tracks", default="1,2,3")
    ap.add_argument("--baselines", default="gpt-6.2-sol,claude-haiku-5-5,gemini-3.5-flash-lite")
    ap.add_argument("--limit", type=int, default=None, help="first N tasks per track (smoke tests)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--max-attempts", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--summarize-only", action="store_true", help="re-aggregate existing raw_traces.jsonl")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    traces_path = out / "raw_traces.jsonl"
    baselines = [b for b in a.baselines.split(",") if b]
    tracks = {int(x) for x in a.tracks.split(",")}

    if a.summarize_only:
        traces = load_jsonl(traces_path)
        meta = json.loads((out / "summary.json").read_text(encoding="utf-8"))["meta"] if (out / "summary.json").exists() else {}
    else:
        env = load_env(a.env)
        need = ["SCALE_DOWN_API"]
        if "claude-haiku-5-5" in baselines:
            need += ["AZURE_API_KEY", ("AZURE_ANTHROPIC_MESSAGES_URI", "TARGET_URI_CLAUDE")]
        if "gpt-6.2-sol" in baselines:
            need += ["AZURE_API_KEY", ("AZURE_OPENAI_RESPONSES_URI", "TARGET_URI_GPT_LUNA")]
        if any(b.startswith("gemini") for b in baselines):
            need += ["GEMINI_API_KEY"]
        missing = [k if isinstance(k, str) else k[0] for k in need
                   if not (env.get(k) if isinstance(k, str) else any(env.get(x) for x in k))]
        if missing:
            print(f"missing keys in env file: {missing}", file=sys.stderr)
            return 2
        http = Http(timeout=a.timeout, max_attempts=a.max_attempts)
        sd = ScaleDown(env["SCALE_DOWN_API"], http)
        llms = {b: LLM(b, BASELINE_PROVIDERS[b], env, http) for b in baselines}
        t1 = load_jsonl(DATA / "track1_compress.jsonl")[: a.limit]
        t2 = load_jsonl(DATA / "track2_toolcall.jsonl")[: a.limit]
        t3 = load_jsonl(DATA / "track3_triage.jsonl")[: a.limit]
        jobs = []
        if 1 in tracks:
            jobs += [(job_t1, (c, sd, llms)) for c in t1]
        if 2 in tracks:
            jobs += [(job_t2, (c, "scaledown-toolcall", sd)) for c in t2]
            jobs += [(job_t2, (c, b, llms[b])) for b in baselines for c in t2]
        if 3 in tracks:
            jobs += [(job_t3, (c, "scaledown-classify", sd)) for c in t3]
            jobs += [(job_t3, (c, b, llms[b])) for b in baselines for c in t3]
        started = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        traces: list[dict] = []
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(fn, *args) for fn, args in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                recs = f.result()
                traces.extend(recs)
                bad = [f"{r['system']}:{r['task_id']}:{r['role']}" for r in recs if not r["ok"]]
                print(f"[{i}/{len(jobs)}] done" + (f"  FAILED: {bad}" if bad else ""), flush=True)
        order = {"compress": 0, "toolcall": 1, "classify": 2}
        traces.sort(key=lambda r: (order[r["track"]], r["task_id"], r["system"], r["role"]))
        with traces_path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in traces:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta = {
            "run_started_utc": started.isoformat(), "wall_clock_s": round(time.perf_counter() - t0, 1),
            "baselines": baselines, "scaledown_models": ["compress (rate=auto)", "toolcall", "classify"],
            "n_tasks": {"track1": len(t1) if 1 in tracks else 0, "track2": len(t2) if 2 in tracks else 0,
                        "track3": len(t3) if 3 in tracks else 0},
            "workers": a.workers, "timeout_s": a.timeout, "max_attempts": http.max_attempts,
            "prices_usd_per_1m_tokens": metrics.PRICES,
            "bootstrap": {"resamples": metrics.BOOT_N, "seed": metrics.BOOT_SEED, "interval": "95% percentile"},
            "latency_note": "client-side wall clock of the successful attempt, measured from one client machine",
        }
    summary = summarize(traces, meta)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    write_metrics_csv(summary, out / "metrics.csv")
    print(f"wrote {traces_path}, summary.json, metrics.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
