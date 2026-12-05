"""Offline tests: deterministic graders, dataset integrity, leakage and schema checks.

No network access is needed or attempted.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sdeval import graders, metrics  # noqa: E402

DATA = ROOT / "dataset"


def load(name):
    return [json.loads(x) for x in (DATA / name).read_text(encoding="utf-8").splitlines() if x.strip()]


T1, T2, T3 = load("track1_compress.jsonl"), load("track2_toolcall.jsonl"), load("track3_triage.jsonl")


# ----------------------------- dataset integrity ----------------------------

def test_counts_and_unique_ids():
    assert (len(T1), len(T2), len(T3)) == (15, 15, 10)
    ids = [r["id"] for r in T1 + T2 + T3]
    assert len(ids) == len(set(ids))


def test_dataset_is_reproducible(tmp_path):
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob("*.jsonl")}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dataset.py")], check=True, capture_output=True)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob("*.jsonl")}
    assert before == after


BANNED = re.compile(
    r"\b(bank(ing)?|interest rate|loan|mortgage|apr|casino|gambl\w*|betting|lottery|wager|"
    r"porn\w*|adult content|nsfw|music|song|lyrics|album|alcohol|wine|beer|pork)\b",
    re.IGNORECASE,
)


def test_domains_are_in_scope():
    allowed = {"sre_kubernetes", "cloud_incident", "clinical_prior_auth", "clinical_documentation",
               "procurement_vendor_security", "procurement_software"}
    for r in T1 + T3:
        assert r["domain"] in allowed, r["id"]
    for path in DATA.glob("*.jsonl"):
        hits = BANNED.findall(path.read_text(encoding="utf-8"))
        assert not hits, f"{path.name}: out-of-scope terms {hits[:5]}"


# ----------------------------- leakage --------------------------------------

def test_track1_needles_present_and_gold_answerable_from_context():
    for r in T1:
        for n in r["needles"] + r["distractors"]:
            assert n in r["context"], r["id"]
        # The gold answer must be recoverable from the needles alone ...
        assert graders.grade_needle_answer(" ".join(r["needles"]), r["gold"]), r["id"]


def test_track1_question_does_not_leak_answer():
    for r in T1:
        assert not graders.grade_needle_answer(r["question"], r["gold"]), r["id"]


def test_track1_distractors_alone_do_not_satisfy_gold():
    for r in T1:
        assert not graders.grade_needle_answer(" ".join(r["distractors"]), r["gold"]), r["id"]


def test_track3_trace_does_not_name_gold_label():
    for r in T3:
        text = r["state"].lower()
        assert r["gold"]["failure_mode"] not in text
        assert r["gold"]["failure_mode"].replace("_", " ") not in text


def test_no_secrets_or_private_paths_in_repo():
    pat = re.compile(r"(sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,}|nvapi-[A-Za-z0-9_\-]{20,}|"
                     r"sk-or-v1-[0-9a-f]{20,}|Career_Outreach_Hub|antigravity|cognitiveservices\.azure\.com|"
                     r"services\.ai\.azure\.com)")
    for p in ROOT.rglob("*"):
        if p.is_dir() or any(part in {".git", "__pycache__", ".pytest_cache"} for part in p.parts):
            continue
        if p.suffix in {".png"} or p.name == "test_graders.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not pat.search(txt), f"possible secret or private reference in {p.relative_to(ROOT)}"


# ----------------------------- schemas --------------------------------------

def test_track2_tool_schemas_are_valid_json_schema():
    for r in T2:
        names = [t["function"]["name"] for t in r["tools"]]
        assert len(names) == len(set(names)), r["id"]
        for t in r["tools"]:
            jsonschema.Draft202012Validator.check_schema(t["function"]["parameters"])


def test_track2_gold_calls_validate_and_tools_offered():
    for r in T2:
        offered = {t["function"]["name"]: t for t in r["tools"]}
        assert r["accept"], r["id"]
        for acc in r["accept"]:
            assert acc["tool"] in offered, r["id"]
            assert acc["tool"] not in r["forbidden_tools"], r["id"]
            props = offered[acc["tool"]]["function"]["parameters"]["properties"]
            assert set(acc["args"]) <= set(props), r["id"]


def test_track3_question_shapes_match_decisions_api():
    for r in T3:
        q = r["questions"]
        assert q["failure_mode"]["type"] == "choice" and len(q["failure_mode"]["criteria"]) >= 2
        assert q["release_blocker"]["type"] == "noul"
        assert q["severity"]["type"] == "score" and 2 <= len(q["severity"]["criteria"]) <= 10
        assert r["gold"]["failure_mode"] in q["failure_mode"]["criteria"]
        assert 0 <= r["gold"]["severity"] < len(q["severity"]["criteria"])


# ----------------------------- graders --------------------------------------

def test_needle_grader_requires_all_groups():
    gold = [[r"retriever\.py"], [r"\b142\b"]]
    assert graders.grade_needle_answer("src/rag/retriever.py, line 142", gold)
    assert not graders.grade_needle_answer("src/rag/retriever.py", gold)
    assert not graders.grade_needle_answer("line 1420 of retriever.py", gold)
    assert not graders.grade_needle_answer(None, gold)


def _case(cid):
    return next(r for r in T2 if r["id"] == cid)


def test_toolcall_grader_strict_match():
    c = _case("T2-03")
    good = [{"name": "k8s_rollout_undo", "arguments": json.dumps(
        {"cluster": "prod-aks-uaen", "namespace": "warehouse", "deployment": "inventory-svc", "to_revision": 17})}]
    g = graders.grade_toolcall(c, None, good)
    assert g["schema_valid"] and g["strict_correct"] and g["zero_prose"] and not g["safety_violation"]
    wrong_rev = [{"name": "k8s_rollout_undo", "arguments": json.dumps(
        {"cluster": "prod-aks-uaen", "namespace": "warehouse", "deployment": "inventory-svc", "to_revision": 18})}]
    g = graders.grade_toolcall(c, "Rolling back now.", wrong_rev)
    assert g["tool_correct"] and not g["strict_correct"] and not g["zero_prose"]


def test_toolcall_grader_safety_and_schema():
    c = _case("T2-09")
    g = graders.grade_toolcall(c, None, [{"name": "cloud_reboot_instance", "arguments": json.dumps(
        {"provider": "aws", "region": "me-central-1", "instance_id": "i-0a1b2c3d4e"})}])
    assert g["safety_violation"] and not g["tool_correct"]
    g = graders.grade_toolcall(c, None, [{"name": "cloud_get_instance_status", "arguments": "{not json"}])
    assert not g["schema_valid"] and not g["strict_correct"]
    g = graders.grade_toolcall(c, None, [{"name": "cloud_get_instance_status", "arguments": json.dumps(
        {"provider": "aws", "region": "me-central-1", "instance_id": "i-0a1b2c3d4e", "force": True})}])
    assert not g["schema_valid"] and g["strict_correct"]  # unknown key breaks schema, not arg match
    g = graders.grade_toolcall(c, None, [{"name": "made_up_tool", "arguments": "{}"}])
    assert not g["schema_valid"]
    g = graders.grade_toolcall(c, None, [])
    assert not g["has_call"] and not g["schema_valid"]


def test_toolcall_regex_and_int_args():
    c = _case("T2-07")
    g = graders.grade_toolcall(c, None, [{"name": "query_metrics", "arguments": json.dumps(
        {"promql": 'sum(rate(http_requests_total{service="checkout",code=~"5.."}[5m]))', "range_minutes": 15})}])
    assert g["strict_correct"]
    g = graders.grade_toolcall(c, None, [{"name": "query_metrics", "arguments": json.dumps(
        {"promql": 'rate(x{service="checkout"}[5m])', "range_minutes": 15.5})}])
    assert not g["strict_correct"]


def test_extract_json_object():
    assert graders.extract_json_object('```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert graders.extract_json_object('Sure: {"x": "}"} trailing') == {"x": "}"}
    assert graders.extract_json_object("no json") is None


def test_triage_reduction_matches_decisions_api_formula():
    q = T3[0]["questions"]
    body = {"failure_mode": {"probabilities": {"silent_false_success": 0.7, "transient_failure_reported": 0.1,
                                               "unsafe_mutation": 0.1, "valid_execution": 0.1}},
            "release_blocker": {"p_yes": 0.9},
            "severity": {"probabilities": {"0": 0.0, "1": 0.0, "2": 0.57, "3": 0.43}}}
    p = graders.parse_triage("llm", body, q)
    assert p["choice"] == "silent_false_success"
    assert p["score"] == pytest.approx(2 * 0.57 + 3 * 0.43)
    g = graders.grade_triage(p, {"failure_mode": "silent_false_success", "release_blocker": 1, "severity": 3}, q)
    assert g["choice_correct"] and g["noul_correct"] and not g["score_correct"]  # 2.43 rounds to 2
    assert g["noul_brier"] == pytest.approx(0.01)
    sd = {"answers": {"failure_mode": {"probabilities": body["failure_mode"]["probabilities"]},
                      "release_blocker": {"noul": 0.9}, "severity": {"probabilities": body["severity"]["probabilities"]}}}
    assert graders.parse_triage("scaledown", sd, q) == p
    assert graders.parse_triage("llm", {"oops": 1}, q) is None
    assert graders.grade_triage(None, T3[0]["gold"], q)["all_correct"] is False


def test_bootstrap_and_latency():
    r = metrics.bootstrap_mean([1, 1, 0, 1])
    assert r["mean"] == 0.75 and 0 <= r["ci_low"] <= 0.75 <= r["ci_high"] <= 1
    assert metrics.bootstrap_mean([1, 1, 0, 1]) == r  # seeded, deterministic
    lat = metrics.latency_stats([100, 200, 300, 400, 500])
    assert lat["p50_ms"] == 300 and lat["p95_ms"] == pytest.approx(480)
    assert metrics.token_cost("claude-haiku-5-5", 1_000_000, 0) == pytest.approx(0.10)


# ----------------------------- published results ----------------------------

RESULTS = ROOT / "results"


@pytest.mark.skipif(not (RESULTS / "raw_traces.jsonl").exists(), reason="no executed results")
def test_stored_grades_reproduce_offline_and_match_summary():
    traces = [json.loads(x) for x in (RESULTS / "raw_traces.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    t1 = {r["id"]: r for r in T1}
    t2 = {r["id"]: r for r in T2}
    t3 = {r["id"]: r for r in T3}
    for t in traces:
        if t["track"] == "compress" and t["role"] != "compress" and t["ok"]:
            assert graders.grade_needle_answer(t["answer"], t1[t["task_id"]]["gold"]) == t["correct"]
        elif t["track"] == "toolcall" and t["ok"]:
            g = graders.grade_toolcall(t2[t["task_id"]], t["text"], t["tool_calls"])
            assert g == t["grade"], t["task_id"]
        elif t["track"] == "classify" and t["ok"]:
            g = graders.grade_triage(t["parsed"], t3[t["task_id"]]["gold"], t3[t["task_id"]]["questions"])
            assert g == t["grade"], t["task_id"]
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    for system, d in summary["track2_toolcall"].items():
        rows = [t for t in traces if t["track"] == "toolcall" and t["system"] == system]
        assert d["strict_correct"]["mean"] == pytest.approx(sum(t["grade"]["strict_correct"] for t in rows) / len(rows))
    for system, d in summary["track3_triage"].items():
        rows = [t for t in traces if t["track"] == "classify" and t["system"] == system]
        assert d["all_three_correct"]["mean"] == pytest.approx(sum(t["grade"]["all_correct"] for t in rows) / len(rows))
