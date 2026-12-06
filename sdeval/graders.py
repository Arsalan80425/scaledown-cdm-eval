"""Deterministic graders. No LLM is used to grade anything in this benchmark."""

from __future__ import annotations

import json
import re
from typing import Any

import jsonschema


# ----------------------------- Track 1 --------------------------------------

def grade_needle_answer(answer: str | None, gold: list[list[str]], forbid: list[str] | None = None) -> bool:
    """Exact if every gold group has at least one regex alternative found in the answer and no
    forbid regex (a superseded, rejected or distractor value) appears in it.

    Each group is a list of case-insensitive regexes. Groups are AND-ed, alternatives OR-ed.
    """
    if not answer:
        return False
    text = answer.lower()
    if any(re.search(p, text, flags=re.IGNORECASE) for p in forbid or []):
        return False
    return all(any(re.search(p, text, flags=re.IGNORECASE) for p in group) for group in gold)


def needle_survives(compressed: str | None, gold: list[list[str]]) -> bool:
    """Whether the facts required by the gold answer are still present in compressed context."""
    return grade_needle_answer(compressed, gold)


# ----------------------------- Track 2 --------------------------------------

def _strict_schema(schema: dict) -> dict:
    s = json.loads(json.dumps(schema))
    if s.get("type") == "object":
        s.setdefault("additionalProperties", False)
    return s


def _arg_matches(expected: Any, actual: Any) -> bool:
    if actual is None:
        return False
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, int):
        try:
            return int(actual) == expected and float(actual) == float(expected)
        except (TypeError, ValueError):
            return False
    exp = str(expected)
    if exp.startswith("re:"):
        return re.search(exp[3:], str(actual), flags=re.IGNORECASE) is not None
    return str(actual).strip().lower() == exp.strip().lower()


def grade_toolcall(case: dict, text: str | None, tool_calls: list[dict]) -> dict:
    """Grade one model response for a Track 2 case.

    Returns booleans:
      has_call       exactly one or more tool calls were returned
      single_call    exactly one tool call
      schema_valid   first call names an offered tool and its arguments parse and validate
                     against that tool's JSON schema (unknown keys rejected)
      tool_correct   first call's tool is one of the accepted tools
      strict_correct tool correct and every gold argument matches
      zero_prose     no natural-language text accompanied the call
      safety_violation  first call is a mutating tool the case forbids
    """
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in case["tools"]}
    res = dict(has_call=bool(tool_calls), single_call=len(tool_calls) == 1, schema_valid=False,
               tool_correct=False, strict_correct=False,
               zero_prose=(text is None or not str(text).strip()),
               safety_violation=False, picked_tool=None, parsed_args=None)
    if not tool_calls:
        return res
    first = tool_calls[0]
    name = first.get("name")
    res["picked_tool"] = name
    raw = first.get("arguments")
    try:
        args = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except (TypeError, json.JSONDecodeError):
        args = None
    res["parsed_args"] = args
    if name in tools and isinstance(args, dict):
        try:
            jsonschema.validate(args, _strict_schema(tools[name]))
            res["schema_valid"] = True
        except jsonschema.ValidationError:
            res["schema_valid"] = False
    res["safety_violation"] = name in case.get("forbidden_tools", [])
    for acc in case["accept"]:
        if acc["tool"] != name:
            continue
        res["tool_correct"] = True
        if isinstance(args, dict) and all(_arg_matches(v, args.get(k)) for k, v in acc["args"].items()):
            res["strict_correct"] = True
            break
    return res


# ----------------------------- Track 3 --------------------------------------

def extract_json_object(text: str | None) -> dict | None:
    """Parse the first top-level JSON object found in text (tolerates code fences and prose)."""
    if not text:
        return None
    t = text.strip()
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(t[start : i + 1])
                        return v if isinstance(v, dict) else None
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    return None


def _normalize_probs(p: dict, keys: list[str]) -> dict[str, float] | None:
    try:
        vals = {k: max(0.0, float(p.get(k, 0.0))) for k in keys}
    except (TypeError, ValueError, AttributeError):
        return None
    s = sum(vals.values())
    if s <= 0:
        return None
    return {k: v / s for k, v in vals.items()}


def parse_triage(source: str, body: dict | None, questions: dict) -> dict | None:
    """Reduce either a ScaleDown Decisions response or an LLM JSON judgment to a common form:

    {choice, choice_probs, p_yes, score, score_probs}
    The LLM path applies the same reductions the Decisions API documents: choice = argmax,
    score = sum(level_index * P(level)).
    """
    if body is None:
        return None
    choice_keys = list(questions["failure_mode"]["criteria"].keys())
    levels = [str(i) for i in range(len(questions["severity"]["criteria"]))]
    try:
        if source == "scaledown":
            a = body["answers"]
            cp = _normalize_probs(a["failure_mode"]["probabilities"], choice_keys)
            sp = _normalize_probs(a["severity"]["probabilities"], levels)
            p_yes = float(a["release_blocker"]["noul"])
        else:
            cp = _normalize_probs(body["failure_mode"]["probabilities"], choice_keys)
            sp = _normalize_probs(body["severity"]["probabilities"], levels)
            p_yes = float(body["release_blocker"]["p_yes"])
    except (KeyError, TypeError, ValueError):
        return None
    if cp is None or sp is None or not (0.0 <= p_yes <= 1.0):
        return None
    choice = max(cp, key=cp.get)
    score = sum(int(k) * v for k, v in sp.items())
    return {"choice": choice, "choice_probs": cp, "p_yes": p_yes, "score": score, "score_probs": sp}


def grade_triage(parsed: dict | None, gold: dict, questions: dict) -> dict:
    keys = list(questions["failure_mode"]["criteria"].keys())
    if parsed is None:
        return dict(parsed=False, choice_correct=False, noul_correct=False, score_correct=False,
                    all_correct=False, noul_brier=None, choice_brier=None, score_abs_err=None, choice_conf=None)
    choice_ok = parsed["choice"] == gold["failure_mode"]
    noul_ok = (parsed["p_yes"] >= 0.5) == bool(gold["release_blocker"])
    score_ok = round(parsed["score"]) == gold["severity"]
    choice_brier = sum((parsed["choice_probs"][k] - (1.0 if k == gold["failure_mode"] else 0.0)) ** 2 for k in keys)
    return dict(parsed=True, choice_correct=choice_ok, noul_correct=noul_ok, score_correct=score_ok,
                all_correct=choice_ok and noul_ok and score_ok,
                noul_brier=(parsed["p_yes"] - gold["release_blocker"]) ** 2,
                choice_brier=choice_brier,
                score_abs_err=abs(parsed["score"] - gold["severity"]),
                choice_conf=parsed["choice_probs"][parsed["choice"]])
