"""Thin HTTP clients for ScaleDown CDMs and the general-purpose LLM baselines.

Every request is timed client-side and every attempt (including failed ones and
retries) is recorded so that nothing is hidden from the raw traces.
API keys are read from a .env file and are never printed, logged, or returned.
"""

from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_ENV = os.environ.get("SDEVAL_ENV_FILE", ".env")

SCALEDOWN_CHAT = "https://api.scaledown.ai/v1/chat/completions"
SCALEDOWN_DECISIONS = "https://api.scaledown.ai/v1/scaledown"
SCALEDOWN_COMPRESS = "https://api.scaledown.ai/compress/raw/"
GEMINI_OPENAI = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def load_env(path: str | os.PathLike = DEFAULT_ENV) -> dict[str, str]:
    env: dict[str, str] = {}
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"env file not found: {p}")
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


class Http:
    def __init__(self, timeout: float = 180.0, max_attempts: int = 4):
        self.timeout = timeout
        self.max_attempts = max_attempts

    def post(self, url: str, headers: dict, payload: dict) -> dict:
        """POST with bounded retries. Returns a dict with body, final latency and the attempt log."""
        attempts: list[dict] = []
        data = json.dumps(payload).encode("utf-8")
        t_total = time.perf_counter()
        for i in range(self.max_attempts):
            req = urllib.request.Request(
                url, data=data, method="POST",
                headers={"Content-Type": "application/json", "User-Agent": "scaledown-cdm-eval/1.0", **headers},
            )
            t0 = time.perf_counter()
            status, body, err = None, None, None
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    status = resp.status
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                status = e.code
                err = e.read().decode("utf-8", errors="replace")[:400]
            except Exception as e:  # timeouts, connection resets
                err = f"{type(e).__name__}: {str(e)[:200]}"
            dt = (time.perf_counter() - t0) * 1000
            attempts.append({"attempt": i + 1, "status": status, "latency_ms": round(dt, 1), "error": err})
            if body is not None and status and 200 <= status < 300:
                return {"ok": True, "body": body, "latency_ms": dt, "attempts": attempts,
                        "total_ms": (time.perf_counter() - t_total) * 1000}
            retryable = status is None or status in RETRY_STATUS
            if not retryable or i == self.max_attempts - 1:
                break
            time.sleep(min(2 ** i * 2, 20))
        return {"ok": False, "body": None, "latency_ms": None, "attempts": attempts,
                "total_ms": (time.perf_counter() - t_total) * 1000}


class ScaleDown:
    def __init__(self, api_key: str, http: Http):
        self._h = {"x-api-key": api_key, "Authorization": f"Bearer {api_key}"}
        self.http = http

    def compress(self, context: str, prompt: str, rate: Any = "auto") -> dict:
        return self.http.post(SCALEDOWN_COMPRESS, self._h, {"context": context, "prompt": prompt, "scaledown": {"rate": rate}})

    def toolcall(self, messages: list[dict], tools: list[dict]) -> dict:
        """messages is an OpenAI-format conversation (system, user, assistant tool_calls, tool results)."""
        r = self.http.post(SCALEDOWN_CHAT, self._h, {"model": "toolcall", "messages": messages, "tools": tools})
        return _normalize_openai(r)

    def classify(self, state: str, questions: dict) -> dict:
        return self.http.post(SCALEDOWN_DECISIONS, self._h, {"model": "classify", "state": state, "questions": questions})


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI-format messages -> (system, Anthropic Messages). Tool results and any following user text
    are merged into one user turn, as the Messages API requires alternating roles."""
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    out: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for tc in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"],
                               "input": json.loads(tc["function"]["arguments"])})
            out.append({"role": "assistant", "content": blocks})
            continue
        block = ({"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                 if m["role"] == "tool" else {"type": "text", "text": m["content"]})
        if out and out[-1]["role"] == "user":
            out[-1]["content"].append(block)
        else:
            out.append({"role": "user", "content": [block]})
    return system, out


def to_responses(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI-format messages -> (instructions, Responses API input items)."""
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    items: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for tc in m.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": tc["id"], "name": tc["function"]["name"],
                              "arguments": tc["function"]["arguments"]})
        elif m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        else:
            items.append({"role": "user", "content": m["content"]})
    return system, items


def _normalize_openai(r: dict) -> dict:
    out = {**r, "text": None, "tool_calls": [], "input_tokens": None, "output_tokens": None}
    if not r["ok"]:
        return out
    b = r["body"]
    msg = (b.get("choices") or [{}])[0].get("message", {}) or {}
    out["text"] = msg.get("content")
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        out["tool_calls"].append({"name": fn.get("name"), "arguments": fn.get("arguments")})
    u = b.get("usage") or {}
    out["input_tokens"] = u.get("prompt_tokens")
    # Gemini bills thinking tokens as output; they appear in total_tokens but not completion_tokens.
    if u.get("total_tokens") is not None and u.get("prompt_tokens") is not None:
        out["output_tokens"] = u["total_tokens"] - u["prompt_tokens"]
    else:
        out["output_tokens"] = u.get("completion_tokens")
    return out


class LLM:
    """General-purpose baseline. provider is 'anthropic_azure', 'azure_openai_responses' or 'gemini_openai'."""

    def __init__(self, name: str, provider: str, env: dict, http: Http):
        self.name, self.provider, self.http = name, provider, http
        if provider == "anthropic_azure":
            self._url = env.get("AZURE_ANTHROPIC_MESSAGES_URI") or env["TARGET_URI_CLAUDE"]
            self._h = {"x-api-key": env["AZURE_API_KEY"], "anthropic-version": "2023-06-01"}
        elif provider == "azure_openai_responses":
            # Azure OpenAI Responses API. Chat completions on this deployment rejects function tools
            # unless reasoning is off, and reasoning cannot be turned off, so Responses is used.
            self._url = env.get("AZURE_OPENAI_RESPONSES_URI") or env["TARGET_URI_GPT_LUNA"]
            self._h = {"api-key": env["AZURE_API_KEY"]}
        elif provider == "gemini_openai":
            self._url = GEMINI_OPENAI
            self._h = {"Authorization": f"Bearer {env['GEMINI_API_KEY']}"}
        else:
            raise ValueError(provider)

    def chat(self, system: str | None = None, user: str | None = None, tools: list[dict] | None = None,
             json_mode: bool = False, max_tokens: int = 1024, messages: list[dict] | None = None) -> dict:
        """Single-turn (system, user) or a full OpenAI-format conversation via messages."""
        if messages is None:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.provider == "anthropic_azure":
            sys_text, msgs = to_anthropic(messages)
            payload: dict = {"model": self.name, "max_tokens": max_tokens, "system": sys_text, "messages": msgs}
            if tools:
                payload["tools"] = [{"name": t["function"]["name"], "description": t["function"]["description"],
                                     "input_schema": t["function"]["parameters"]} for t in tools]
                payload["tool_choice"] = {"type": "auto"}
            r = self.http.post(self._url, self._h, payload)
            out = {**r, "text": None, "tool_calls": [], "input_tokens": None, "output_tokens": None}
            if r["ok"]:
                b = r["body"]
                texts = [c.get("text", "") for c in b.get("content", []) if c.get("type") == "text"]
                out["text"] = "".join(texts) if texts else None
                for c in b.get("content", []):
                    if c.get("type") == "tool_use":
                        out["tool_calls"].append({"name": c.get("name"), "arguments": json.dumps(c.get("input"))})
                u = b.get("usage") or {}
                out["input_tokens"], out["output_tokens"] = u.get("input_tokens"), u.get("output_tokens")
            return out
        if self.provider == "azure_openai_responses":
            # reasoning effort "low" (the lowest level this deployment accepts) for every GPT call.
            instructions, items = to_responses(messages)
            payload = {"model": self.name, "instructions": instructions, "input": items,
                       "max_output_tokens": max(max_tokens, 1024), "reasoning": {"effort": "low"}}
            if tools:
                payload["tools"] = [{"type": "function", "name": t["function"]["name"],
                                     "description": t["function"]["description"],
                                     "parameters": t["function"]["parameters"]} for t in tools]
                payload["tool_choice"] = "auto"
            if json_mode:
                payload["text"] = {"format": {"type": "json_object"}}
            r = self.http.post(self._url, self._h, payload)
            out = {**r, "text": None, "tool_calls": [], "input_tokens": None, "output_tokens": None}
            if r["ok"]:
                b = r["body"]
                texts = []
                for o in b.get("output", []):
                    if o.get("type") == "function_call":
                        out["tool_calls"].append({"name": o.get("name"), "arguments": o.get("arguments")})
                    elif o.get("type") == "message":
                        texts += [c.get("text", "") for c in o.get("content") or [] if c.get("type") == "output_text"]
                out["text"] = "".join(texts) if texts else None
                u = b.get("usage") or {}
                # output_tokens includes reasoning tokens, which are billed as output.
                out["input_tokens"], out["output_tokens"] = u.get("input_tokens"), u.get("output_tokens")
            return out
        # Gemini via its OpenAI-compatible endpoint. Provider-default sampling and thinking; no max_tokens cap
        # because thinking tokens count against it and would truncate answers.
        payload = {"model": self.name, "messages": messages}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return _normalize_openai(self.http.post(self._url, self._h, payload))
