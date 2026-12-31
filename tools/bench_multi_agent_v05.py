#!/usr/bin/env python3
"""Multi-Agent Swarm HTTP/SSE Benchmark Harness for gfx11-engine v0.5.0.

Zero external pip dependencies (Python 3 stdlib asyncio HTTP/1.1 + SSE client).

Implements all 4 v0.5.0 agentic serving suites:
  - Suite M1 (Shared-Repo Coding Swarm): 12K shared system + <tools> + repo prefix
    + 512-tok unique per-agent task (T=1.0, top_p=0.95, top_k=20, presence_penalty=0.2).
  - Suite M2 (Structured Tool-Call JSON Swarm): response_format json_schema +
    <tool_call> emissions with built-in recursive JSON-Schema validator (100% assertion).
  - Suite M3 (Staggered Poisson Arrival ITL Stress Test): 16K prefill arrivals injected
    mid-decode to measure Sarathi-Serve decode ITL p50/p95/p99 (ms).
  - Suite M4 (Suite-H Backward-Compatible Throughput Sweep): direct apples-to-apples
    sweep against docs/BENCHMARKS.md Suite H (B = 1, 2, 4, 8, 16, 32).

Includes --self-test spinning up an in-process mock asyncio OpenAI SSE server on
127.0.0.1:0 (ephemeral port) exercising Suites M1, M2, M3, M4 and Prometheus /metrics.

Clean-room MIT/Apache-2.0 implementation.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import ssl
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Pure-Stdlib Quantiles & Prometheus Metrics Scraper
# ---------------------------------------------------------------------------


def percentile_linear(vals: Sequence[float], p: float) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    s = sorted(vals)
    if n == 1:
        return float(s[0])
    pos = (p / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo]) * (1.0 - frac) + float(s[hi]) * frac


def summarize_latencies_ms(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(vals),
        "mean_ms": math.fsum(vals) / len(vals),
        "p50_ms": percentile_linear(vals, 50.0),
        "p95_ms": percentile_linear(vals, 95.0),
        "p99_ms": percentile_linear(vals, 99.0),
        "max_ms": max(vals),
    }


_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+0-9.eE]+|NaN|[+-]?Inf)")


def parse_prometheus_text(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        key, val_s = m.group(1), m.group(2)
        try:
            out[key] = float(val_s)
        except ValueError:
            continue
    return out


def diff_metrics(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, float]:
    delta: Dict[str, float] = {}
    for k, v in after.items():
        if k in before:
            d = v - before[k]
            if d != 0.0:
                delta[k] = d
        else:
            delta[k] = v
    return delta


# ---------------------------------------------------------------------------
# Pure-Stdlib Recursive JSON-Schema Validator (Draft-07 / 2020-12 subset)
# ---------------------------------------------------------------------------


def validate_json_schema(instance: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    """Validate `instance` against JSON Schema `schema`. Returns list of error strings."""
    errors: List[str] = []

    if "const" in schema:
        if instance != schema["const"] or type(instance) is not type(schema["const"]):
            errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema:
        matched = any(instance == v and type(instance) is type(v) for v in schema["enum"])
        if not matched:
            errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if "anyOf" in schema:
        if not any(len(validate_json_schema(instance, sub, path)) == 0 for sub in schema["anyOf"]):
            errors.append(f"{path}: value did not match anyOf branches")

    if "oneOf" in schema:
        n_ok = sum(1 for sub in schema["oneOf"] if len(validate_json_schema(instance, sub, path)) == 0)
        if n_ok != 1:
            errors.append(f"{path}: expected exactly 1 oneOf branch match, got {n_ok}")

    if "allOf" in schema:
        for idx, sub in enumerate(schema["allOf"]):
            errors.extend(validate_json_schema(instance, sub, f"{path}.allOf[{idx}]"))

    if "type" in schema:
        expected = schema["type"]
        types = expected if isinstance(expected, list) else [expected]
        if not any(_matches_json_type(instance, t) for t in types):
            errors.append(f"{path}: expected type {expected!r}, got {type(instance).__name__}")
            return errors

    if isinstance(instance, dict):
        req = schema.get("required", [])
        for key in req:
            if key not in instance:
                errors.append(f"{path}: missing required property '{key}'")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for key, val in instance.items():
            if key in props:
                errors.extend(validate_json_schema(val, props[key], f"{path}.{key}"))
            else:
                if addl is False:
                    errors.append(f"{path}: unexpected additionalProperty '{key}'")
                elif isinstance(addl, dict):
                    errors.extend(validate_json_schema(val, addl, f"{path}.{key}"))
        if "minProperties" in schema and len(instance) < int(schema["minProperties"]):
            errors.append(f"{path}: fewer than {schema['minProperties']} properties")
        if "maxProperties" in schema and len(instance) > int(schema["maxProperties"]):
            errors.append(f"{path}: more than {schema['maxProperties']} properties")

    elif isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, elem in enumerate(instance):
                errors.extend(validate_json_schema(elem, item_schema, f"{path}[{idx}]"))

    elif isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            errors.append(f"{path}: string length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    elif isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: value {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: value {instance} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    return errors


def _matches_json_type(val: Any, jtype: str) -> bool:
    if jtype == "null":
        return val is None
    if jtype == "boolean":
        return isinstance(val, bool)
    if jtype == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if jtype == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if jtype == "string":
        return isinstance(val, str)
    if jtype == "array":
        return isinstance(val, list)
    if jtype == "object":
        return isinstance(val, dict)
    return False


# ---------------------------------------------------------------------------
# Pure-Stdlib Async HTTP/1.1 + SSE Client
# ---------------------------------------------------------------------------


@dataclass
class StreamResult:
    request_id: str
    role: str  # "decode" | "prefill_stress" | "warmup"
    status_code: int
    ok: bool
    error: Optional[str] = None
    t_start: float = 0.0
    t_first_token: Optional[float] = None
    t_end: float = 0.0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    itl_ms: List[float] = field(default_factory=list)
    content: str = ""
    reasoning_content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reused_tokens: int = 0
    chunk_events: int = 0
    server_timings: Dict[str, Any] = field(default_factory=dict)

    @property
    def per_slot_tok_s(self) -> float:
        toks = self.completion_tokens if self.completion_tokens > 0 else self.chunk_events
        if toks <= 0:
            return 0.0
        # v0.6.0-rc2 (Bug 3C): When OutParser buffers a <tool_call> block until closing tag / [DONE],
        # chunk_events << completion_tokens and (toks - 1) / (t_end - t_first_token) inflates tok/s
        # by dividing all tokens by final flush latency. Use server-reported decode_ms (or total wall)
        # whenever SSE emission was buffered.
        buffered = self.chunk_events <= 1 or (toks >= 8 and self.chunk_events * 4 < toks)
        if buffered:
            dec_ms = self.server_timings.get("decode_ms")
            if isinstance(dec_ms, (int, float)) and dec_ms > 0.0:
                return toks / (float(dec_ms) / 1000.0)
            elapsed = self.t_end - self.t_start
            return toks / elapsed if elapsed > 0.0 else 0.0
        if self.t_first_token is not None and self.t_end > self.t_first_token and toks > 1:
            return (toks - 1) / (self.t_end - self.t_first_token)
        elapsed = self.t_end - self.t_start
        return toks / elapsed if elapsed > 0.0 else 0.0


def _parse_url(url: str) -> Tuple[str, str, int, str]:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    return scheme, host, port, base_path


async def _read_http_headers(
    reader: asyncio.StreamReader,
) -> Tuple[int, Dict[str, str]]:
    status_line = await reader.readline()
    if not status_line:
        raise EOFError("Empty HTTP response")
    parts = status_line.decode("latin-1").strip().split(" ", 2)
    if len(parts) < 2:
        raise ValueError(f"Malformed HTTP status line: {status_line!r}")
    status_code = int(parts[1])
    headers: Dict[str, str] = {}
    while True:
        line = await reader.readline()
        if not line or line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("latin-1").strip()
        if ":" in decoded:
            k, v = decoded.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers


async def _iter_http_body_lines(
    reader: asyncio.StreamReader, headers: Dict[str, str]
) -> Any:
    """Async generator yielding decoded UTF-8 lines from chunked or identity HTTP bodies."""
    is_chunked = "chunked" in headers.get("transfer-encoding", "").lower()
    if not is_chunked:
        cl = headers.get("content-length")
        if cl is not None:
            rem = int(cl)
            buf = bytearray()
            while rem > 0:
                chunk = await reader.read(min(65536, rem))
                if not chunk:
                    break
                rem -= len(chunk)
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(buf[: nl + 1])
                    del buf[: nl + 1]
                    yield line.decode("utf-8", errors="replace")
            if buf:
                yield bytes(buf).decode("utf-8", errors="replace")
        else:
            while True:
                line = await reader.readline()
                if not line:
                    break
                yield line.decode("utf-8", errors="replace")
        return

    buf = bytearray()
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        size_str = size_line.decode("latin-1").strip().split(";", 1)[0]
        if not size_str:
            continue
        chunk_size = int(size_str, 16)
        if chunk_size == 0:
            # Consume trailing CRLF/headers
            while True:
                tr = await reader.readline()
                if not tr or tr in (b"\r\n", b"\n"):
                    break
            break
        data = await reader.readexactly(chunk_size)
        # Consume chunk-terminating CRLF
        await reader.readline()
        buf.extend(data)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(buf[: nl + 1])
            del buf[: nl + 1]
            yield line.decode("utf-8", errors="replace")
    if buf:
        yield bytes(buf).decode("utf-8", errors="replace")


async def http_get_text(url: str, path: str, timeout_s: float = 15.0) -> Tuple[int, str]:
    scheme, host, port, base_path = _parse_url(url)
    full_path = f"{base_path}{path}"
    ssl_ctx = ssl.create_default_context() if scheme == "https" else None
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ssl_ctx), timeout=timeout_s
    )
    try:
        req = (
            f"GET {full_path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Accept: */*\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(req)
        await writer.drain()
        status, headers = await asyncio.wait_for(_read_http_headers(reader), timeout=timeout_s)
        lines: List[str] = []
        async for line in _iter_http_body_lines(reader, headers):
            lines.append(line)
        return status, "".join(lines)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def stream_chat_completion(
    url: str,
    payload: Dict[str, Any],
    request_id: str,
    role: str = "decode",
    timeout_s: float = 300.0,
) -> StreamResult:
    scheme, host, port, base_path = _parse_url(url)
    full_path = f"{base_path}/v1/chat/completions"
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ssl_ctx = ssl.create_default_context() if scheme == "https" else None

    res = StreamResult(request_id=request_id, role=role, status_code=0, ok=False)
    res.t_start = time.perf_counter()

    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx), timeout=timeout_s
        )
    except Exception as exc:
        res.t_end = time.perf_counter()
        res.total_ms = (res.t_end - res.t_start) * 1000.0
        res.error = f"connect failed: {exc}"
        return res

    try:
        req_hdr = (
            f"POST {full_path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Accept: text/event-stream\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(req_hdr)
        writer.write(body)
        await writer.drain()

        status, headers = await asyncio.wait_for(_read_http_headers(reader), timeout=timeout_s)
        res.status_code = status
        if status != 200:
            err_lines = []
            async for ln in _iter_http_body_lines(reader, headers):
                err_lines.append(ln)
            res.t_end = time.perf_counter()
            res.total_ms = (res.t_end - res.t_start) * 1000.0
            res.error = f"HTTP {status}: {''.join(err_lines)[:240]}"
            return res

        t_prev: Optional[float] = None
        content_parts: List[str] = []
        reason_parts: List[str] = []
        tc_accum: Dict[int, Dict[str, Any]] = {}

        async for raw_line in _iter_http_body_lines(reader, headers):
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now = time.perf_counter()
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if "error" in evt:
                res.error = str(evt["error"])
                break

            usage = evt.get("usage")
            if isinstance(usage, dict):
                if "prompt_tokens" in usage:
                    res.prompt_tokens = int(usage["prompt_tokens"])
                if "completion_tokens" in usage:
                    res.completion_tokens = int(usage["completion_tokens"])
                if "prompt_tokens_cached" in usage:
                    res.reused_tokens = int(usage["prompt_tokens_cached"])
                elif isinstance(usage.get("prompt_tokens_details"), dict):
                    ct = usage["prompt_tokens_details"].get("cached_tokens")
                    if ct is not None:
                        res.reused_tokens = int(ct)

            timings = evt.get("timings")
            if isinstance(timings, dict):
                res.server_timings = timings
                if "reused" in timings and res.reused_tokens == 0:
                    res.reused_tokens = int(timings["reused"])

            choices = evt.get("choices")
            emitted = False
            if isinstance(choices, list) and choices:
                delta = choices[0].get("delta") or {}
                c_txt = delta.get("content")
                if c_txt:
                    content_parts.append(c_txt)
                    emitted = True
                r_txt = delta.get("reasoning_content")
                if r_txt:
                    reason_parts.append(r_txt)
                    emitted = True
                tcs = delta.get("tool_calls")
                if isinstance(tcs, list) and tcs:
                    emitted = True
                    for tc in tcs:
                        idx = int(tc.get("index", 0))
                        slot = tc_accum.setdefault(
                            idx,
                            {
                                "id": tc.get("id", f"call_{idx}"),
                                "type": tc.get("type", "function"),
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]

            if emitted:
                res.chunk_events += 1
                if res.t_first_token is None:
                    res.t_first_token = now
                    res.ttft_ms = (now - res.t_start) * 1000.0
                elif t_prev is not None:
                    res.itl_ms.append((now - t_prev) * 1000.0)
                t_prev = now

        res.t_end = time.perf_counter()
        res.total_ms = (res.t_end - res.t_start) * 1000.0
        res.content = "".join(content_parts)
        res.reasoning_content = "".join(reason_parts)
        res.tool_calls = [tc_accum[k] for k in sorted(tc_accum.keys())]
        if res.completion_tokens == 0:
            res.completion_tokens = res.chunk_events
        res.ok = res.error is None
        return res
    except Exception as exc:
        res.t_end = time.perf_counter()
        res.total_ms = (res.t_end - res.t_start) * 1000.0
        res.error = f"stream error: {exc}"
        return res
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Deterministic Synthetic Corpus & Schema Generators for Suites M1–M4
# ---------------------------------------------------------------------------


def _build_token_sized_code_corpus(target_tokens: int, seed: int = 101) -> str:
    """Generate deterministic realistic repo code (~4 chars / token) of `target_tokens`."""
    rng = random.Random(seed)
    target_chars = max(128, target_tokens * 4)
    chunks: List[str] = [
        "You are an expert systems engineer working inside the gfx11-engine repository.\n"
        "Repository snapshot follows:\n"
    ]
    total = len(chunks[0])
    mod_idx = 0
    while total < target_chars:
        fn_name = f"schedule_slot_batch_{mod_idx:04d}"
        reg_a = rng.randint(16, 128)
        reg_b = rng.randint(2, 32)
        block = (
            f"// file: src/serve/module_{mod_idx:04d}.hpp\n"
            f"inline int {fn_name}(int n_slots, int page_tok, int tau_budget) {{\n"
            f"    int acc = 0;\n"
            f"    for (int s = 0; s < n_slots; ++s) {{\n"
            f"        const int pages = (page_tok + {reg_a} + s * {reg_b}) / 64;\n"
            f"        acc += (pages <= tau_budget) ? pages : tau_budget;\n"
            f"    }}\n"
            f"    return acc;\n"
            f"}}\n\n"
        )
        chunks.append(block)
        total += len(block)
        mod_idx += 1
    return "".join(chunks)[:target_chars]


M1_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a targeted unified diff patch to a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "summary": {"type": "string"},
                    "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                },
                "required": ["path", "summary", "risk_level"],
                "additionalProperties": False,
            },
        },
    },
]

M2_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string", "minLength": 1},
        "priority": {"type": "integer", "minimum": 1, "maximum": 5},
        "status": {"type": "string", "enum": ["planned", "ready", "blocked"]},
        "estimated_speedup": {"type": "number", "minimum": 0.5, "maximum": 100.0},
        "zero_spill_verified": {"type": "boolean"},
        "edits": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string", "minLength": 1},
                    "line_start": {"type": "integer", "minimum": 1},
                    "action": {"type": "string", "enum": ["add", "modify", "remove"]},
                },
                "required": ["file", "line_start", "action"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["task_id", "priority", "status", "estimated_speedup", "zero_spill_verified", "edits"],
    "additionalProperties": False,
}

M2_TOOL_CALL_ARG_SCHEMA: Dict[str, Any] = M1_TOOLS[1]["function"]["parameters"]
M1_TOOL_SCHEMAS_BY_NAME: Dict[str, Dict[str, Any]] = {
    t["function"]["name"]: t["function"]["parameters"] for t in M1_TOOLS
}


async def _scrape_metrics_and_health(url: str) -> Tuple[Dict[str, float], Dict[str, Any]]:
    metrics: Dict[str, float] = {}
    health: Dict[str, Any] = {}
    try:
        st, txt = await http_get_text(url, "/metrics", timeout_s=5.0)
        if st == 200:
            metrics = parse_prometheus_text(txt)
    except Exception:
        pass
    try:
        st, txt = await http_get_text(url, "/health", timeout_s=5.0)
        if st == 200:
            health = json.loads(txt)
    except Exception:
        pass
    return metrics, health


async def _discover_model(url: str, requested: Optional[str]) -> str:
    if requested:
        return requested
    try:
        st, txt = await http_get_text(url, "/v1/models", timeout_s=5.0)
        if st == 200:
            obj = json.loads(txt)
            data = obj.get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                return str(data[0]["id"])
    except Exception:
        pass
    return "gfx11-engine"


def _aggregate_results(
    results: Sequence[StreamResult], wall_s: float, role_filter: Optional[str] = None
) -> Dict[str, Any]:
    subset = [r for r in results if role_filter is None or r.role == role_filter]
    ok_res = [r for r in subset if r.ok]
    ttfts = [r.ttft_ms for r in ok_res if r.t_first_token is not None]
    all_itls = [x for r in ok_res for x in r.itl_ms]
    per_slot = [r.per_slot_tok_s for r in ok_res if r.per_slot_tok_s > 0.0]
    total_comp = sum(r.completion_tokens for r in ok_res)
    total_prompt = sum(r.prompt_tokens for r in ok_res)
    total_reused = sum(r.reused_tokens for r in ok_res)
    reused_vals = [r.reused_tokens for r in ok_res]
    agg_tok_s = (total_comp / wall_s) if wall_s > 0.0 else 0.0
    return {
        "n_requests": len(subset),
        "n_ok": len(ok_res),
        "n_failed": len(subset) - len(ok_res),
        "wall_s": wall_s,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "agg_tok_s": agg_tok_s,
        "per_slot_tok_s_mean": (math.fsum(per_slot) / len(per_slot)) if per_slot else 0.0,
        "per_slot_tok_s_p50": percentile_linear(per_slot, 50.0),
        "ttft": summarize_latencies_ms(ttfts),
        "itl": summarize_latencies_ms(all_itls),
        "prefix_reuse": {
            "total_reused_tokens": total_reused,
            "mean_reused_tokens": (math.fsum(reused_vals) / len(reused_vals)) if reused_vals else 0.0,
            "min_reused_tokens": min(reused_vals) if reused_vals else 0,
            "max_reused_tokens": max(reused_vals) if reused_vals else 0,
            "cache_hit_pct": (100.0 * total_reused / total_prompt) if total_prompt > 0 else 0.0,
        },
        "errors": [r.error for r in subset if not r.ok][:5],
    }


# ---------------------------------------------------------------------------
# Suite Runners (M1, M2, M3, M4)
# ---------------------------------------------------------------------------


async def run_suite_m1(
    url: str,
    model: str,
    concurrencies: Sequence[int],
    max_tokens: int,
    prefix_tokens: int,
    tail_tokens: int,
    seed: int,
    warmup_prefix: bool,
    timeout_s: float,
) -> Dict[str, Any]:
    """Suite M1: Shared-Repo Coding Swarm (12K shared prefix + 512 unique tail)."""
    shared_sys = _build_token_sized_code_corpus(prefix_tokens, seed=seed)
    runs: List[Dict[str, Any]] = []

    warmup_info: Optional[Dict[str, Any]] = None
    if warmup_prefix:
        warm_tail = _build_token_sized_code_corpus(tail_tokens, seed=seed + 999)
        warm_payload = {
            "model": model,
            "stream": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.2,
            "seed": seed,
            "max_tokens": min(16, max_tokens),
            "tools": M1_TOOLS,
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"Warmup inspection task:\n{warm_tail}"},
            ],
        }
        wres = await stream_chat_completion(url, warm_payload, "m1_warmup", role="warmup", timeout_s=timeout_s)
        warmup_info = {
            "ok": wres.ok,
            "cold_ttft_ms": wres.ttft_ms,
            "prompt_tokens": wres.prompt_tokens,
            "reused_tokens": wres.reused_tokens,
        }

    for c in concurrencies:
        m_before, _ = await _scrape_metrics_and_health(url)
        tasks = []
        t0 = time.perf_counter()
        for i in range(c):
            unique_tail = _build_token_sized_code_corpus(tail_tokens, seed=seed + c * 100 + i)
            payload = {
                "model": model,
                "stream": True,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.2,
                "seed": seed + i,
                "max_tokens": max_tokens,
                "tools": M1_TOOLS,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {
                        "role": "user",
                        "content": f"Agent {i} task (concurrency={c}): audit and patch this module:\n{unique_tail}",
                    },
                ],
            }
            tasks.append(stream_chat_completion(url, payload, f"m1_c{c}_a{i}", role="decode", timeout_s=timeout_s))
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0
        m_after, health = await _scrape_metrics_and_health(url)
        summary = _aggregate_results(results, wall_s)
        summary["concurrency"] = c
        summary["metrics_delta"] = diff_metrics(m_before, m_after)
        summary["health_snapshot"] = health.get("prefix_cache") or {}
        runs.append(summary)

    return {
        "suite": "M1",
        "name": "Shared-Repo Coding Swarm",
        "config": {
            "prefix_tokens": prefix_tokens,
            "tail_tokens": tail_tokens,
            "max_tokens": max_tokens,
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.2},
        },
        "warmup": warmup_info,
        "runs": runs,
    }


def _extract_tool_call_blocks(text: str) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL):
        try:
            blocks.append(json.loads(m.group(1)))
        except json.JSONDecodeError:
            blocks.append({"_parse_error": m.group(1)[:120]})
    return blocks


async def run_suite_m2(
    url: str,
    model: str,
    concurrencies: Sequence[int],
    max_tokens: int,
    seed: int,
    timeout_s: float,
) -> Dict[str, Any]:
    """Suite M2: Structured Tool-Call JSON Swarm with 100% recursive schema validation."""
    runs: List[Dict[str, Any]] = []
    for c in concurrencies:
        m_before, _ = await _scrape_metrics_and_health(url)
        tasks = []
        t0 = time.perf_counter()
        m2_max_tok = max(max_tokens, 512)
        for i in range(c):
            mode = "tool_call" if (i % 2 == 1) else "json_schema"
            if mode == "json_schema":
                payload: Dict[str, Any] = {
                    "model": model,
                    "stream": True,
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "top_k": 20,
                    "presence_penalty": 0.1,
                    "seed": seed + i,
                    "max_tokens": m2_max_tok,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "agent_patch_plan",
                            "strict": True,
                            "schema": M2_JSON_SCHEMA,
                        },
                    },
                    "messages": [
                        {
                            "role": "system",
                            "content": "Respond strictly with a JSON object matching the provided schema.",
                        },
                        {
                            "role": "user",
                            "content": f"Produce a structured patch plan for task_id='v050_task_{c}_{i}'.",
                        },
                    ],
                }
            else:
                payload = {
                    "model": model,
                    "stream": True,
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "top_k": 20,
                    "seed": seed + i,
                    "max_tokens": max_tokens,
                    "tools": M1_TOOLS,
                    "tool_choice": "required",
                    "messages": [
                        {
                            "role": "system",
                            "content": "Invoke the apply_patch tool with valid JSON arguments.",
                        },
                        {
                            "role": "user",
                            "content": f"Patch src/serve/slot_{i}.hpp for task {c}_{i} with low risk.",
                        },
                    ],
                }
            tasks.append(stream_chat_completion(url, payload, f"m2_c{c}_a{i}_{mode}", role=mode, timeout_s=timeout_s))

        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0
        m_after, _ = await _scrape_metrics_and_health(url)

        n_valid = 0
        violations: List[Dict[str, Any]] = []
        for r in results:
            if not r.ok:
                violations.append({"request_id": r.request_id, "errors": [r.error or "request failed"]})
                continue
            if r.role == "json_schema":
                try:
                    parsed = json.loads(r.content.strip())
                    errs = validate_json_schema(parsed, M2_JSON_SCHEMA)
                except Exception as exc:
                    errs = [f"invalid JSON: {exc}"]
                if not errs:
                    n_valid += 1
                else:
                    violations.append({
                        "request_id": r.request_id,
                        "finish_reason": r.finish_reason,
                        "completion_tokens": r.completion_tokens,
                        "errors": errs,
                    })
            else:
                # Validate structured tool_calls (OpenAI delta.tool_calls OR inline <tool_call> tags)
                errs = []
                if r.tool_calls:
                    for tc in r.tool_calls:
                        fn = tc.get("function") or {}
                        fn_name = str(fn.get("name", ""))
                        schema = M1_TOOL_SCHEMAS_BY_NAME.get(fn_name)
                        if schema is None:
                            errs.append(f"unknown tool_call name: {fn_name!r}")
                            continue
                        arg_s = fn.get("arguments", "")
                        try:
                            arg_obj = json.loads(arg_s) if isinstance(arg_s, str) else arg_s
                            errs.extend(validate_json_schema(arg_obj, schema))
                        except Exception as exc:
                            errs.append(f"tool_call arguments invalid JSON: {exc}")
                else:
                    blocks = _extract_tool_call_blocks(r.content)
                    if not blocks:
                        errs.append("no tool_calls delta or <tool_call> block emitted")
                    for b in blocks:
                        if "_parse_error" in b:
                            errs.append(f"malformed <tool_call> JSON: {b['_parse_error']}")
                        else:
                            fn_name = str(b.get("name", ""))
                            schema = M1_TOOL_SCHEMAS_BY_NAME.get(fn_name)
                            if schema is None:
                                errs.append(f"unknown <tool_call> name: {fn_name!r}")
                            else:
                                args_obj = b.get("arguments", b)
                                errs.extend(validate_json_schema(args_obj, schema))
                if not errs:
                    n_valid += 1
                else:
                    violations.append({
                        "request_id": r.request_id,
                        "finish_reason": r.finish_reason,
                        "completion_tokens": r.completion_tokens,
                        "errors": errs,
                    })

        summary = _aggregate_results(results, wall_s)
        summary["concurrency"] = c
        summary["schema_validation"] = {
            "valid": n_valid,
            "total": len(results),
            "validity_pct": (100.0 * n_valid / len(results)) if results else 0.0,
            "pass_100pct": n_valid == len(results) and len(results) > 0,
            "violations": violations[:10],
        }
        summary["metrics_delta"] = diff_metrics(m_before, m_after)
        runs.append(summary)

    return {
        "suite": "M2",
        "name": "Structured Tool-Call JSON Swarm",
        "config": {"max_tokens": max_tokens},
        "runs": runs,
    }


async def run_suite_m3(
    url: str,
    model: str,
    concurrencies: Sequence[int],
    max_tokens: int,
    prefill_tokens: int,
    arrival_rate_hz: float,
    n_prefill_arrivals: int,
    seed: int,
    timeout_s: float,
) -> Dict[str, Any]:
    """Suite M3: Staggered Poisson 16K prefill arrivals injected mid-decode (Sarathi ITL stress)."""
    runs: List[Dict[str, Any]] = []
    rng = random.Random(seed + 303)

    for c in concurrencies:
        m_before, _ = await _scrape_metrics_and_health(url)
        t0 = time.perf_counter()

        async def _decode_worker(idx: int) -> StreamResult:
            prompt = _build_token_sized_code_corpus(512, seed=seed + c * 50 + idx)
            payload = {
                "model": model,
                "stream": True,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.2,
                "seed": seed + idx,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": "Provide a thorough line-by-line systems analysis."},
                    {"role": "user", "content": f"Decode stream {idx}:\n{prompt}"},
                ],
            }
            return await stream_chat_completion(url, payload, f"m3_c{c}_dec{idx}", role="decode", timeout_s=timeout_s)

        async def _poisson_prefill_worker(idx: int, delay_s: float) -> StreamResult:
            await asyncio.sleep(delay_s)
            long_prompt = _build_token_sized_code_corpus(prefill_tokens, seed=seed + 7000 + c * 10 + idx)
            payload = {
                "model": model,
                "stream": True,
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 20,
                "seed": seed + 500 + idx,
                "max_tokens": min(32, max_tokens),
                "messages": [
                    {"role": "system", "content": "Summarize this long repository dump concisely."},
                    {"role": "user", "content": long_prompt},
                ],
            }
            return await stream_chat_completion(
                url, payload, f"m3_c{c}_pf{idx}", role="prefill_stress", timeout_s=timeout_s
            )

        dec_tasks = [asyncio.create_task(_decode_worker(i)) for i in range(c)]
        pf_tasks = []
        acc_delay = 0.0
        lam = max(0.05, arrival_rate_hz)
        for j in range(n_prefill_arrivals):
            acc_delay += rng.expovariate(lam)
            pf_tasks.append(asyncio.create_task(_poisson_prefill_worker(j, acc_delay)))

        all_res = await asyncio.gather(*(dec_tasks + pf_tasks))
        wall_s = time.perf_counter() - t0
        m_after, _ = await _scrape_metrics_and_health(url)

        summary = _aggregate_results(all_res, wall_s)
        summary["concurrency"] = c
        summary["decode_slice"] = _aggregate_results(all_res, wall_s, role_filter="decode")
        summary["prefill_slice"] = _aggregate_results(all_res, wall_s, role_filter="prefill_stress")
        summary["metrics_delta"] = diff_metrics(m_before, m_after)
        runs.append(summary)

    return {
        "suite": "M3",
        "name": "Staggered Poisson Arrival ITL Stress Test",
        "config": {
            "prefill_tokens": prefill_tokens,
            "arrival_rate_hz": arrival_rate_hz,
            "n_prefill_arrivals": n_prefill_arrivals,
            "max_tokens": max_tokens,
        },
        "runs": runs,
    }


async def run_suite_m4(
    url: str,
    model: str,
    concurrencies: Sequence[int],
    max_tokens: int,
    seed: int,
    timeout_s: float,
) -> Dict[str, Any]:
    """Suite M4: Suite-H backward-compatible diverse-prompt throughput sweep (B=1..32)."""
    runs: List[Dict[str, Any]] = []
    b1_agg: Optional[float] = None

    for b in concurrencies:
        m_before, _ = await _scrape_metrics_and_health(url)
        t0 = time.perf_counter()
        tasks = []
        for s in range(b):
            diverse_prompt = _build_token_sized_code_corpus(512 + (s % 4) * 128, seed=seed + 900 + b * 31 + s)
            payload = {
                "model": model,
                "stream": True,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "seed": seed + s,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": "You are a helpful systems engineering assistant."},
                    {"role": "user", "content": f"Slot {s} diverse task:\n{diverse_prompt}"},
                ],
            }
            tasks.append(stream_chat_completion(url, payload, f"m4_b{b}_s{s}", role="decode", timeout_s=timeout_s))
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0
        m_after, _ = await _scrape_metrics_and_health(url)

        summary = _aggregate_results(results, wall_s)
        summary["concurrency"] = b
        if b == 1 or b1_agg is None:
            b1_agg = summary["agg_tok_s"] if summary["agg_tok_s"] > 0 else 1.0
        summary["scaling_vs_b1"] = summary["agg_tok_s"] / b1_agg if b1_agg else 0.0
        summary["metrics_delta"] = diff_metrics(m_before, m_after)
        runs.append(summary)

    return {
        "suite": "M4",
        "name": "Suite-H Backward-Compatible Throughput Sweep",
        "config": {
            "max_tokens": max_tokens,
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
        },
        "runs": runs,
    }


def format_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        f"## `bench_multi_agent_v05` Report (`{report['url']}`, model=`{report['model']}`)",
        "",
    ]
    for suite_key, sdata in report["suites"].items():
        lines.append(f"### Suite {suite_key} — {sdata['name']}")
        lines.append("")
        if suite_key == "M2":
            lines.append(
                "| Concurrency | OK/Tot | Agg tok/s | Per-Slot tok/s | TTFT p50/p99 (ms) | ITL p50/p95/p99 (ms) | Schema Valid |"
            )
            lines.append("|---:|---:|---:|---:|---|---|---|")
            for r in sdata["runs"]:
                sv = r["schema_validation"]
                lines.append(
                    f"| `{r['concurrency']}` | {r['n_ok']}/{r['n_requests']} | `{r['agg_tok_s']:.1f}` | "
                    f"`{r['per_slot_tok_s_mean']:.1f}` | `{r['ttft']['p50_ms']:.1f}` / `{r['ttft']['p99_ms']:.1f}` | "
                    f"`{r['itl']['p50_ms']:.2f}` / `{r['itl']['p95_ms']:.2f}` / `{r['itl']['p99_ms']:.2f}` | "
                    f"**{sv['valid']}/{sv['total']} ({sv['validity_pct']:.1f}%)** |"
                )
        elif suite_key == "M3":
            lines.append(
                "| Decode C | OK/Tot | Mixed Agg tok/s | Decode ITL p50/p95/p99 (ms) | Prefill TTFT p50/p99 (ms) |"
            )
            lines.append("|---:|---:|---:|---|---|")
            for r in sdata["runs"]:
                ds = r["decode_slice"]
                ps = r["prefill_slice"]
                lines.append(
                    f"| `{r['concurrency']}` | {r['n_ok']}/{r['n_requests']} | `{r['agg_tok_s']:.1f}` | "
                    f"`{ds['itl']['p50_ms']:.2f}` / `{ds['itl']['p95_ms']:.2f}` / `{ds['itl']['p99_ms']:.2f}` | "
                    f"`{ps['ttft']['p50_ms']:.1f}` / `{ps['ttft']['p99_ms']:.1f}` |"
                )
        elif suite_key == "M4":
            lines.append(
                "| `B` | OK/Tot | Agg tok/s | Scaling vs `B=1` | Per-Slot tok/s | TTFT p50 (ms) | ITL p99 (ms) |"
            )
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for r in sdata["runs"]:
                lines.append(
                    f"| `{r['concurrency']}` | {r['n_ok']}/{r['n_requests']} | `{r['agg_tok_s']:.1f}` | "
                    f"`{r['scaling_vs_b1']:.2f}x` | `{r['per_slot_tok_s_mean']:.1f}` | "
                    f"`{r['ttft']['p50_ms']:.1f}` | `{r['itl']['p99_ms']:.2f}` |"
                )
        else:
            lines.append(
                "| Concurrency | OK/Tot | Agg tok/s | Per-Slot tok/s | TTFT p50/p99 (ms) | ITL p50/p95/p99 (ms) | Reused Prefix Tok (Hit%) |"
            )
            lines.append("|---:|---:|---:|---:|---|---|---|")
            for r in sdata["runs"]:
                pr = r["prefix_reuse"]
                lines.append(
                    f"| `{r['concurrency']}` | {r['n_ok']}/{r['n_requests']} | `{r['agg_tok_s']:.1f}` | "
                    f"`{r['per_slot_tok_s_mean']:.1f}` | `{r['ttft']['p50_ms']:.1f}` / `{r['ttft']['p99_ms']:.1f}` | "
                    f"`{r['itl']['p50_ms']:.2f}` / `{r['itl']['p95_ms']:.2f}` / `{r['itl']['p99_ms']:.2f}` | "
                    f"`{pr['mean_reused_tokens']:.0f}` ({pr['cache_hit_pct']:.1f}%) |"
                )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# In-Process Mock Asyncio OpenAI SSE Server for --self-test
# ---------------------------------------------------------------------------


class _MockOpenAIServer:
    def __init__(self) -> None:
        self.prefix_cache: Dict[str, int] = {}
        self.hits_total = 0
        self.tokens_saved_total = 0
        self.cow_pages_shared = 0
        self.gdn_restores_vram = 0
        self.requests_total = 0
        self.server: Optional[asyncio.base_events.Server] = None
        self.port: int = 0

    async def start(self) -> str:
        self.server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self.server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return f"http://127.0.0.1:{self.port}"

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        hdr = (
            f"HTTP/1.1 {status} OK\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr)
        writer.write(body)
        await writer.drain()

    async def _send_text(self, writer: asyncio.StreamWriter, status: int, text: str) -> None:
        body = text.encode("utf-8")
        hdr = (
            f"HTTP/1.1 {status} OK\r\n"
            f"Content-Type: text/plain; version=0.0.4\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr)
        writer.write(body)
        await writer.drain()

    async def _write_chunk(self, writer: asyncio.StreamWriter, data: bytes) -> None:
        writer.write(f"{len(data):x}\r\n".encode("ascii"))
        writer.write(data)
        writer.write(b"\r\n")
        await writer.drain()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("latin-1").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]
            headers: Dict[str, str] = {}
            while True:
                ln = await reader.readline()
                if not ln or ln in (b"\r\n", b"\n"):
                    break
                dec = ln.decode("latin-1").strip()
                if ":" in dec:
                    k, v = dec.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            cl = int(headers.get("content-length", "0"))
            body = await reader.readexactly(cl) if cl > 0 else b""

            if method == "GET" and path == "/v1/models":
                await self._send_json(
                    writer,
                    200,
                    {"object": "list", "data": [{"id": "mock-gfx11-v050", "object": "model"}]},
                )
            elif method == "GET" and path == "/health":
                await self._send_json(
                    writer,
                    200,
                    {
                        "status": "ok",
                        "kv_mode": "nvfp4",
                        "max_batch": 32,
                        "prefix_cache": {"hits": self.hits_total, "reused": self.tokens_saved_total},
                    },
                )
            elif method == "GET" and path == "/metrics":
                prom = (
                    "# TYPE gx_prefix_cache_hits_total counter\n"
                    f"gx_prefix_cache_hits_total {self.hits_total}\n"
                    "# TYPE gx_prefix_tokens_saved_total counter\n"
                    f"gx_prefix_tokens_saved_total {self.tokens_saved_total}\n"
                    "# TYPE gx_cow_pages_shared gauge\n"
                    f"gx_cow_pages_shared {self.cow_pages_shared}\n"
                    "# TYPE gx_gdn_tier_restores_total counter\n"
                    f'gx_gdn_tier_restores_total{{tier="vram"}} {self.gdn_restores_vram}\n'
                )
                await self._send_text(writer, 200, prom)
            elif method == "POST" and path == "/v1/chat/completions":
                await self._handle_chat(writer, json.loads(body.decode("utf-8")))
            else:
                await self._send_json(writer, 404, {"error": "not found"})
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _handle_chat(self, writer: asyncio.StreamWriter, req: Dict[str, Any]) -> None:
        self.requests_total += 1
        msgs = req.get("messages") or []
        sys_txt = ""
        usr_txt = ""
        for m in msgs:
            if m.get("role") == "system":
                sys_txt += str(m.get("content", ""))
            elif m.get("role") == "user":
                usr_txt += str(m.get("content", ""))

        sys_toks = max(1, len(sys_txt) // 4)
        usr_toks = max(1, len(usr_txt) // 4)
        prompt_toks = sys_toks + usr_toks
        reused = 0
        if len(sys_txt) >= 256:
            h = hashlib.sha256(sys_txt.encode("utf-8")).hexdigest()
            if h in self.prefix_cache:
                reused = (self.prefix_cache[h] // 64) * 64
                self.hits_total += 1
                self.tokens_saved_total += reused
                self.cow_pages_shared += reused // 64
                self.gdn_restores_vram += 1
            else:
                self.prefix_cache[h] = sys_toks

        # Simulate realistic prefill delay (much faster on cache hit)
        uncached = max(1, prompt_toks - reused)
        prefill_s = min(0.035, 0.002 + uncached * 0.000008)
        await asyncio.sleep(prefill_s)

        max_toks = min(int(req.get("max_tokens", 16)), 24)
        rf = req.get("response_format") or {}
        has_tools = bool(req.get("tools")) and rf.get("type") != "json_schema"

        if rf.get("type") == "json_schema":
            obj = {
                "task_id": f"v050_mock_{self.requests_total}",
                "priority": 2,
                "status": "ready",
                "estimated_speedup": 2.75,
                "zero_spill_verified": True,
                "edits": [{"file": "src/serve/hybrid_radix_cache_v05.hpp", "line_start": 42, "action": "modify"}],
            }
            full_text = json.dumps(obj, separators=(",", ":"))
            pieces = [full_text[i : i + 12] for i in range(0, len(full_text), 12)]
            is_tool = False
        elif has_tools and "Invoke the apply_patch tool" in sys_txt:
            arg_str = json.dumps(
                {"path": "src/serve/slot_0.hpp", "summary": "Add CoW guard", "risk_level": "low"},
                separators=(",", ":"),
            )
            pieces = [arg_str[i : i + 16] for i in range(0, len(arg_str), 16)]
            is_tool = True
        else:
            pieces = [f"tok{i} " for i in range(max_toks)]
            is_tool = False

        hdr = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr)
        await writer.drain()

        t_dec0 = time.perf_counter()
        for idx, piece in enumerate(pieces):
            await asyncio.sleep(0.0025)
            if is_tool:
                delta: Dict[str, Any] = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_mock_0",
                            "type": "function",
                            "function": {
                                "name": "apply_patch" if idx == 0 else "",
                                "arguments": piece,
                            },
                        }
                    ]
                }
            else:
                delta = {"content": piece}
            chunk_obj = {
                "id": f"cmpl-{self.requests_total}",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": req.get("model", "mock-gfx11-v050"),
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            await self._write_chunk(writer, f"data: {json.dumps(chunk_obj)}\n\n".encode("utf-8"))

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        fin_obj = {
            "id": f"cmpl-{self.requests_total}",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": req.get("model", "mock-gfx11-v050"),
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if is_tool else "stop"}],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": len(pieces),
                "total_tokens": prompt_toks + len(pieces),
                "prompt_tokens_cached": reused,
            },
            "timings": {
                "prefill_ms": prefill_s * 1000.0,
                "decode_ms": decode_ms,
                "tok_per_s": (1000.0 * len(pieces) / decode_ms) if decode_ms > 0 else 0.0,
            },
        }
        await self._write_chunk(writer, f"data: {json.dumps(fin_obj)}\n\n".encode("utf-8"))
        await self._write_chunk(writer, b"data: [DONE]\n\n")
        writer.write(b"0\r\n\r\n")
        await writer.drain()


def _test_json_schema_validator() -> None:
    good = {
        "task_id": "t1",
        "priority": 3,
        "status": "planned",
        "estimated_speedup": 1.8,
        "zero_spill_verified": True,
        "edits": [{"file": "a.hpp", "line_start": 10, "action": "add"}],
    }
    assert validate_json_schema(good, M2_JSON_SCHEMA) == []

    # Missing required key
    bad1 = dict(good)
    del bad1["status"]
    assert len(validate_json_schema(bad1, M2_JSON_SCHEMA)) >= 1

    # Bool must NOT satisfy integer in JSON Schema
    bad2 = dict(good, priority=True)
    assert len(validate_json_schema(bad2, M2_JSON_SCHEMA)) >= 1

    # additionalProperties: false
    bad3 = dict(good, unexpected_extra=123)
    assert len(validate_json_schema(bad3, M2_JSON_SCHEMA)) >= 1

    # Range check & enum check
    bad4 = dict(good, priority=9, status="invalid")
    assert len(validate_json_schema(bad4, M2_JSON_SCHEMA)) >= 2

    # Nested array item check
    bad5 = dict(good, edits=[{"file": "a.hpp", "line_start": 0, "action": "nope"}])
    assert len(validate_json_schema(bad5, M2_JSON_SCHEMA)) >= 2

    # oneOf / anyOf check
    s_comb = {"oneOf": [{"type": "integer", "minimum": 10}, {"type": "string", "minLength": 2}]}
    assert validate_json_schema(12, s_comb) == []
    assert validate_json_schema("ok", s_comb) == []
    assert len(validate_json_schema(5, s_comb)) >= 1

    # Buffered single-chunk tool_call throughput guard (v0.6.0-rc2 Bug 3C)
    buf_res = StreamResult(
        request_id="m2_buf_test",
        role="tool_call",
        status_code=200,
        ok=True,
        t_start=10.0,
        t_first_token=12.0,
        t_end=12.02,
        completion_tokens=128,
        chunk_events=1,
        server_timings={"decode_ms": 2000.0},
    )
    assert abs(buf_res.per_slot_tok_s - 64.0) < 1e-6, buf_res.per_slot_tok_s


async def _run_self_test_async() -> int:
    print("[bench_multi_agent_v05 --self-test] starting...")
    _test_json_schema_validator()
    print("  PASS 1/5: recursive JSON-Schema validator (positive + 6 negative cases)")

    mock = _MockOpenAIServer()
    url = await mock.start()
    try:
        model = await _discover_model(url, None)
        assert model == "mock-gfx11-v050", model

        # Suite M1: verify warm prefix cache reuse + /metrics counter deltas
        m1 = await run_suite_m1(
            url=url,
            model=model,
            concurrencies=[1, 4],
            max_tokens=10,
            prefix_tokens=512,
            tail_tokens=64,
            seed=101,
            warmup_prefix=True,
            timeout_s=30.0,
        )
        assert m1["warmup"]["ok"] is True
        assert m1["runs"][1]["n_ok"] == 4
        assert m1["runs"][1]["prefix_reuse"]["total_reused_tokens"] > 0
        assert m1["runs"][1]["metrics_delta"].get("gx_prefix_cache_hits_total", 0) == 4.0
        print("  PASS 2/5: Suite M1 (Shared-Repo Swarm, prefix reuse + /metrics deltas)")

        # Suite M2: verify 100% JSON schema + tool_call validation
        m2 = await run_suite_m2(
            url=url, model=model, concurrencies=[2, 4], max_tokens=16, seed=101, timeout_s=30.0
        )
        for r in m2["runs"]:
            assert r["schema_validation"]["pass_100pct"] is True, r["schema_validation"]
        print("  PASS 3/5: Suite M2 (Structured JSON-Schema + tool_call 100% validity)")

        # Suite M3: verify staggered Poisson arrivals + ITL p50 <= p95 <= p99
        m3 = await run_suite_m3(
            url=url,
            model=model,
            concurrencies=[3],
            max_tokens=16,
            prefill_tokens=1024,
            arrival_rate_hz=80.0,
            n_prefill_arrivals=2,
            seed=101,
            timeout_s=30.0,
        )
        ds = m3["runs"][0]["decode_slice"]
        ps = m3["runs"][0]["prefill_slice"]
        assert ds["n_ok"] == 3 and ps["n_ok"] == 2
        assert ds["itl"]["count"] > 0
        assert 0.0 < ds["itl"]["p50_ms"] <= ds["itl"]["p95_ms"] <= ds["itl"]["p99_ms"]
        print("  PASS 4/5: Suite M3 (Staggered Poisson prefill + decode ITL p50/p95/p99)")

        # Suite M4: Suite-H backward-compatible sweep
        m4 = await run_suite_m4(
            url=url, model=model, concurrencies=[1, 2, 4], max_tokens=10, seed=101, timeout_s=30.0
        )
        assert len(m4["runs"]) == 3
        assert all(r["n_ok"] == r["concurrency"] and r["agg_tok_s"] > 0.0 for r in m4["runs"])
        rep = {"url": url, "model": model, "suites": {"M1": m1, "M2": m2, "M3": m3, "M4": m4}}
        md = format_markdown_report(rep)
        assert "Suite M1" in md and "Suite M2" in md and "Suite M3" in md and "Suite M4" in md
        print("  PASS 5/5: Suite M4 (Suite-H sweep + Markdown/JSON reporting)")
    finally:
        await mock.stop()

    print("[bench_multi_agent_v05 --self-test] ALL 5/5 PASSED")
    return 0


def parse_concurrencies(raw: str) -> List[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid --concurrency list: {raw!r}")
    return vals


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-Agent Swarm HTTP/SSE Benchmark Harness for gfx11-engine v0.5.0"
    )
    p.add_argument("--self-test", action="store_true", help="Run built-in mock-server self-test and exit")
    p.add_argument("--url", type=str, default="http://127.0.0.1:8080", help="Server base URL")
    p.add_argument("--model", type=str, default=None, help="Model ID (auto-detected via /v1/models if omitted)")
    p.add_argument("--suites", type=str, default="M1,M2,M3,M4", help="Comma-separated suites: M1,M2,M3,M4 or all")
    p.add_argument("--concurrency", type=str, default="1,2,4,8,16,32", help="Comma-separated concurrency sweep")
    p.add_argument("--max-tokens", type=int, default=256, help="Max output tokens per request (default 256)")
    p.add_argument("--m1-prefix-tokens", type=int, default=12288, help="Suite M1 shared prefix tokens (default 12288)")
    p.add_argument("--m1-tail-tokens", type=int, default=512, help="Suite M1 unique tail tokens (default 512)")
    p.add_argument("--no-warmup-prefix", action="store_true", help="Disable Suite M1 cold warmup request")
    p.add_argument("--m3-prefill-tokens", type=int, default=16384, help="Suite M3 injected prefill length (default 16384)")
    p.add_argument("--m3-arrival-rate", type=float, default=1.0, help="Suite M3 Poisson arrival rate in req/s")
    p.add_argument("--m3-arrivals", type=int, default=3, help="Suite M3 number of injected long prefills per sweep point")
    p.add_argument("--seed", type=int, default=101, help="Base deterministic seed (default 101)")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request timeout in seconds")
    p.add_argument("--json-out", type=str, default=None, help="Write full JSON benchmark report to path")
    p.add_argument("--md-out", type=str, default=None, help="Write Markdown report to path")
    p.add_argument("--quiet", action="store_true", help="Suppress Markdown report on stdout")
    return p


async def _run_main_async(args: argparse.Namespace) -> int:
    concurrencies = parse_concurrencies(args.concurrency)
    suite_tokens = [s.strip().upper() for s in args.suites.split(",") if s.strip()]
    if "ALL" in suite_tokens:
        suite_tokens = ["M1", "M2", "M3", "M4"]
    for s in suite_tokens:
        if s not in ("M1", "M2", "M3", "M4"):
            raise ValueError(f"Unknown suite '{s}' (expected M1, M2, M3, M4)")

    model = await _discover_model(args.url, args.model)
    suites_out: Dict[str, Any] = {}
    any_m2_fail = False

    if "M1" in suite_tokens:
        suites_out["M1"] = await run_suite_m1(
            url=args.url,
            model=model,
            concurrencies=concurrencies,
            max_tokens=args.max_tokens,
            prefix_tokens=args.m1_prefix_tokens,
            tail_tokens=args.m1_tail_tokens,
            seed=args.seed,
            warmup_prefix=not args.no_warmup_prefix,
            timeout_s=args.timeout,
        )
    if "M2" in suite_tokens:
        m2 = await run_suite_m2(
            url=args.url,
            model=model,
            concurrencies=concurrencies,
            max_tokens=args.max_tokens,
            seed=args.seed,
            timeout_s=args.timeout,
        )
        suites_out["M2"] = m2
        for r in m2["runs"]:
            if not r["schema_validation"]["pass_100pct"]:
                any_m2_fail = True
    if "M3" in suite_tokens:
        suites_out["M3"] = await run_suite_m3(
            url=args.url,
            model=model,
            concurrencies=concurrencies,
            max_tokens=args.max_tokens,
            prefill_tokens=args.m3_prefill_tokens,
            arrival_rate_hz=args.m3_arrival_rate,
            n_prefill_arrivals=args.m3_arrivals,
            seed=args.seed,
            timeout_s=args.timeout,
        )
    if "M4" in suite_tokens:
        suites_out["M4"] = await run_suite_m4(
            url=args.url,
            model=model,
            concurrencies=concurrencies,
            max_tokens=args.max_tokens,
            seed=args.seed,
            timeout_s=args.timeout,
        )

    report = {
        "schema_version": "gfx11-bench-multi-agent-v05",
        "url": args.url,
        "model": model,
        "concurrency": concurrencies,
        "suites": suites_out,
    }
    md = format_markdown_report(report)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    if not args.quiet:
        print(md)
    if any_m2_fail:
        print("ERROR: Suite M2 structured JSON-schema validation failed (<100% valid).", file=sys.stderr)
        return 3
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return asyncio.run(_run_self_test_async())
    try:
        return asyncio.run(_run_main_async(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
