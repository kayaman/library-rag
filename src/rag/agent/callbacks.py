"""The callback pattern: observe and extend the agent without touching its loop.

The loop in `rag.agent.loop` knows nothing about web pages, terminals, log
files or billing. At each step it calls a hook on every registered callback:

    on_run_start -> [ on_llm_start -> on_thinking_delta* / on_text_delta*
                      -> on_llm_end -> ( before_tool -> on_tool_call
                                         -> on_tool_result )* ]* -> on_run_end

New capabilities are new callbacks:

* StreamingCallback   pushes every step to the browser (SSE)
* ConsoleCallback     prints every step in the terminal
* TraceRecorder       writes a JSONL trace per run for replay/debugging
* UsageTracker        tokens, cache hits and dollar cost per run
* LoggingCallback     one line per step to the terminal and data/logs/rag.log
* CitationCollector   gathers every source the tools returned and attaches
                      the de-duplicated list to the final result
* ResultLimitGuard    an *interceptor*: clamps tool arguments before the tool
                      runs (callbacks can change behaviour, not just watch)

A failing callback is logged and skipped: observers must never break a run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from rag.config import PRICES, settings
from rag.store import to_jsonable

log = logging.getLogger("rag.callbacks")


@dataclass
class ToolCall:
    id: str
    name: str
    family: str
    input: dict
    iteration: int
    started: float = 0.0
    raw_input: dict = field(default_factory=dict)  # exactly what the model sent
    lifecycle: list[dict] = field(default_factory=list)  # [{stage, at, ...details}]

    def stage(self, name: str, **details) -> None:
        self.lifecycle.append({"stage": name, "at": time.time(), **{k: v for k, v in details.items() if v not in (None, {}, "")}})


@dataclass
class RunResult:
    run_id: str
    question: str
    answer: str = ""
    stop_reason: str | None = None
    iterations: int = 0
    tool_calls: int = 0
    duration_ms: int = 0
    model: str = ""
    # Callbacks may attach their contributions here in on_run_end
    # (usage totals, collected sources, ...). Registration order matters:
    # contributors first, emitters (streaming/console) last.
    extras: dict[str, Any] = field(default_factory=dict)


class AgentCallback:
    """Base class: override only the hooks you need. All hooks are async."""

    async def on_run_start(self, run_id: str, question: str, config: dict) -> None: ...
    async def on_llm_start(self, iteration: int, n_messages: int) -> None: ...
    async def on_llm_request(self, iteration: int, request: dict) -> None: ...
    async def on_thinking_delta(self, iteration: int, text: str) -> None: ...
    async def on_text_delta(self, iteration: int, text: str) -> None: ...
    async def on_tool_input_start(self, iteration: int, tool_id: str, name: str) -> None: ...
    async def on_fallback(self, iteration: int, from_model: str, to_model: str) -> None: ...
    async def on_llm_end(self, iteration: int, message: Any, duration_ms: int, meta: dict | None = None) -> None: ...
    async def before_tool(self, call: ToolCall) -> None: ...
    async def on_tool_call(self, call: ToolCall) -> None: ...
    async def on_tool_result(self, call: ToolCall, output: Any, duration_ms: int, error: str | None) -> None: ...
    async def on_run_end(self, result: RunResult) -> None: ...
    async def on_error(self, error: BaseException) -> None: ...


class CallbackManager:
    def __init__(self, callbacks: list[AgentCallback] | None = None):
        self.callbacks = list(callbacks or [])

    def add(self, cb: AgentCallback) -> None:
        self.callbacks.append(cb)

    async def emit(self, hook: str, *args) -> None:
        for cb in self.callbacks:
            try:
                await getattr(cb, hook)(*args)
            except Exception:  # noqa: BLE001 - an observer must never break the run
                log.exception("callback %s.%s failed", type(cb).__name__, hook)

    async def intercept(self, call: ToolCall) -> None:
        """Like emit, but exceptions propagate: an interceptor may veto a call."""
        for cb in self.callbacks:
            await cb.before_tool(call)


# ---------------------------------------------------------------------------
# Contributors
# ---------------------------------------------------------------------------


def _usage_dict(usage: Any) -> dict:
    return {
        "input_tokens": getattr(usage, "input_tokens", 0) or 0,
        "output_tokens": getattr(usage, "output_tokens", 0) or 0,
        "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
    }


def cost_usd(model: str, u: dict) -> float:
    base_model = model.removeprefix("us.").removeprefix("eu.")
    p = PRICES.get(model) or PRICES.get(base_model) or PRICES.get(settings.model) or PRICES["claude-sonnet-5-5"]
    return (
        u["input_tokens"] * p["input"]
        + u["output_tokens"] * p["output"]
        + u["cache_read_input_tokens"] * p["cache_read"]
        + u["cache_creation_input_tokens"] * p["cache_write"]
    ) / 1e6


class UsageTracker(AgentCallback):
    def __init__(self):
        self.totals = _usage_dict(None)
        self.per_call: list[dict] = []
        self.model = ""

    async def on_llm_end(self, iteration, message, duration_ms, meta=None):
        u = _usage_dict(message.usage)
        self.model = message.model
        for k in self.totals:
            self.totals[k] += u[k]
        self.per_call.append({"iteration": iteration, **u, "cost_usd": round(cost_usd(message.model, u), 5), "duration_ms": duration_ms})

    async def on_run_end(self, result):
        result.extras["usage"] = {**self.totals, "cost_usd": round(cost_usd(self.model, self.totals), 4), "per_call": self.per_call}


class CitationCollector(AgentCallback):
    """Extends the agent with a 'sources consulted' list, with zero changes to the loop."""

    def __init__(self):
        self.sources: dict[tuple, dict] = {}

    async def on_tool_result(self, call, output, duration_ms, error):
        if error or output is None:
            return
        for s in output.sources:
            key = (s.get("book"), s.get("page_start"), s.get("chunk_id"), s.get("url"))
            if key not in self.sources:
                self.sources[key] = {**s, "via": [call.name]}
            elif call.name not in self.sources[key]["via"]:
                self.sources[key]["via"].append(call.name)

    async def on_run_end(self, result):
        result.extras["sources"] = list(self.sources.values())


class ResultLimitGuard(AgentCallback):
    """Interceptor: keeps result sizes (and so context growth) bounded."""

    def __init__(self, max_k: int = 12, max_lines: int = 200):
        self.max_k, self.max_lines = max_k, max_lines

    async def before_tool(self, call):
        if "k" in call.input and call.input["k"] > self.max_k:
            call.input["k"] = self.max_k
        if call.name == "read_file" and call.input.get("num_lines", 0) > self.max_lines:
            call.input["num_lines"] = self.max_lines


def _llm_detail(message: Any, meta: dict | None) -> dict:
    """Raw response details for debugging: content blocks, usage, ids, timing."""
    meta = meta or {}
    usage = message.usage.to_dict(mode="json") if hasattr(message.usage, "to_dict") else _usage_dict(message.usage)
    stop_details = getattr(message, "stop_details", None)
    return {
        "request_id": meta.get("request_id"),
        "message_id": getattr(message, "id", None),
        "ttft_ms": meta.get("ttft_ms"),
        "headers_ms": meta.get("headers_ms"),
        "stop_details": to_jsonable(stop_details) if stop_details else None,
        "usage_raw": usage,
        "content": to_jsonable(list(message.content)),
    }


def _lifecycle(call: ToolCall, t0: float) -> list[dict]:
    """Tool-call stages with times relative to the start of the run (ms)."""
    return [{**{k: v for k, v in st.items() if k != "at"}, "t": int((st["at"] - t0) * 1000)} for st in call.lifecycle]


class TraceFile:
    """One JSONL trace file, possibly shared by several agents (a research run)."""

    def __init__(self, path: Path, t0: float | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.t0 = t0 or time.time()
        self.f = open(path, "w")

    def write(self, event: str, **data) -> None:
        if self.f:
            self.f.write(json.dumps({"t": round(time.time() - self.t0, 3), "event": event, **data}, default=str) + "\n")
            self.f.flush()

    def close(self) -> None:
        if self.f:
            self.f.close()
            self.f = None


class TraceRecorder(AgentCallback):
    """Append every event of a run to data/traces/<run_id>.jsonl (read by the trace browser).

    With `shared` (a TraceFile) and a `scope` ({agent, task, ...}), a subagent writes
    into its parent's trace instead, every line tagged with its scope.
    """

    def __init__(self, directory: Path, shared: TraceFile | None = None, scope: dict | None = None):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shared = shared
        self.scope = scope
        self.f = None
        self.t0 = shared.t0 if shared else time.time()

    def _write(self, event: str, **data):
        if self.scope:
            data["scope"] = self.scope
        if self.shared:
            self.shared.write(event, **data)
        elif self.f:
            self.f.write(json.dumps({"t": round(time.time() - self.t0, 3), "event": event, **data}, default=str) + "\n")
            self.f.flush()

    async def on_run_start(self, run_id, question, config):
        if self.shared:
            self._write("agent_start", run_id=run_id, task=question, config=config)
            return
        self.t0 = time.time()
        self.f = open(self.dir / f"{run_id}.jsonl", "w")
        self._write("run_start", run_id=run_id, question=question, config=config, started_at=self.t0)

    async def on_llm_request(self, iteration, request):
        self._write("llm_request", iteration=iteration, **request)

    async def on_llm_end(self, iteration, message, duration_ms, meta=None):
        self._write("llm_end", iteration=iteration, stop_reason=message.stop_reason, model=message.model,
                    usage=_usage_dict(message.usage), duration_ms=duration_ms, **_llm_detail(message, meta))

    async def on_tool_call(self, call):
        self._write("tool_call", id=call.id, name=call.name, input=call.input, raw_input=call.raw_input)

    async def on_tool_result(self, call, output, duration_ms, error):
        self._write("tool_result", id=call.id, name=call.name, duration_ms=duration_ms, error=error,
                    text=None if output is None else output.text, lifecycle=_lifecycle(call, self.t0))

    async def on_run_end(self, result):
        self._write("agent_end" if self.shared else "run_end", answer=result.answer, stop_reason=result.stop_reason,
                    iterations=result.iterations, tool_calls=result.tool_calls, duration_ms=result.duration_ms,
                    model=result.model, extras={k: v for k, v in result.extras.items() if k != "sources"})
        if self.f:
            self.f.close()
            self.f = None

    async def on_error(self, error):
        self._write("error", error=repr(error))


class LoggingCallback(AgentCallback):
    """Server log lines: one-line summaries at INFO, full payloads at DEBUG."""

    def __init__(self, logger: logging.Logger | None = None, prefix: str | None = None):
        self.log = logger or logging.getLogger("rag.agent")
        self.prefix = prefix  # e.g. "<research id>/librarian:q2" for a research subagent
        self.run_id = prefix or "-"

    async def on_run_start(self, run_id, question, config):
        self.run_id = self.prefix or run_id
        self.log.info("[%s] question: %s (model=%s effort=%s)", run_id, question[:200], config.get("model"), config.get("effort"))

    async def on_llm_request(self, iteration, request):
        self.log.info("[%s] llm call %d: %d messages (%d new)", self.run_id, iteration, request["total_messages"], len(request["new_messages"]))
        if self.log.isEnabledFor(logging.DEBUG):
            self.log.debug("[%s] llm call %d request: %s", self.run_id, iteration,
                           json.dumps({k: v for k, v in request.items() if k not in ("system", "tools")}, default=str)[:20000])

    async def on_llm_end(self, iteration, message, duration_ms, meta=None):
        u = _usage_dict(message.usage)
        meta = meta or {}
        self.log.info("[%s] llm call %d done: stop=%s in=%d cache_read=%d out=%d ttft=%sms total=%dms request_id=%s",
                      self.run_id, iteration, message.stop_reason, u["input_tokens"], u["cache_read_input_tokens"],
                      u["output_tokens"], meta.get("ttft_ms"), duration_ms, meta.get("request_id"))
        if self.log.isEnabledFor(logging.DEBUG):
            self.log.debug("[%s] llm call %d response: %s", self.run_id, iteration, json.dumps(to_jsonable(list(message.content)), default=str)[:20000])

    async def on_tool_result(self, call, output, duration_ms, error):
        args = json.dumps(call.input, ensure_ascii=False)[:300]
        if error:
            self.log.warning("[%s] tool %s(%s) failed after %dms: %s", self.run_id, call.name, args, duration_ms, error)
        else:
            self.log.info("[%s] tool %s(%s) ok in %dms, %d chars", self.run_id, call.name, args, duration_ms, len(output.text))
        if self.log.isEnabledFor(logging.DEBUG):
            self.log.debug("[%s] tool %s lifecycle: %s", self.run_id, call.name, json.dumps(_lifecycle(call, call.lifecycle[0]["at"] if call.lifecycle else time.time()), default=str))

    async def on_run_end(self, result):
        u = result.extras.get("usage", {})
        self.log.info("[%s] done: stop=%s llm_calls=%d tool_calls=%d %dms $%.4f", self.run_id, result.stop_reason,
                      result.iterations, result.tool_calls, result.duration_ms, u.get("cost_usd", 0))

    async def on_error(self, error):
        self.log.error("[%s] run failed: %r", self.run_id, error, exc_info=error)


# ---------------------------------------------------------------------------
# Emitters
# ---------------------------------------------------------------------------


class StreamingCallback(AgentCallback):
    """Turns hooks into JSON events on an asyncio.Queue (served as SSE).

    `sink`, if given, also receives every event synchronously, before it is
    queued. The server uses it to build the stored copy of the run, so the
    record is complete the moment the run finishes.
    """

    def __init__(self, queue: asyncio.Queue, sink: Callable[[dict], None] | None = None,
                 scope: dict | None = None, t0: float | None = None):
        """`scope` ({agent, task, round, run}) is added to every event so the UI can route
        a research subagent's events to its own panel; `t0` shares one clock across agents."""
        self.q = queue
        self.sink = sink
        self.scope = scope
        self.fixed_t0 = t0 is not None
        self.t0 = t0 or time.time()

    async def emit(self, type_: str, data: dict) -> None:
        """Push a non-hook event (research bus events, research start/end)."""
        await self._put(type_, **data)

    async def _put(self, type_: str, **data):
        ev = {"type": type_, "t": int((time.time() - self.t0) * 1000), **data}
        if self.scope:
            ev["scope"] = self.scope
        if self.sink:
            self.sink(ev)
        await self.q.put(ev)

    async def on_run_start(self, run_id, question, config):
        if not self.fixed_t0:
            self.t0 = time.time()
        await self._put("run_start", run_id=run_id, question=question, config=config)

    async def on_llm_start(self, iteration, n_messages):
        await self._put("llm_start", iteration=iteration, n_messages=n_messages)

    async def on_llm_request(self, iteration, request):
        await self._put("llm_request", iteration=iteration, **to_jsonable(request))

    async def on_thinking_delta(self, iteration, text):
        await self._put("thinking_delta", iteration=iteration, text=text)

    async def on_text_delta(self, iteration, text):
        await self._put("text_delta", iteration=iteration, text=text)

    async def on_tool_input_start(self, iteration, tool_id, name):
        await self._put("tool_input_start", iteration=iteration, id=tool_id, name=name)

    async def on_fallback(self, iteration, from_model, to_model):
        await self._put("fallback", iteration=iteration, from_model=from_model, to_model=to_model)

    async def on_llm_end(self, iteration, message, duration_ms, meta=None):
        u = _usage_dict(message.usage)
        await self._put("llm_end", iteration=iteration, stop_reason=message.stop_reason, model=message.model,
                        usage=u, cost_usd=round(cost_usd(message.model, u), 5), duration_ms=duration_ms,
                        debug=_llm_detail(message, meta))

    async def on_tool_call(self, call):
        await self._put("tool_call", id=call.id, name=call.name, family=call.family, input=call.input, iteration=call.iteration)

    async def on_tool_result(self, call, output, duration_ms, error):
        await self._put("tool_result", id=call.id, name=call.name, family=call.family, duration_ms=duration_ms, error=error,
                        text=None if output is None else output.text, data=None if output is None else output.data,
                        raw_input=call.raw_input, lifecycle=_lifecycle(call, self.t0))

    async def on_run_end(self, result):
        await self._put("run_end", answer=result.answer, stop_reason=result.stop_reason, iterations=result.iterations,
                        tool_calls=result.tool_calls, duration_ms=result.duration_ms, model=result.model, **result.extras)

    async def on_error(self, error):
        await self._put("error", message=str(error) or type(error).__name__)


class ConsoleCallback(AgentCallback):
    """Pretty-prints each step to the terminal (`uv run rag ask ...`)."""

    DIM, BOLD, CYAN, YELLOW, GREEN, RED, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[32m", "\033[31m", "\033[0m"

    def __init__(self, stream=sys.stdout):
        self.out = stream
        self.mode = None

    def _w(self, s: str):
        self.out.write(s)
        self.out.flush()

    async def on_llm_start(self, iteration, n_messages):
        self._w(f"\n{self.DIM}── LLM call #{iteration} ({n_messages} messages) ──{self.RESET}\n")
        self.mode = None

    async def on_thinking_delta(self, iteration, text):
        if self.mode != "thinking":
            self._w(f"{self.DIM}[thinking] ")
            self.mode = "thinking"
        self._w(text)

    async def on_text_delta(self, iteration, text):
        if self.mode != "text":
            self._w(f"{self.RESET}\n")
            self.mode = "text"
        self._w(text)

    async def on_llm_end(self, iteration, message, duration_ms, meta=None):
        u = _usage_dict(message.usage)
        self._w(f"{self.RESET}\n{self.DIM}   stop={message.stop_reason} in={u['input_tokens']} cache_read={u['cache_read_input_tokens']} out={u['output_tokens']} {duration_ms}ms{self.RESET}\n")

    async def on_tool_call(self, call):
        self._w(f"{self.CYAN}▶ {call.name}{self.RESET} {json.dumps(call.input, ensure_ascii=False)}\n")

    async def on_tool_result(self, call, output, duration_ms, error):
        if error:
            self._w(f"{self.RED}  ✗ {error}{self.RESET}\n")
            return
        first = output.text.splitlines()[0] if output.text else ""
        self._w(f"{self.GREEN}  ✓ {duration_ms}ms{self.RESET} {self.DIM}{first[:150]}{self.RESET}\n")

    async def on_run_end(self, result):
        u = result.extras.get("usage", {})
        self._w(f"\n{self.BOLD}done{self.RESET} {self.DIM}{result.iterations} LLM calls, {result.tool_calls} tool calls, "
                f"{result.duration_ms / 1000:.1f}s, ${u.get('cost_usd', 0):.4f}{self.RESET}\n")
        for s in result.extras.get("sources", [])[:12]:
            self._w(f"{self.DIM}  · {s['book_title']} p. {s.get('page_start')}  (via {', '.join(s['via'])}){self.RESET}\n")

    async def on_error(self, error):
        self._w(f"\n{self.RED}error: {error}{self.RESET}\n")
