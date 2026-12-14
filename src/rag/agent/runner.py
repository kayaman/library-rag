"""Wiring: build the callback stack for a run."""

from __future__ import annotations

import asyncio
import json

from rag.agent.callbacks import (
    AgentCallback,
    CallbackManager,
    CitationCollector,
    ConsoleCallback,
    LoggingCallback,
    ResultLimitGuard,
    TraceRecorder,
    UsageTracker,
)
from rag.agent.loop import Agent, Conversation
from rag.agent.tools import Toolkit
from rag.config import settings


def default_callbacks(*emitters: AgentCallback) -> CallbackManager:
    """Interceptors and contributors first, emitters last (they read result.extras)."""
    return CallbackManager([
        ResultLimitGuard(),
        UsageTracker(),
        CitationCollector(),
        TraceRecorder(settings.traces_dir),
        LoggingCallback(),
        *emitters,
    ])


async def ask_in_terminal(question: str, effort: str | None = None) -> int:
    toolkit = await asyncio.to_thread(Toolkit.load)
    agent = Agent(toolkit, effort=effort or settings.effort, oreilly_titles=True)
    result = await agent.run(Conversation(), question, default_callbacks(ConsoleCallback()))
    return 0 if result.stop_reason != "error" else 1


class ScopedConsole(AgentCallback):
    """Terminal output for one research subagent: one line per step, prefixed with
    its agent and task (deltas are skipped; several subagents run at once)."""

    DIM, CYAN, GREEN, RED, RESET = "\033[2m", "\033[36m", "\033[32m", "\033[31m", "\033[0m"

    def __init__(self, scope: dict):
        self.tag = f"{scope['agent']}:{scope['task']}"

    def _p(self, s: str) -> None:
        print(f"{self.DIM}{self.tag:>22}{self.RESET} {s}", flush=True)

    async def on_llm_end(self, iteration, message, duration_ms, meta=None):
        u = message.usage
        self._p(f"{self.DIM}LLM call {iteration}: stop={message.stop_reason} in={u.input_tokens} "
                f"cached={u.cache_read_input_tokens or 0} out={u.output_tokens} {duration_ms}ms{self.RESET}")

    async def on_tool_call(self, call):
        self._p(f"{self.CYAN}▶ {call.name}{self.RESET} {json.dumps(call.input, ensure_ascii=False)[:160]}")

    async def on_tool_result(self, call, output, duration_ms, error):
        self._p(f"{self.RED}  ✗ {error}{self.RESET}" if error else f"{self.GREEN}  ✓ {call.name} {duration_ms}ms{self.RESET}")


def _bus_line(data: dict) -> str:
    e = data["event"]
    d = e["data"]
    detail = {
        "plan.proposed": lambda: d.get("approach", ""),
        "subquestion.opened": lambda: f"{d['id']} → {d['specialist']}: {d['question']}",
        "subquestion.claimed": lambda: d["id"],
        "findings.reported": lambda: f"{d['id']} ({d['confidence']}, {d['tool_calls']} tool calls, {len(d['sources'])} sources)",
        "subquestion.failed": lambda: f"{d['id']}: {d['error']}",
        "round.opened": lambda: f"waiting for {', '.join(d['ids']) or 'no new research (redraft)'}",
        "draft.ready": lambda: f"{len(d['answer'].split())} words",
        "review.completed": lambda: f"{d['verdict'].upper()} scores={d['scores']} (pass ≥ {d['threshold']}) gaps={len(d['gaps'])}",
        "budget.exhausted": lambda: d["reason"],
        "research.finished": lambda: f"{d['reason']} after {d['rounds']} round(s)",
        "agent.failed": lambda: d["error"],
    }.get(e["type"], lambda: "")()
    return f"\033[1m{e['t'] / 1000:6.1f}s  r{e['round']}  {e['source']:>12} ⇢ {e['type']}\033[0m  {detail}  \033[2m${data['cost_usd']:.3f}\033[0m"


async def research_in_terminal(question: str, effort: str | None = None) -> int:
    from rag.research.session import ResearchSession

    toolkit = await asyncio.to_thread(Toolkit.load)

    async def emit(type_: str, data: dict) -> None:
        if type_ == "bus":
            print(_bus_line(data), flush=True)
        elif type_ == "research_start":
            c = data["config"]
            print(f"research {data['run_id']}: budget ${c['budget_usd']:.2f}, ≤{c['max_rounds']} rounds, pass ≥ {c['min_score']}, "
                  f"specialists: {', '.join(c['specialists'])}\n", flush=True)
        elif type_ == "error":
            print(f"\033[31merror: {data['message']}\033[0m", flush=True)

    session = ResearchSession(toolkit, effort=effort or settings.effort, emit=emit, scoped_emitters=lambda scope: [ScopedConsole(scope)])
    result = await session.run(Conversation(), question)
    u = result.extras.get("usage", {})
    print(f"\n{result.answer}\n")
    print(f"\033[2m{result.stop_reason} · {result.iterations} LLM calls · {result.tool_calls} tool calls · "
          f"{result.duration_ms / 1000:.1f}s · ${u.get('cost_usd', 0):.3f}\033[0m")
    for agent, a in (u.get("by_agent") or {}).items():
        print(f"\033[2m  {agent:>12}: {a['llm_calls']} LLM calls, {a['tool_calls']} tools, ${a['cost_usd']:.4f}\033[0m")
    return 0 if result.stop_reason != "error" else 1
