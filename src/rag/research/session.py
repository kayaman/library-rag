"""One research run: build the bus, the ledger and the team, publish the
question, and wait until the team publishes research.finished.

The session sets things up and records the outcome; it does not sequence the
agents (that's the choreography in agents.py). Everything that happens is
observable three ways:

* `emit(type, data)`      top-level events for the UI: research_start, every bus
                          event (type "bus"), and the final run_end
* `scoped_emitters(scope)` per-subagent callbacks (StreamingCallback with a scope
                          in the server, ConsoleCallback in the terminal)
* one trace file          data/traces/<id>.jsonl with the bus events and every
                          subagent's LLM and tool events, each tagged by scope
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Awaitable, Callable

from rag.agent.callbacks import (
    AgentCallback,
    CallbackManager,
    CitationCollector,
    LoggingCallback,
    ResultLimitGuard,
    RunResult,
    TraceFile,
    TraceRecorder,
    UsageTracker,
)
from rag.agent.loop import Conversation, make_client
from rag.agent.tools import Toolkit
from rag.config import settings
from rag.research.agents import Critic, LedgerCallback, Planner, Specialist, Team, Writer
from rag.research.bus import Event, EventBus, Ledger
from rag.research.prompts import specialists_for

Emit = Callable[[str, dict], Awaitable[None]]


class ResearchSession:
    def __init__(self, toolkit: Toolkit, *, web: bool = settings.web_search, oreilly: bool = True, effort: str = settings.effort,
                 client: Any | None = None, emit: Emit | None = None,
                 scoped_emitters: Callable[[dict], list[AgentCallback]] | None = None,
                 budget_usd: float | None = None, max_rounds: int | None = None, min_score: int | None = None,
                 concurrency: int | None = None):
        self.toolkit = toolkit
        self.web = web
        self.oreilly = oreilly
        self.effort = effort
        self.client = client or make_client()
        self.emit = emit
        self.scoped_emitters = scoped_emitters or (lambda scope: [])
        self.limits = {
            "budget_usd": settings.research_budget_usd if budget_usd is None else budget_usd,
            "max_rounds": settings.research_max_rounds if max_rounds is None else max_rounds,
            "min_score": settings.research_min_score if min_score is None else min_score,
            "concurrency": settings.research_concurrency if concurrency is None else concurrency,
        }

    async def _emit(self, type_: str, **data: Any) -> None:
        if self.emit:
            await self.emit(type_, data)

    def _build_team(self, rid: str, question: str, bus: EventBus, ledger: Ledger, trace: TraceFile) -> Team:
        def make_callbacks(scope: dict, agent: str) -> CallbackManager:
            return CallbackManager([
                ResultLimitGuard(),
                LedgerCallback(ledger, agent),
                UsageTracker(),
                CitationCollector(),
                TraceRecorder(settings.traces_dir, shared=trace, scope=scope),
                LoggingCallback(prefix=f"{rid}/{agent}:{scope['task']}"),
                *self.scoped_emitters(scope),
            ])

        team = Team(self.toolkit, bus, ledger, question, self.web, self.effort, rid, self.client, make_callbacks, oreilly=self.oreilly)
        for role in (Planner(team), *(Specialist(team, s) for s in specialists_for(self.web)), Writer(team), Critic(team)):
            bus.subscribe(role)
        return team

    async def run(self, conversation: Conversation, question: str) -> RunResult:
        rid = time.strftime("%Y%m%d-%H%M%S-") + "r" + uuid.uuid4().hex[:5]
        t0 = time.time()
        config = {"mode": "research", "model": settings.model, "worker_model": settings.research_worker_model,
                  "effort": self.effort, "worker_effort": settings.research_worker_effort,
                  "critic_effort": settings.research_critic_effort, "web_search": self.web, "oreilly_titles": self.oreilly,
                  "specialists": specialists_for(self.web), **self.limits}
        trace = TraceFile(settings.traces_dir / f"{rid}.jsonl", t0)
        trace.write("run_start", run_id=rid, question=question, config=config, started_at=t0)
        bus = EventBus(self.limits["concurrency"], t0)
        ledger = Ledger(self.limits["budget_usd"], self.limits["max_rounds"], self.limits["min_score"])
        team = self._build_team(rid, question, bus, ledger, trace)

        async def observe(ev: Event) -> None:
            d = ev.to_dict()
            d["t_ms"] = d.pop("t")  # the trace line has its own `t` (seconds)
            trace.write("bus", **d)
            await self._emit("bus", event=ev.to_dict(), cost_usd=round(ledger.cost, 5))

        bus.observers.append(observe)
        result = RunResult(run_id=rid, question=question, model=settings.model)
        await self._emit("research_start", run_id=rid, question=question, config=config)
        try:
            await bus.publish(Event("research.requested", "user", {"question": question, "web": self.web, "limits": self.limits}))
            finished = await bus.run_until_finished()
            if finished is None:
                raise RuntimeError("the research team stopped without an answer")
            result.answer = finished.data["answer"]
            result.stop_reason = finished.data["reason"]
        except asyncio.CancelledError:
            await bus.cancel()
            trace.write("error", error="cancelled")
            trace.close()
            raise
        except Exception as e:  # noqa: BLE001
            result.stop_reason = "error"
            result.answer = f"Error: {e}"
            trace.write("error", error=repr(e))
            await self._emit("error", message=str(e))

        result.duration_ms = int((time.time() - t0) * 1000)
        snap = ledger.snapshot()
        result.iterations = sum(a["llm_calls"] for a in snap["by_agent"].values())
        result.tool_calls = sum(a["tool_calls"] for a in snap["by_agent"].values())
        totals = {k: sum(a.get(k, 0) for a in snap["by_agent"].values())
                  for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
        result.extras["usage"] = {**totals, "cost_usd": round(ledger.cost, 4), "by_agent": snap["by_agent"]}
        result.extras["sources"] = merged_sources(bus.log)
        result.extras["research"] = summarize(bus.log, ledger, team.runs, result.stop_reason)

        if result.stop_reason != "error":
            # Follow-up questions in the normal chat see the research answer as context.
            conversation.messages.append({"role": "user", "content": question})
            conversation.messages.append({"role": "assistant", "content": result.answer})
            conversation.title = conversation.title or question[:80]

        trace.write("run_end", answer=result.answer, stop_reason=result.stop_reason, iterations=result.iterations,
                    tool_calls=result.tool_calls, duration_ms=result.duration_ms, model=result.model,
                    extras={k: v for k, v in result.extras.items() if k != "sources"})
        trace.close()
        await self._emit("run_end", answer=result.answer, stop_reason=result.stop_reason, iterations=result.iterations,
                         tool_calls=result.tool_calls, duration_ms=result.duration_ms, model=result.model, mode="research",
                         **result.extras)
        return result


def merged_sources(log: list[Event]) -> list[dict]:
    out: dict[tuple, dict] = {}
    for ev in log:
        if ev.type != "findings.reported":
            continue
        for s in ev.data.get("sources", []):
            key = (s.get("book"), s.get("page_start"), s.get("chunk_id"), s.get("url"))
            if key not in out:
                out[key] = {**s, "via": list(s.get("via", []))}
            else:
                out[key]["via"] = sorted(set(out[key]["via"]) | set(s.get("via", [])))
    return list(out.values())


def summarize(log: list[Event], ledger: Ledger, runs: list[dict], reason: str | None) -> dict:
    """The research process in one dict: plan, sub-questions with outcomes, reviews per round."""
    plan = next((e.data for e in log if e.type == "plan.proposed"), {})
    subs: dict[str, dict] = {}
    for e in log:
        if e.type == "subquestion.opened":
            subs[e.data["id"]] = {"id": e.data["id"], "question": e.data["question"], "specialist": e.data["specialist"],
                                  "why": e.data.get("why"), "round": e.round, "status": "open"}
        elif e.type in ("findings.reported", "subquestion.failed") and e.data["id"] in subs:
            s = subs[e.data["id"]]
            if e.type == "findings.reported":
                s.update(status="reported", confidence=e.data.get("confidence"), summary=e.data.get("summary"),
                         key_points=e.data.get("key_points"), open_questions=e.data.get("open_questions"))
            else:
                s.update(status="failed", error=e.data.get("error"))
    reviews = [{"round": e.round, **{k: e.data.get(k) for k in ("scores", "verdict", "threshold", "summary", "issues", "gaps")}}
               for e in log if e.type == "review.completed"]
    finished = next((e for e in log if e.type == "research.finished"), None)
    return {
        "approach": plan.get("approach"), "sub_questions": list(subs.values()), "reviews": reviews,
        "rounds": finished.data.get("rounds") if finished else len(reviews), "reason": reason,
        "limits": {k: v for k, v in ledger.snapshot().items() if k != "by_agent"},
        "agents_run": len(runs), "events": len(log),
    }

