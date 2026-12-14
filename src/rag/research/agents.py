"""The research team. Each role reacts to bus events and publishes its results.

    research.requested ─▶ Planner ─▶ plan.proposed, subquestion.opened ×N, round.opened
    subquestion.opened ─▶ Specialist (librarian | cartographer | web_scout) ─▶ findings.reported | subquestion.failed
    round.opened / findings.* ─▶ Writer (when the round is complete) ─▶ draft.ready
    draft.ready ─▶ Critic ─▶ review.completed {scores, verdict, gaps}
    review.completed (revise) ─▶ Planner ─▶ next round of subquestion.opened … | budget.exhausted
    review.completed (accept) / budget.exhausted / research.stalled ─▶ Writer ─▶ research.finished

Nobody calls anybody. Every LLM step is an ordinary `Agent` run (the same loop
as the chat) with its own toolset, prompt and output schema, and its own
callback stack tagged with a scope, so each subagent streams, logs and traces
exactly like the chat agent does.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Callable

from rag.agent.callbacks import AgentCallback, CallbackManager, RunResult, _usage_dict, cost_usd
from rag.agent.loop import Agent, Conversation
from rag.agent.tools import Toolkit
from rag.config import settings
from rag.research.bus import FINISHED, STALLED, Event, EventBus, Ledger
from rag.research.prompts import (
    FINDINGS_SCHEMA,
    SPECIALISTS,
    critic_system,
    plan_schema,
    planner_system,
    review_schema,
    specialist_system,
    specialists_for,
    tools_for_specialist,
    writer_system,
)


class LedgerCallback(AgentCallback):
    """Feeds every subagent's spend into the shared ledger, and acts as an
    interceptor: once the research budget is spent, further tool calls are
    vetoed, which tells the subagent to wrap up with what it has."""

    def __init__(self, ledger: Ledger, agent: str):
        self.ledger, self.agent = ledger, agent

    async def on_llm_end(self, iteration, message, duration_ms, meta=None):
        u = _usage_dict(message.usage)
        self.ledger.add_llm_call(self.agent, u, cost_usd(message.model, u))

    async def before_tool(self, call):
        if self.ledger.over_budget():
            raise RuntimeError(f"the research budget (${self.ledger.budget_usd:.2f}) is used up: "
                               "stop searching and report what you have found so far")

    async def on_tool_call(self, call):
        self.ledger.add_tool_call(self.agent)


@dataclass
class Team:
    """What every role shares: the corpus, the bus, the ledger and how to build callbacks."""
    toolkit: Toolkit
    bus: EventBus
    ledger: Ledger
    question: str
    web: bool
    effort: str
    research_id: str
    client: object
    make_callbacks: Callable[[dict, str], CallbackManager]
    oreilly: bool = True  # suggest O'Reilly titles (planner adds a librarian sub-question; see prompts.py)
    runs: list[dict] = field(default_factory=list)  # every subagent run: scope + outcome (for the summary)


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        # Structured outputs guarantee JSON; a forced final answer or a refusal may not be.
        start, end = (text or "").find("{"), (text or "").rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise ValueError(f"expected a JSON report, got: {(text or '')[:200]!r}") from None


class Role:
    name = "role"

    def __init__(self, team: Team):
        self.team = team

    def wants(self, event: Event) -> bool:
        return False

    async def handle(self, event: Event) -> None:
        raise NotImplementedError

    async def publish(self, type_: str, data: dict, cause: Event, round_: int | None = None) -> Event:
        return await self.team.bus.publish(Event(type_, self.name, data, round=round_ or cause.round, caused_by=cause.id))

    async def run_subagent(self, *, task: str, round_: int, prompt: str, system: str, tools: list[str], model: str,
                           effort: str, output_format: dict | None, max_iterations: int, take_slot: bool = True) -> tuple[RunResult, dict]:
        """One LLM subagent run, on the chat's own loop, with a scoped callback stack."""
        scope = {"agent": self.name, "task": task, "round": round_, "run": f"{self.name}.{task}.{uuid.uuid4().hex[:4]}"}
        agent = Agent(self.team.toolkit, client=self.team.client, model=model, effort=effort, max_iterations=max_iterations,
                      web_search=self.team.web, oreilly_titles=any(t.endswith("search_oreilly_content") for t in tools),
                      tool_names=tools, system=system, output_format=output_format, label=self.name)
        callbacks = self.team.make_callbacks(scope, self.name)
        if take_slot:
            async with self.team.bus.slot():
                result = await agent.run(Conversation(), prompt, callbacks)
        else:
            result = await agent.run(Conversation(), prompt, callbacks)
        self.team.runs.append({**scope, "stop_reason": result.stop_reason, "llm_calls": result.iterations,
                               "tool_calls": result.tool_calls, "duration_ms": result.duration_ms,
                               "cost_usd": (result.extras.get("usage") or {}).get("cost_usd")})
        if result.stop_reason in ("error", "refusal"):
            raise RuntimeError(result.answer or f"{self.name} stopped: {result.stop_reason}")
        return result, scope


# ---------------------------------------------------------------------------
class Planner(Role):
    """Splits the question into sub-questions; turns the critic's gaps into the next round."""
    name = "planner"

    def __init__(self, team: Team):
        super().__init__(team)
        self.seq = 0

    def wants(self, event):
        return event.type == "research.requested" or (event.type == "review.completed" and event.data.get("verdict") == "revise")

    async def handle(self, event):
        if event.type == "research.requested":
            result, scope = await self.run_subagent(
                task="plan", round_=1, prompt=f"Question: {self.team.question}", system=planner_system(self.team.toolkit, self.team.web, oreilly=self.team.oreilly),
                tools=[], model=settings.model, effort=self.team.effort, output_format=plan_schema(self.team.web), max_iterations=2)
            plan = parse_json(result.answer)
            subs = [s for s in plan.get("sub_questions", []) if s.get("question")][:5]
            if not subs:
                subs = [{"question": self.team.question, "specialist": "librarian", "why": "the planner proposed no split"}]
            proposed = await self.publish("plan.proposed", {"approach": plan.get("approach", ""), "sub_questions": subs, "run": scope["run"]}, event)
            await self.open_round(1, subs, proposed)
            return

        # A review asked for revisions: is another round allowed? The ledger says; the planner decides.
        next_round = event.round + 1
        reason = self.team.ledger.stop_reason(next_round)
        if reason:
            await self.publish("budget.exhausted", {"reason": reason, "after_round": event.round, "ledger": self.team.ledger.snapshot()}, event)
            return
        await self.open_round(next_round, event.data.get("gaps", [])[:3], event)

    async def open_round(self, round_: int, subs: list[dict], cause: Event) -> None:
        allowed = specialists_for(self.team.web)
        ids = []
        for s in subs:
            self.seq += 1
            qid = f"q{self.seq}"
            ids.append(qid)
            specialist = s.get("specialist") if s.get("specialist") in allowed else "librarian"
            await self.publish("subquestion.opened", {"id": qid, "question": s["question"], "specialist": specialist,
                                                      "why": s.get("why", "")}, cause, round_)
        # Announces how many answers this round waits for (an empty round means "redraft from the critique").
        await self.publish("round.opened", {"ids": ids}, cause, round_)


class Specialist(Role):
    """A searcher with its own toolset; claims the sub-questions addressed to it."""

    def __init__(self, team: Team, name: str):
        super().__init__(team)
        self.name = name

    def wants(self, event):
        return event.type == "subquestion.opened" and event.data.get("specialist") == self.name

    async def handle(self, event):
        q = event.data
        async with self.team.bus.slot():  # claim only when a slot is free, so the UI shows real queueing
            await self.publish("subquestion.claimed", {"id": q["id"]}, event)
            try:
                result, scope = await self.run_subagent(
                    task=q["id"], round_=event.round, take_slot=False,
                    prompt=(f"Original question: {self.team.question}\n\nYour sub-question ({q['id']}): {q['question']}\n"
                            f"Why it matters: {q.get('why') or '-'}"),
                    system=specialist_system(self.team.toolkit, self.name, oreilly=self.team.oreilly),
                    tools=tools_for_specialist(self.name, self.team.toolkit, oreilly=self.team.oreilly),
                    model=settings.research_worker_model, effort=settings.research_worker_effort,
                    output_format=FINDINGS_SCHEMA, max_iterations=8)
                report = parse_json(result.answer)
            except Exception as e:  # noqa: BLE001 - a failed sub-question is news, not a crash
                await self.publish("subquestion.failed", {"id": q["id"], "question": q["question"], "specialist": self.name,
                                                          "error": f"{type(e).__name__}: {e}"}, event)
                return
        await self.publish("findings.reported", {
            "id": q["id"], "question": q["question"], "specialist": self.name, "run": scope["run"],
            "summary": report.get("summary", ""), "key_points": report.get("key_points", []),
            "confidence": report.get("confidence", "low"), "open_questions": report.get("open_questions", []),
            "sources": result.extras.get("sources", []), "tool_calls": result.tool_calls,
        }, event)


class Writer(Role):
    """Drafts when a round's findings are all in; publishes the final answer when the work is judged done."""
    name = "writer"
    WANTS = {"subquestion.opened", "round.opened", "findings.reported", "subquestion.failed",
             "review.completed", "budget.exhausted", STALLED}

    def __init__(self, team: Team):
        super().__init__(team)
        self.questions: dict[str, dict] = {}   # id -> subquestion.opened data (+ round)
        self.results: dict[str, Event] = {}    # id -> findings.reported | subquestion.failed
        self.expected: dict[int, list[str]] = {}
        self.drafted: set[int] = set()
        self.drafts: dict[int, str] = {}
        self.reviews: dict[int, dict] = {}
        self.done = False

    def wants(self, event):
        return event.type in self.WANTS

    async def handle(self, event):
        d = event.data
        if event.type == "subquestion.opened":
            self.questions[d["id"]] = {**d, "round": event.round}
        elif event.type == "round.opened":
            self.expected[event.round] = list(d["ids"])
            await self.maybe_draft(event.round, event)
        elif event.type in ("findings.reported", "subquestion.failed"):
            self.results[d["id"]] = event
            await self.maybe_draft(self.questions.get(d["id"], {}).get("round", event.round), event)
        elif event.type == "review.completed":
            self.reviews[event.round] = d
            if d.get("verdict") == "accept":
                await self.finish("accepted", event)
        elif event.type == "budget.exhausted":
            await self.finish(d.get("reason", "budget"), event)
        elif event.type == STALLED:
            if not self.drafts and self.results:
                await self.draft(max(self.expected or {1: []}), event)
            await self.finish("stalled", event)

    async def maybe_draft(self, round_: int, cause: Event) -> None:
        ids = self.expected.get(round_)
        if ids is None or round_ in self.drafted or not all(i in self.results for i in ids):
            return
        self.drafted.add(round_)  # set before awaiting, so concurrent arrivals can't draft twice
        await self.draft(round_, cause)

    def _findings_text(self) -> str:
        parts = []
        for qid, ev in self.results.items():
            q = self.questions.get(qid, {})
            d = ev.data
            head = f"### {qid} · round {q.get('round', '?')} · {d.get('specialist')} · {q.get('question', d.get('question'))}"
            if ev.type == "subquestion.failed":
                parts.append(f"{head}\n(failed: {d.get('error')})")
                continue
            body = [head, f"Confidence: {d.get('confidence')}", d.get("summary", "")]
            if d.get("key_points"):
                body.append("Key points:\n" + "\n".join(f"- {p}" for p in d["key_points"]))
            if d.get("open_questions"):
                body.append("Not established:\n" + "\n".join(f"- {p}" for p in d["open_questions"]))
            parts.append("\n".join(body))
        return "\n\n".join(parts) or "(no findings)"

    async def draft(self, round_: int, cause: Event) -> None:
        prompt = [f"Original question: {self.team.question}", "", "## Findings from the specialists", self._findings_text()]
        prev = max((r for r in self.drafts if r < round_), default=None)
        if prev is not None:
            review = self.reviews.get(prev, {})
            prompt += ["", f"## Your previous draft (round {prev})", self.drafts[prev], "",
                       "## The reviewer's critique of it", review.get("summary", ""),
                       *(f"- {i}" for i in review.get("issues", [])),
                       "", "Write an improved answer that fixes these issues using all the findings above."]
        else:
            prompt += ["", "Write the answer."]
        result, scope = await self.run_subagent(
            task=f"draft{round_}", round_=round_, prompt="\n".join(prompt), system=writer_system(self.team.toolkit, oreilly=self.team.oreilly),
            tools=[], model=settings.model, effort=self.team.effort, output_format=None, max_iterations=2)
        self.drafts[round_] = result.answer
        await self.publish("draft.ready", {"answer": result.answer, "run": scope["run"],
                                           "findings_used": list(self.results)}, cause, round_)

    async def finish(self, reason: str, cause: Event) -> None:
        if self.done:
            return
        self.done = True
        last = max(self.drafts) if self.drafts else None
        answer = self.drafts.get(last, "") if last is not None else ""
        review = self.reviews.get(last, {}) if last is not None else {}
        if not answer:
            answer = "The research team could not produce an answer. Open the steps above to see what failed."
        elif reason != "accepted":
            why = {"budget": f"the research budget (${self.team.ledger.budget_usd:.2f}) was reached",
                   "max_rounds": f"the limit of {self.team.ledger.max_rounds} review rounds was reached",
                   "stalled": "the team could not continue"}.get(reason, reason)
            answer += f"\n\n---\n*Research stopped before the reviewer was satisfied: {why}.*"
            concerns = review.get("issues", [])[:3]
            if concerns:
                answer += "\n\n*The reviewer's open concerns:*\n" + "\n".join(f"- {c}" for c in concerns)
        await self.publish(FINISHED, {"answer": answer, "reason": reason, "verdict": review.get("verdict"),
                                      "rounds": len(self.drafts), "final_round": last}, cause, last or cause.round)


class Critic(Role):
    """Scores each draft against the rubric, spot-checking citations; the verdict is computed from the scores."""
    name = "critic"

    def wants(self, event):
        return event.type == "draft.ready"

    async def handle(self, event):
        r = event.round
        prompt = (f"Original question: {self.team.question}\n\nRound {r} of at most {self.team.ledger.max_rounds}.\n\n"
                  f"## Draft answer\n{event.data['answer']}")
        result, scope = await self.run_subagent(
            task=f"review{r}", round_=r, prompt=prompt, system=critic_system(self.team.toolkit, self.team.ledger.min_score, self.team.web, oreilly=self.team.oreilly),
            tools=["keyword_search", "read_file"], model=settings.research_worker_model, effort=settings.research_critic_effort,
            output_format=review_schema(self.team.web), max_iterations=6)
        review = parse_json(result.answer)
        scores = {k: max(1, min(10, int(v))) for k, v in (review.get("scores") or {}).items()}
        verdict = self.team.ledger.verdict(scores)
        await self.publish("review.completed", {
            "scores": scores, "verdict": verdict, "threshold": self.team.ledger.min_score, "summary": review.get("summary", ""),
            "issues": review.get("issues", []), "gaps": review.get("gaps", []) if verdict == "revise" else [],
            "run": scope["run"], "checks": result.tool_calls,
        }, event)
