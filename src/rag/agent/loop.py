"""The agent loop: Claude decides which searches to run; we run them.

    user question
      -> stream Claude's turn (thinking, text, tool_use blocks)
      -> if tool_use: run tools (in parallel), append results, repeat
      -> else: done

The loop owns control flow only. Everything observable goes through
CallbackManager hooks, so the UI, terminal, traces and cost tracking are all
plug-ins (see callbacks.py).
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any

import anthropic
from jsonschema import Draft202012Validator

from rag.agent.callbacks import CallbackManager, RunResult, ToolCall
from rag.agent.prompts import system_prompt
from rag.agent.tools import Toolkit, ToolOutput, validate_input
from rag.config import settings
from rag.store import to_jsonable

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def make_client(provider: str | None = None):
    provider = provider or settings.llm_provider
    if provider == "bedrock":
        from rag.agent.bedrock import BedrockClient
        return BedrockClient()
    if provider == "anthropic":
        return anthropic.AsyncAnthropic()
    raise ValueError(f"Unknown model provider {provider!r}")


@dataclass
class Conversation:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    # Full API history. Assistant turns are appended verbatim (thinking blocks
    # included): the API requires them unchanged on later requests.
    messages: list[dict[str, Any]] = field(default_factory=list)
    title: str = ""
    created: float = field(default_factory=time.time)
    owner: str = ""


class Agent:
    def __init__(self, toolkit: Toolkit, client: anthropic.AsyncAnthropic | None = None,
                 model: str | None = None, effort: str = settings.effort,
                 max_iterations: int = settings.max_agent_iterations, web_search: bool = settings.web_search,
                 oreilly_titles: bool = False,
                 *, tool_names: list[str] | None = None, system: str | None = None,
                 output_format: dict | None = None, label: str = "assistant", provider: str | None = None):
        """The chat agent by default. Research subagents pass `tool_names` (a subset
        of the toolkit, possibly empty), their own `system` prompt, and a JSON
        `output_format` (structured outputs) for their final answer."""
        self.toolkit = toolkit
        self.provider = provider or settings.llm_provider
        self.client = client or make_client(self.provider)
        self.model = model or (settings.bedrock_model if self.provider == "bedrock" else settings.claude_model)
        self.effort = effort
        self.max_iterations = max_iterations
        self.web_search = web_search
        self.oreilly_titles = oreilly_titles
        self.label = label
        self.output_format = output_format
        self.system = system or system_prompt(toolkit, web_search=web_search, oreilly_titles=oreilly_titles)  # stable across runs -> prompt-cacheable
        self._turn_meta: dict[str, Any] = {}  # timing + request id of the turn being streamed
        defs = toolkit.definitions(web=web_search, oreilly=oreilly_titles)
        if tool_names is not None:
            defs = [d for d in defs if d["name"] in tool_names]
        self.tool_defs = defs
        self.allowed_tools = {d["name"] for d in defs}

    async def run(self, conversation: Conversation, question: str, callbacks: CallbackManager) -> RunResult:
        run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        result = RunResult(run_id=run_id, question=question, model=self.model)
        t0 = time.time()
        await callbacks.emit("on_run_start", run_id, question, {"model": self.model, "effort": self.effort, "web_search": self.web_search, "oreilly_titles": self.oreilly_titles,
                                                                "tools": [d["name"] for d in self.tool_defs], "agent": self.label,
                                                                "structured_output": self.output_format is not None})

        snapshot = len(conversation.messages)
        conversation.messages.append({"role": "user", "content": question})
        conversation.title = conversation.title or question[:80]
        try:
            await self._loop(conversation, callbacks, result, reported=snapshot)
        except BaseException as e:
            # Roll the history back so a failed or cancelled run can't leave a
            # dangling tool_use without its tool_result.
            del conversation.messages[snapshot:]
            if not isinstance(e, Exception):
                raise  # cancellation / interrupt: propagate after cleanup
            await callbacks.emit("on_error", e)
            result.stop_reason = "error"
            result.answer = result.answer or f"Error: {e}"
        result.duration_ms = int((time.time() - t0) * 1000)
        await callbacks.emit("on_run_end", result)
        return result

    async def _loop(self, conv: Conversation, cb: CallbackManager, result: RunResult, reported: int = 0) -> None:
        force_answer = False
        json_retries = 0
        structured_retries = 0
        iteration = 0
        while True:
            iteration += 1
            result.iterations = iteration
            if iteration > self.max_iterations and not force_answer:
                # Operator instruction mid-conversation (doesn't disturb the cached prefix).
                conv.messages.append({"role": "system", "content": "Tool budget for this question is used up. Answer now from what you have gathered, and say what you could not verify."})
                force_answer = True

            await cb.emit("on_llm_start", iteration, len(conv.messages))
            # Debug view of the exact request: settings every call, system prompt and
            # tools on the first call of a run, and only the messages added since the
            # previous call (the rest of the history was already shown).
            await cb.emit("on_llm_request", iteration, {
                "params": self._settings(force_answer),
                "system": self._system() if iteration == 1 else None,
                "tools": self.tool_defs if iteration == 1 else None,
                "earlier_messages": reported,
                "new_messages": to_jsonable(conv.messages[reported:]),
                "total_messages": len(conv.messages),
            })
            reported = len(conv.messages)
            self._turn_meta = {}
            t = time.time()
            try:
                message = await self._stream_turn(conv, cb, iteration, force_answer)
                json_retries = 0
            except ValueError:
                # The SDK could not parse a streamed tool input at all: re-issue the turn (bounded).
                json_retries += 1
                if json_retries > 2:
                    raise
                continue
            conv.messages.append({"role": "assistant", "content": message.content})
            result.model = message.model
            await cb.emit("on_llm_end", iteration, message, int((time.time() - t) * 1000), dict(self._turn_meta))

            if message.stop_reason == "pause_turn":
                continue
            result.stop_reason = message.stop_reason
            tool_uses = [b for b in message.content if b.type == "tool_use"]
            if message.stop_reason == "refusal" or not tool_uses or force_answer:
                result.answer = "".join(b.text for b in message.content if b.type == "text").strip()
                if message.stop_reason == "refusal" and not result.answer:
                    result.answer = "The model declined to answer this request."
                if self.provider == "bedrock" and self.output_format and message.stop_reason != "refusal":
                    try:
                        text = result.answer
                        if text.startswith("```"):
                            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                        value = json.loads(text)
                        errors = list(Draft202012Validator(self.output_format["schema"]).iter_errors(value))
                        if errors:
                            raise ValueError(errors[0].message)
                        result.answer = json.dumps(value, ensure_ascii=False)
                    except (ValueError, IndexError) as e:
                        structured_retries += 1
                        if structured_retries > 2:
                            raise RuntimeError(f"Model did not produce a valid structured response: {e}") from None
                        conv.messages.append({"role": "user", "content": "Your last response did not match the required JSON schema. Return only a corrected JSON object."})
                        force_answer = True
                        continue
                return
            if message.stop_reason == "max_tokens":
                raise RuntimeError("A tool call was cut off by max_tokens; try a narrower question.")

            outputs = await asyncio.gather(*(self._run_tool(b, iteration, cb) for b in tool_uses))
            result.tool_calls += len(tool_uses)
            # All results go back in ONE user message (keeps parallel tool use working well).
            conv.messages.append({"role": "user", "content": outputs})

    def _settings(self, force_answer: bool) -> dict[str, Any]:
        """Request parameters other than system/tools/messages."""
        if self.provider == "bedrock":
            return {"modelId": self.model, "inferenceConfig": {"maxTokens": settings.max_output_tokens, "temperature": 0.0}}
        params: dict[str, Any] = dict(
            model=self.model,
            max_tokens=32000,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort, **({"format": self.output_format} if self.output_format else {})},
            cache_control={"type": "ephemeral"},
            betas=[FALLBACK_BETA],
            fallbacks="default",  # if the model declines on policy grounds, the server retries on a fallback model
        )
        if force_answer and self.tool_defs:
            params["tool_choice"] = {"type": "none"}
        return params

    def _system(self) -> str:
        if self.provider == "bedrock" and self.output_format:
            return (self.system + "\n\nYour final response must be a single valid JSON object, without Markdown, "
                    "matching this JSON schema exactly: " + json.dumps(self.output_format["schema"], ensure_ascii=False))
        return self.system

    async def _stream_turn(self, conv: Conversation, cb: CallbackManager, iteration: int, force_answer: bool):
        if self.provider == "bedrock":
            async def emit(hook, *args):
                await cb.emit(hook, iteration, *args)
            return await self.client.stream(model=self.model, system=self._system(), history=conv.messages,
                                            tools=[] if force_answer else self.tool_defs,
                                            max_tokens=settings.max_output_tokens, emit=emit, meta=self._turn_meta)
        params = {**self._settings(force_answer), "system": self.system, "messages": conv.messages}
        if self.tool_defs:  # a tool-less subagent (planner, writer) sends no tools at all
            params["tools"] = self.tool_defs
        t0 = time.time()
        meta = self._turn_meta
        async with self.client.beta.messages.stream(**params) as stream:
            meta["request_id"] = stream.request_id
            async for event in stream:
                if event.type == "message_start":
                    meta.setdefault("headers_ms", int((time.time() - t0) * 1000))
                elif event.type == "content_block_delta":
                    meta.setdefault("ttft_ms", int((time.time() - t0) * 1000))  # first generated token
                if event.type == "content_block_start":
                    block = event.content_block
                    if block.type == "tool_use":
                        await cb.emit("on_tool_input_start", iteration, block.id, block.name)
                    elif block.type == "fallback":
                        await cb.emit("on_fallback", iteration, block.from_.model, block.to.model)
                elif event.type == "content_block_delta":
                    if event.delta.type == "thinking_delta":
                        await cb.emit("on_thinking_delta", iteration, event.delta.thinking)
                    elif event.delta.type == "text_delta":
                        await cb.emit("on_text_delta", iteration, event.delta.text)
            return await stream.get_final_message()

    async def _run_tool(self, block, iteration: int, cb: CallbackManager) -> dict:
        tool = self.toolkit.tools.get(block.name)
        if tool is not None and tool.name not in self.allowed_tools:
            tool = None  # not offered to this agent (web switched off, or outside a subagent's toolset)
        raw = block.input if isinstance(block.input, dict) else {}
        call = ToolCall(block.id, block.name, tool.family if tool else "unknown", dict(raw), iteration, raw_input=to_jsonable(raw))
        call.stage("received")
        output: ToolOutput | None = None
        error = None
        announced = False
        t = time.time()
        try:
            if tool is None:
                raise ValueError(f"unknown tool {block.name!r}")
            try:
                call.input = validate_input(tool.input_schema, block.input)
            except ValueError as e:
                call.stage("validation_failed", error=str(e))
                raise
            call.stage("validated", changes=_diff(raw, call.input))
            before = dict(call.input)
            try:
                await cb.intercept(call)
            except Exception as e:
                call.stage("vetoed", error=f"{type(e).__name__}: {e}")
                raise
            call.stage("intercepted", changes=_diff(before, call.input))
            await cb.emit("on_tool_call", call)
            announced = True
            t = call.started = time.time()
            call.stage("started")
            output = await asyncio.to_thread(tool.handler, **call.input)
            call.stage("finished", output_chars=len(output.text), approx_tokens=len(output.text) // 4, sources=len(output.sources))
        except Exception as e:  # tool errors go back to the model, which can adapt
            error = f"{type(e).__name__}: {e}"
            if call.started:
                call.stage("failed", error=error, traceback=traceback.format_exc(limit=6))
            if not announced:
                await cb.emit("on_tool_call", call)
        await cb.emit("on_tool_result", call, output, int((time.time() - t) * 1000), error)
        if error:
            return {"type": "tool_result", "tool_use_id": block.id, "content": error, "is_error": True}
        return {"type": "tool_result", "tool_use_id": block.id, "content": output.text}


def _diff(before: dict, after: dict) -> dict:
    """{field: [before, after]} for every argument a step changed."""
    keys = set(before) | set(after)
    return {k: [before.get(k), after.get(k)] for k in sorted(keys) if before.get(k) != after.get(k)}
