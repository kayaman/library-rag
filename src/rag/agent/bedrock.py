"""Translate the agent's message format to Bedrock ConverseStream.

The synchronous boto3 event stream is consumed in a worker thread; UI events
and the agent's tool execution stay on the asyncio event loop.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config

from rag.config import settings
from rag.store import to_jsonable


@dataclass
class Block:
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict | None = None

    def to_dict(self, mode="python") -> dict:
        return {k: v for k, v in vars(self).items() if v is not None}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class Message:
    model: str
    content: list[Block]
    stop_reason: str
    usage: Usage


def _messages(history: list[dict], *, strip_tools: bool = False) -> list[dict]:
    """Convert our message format to Converse format. With `strip_tools` (a forced
    final answer with no tools offered), tool calls/results flatten to plain text:
    Bedrock rejects toolResult blocks when no toolConfig is present, and an empty
    toolConfig.tools list is invalid too, so the findings travel as text instead."""
    out: list[dict] = []
    for msg in history:
        role = "assistant" if msg["role"] == "assistant" else "user"
        content = to_jsonable(msg["content"])
        if isinstance(content, str):
            blocks = [{"text": content}]
        else:
            blocks = []
            for block in content:
                typ = block.get("type")
                if typ == "text":
                    blocks.append({"text": block.get("text", "")})
                elif typ == "tool_use":
                    if not strip_tools:
                        blocks.append({"toolUse": {"toolUseId": block["id"], "name": block["name"], "input": block["input"]}})
                elif typ == "tool_result":
                    if strip_tools:
                        blocks.append({"text": str(block.get("content", ""))})
                    else:
                        blocks.append({"toolResult": {"toolUseId": block["tool_use_id"],
                                                      "content": [{"text": str(block.get("content", ""))}],
                                                      "status": "error" if block.get("is_error") else "success"}})
                # Provider-specific thinking blocks from old saved chats are not
                # portable to a different model and are deliberately omitted.
        if not blocks:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    return out


def _tools(definitions: list[dict]) -> list[dict]:
    out = []
    for tool in definitions:
        # Nova's top-level tool schema supports type, properties and required.
        schema = {k: v for k, v in tool["input_schema"].items() if k in ("type", "properties", "required")}
        out.append({"toolSpec": {"name": tool["name"], "description": tool["description"], "inputSchema": {"json": schema}}})
    return out


class BedrockClient:
    def __init__(self, client: Any | None = None):
        self._client = client
        self._lock = threading.Lock()

    def _runtime(self):
        with self._lock:
            if self._client is None:
                self._client = boto3.client("bedrock-runtime", region_name=settings.bedrock_region,
                                            config=Config(retries={"mode": "adaptive", "total_max_attempts": 5},
                                                          connect_timeout=10, read_timeout=120))
        return self._client

    async def stream(self, *, model: str, system: str, history: list[dict], tools: list[dict],
                     max_tokens: int, emit, meta: dict) -> Message:
        request = {"modelId": model, "messages": _messages(history, strip_tools=not tools), "system": [{"text": system}],
                   "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0.0}}
        if tools:
            request["toolConfig"] = {"tools": _tools(tools)}
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stopped = threading.Event()
        stream_holder: list[Any] = []

        def send(item):
            if not stopped.is_set():
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:  # loop closed after cancellation
                    pass

        def read_stream():
            stream = None
            try:
                response = self._runtime().converse_stream(**request)
                stream = response["stream"]
                stream_holder.append(stream)
                send(("headers", response.get("ResponseMetadata", {})))
                for event in stream:
                    if stopped.is_set():
                        break
                    send(("event", event))
            except Exception as e:
                send(("error", e))
            finally:
                if stream is not None and hasattr(stream, "close"):
                    stream.close()
                send(("end", None))

        task = asyncio.create_task(asyncio.to_thread(read_stream))
        started = time.monotonic()
        blocks: dict[int, dict] = {}
        usage = Usage()
        stop_reason = None
        try:
            while True:
                kind, value = await queue.get()
                if kind == "end":
                    break
                if kind == "error":
                    raise value
                if kind == "headers":
                    meta["request_id"] = value.get("RequestId")
                    meta["headers_ms"] = int((time.monotonic() - started) * 1000)
                    continue
                ev = value
                if "contentBlockStart" in ev:
                    start = ev["contentBlockStart"]
                    index = start["contentBlockIndex"]
                    tool = start.get("start", {}).get("toolUse")
                    if tool:
                        blocks[index] = {"type": "tool_use", "id": tool["toolUseId"], "name": tool["name"], "raw": ""}
                        await emit("on_tool_input_start", tool["toolUseId"], tool["name"])
                elif "contentBlockDelta" in ev:
                    delta = ev["contentBlockDelta"]
                    index = delta["contentBlockIndex"]
                    data = delta["delta"]
                    meta.setdefault("ttft_ms", int((time.monotonic() - started) * 1000))
                    if "text" in data:
                        block = blocks.setdefault(index, {"type": "text", "text": ""})
                        block["text"] += data["text"]
                        await emit("on_text_delta", data["text"])
                    elif "toolUse" in data:
                        blocks[index]["raw"] += data["toolUse"].get("input", "")
                elif "messageStop" in ev:
                    stop_reason = ev["messageStop"]["stopReason"]
                elif "metadata" in ev:
                    u = ev["metadata"].get("usage", {})
                    usage = Usage(u.get("inputTokens", 0), u.get("outputTokens", 0),
                                  u.get("cacheReadInputTokens", 0), u.get("cacheWriteInputTokens", 0))
                elif any(k.endswith("Exception") for k in ev):
                    raise RuntimeError(f"Bedrock stream failed: {ev}")
            if stop_reason is None:
                raise RuntimeError("Bedrock stream ended without a final status")
            content = []
            for b in (blocks[k] for k in sorted(blocks)):
                if b["type"] == "text":
                    content.append(Block("text", text=b["text"]))
                else:
                    tool_input = json.loads(b["raw"] or "{}")
                    if not isinstance(tool_input, dict):
                        raise ValueError("Bedrock tool input must be an object")
                    content.append(Block("tool_use", id=b["id"], name=b["name"], input=tool_input))
            return Message(model, content, stop_reason, usage)
        finally:
            stopped.set()
            if not task.done():
                if stream_holder and hasattr(stream_holder[0], "close"):
                    await asyncio.to_thread(stream_holder[0].close)
                task.cancel()
