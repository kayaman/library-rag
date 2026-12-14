"""Bedrock streaming and research output handling, without AWS calls."""

import asyncio
import json

from rag.agent.bedrock import BedrockClient, _messages, _tools
from rag.agent.callbacks import AgentCallback, CallbackManager
from rag.agent.loop import Agent, Conversation
from rag.agent.tools import Tool, ToolOutput, _schema


class Runtime:
    def __init__(self, streams):
        self.streams = list(streams)
        self.requests = []

    def converse_stream(self, **request):
        self.requests.append(request)
        return {"stream": iter(self.streams.pop(0)), "ResponseMetadata": {"RequestId": "test-request"}}


def text_stream(text):
    return [{"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": text}}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 12, "outputTokens": 4}}}]


class Capture(AgentCallback):
    def __init__(self):
        self.text = ""
        self.calls = []

    async def on_text_delta(self, iteration, text):
        self.text += text

    async def on_tool_call(self, call):
        self.calls.append(call.name)


class Toolkit:
    def __init__(self):
        schema = _schema({"query": {"type": "string"}}, ["query"])
        self.tools = {"lookup": Tool("lookup", "keyword", "Find a passage", schema,
                                      lambda query: ToolOutput(f"found {query}"))}

    def definitions(self, web=True, oreilly=True):
        return [t.definition() for t in self.tools.values()]


def test_bedrock_streams_tool_calls_and_returns_search_answer():
    first = [{"messageStart": {"role": "assistant"}},
             {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "call1", "name": "lookup"}}}},
             {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"query":'}}}},
             {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '"saga"}'}}}},
             {"messageStop": {"stopReason": "tool_use"}}, {"metadata": {"usage": {"inputTokens": 8, "outputTokens": 3}}}]
    runtime = Runtime([first, text_stream("A saga coordinates steps.")])
    capture = Capture()
    conversation = Conversation()
    agent = Agent(Toolkit(), client=BedrockClient(runtime), provider="bedrock", system="Find facts")
    result = asyncio.run(agent.run(conversation, "What is a saga?", CallbackManager([capture])))
    assert result.answer == "A saga coordinates steps."
    assert capture.calls == ["lookup"] and capture.text == result.answer
    assert runtime.requests[0]["inferenceConfig"]["maxTokens"] > 0
    assert "additionalProperties" not in runtime.requests[0]["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert runtime.requests[1]["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"] == "found saga"


def test_bedrock_validates_and_retries_research_json():
    runtime = Runtime([text_stream('{"score":"wrong"}'), text_stream('{"score":7}')])
    fmt = {"type": "json_schema", "schema": _schema({"score": {"type": "integer"}}, ["score"])}
    agent = Agent(Toolkit(), client=BedrockClient(runtime), provider="bedrock", system="Review", output_format=fmt, tool_names=[])
    result = asyncio.run(agent.run(Conversation(), "Review this", CallbackManager([])))
    assert json.loads(result.answer) == {"score": 7}
    assert len(runtime.requests) == 2
    assert "toolConfig" not in runtime.requests[1]


def test_bedrock_forced_answer_flattens_tool_history_without_toolconfig():
    runtime = Runtime([text_stream("Forced answer.")])
    client = BedrockClient(runtime)

    async def emit(hook, *args):
        pass

    history = [{"role": "user", "content": "What is a saga?"},
               {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "lookup", "input": {"query": "saga"}}]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "found saga"}]}]
    message = asyncio.run(client.stream(model="m", system="Answer now", history=history, tools=[],
                                        max_tokens=100, emit=emit, meta={}))
    assert message.content[0].text == "Forced answer."
    request = runtime.requests[0]
    assert "toolConfig" not in request
    sent = json.dumps(request["messages"])
    assert '"toolResult"' not in sent and '"toolUse"' not in sent and "found saga" in sent


def test_bedrock_converts_saved_messages_and_filters_tool_schema():
    history = [{"role": "user", "content": "question"},
               {"role": "assistant", "content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "answer"}]}]
    assert _messages(history) == [{"role": "user", "content": [{"text": "question"}]},
                                  {"role": "assistant", "content": [{"text": "answer"}]}]
    assert _tools(Toolkit().definitions())[0]["toolSpec"]["name"] == "lookup"
