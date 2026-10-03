"""OpenTelemetry GenAI telemetry: span tree, attributes, metrics and PHI handling.

Rollouts run end to end against a scripted LLM and a stub FHIR server, exporting to
in-memory OpenTelemetry readers.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
from openai.types.completion_usage import CompletionUsage
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from percepteye_fhir_harness import load_config, run_rollout
from percepteye_fhir_harness.telemetry import genai

REPO = Path(__file__).resolve().parents[1]
PATIENT_ID = "pt-PHI-4471"  # must not reach telemetry unless content capture is on
AGENT_SPAN = "invoke_agent percepteye-fhir-agent"

_spans = InMemorySpanExporter()
_metrics = InMemoryMetricReader()


@pytest.fixture(scope="session", autouse=True)
def _otel_providers():
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(_spans))
    trace.set_tracer_provider(tracer_provider)
    metrics.set_meter_provider(MeterProvider(metric_readers=[_metrics]))


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    saved_env = dict(os.environ)  # run_rollout exports FHIR settings into os.environ
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    monkeypatch.setattr(genai, "_handler", None)  # re-read the content capture mode
    monkeypatch.setattr(genai, "_capture_content", None)
    _spans.clear()
    yield
    os.environ.clear()
    os.environ.update(saved_env)


class _FhirHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0].endswith("/Condition"):
            entries = [{"resource": {"resourceType": "Condition", "id": f"c{i}"}} for i in range(2)]
            self._send(200, {"resourceType": "Bundle", "type": "searchset", "entry": entries})
        else:
            self._send(404, {"resourceType": "OperationOutcome"})

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/fhir+json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def fhir_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FhirHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/r4"
    server.shutdown()


class FakeLLM:
    """OpenAI-shaped client replaying scripted completions (or raising scripted errors)."""

    def __init__(self, *turns):
        self._turns = list(turns)
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **_kwargs):
        turn = self._turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def completion(*, content=None, tool_calls=(), prompt_tokens=100, completion_tokens=20):
    calls = [
        ChatCompletionMessageFunctionToolCall(
            type="function", id=f"call_{i}", function=Function(name=name, arguments=json.dumps(args))
        )
        for i, (name, args) in enumerate(tool_calls)
    ]
    return ChatCompletion(
        id="resp-1",
        object="chat.completion",
        created=0,
        model="test-model-2026-10",
        choices=[
            Choice(
                index=0,
                finish_reason="tool_calls" if calls else "stop",
                message=ChatCompletionMessage(role="assistant", content=content, tool_calls=calls or None),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def search_conditions():
    return completion(tool_calls=[("fhir_condition_search_problems", {"patient": PATIENT_ID})])


def make_cfg(tmp_path, fhir_url, *, agent_mode="tools_only", model="test-model"):
    return load_config(
        overrides={
            "model": {"backend": "openai", "model": model, "base_url": "https://llm.example.com/v1"},
            "fhir": {
                "backend": "open",
                "base_url": fhir_url,
                "tools_file": str(REPO / "examples" / "tools.yaml"),
                "virtual_writes": True,
            },
            "rollout": {
                "agent_mode": agent_mode,
                "instruction": f"Review the chart of patient {PATIENT_ID}",
                "job_dir": str(tmp_path),
                "max_main_turns": 5,
            },
        }
    )


def run(cfg, llm):
    async def collect():
        return [event async for event in run_rollout(cfg, openai_client=llm)]

    return asyncio.run(collect())


def named(name):
    return [s for s in _spans.get_finished_spans() if s.name == name]


def one(name):
    matches = named(name)
    assert len(matches) == 1, f"expected one {name!r} span, got {[s.name for s in _spans.get_finished_spans()]}"
    return matches[0]


def exported_text():
    return "\n".join(s.to_json() for s in _spans.get_finished_spans())


def test_rollout_emits_genai_span_tree(tmp_path, fhir_url):
    llm = FakeLLM(search_conditions(), completion(content="Assessment done.", prompt_tokens=300, completion_tokens=40))
    events = run(make_cfg(tmp_path, fhir_url), llm)

    agent = one(AGENT_SPAN)
    chats = named("chat test-model")
    tool = one("execute_tool fhir_condition_search_problems")
    fhir = one("FHIR search Condition")

    assert len(chats) == 2
    assert agent.parent is None
    assert [c.parent.span_id for c in chats] == [agent.context.span_id] * 2
    assert tool.parent.span_id == agent.context.span_id
    assert fhir.parent.span_id == tool.context.span_id
    assert {s.context.trace_id for s in _spans.get_finished_spans()} == {agent.context.trace_id}

    trace_id = format(agent.context.trace_id, "032x")
    assert events[0]["type"] == "start" and events[0]["trace_id"] == trace_id
    assert events[-1]["type"] == "done" and events[-1]["trace_id"] == trace_id

    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert agent.attributes["gen_ai.agent.name"] == "percepteye-fhir-agent"
    assert agent.attributes["gen_ai.conversation.id"] == events[0]["rollout_id"]
    assert agent.attributes["gen_ai.request.model"] == "test-model"
    assert agent.attributes["gen_ai.usage.input_tokens"] == 400
    assert agent.attributes["gen_ai.usage.output_tokens"] == 60
    assert agent.attributes["percepteye.agent_mode"] == "tools_only"
    assert agent.attributes["percepteye.rollout.terminating_reason"] == "final_answer"
    assert agent.attributes["percepteye.rollout.turns"] == 2

    chat = chats[0].attributes
    assert chat["gen_ai.operation.name"] == "chat"
    assert chat["gen_ai.provider.name"] == "openai"
    assert chat["gen_ai.conversation.id"] == events[0]["rollout_id"]
    assert chat["gen_ai.request.model"] == "test-model"
    assert chat["gen_ai.response.model"] == "test-model-2026-10"
    assert chat["gen_ai.response.id"] == "resp-1"
    assert tuple(chat["gen_ai.response.finish_reasons"]) == ("tool_calls",)
    assert chat["gen_ai.usage.input_tokens"] == 100
    assert chat["gen_ai.usage.output_tokens"] == 20
    assert chat["gen_ai.request.temperature"] == 1.0
    assert chat["gen_ai.request.top_k"] == 20
    assert chat["server.address"] == "llm.example.com"
    assert chat["server.port"] == 443

    assert tool.attributes["gen_ai.operation.name"] == "execute_tool"
    assert tool.attributes["gen_ai.tool.call.id"] == "call_0"
    assert tool.attributes["gen_ai.tool.type"] == "function"

    assert fhir.kind == trace.SpanKind.CLIENT
    assert fhir.attributes["fhir.interaction"] == "search"
    assert fhir.attributes["fhir.resource_type"] == "Condition"
    assert fhir.attributes["fhir.backend"] == "open"
    assert tuple(fhir.attributes["fhir.search.params"]) == ("patient",)
    assert fhir.attributes["fhir.result.count"] == 2
    assert fhir.attributes["percepteye.tool.name"] == "fhir_condition_search_problems"


def test_content_is_not_recorded_by_default(tmp_path, fhir_url):
    run(make_cfg(tmp_path, fhir_url), FakeLLM(search_conditions(), completion(content="ok")))

    assert PATIENT_ID not in exported_text()
    for span in _spans.get_finished_spans():
        assert not any(
            key in span.attributes
            for key in (
                "gen_ai.input.messages",
                "gen_ai.output.messages",
                "gen_ai.system_instructions",
                "gen_ai.tool.call.arguments",
                "gen_ai.tool.call.result",
            )
        ), span.name


def test_content_capture_opt_in_records_semconv_messages(tmp_path, fhir_url, monkeypatch):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY")
    run(make_cfg(tmp_path, fhir_url), FakeLLM(search_conditions(), completion(content="Assessment done.")))

    second_chat = named("chat test-model")[1]
    inputs = json.loads(second_chat.attributes["gen_ai.input.messages"])
    assert [m["role"] for m in inputs] == ["system", "user", "assistant", "tool"]
    tool_call = inputs[2]["parts"][0]
    assert tool_call["type"] == "tool_call"
    assert tool_call["name"] == "fhir_condition_search_problems"
    assert tool_call["arguments"] == {"patient": PATIENT_ID}
    assert inputs[3]["parts"][0]["type"] == "tool_call_response"
    outputs = json.loads(second_chat.attributes["gen_ai.output.messages"])
    assert outputs[0]["parts"][0] == {"type": "text", "content": "Assessment done."}

    tool = one("execute_tool fhir_condition_search_problems")
    assert json.loads(tool.attributes["gen_ai.tool.call.arguments"]) == {"patient": PATIENT_ID}
    assert "Condition" in tool.attributes["gen_ai.tool.call.result"]

    agent = one(AGENT_SPAN)
    assert "clinical AI assistant" in agent.attributes["gen_ai.system_instructions"]
    definitions = json.loads(agent.attributes["gen_ai.tool.definitions"])
    assert "fhir_condition_search_problems" in {d["name"] for d in definitions}


def test_llm_failure_marks_spans_without_leaking_the_message(tmp_path, fhir_url):
    llm = FakeLLM(RuntimeError(f"upstream rejected prompt about {PATIENT_ID}"))
    events = run(make_cfg(tmp_path, fhir_url), llm)

    assert events[-1]["terminating_reason"] == "fatal"
    chat = one("chat test-model")
    agent = one(AGENT_SPAN)
    for span in (chat, agent):
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes["error.type"] == "RuntimeError"
    assert agent.attributes["percepteye.rollout.terminating_reason"] == "fatal"
    assert PATIENT_ID not in exported_text()


def test_fhir_http_error_records_status_not_url(tmp_path, fhir_url):
    lookup = completion(tool_calls=[("fhir_patient_search_demographics", {"identifier": PATIENT_ID})])
    run(make_cfg(tmp_path, fhir_url), FakeLLM(lookup, completion(content="not found")))

    fhir = one("FHIR search Patient")
    assert fhir.status.status_code == StatusCode.ERROR
    assert fhir.attributes["http.response.status_code"] == 404
    assert fhir.attributes["error.type"] == "404"
    tool = one("execute_tool fhir_patient_search_demographics")
    assert tool.status.status_code == StatusCode.ERROR
    assert tool.attributes["error.type"] == "requests.exceptions.HTTPError"
    # requests embeds the request URL, query string included, in its error message.
    assert PATIENT_ID not in exported_text()


def test_abandoned_rollout_ends_as_cancelled(tmp_path, fhir_url):
    cfg = make_cfg(tmp_path, fhir_url)

    async def start_then_disconnect():
        events = run_rollout(cfg, openai_client=FakeLLM(search_conditions()))
        await events.__anext__()
        await events.aclose()

    asyncio.run(start_then_disconnect())

    agent = one(AGENT_SPAN)
    assert agent.attributes["percepteye.rollout.terminating_reason"] == "cancelled"
    assert agent.status.status_code != StatusCode.ERROR


def test_genai_client_metrics(tmp_path, fhir_url):
    run(make_cfg(tmp_path, fhir_url, model="metrics-model"), FakeLLM(completion(content="ok")))

    points = {
        metric.name: [p for p in metric.data.data_points if p.attributes.get("gen_ai.request.model") == "metrics-model"]
        for resource in _metrics.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    tokens = {p.attributes["gen_ai.token.type"]: p.sum for p in points["gen_ai.client.token.usage"]}
    assert tokens == {"input": 100, "output": 20}
    (duration,) = points["gen_ai.client.operation.duration"]
    assert duration.attributes["gen_ai.operation.name"] == "chat"
    assert duration.attributes["gen_ai.provider.name"] == "openai"


def test_code_exec_hands_trace_context_to_the_sandbox(tmp_path, fhir_url, monkeypatch):
    # Any configured exporter turns kernel-side telemetry on; console output goes to stderr.
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "console")
    code = "import os\nprint('traceparent=' + os.environ['TRACEPARENT'])"
    llm = FakeLLM(completion(tool_calls=[("code_exec", {"code": code})]), completion(content="done"))
    events = run(make_cfg(tmp_path, fhir_url, agent_mode="code_exec_only"), llm)

    tool = one("execute_tool code_exec")
    ctx = tool.context
    expected = f"traceparent=00-{ctx.trace_id:032x}-{ctx.span_id:016x}-{ctx.trace_flags:02x}"
    (result,) = [e["result"] for e in events if e["type"] == "tool_result"]
    assert expected in result
    # Kernel boot is part of the rollout, so its span nests under the agent.
    assert one("sandbox.start").parent.span_id == one(AGENT_SPAN).context.span_id
