"""Time limits, turn savers and the shared chart. Slow parts are simulated with short sleeps."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from openai.types.chat.chat_completion import ChatCompletion

from percepteye_fhir_harness import Chart, fetch_chart, load_config, run_rollout
from percepteye_fhir_harness.fhir.client import FhirClient
from percepteye_fhir_harness.fhir.spec import load_tools_file

REPO = Path(__file__).resolve().parents[1]
PATIENT = "pt-PHI-1"
SEARCH = "fhir_condition_search_problems"


class Fhir:
    """Stub FHIR server: per-resource delay, failures and paging."""

    def __init__(self):
        self.delay, self.fail, self.endless, self.hits = 0.0, {}, set(), []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                parts = self.path.split("?")[0].split("/")
                resource = "Patient" if "Patient" in parts else parts[-1]
                stub.hits.append(("GET", resource))
                time.sleep(stub.delay)
                if stub.fail.get(resource, 0) > 0:
                    stub.fail[resource] -= 1
                    return self.send(503, {})
                if resource == "Patient":
                    return self.send(200, {"resourceType": "Patient", "gender": "female", "birthDate": "2020-01-02"})
                body = {"resourceType": "Bundle", "entry": [
                    {"resource": {"resourceType": resource, "id": "r1", "code": {"text": "Asthma"}, "status": "final"}}]}
                if resource in stub.endless:
                    body["link"] = [{"relation": "next", "url": f"{stub.url}/{resource}?page=2"}]
                self.send(200, body)

            def do_POST(self):
                stub.hits.append(("POST", self.path.split("/")[-1]))
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send(503, {})

            def send(self, status, body):
                data = json.dumps(body).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Retry-After", "3600")
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/r4"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fhir():
    stub = Fhir()
    yield stub
    stub.server.shutdown()


def config(tmp_path, url="http://127.0.0.1:9/r4", mode="tools_only", virtual=True, **rollout):
    return load_config(overrides={
        "model": {"backend": "openai", "model": "m", "base_url": "http://127.0.0.1:9/v1"},
        "fhir": {"backend": "open", "base_url": url, "virtual_writes": virtual,
                 "tools_file": str(REPO / "examples" / "tools.yaml")},
        "rollout": {"agent_mode": mode, "instruction": "Review the chart.", "job_dir": str(tmp_path), **rollout},
    })


def reply(content=None, call=None, finish=None):
    message = {"role": "assistant", "content": content}
    if call:
        name, args = call
        message["tool_calls"] = [
            {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
    return ChatCompletion.model_validate({
        "id": "r", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish or ("tool_calls" if call else "stop"), "message": message}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}})


HANG = object()


class LLM:
    """Replays replies; the last one repeats. HANG never returns."""

    def __init__(self, *turns, delay=0.0):
        self.turns, self.delay, self.requests, self.reconnects = list(turns), delay, [], 0
        self.chat = SimpleNamespace(completions=self)

    def reconnect(self):
        self.reconnects += 1

    async def create(self, **kwargs):
        self.requests.append(kwargs["messages"])
        turn = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        await asyncio.sleep(3600 if turn is HANG else self.delay)
        return turn


def run(cfg, llm, **kwargs):
    async def collect():
        return [e async for e in run_rollout(cfg, openai_client=llm, **kwargs)]

    started = time.monotonic()
    events = asyncio.run(collect())
    return events, time.monotonic() - started


def reason(events):
    return events[-1]["terminating_reason"]


def nudges(events):
    return [e["message"] for e in events if e["type"] == "nudge"]


# --- nothing waits forever ---


def test_hung_model_call_ends_at_the_rollout_deadline(tmp_path):
    events, took = run(config(tmp_path, wallclock_cap_s=1), LLM(HANG))
    assert reason(events) == "wallclock"
    assert took < 2


def test_hung_model_call_is_retried_on_a_new_connection(tmp_path):
    llm = LLM(HANG, reply("done"))
    events, took = run(config(tmp_path, llm_timeout_s=0.3), llm)
    assert reason(events) == "final_answer"
    assert llm.reconnects == 1
    assert took < 2


def test_model_that_never_answers_fails_after_its_attempts(tmp_path):
    llm = LLM(HANG)
    events, _ = run(config(tmp_path, llm_timeout_s=0.2), llm)
    assert reason(events) == "fatal"
    assert len(llm.requests) == 2


def test_code_that_never_finishes_is_cut_off_at_the_deadline(tmp_path):
    llm = LLM(reply(call=("code_exec", {"code": "import time; time.sleep(3600)"})))
    events, took = run(config(tmp_path, mode="code_exec_only", wallclock_cap_s=6), llm)
    assert reason(events) == "wallclock"
    assert took < 15


def test_endless_direct_search_is_cut_off(tmp_path, fhir):
    fhir.delay, fhir.endless = 1.5, {"Condition"}
    llm = LLM(reply(call=(SEARCH, {"patient": PATIENT, "page_limit": 1000})), reply("done"))
    events, took = run(config(tmp_path, fhir.url, code_exec_timeout_s=5), llm)
    result = next(e["result"] for e in events if e["type"] == "tool_result")
    assert "timed out" in result or '"truncated": true' in result
    assert took < 10  # includes waiting for the search thread to stop


def test_model_is_told_to_finish_before_time_runs_out(tmp_path, fhir):
    llm = LLM(reply(call=(SEARCH, {"patient": PATIENT})), delay=0.3)
    cfg = config(tmp_path, fhir.url, wallclock_cap_s=2, wrap_up_at=0.4, max_main_turns=100)
    events, _ = run(cfg, llm)
    assert nudges(events) == [cfg.rollout.wrap_up_hint]


# --- no wasted turns ---


def test_cut_off_reply_is_not_taken_as_the_answer(tmp_path):
    cfg = config(tmp_path)
    events, _ = run(cfg, LLM(reply("Let me th", finish="length"), reply("Full answer")))
    assert reason(events) == "final_answer"
    assert nudges(events) == [cfg.rollout.truncated_hint]
    events, _ = run(cfg, LLM(reply("Let me th", finish="length")))
    assert reason(events) == "truncated"


def test_answer_without_reading_the_chart_is_sent_back_once(tmp_path):
    llm = LLM(reply("Looks fine"))
    events, _ = run(config(tmp_path, require_tool_use=True), llm)
    assert reason(events) == "final_answer"
    assert len(llm.requests) == 2


def test_direct_search_in_code_exec_mode_runs_instead_of_being_refused(tmp_path, fhir):
    tricky = "it's \"quoted\" \\ ünï"
    llm = LLM(
        reply(call=(SEARCH, {"patient": tricky})),
        reply(call=("code_exec", {"code": "print(len(last_result['entries']), 'kept')"})),
        reply("done"),
    )
    events, _ = run(config(tmp_path, fhir.url, mode="code_exec_only"), llm)
    first, second = [e["result"] for e in events if e["type"] == "tool_result"]
    assert "Asthma" in first and "error" not in first.lower()
    assert "1 kept" in second


def test_direct_write_is_still_refused_in_code_exec_mode(tmp_path, fhir):
    llm = LLM(reply(call=("fhir_medication_request_create", {"patient_reference": "p"})), reply("done"))
    events, _ = run(config(tmp_path, fhir.url, mode="code_exec_only", ), llm)
    assert "not allowed" in next(e["result"] for e in events if e["type"] == "tool_result")


def test_direct_write_file_finishes_the_rollout(tmp_path):
    llm = LLM(reply(call=("write_file", {"file_path": "/workspace/output/a.txt", "content": "note"})))
    events, _ = run(config(tmp_path, mode="code_exec_only"), llm)
    assert reason(events) == "write_file_complete"
    assert len(llm.requests) == 1
    assert (tmp_path / "workspace/output/a.txt").read_text() == "note"


# --- shared chart ---


def test_chart_searches_run_in_parallel_and_reach_model_and_sandbox(tmp_path, fhir):
    fhir.delay = 0.4
    cfg = config(tmp_path, fhir.url, mode="code_exec_only")
    chart = asyncio.run(fetch_chart(cfg, PATIENT))
    assert not chart.errors
    assert len(fhir.hits) >= 8
    assert chart.seconds < 1.2  # one after another would be over 3s

    llm = LLM(reply(call=("code_exec", {"code": f"print(chart['patient']['gender'], len(chart['{SEARCH}']['entries']))"})),
              reply("done"))
    events, _ = run(cfg, llm, chart=chart)
    assert "female 1" in next(e["result"] for e in events if e["type"] == "tool_result")
    assert "Asthma" in llm.requests[0][1]["content"]


def test_missing_chart_data_is_flagged_not_hidden(tmp_path, fhir):
    fhir.fail, fhir.endless = {"Procedure": 99}, {"Condition"}
    chart = asyncio.run(fetch_chart(config(tmp_path, fhir.url), PATIENT))
    text = chart.summary()
    assert "### fhir_procedure_search_orders: FAILED (HTTP 503)" in text
    assert f"### {SEARCH} (3 entries, INCOMPLETE" in text
    assert PATIENT not in json.dumps(chart.errors)


def test_chart_summary_counts_what_it_leaves_out():
    entries = [{"resourceType": "Condition", "id": str(i), "code": {"text": "Asthma"}} for i in range(500)]
    text = Chart("p", {SEARCH: {"entries": entries}}).summary(max_chars=2000)
    assert len(text) < 2500
    shown = text.count("Asthma")
    assert f"[{500 - shown} older entries not shown here]" in text


def test_slow_chart_search_does_not_hold_up_the_rest(tmp_path, fhir):
    fhir.delay = 3
    started = time.monotonic()
    chart = asyncio.run(fetch_chart(config(tmp_path, fhir.url), PATIENT, timeout_s=0.3))
    assert time.monotonic() - started < 2
    assert set(chart.errors.values()) == {"TimeoutError"}


# --- FHIR retries ---


def test_reads_are_retried_and_writes_are_not(tmp_path, fhir):
    cfg = config(tmp_path, fhir.url, virtual=False)
    client = FhirClient(cfg.fhir)
    specs = {s.name: s for s in load_tools_file(cfg.fhir.tools_file)}
    fhir.fail = {"Condition": 2}
    started = time.monotonic()
    assert client.call(specs[SEARCH], {"patient": PATIENT})["total"] == 1
    assert time.monotonic() - started < 5  # ignores the server's Retry-After: 3600
    with pytest.raises(requests.HTTPError):
        client.call(specs["fhir_communication_create_message"], {"patient_reference": "p", "message_text": "x"})
    assert [h for h in fhir.hits if h[0] == "POST"] == [("POST", "Communication")]


def test_turns_report_where_time_went(tmp_path):
    events, _ = run(config(tmp_path), LLM(reply("done"), delay=0.2))
    turn = next(e for e in events if e["type"] == "assistant")
    assert 0.2 <= turn["model_s"] < 1
    assert (turn["prompt_tokens"], turn["completion_tokens"]) == (7, 3)
    assert turn["loop_lag_s"] < 0.2
