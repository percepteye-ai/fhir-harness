"""Playground backend: concurrent runs, per-run job directories, capped prompt echo."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage

import services.backend.app as backend
from percepteye_fhir_harness import load_config, run_rollout

REPO = Path(__file__).resolve().parents[1]


def gated_rollout(gate: asyncio.Event, seen: list):
    """Stand-in for run_rollout that holds each run open until the gate is set."""

    async def fake(cfg, *, instruction, system_prompt, rollout_id):
        seen.append(cfg)
        yield {"type": "start", "rollout_id": rollout_id}
        yield {"type": "system_prompt", "system_prompt": system_prompt, "instruction": instruction}
        await gate.wait()
        yield {"type": "done", "rollout_id": rollout_id, "terminating_reason": "final_answer"}

    return fake


async def start_run(instruction="Review the chart."):
    response = await backend.playground_run(backend.PlaygroundRequest(instruction=instruction))
    return response.body_iterator


async def next_event(stream):
    chunk = await asyncio.wait_for(stream.__anext__(), timeout=5)
    return json.loads(chunk[len("data: "):])


async def drain(stream):
    return [json.loads(chunk[len("data: "):]) async for chunk in stream]


@pytest.fixture
def gate_and_seen(monkeypatch):
    seen: list = []
    gate = asyncio.Event()
    monkeypatch.setattr(backend, "run_rollout", gated_rollout(gate, seen))
    return gate, seen


def use_slots(monkeypatch, limit):
    monkeypatch.setattr(backend, "MAX_CONCURRENT_RUNS", limit)
    monkeypatch.setattr(backend, "_run_slots", asyncio.Semaphore(limit))


def test_runs_proceed_in_parallel(monkeypatch, gate_and_seen):
    gate, _ = gate_and_seen

    async def scenario():
        use_slots(monkeypatch, 2)
        first, second = await start_run(), await start_run()
        assert (await next_event(first))["type"] == "preparing"
        assert (await next_event(second))["type"] == "preparing"  # not queued behind the first
        gate.set()
        return await drain(first), await drain(second)

    first_events, second_events = asyncio.run(scenario())
    assert first_events[-1]["type"] == second_events[-1]["type"] == "done"


def test_runs_beyond_the_limit_queue_then_complete(monkeypatch, gate_and_seen):
    gate, _ = gate_and_seen

    async def scenario():
        use_slots(monkeypatch, 1)
        first, second = await start_run(), await start_run()
        assert (await next_event(first))["type"] == "preparing"
        assert (await next_event(second))["type"] == "queued"
        waiting = asyncio.ensure_future(next_event(second))
        await asyncio.sleep(0.05)
        assert not waiting.done()  # still waiting for a free slot
        gate.set()
        await drain(first)
        assert (await waiting)["type"] == "preparing"
        return await drain(second)

    assert asyncio.run(scenario())[-1]["type"] == "done"


def test_configured_job_dir_gets_a_subdirectory_per_run(monkeypatch, gate_and_seen, tmp_path):
    gate, seen = gate_and_seen
    cfg = load_config(REPO / "examples" / "rollout.yaml")
    cfg.rollout.job_dir = str(tmp_path)
    monkeypatch.setattr(backend, "_base_config", lambda: cfg.model_copy(deep=True))
    gate.set()

    async def scenario():
        use_slots(monkeypatch, 2)
        return await drain(await start_run()), await drain(await start_run())

    first, second = asyncio.run(scenario())
    run_ids = [events[1]["rollout_id"] for events in (first, second)]
    assert [c.rollout.job_dir for c in seen] == [str(tmp_path / run_id) for run_id in run_ids]
    assert run_ids[0] != run_ids[1]


def test_large_instruction_is_not_echoed_back_in_full(monkeypatch, gate_and_seen):
    gate, _ = gate_and_seen
    gate.set()

    async def scenario():
        use_slots(monkeypatch, 1)
        return await drain(await start_run("x" * 5_000_000))

    echo = next(e for e in asyncio.run(scenario()) if e["type"] == "system_prompt")
    assert len(echo["instruction"]) < backend.ECHO_LIMIT_CHARS + 100
    assert echo["instruction"].endswith("more chars not echoed]")


def test_rollout_does_not_modify_process_environment(tmp_path):
    answer = ChatCompletion(
        id="c", object="chat.completion", created=0, model="m",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="ok"))],
    )

    async def create(**_):
        return answer

    cfg = load_config(overrides={
        "model": {"backend": "openai", "model": "m", "base_url": "http://127.0.0.1:9/v1"},
        "fhir": {"backend": "open", "base_url": "http://127.0.0.1:9/r4", "tools_file": str(REPO / "examples" / "tools.yaml")},
        "rollout": {"agent_mode": "tools_only", "instruction": "hi", "job_dir": str(tmp_path)},
    })
    before = dict(os.environ)

    async def collect():
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return [e async for e in run_rollout(cfg, openai_client=client)]

    assert asyncio.run(collect())[-1]["terminating_reason"] == "final_answer"
    assert dict(os.environ) == before
