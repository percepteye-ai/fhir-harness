"""Tinker startup: one shared load per checkpoint, off the event loop, recoverable."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from percepteye_fhir_harness.llm import tinker_sampling as ts

LOAD_S = 0.3


class FakeTinker:
    """Stands in for the tinker SDK, with blocking construction like the real one."""

    def __init__(self):
        self.sessions = 0
        self.load_threads: set = set()
        self.connect_error = None
        self.stale_sessions: set = set()
        self.types = SimpleNamespace(
            ModelInput=SimpleNamespace(from_ints=list), SamplingParams=lambda **kw: kw
        )

    def ServiceClient(self, api_key):
        self.sessions += 1
        self.load_threads.add(threading.current_thread())
        time.sleep(LOAD_S)
        session = self.sessions

        async def sample_async(**_):
            if session in self.stale_sessions:
                raise RuntimeError("session expired")
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2], stop_reason="stop")])

        async def create_sampling_client_async(model_path):
            if self.connect_error:
                raise self.connect_error
            return SimpleNamespace(sample_async=sample_async)

        return SimpleNamespace(create_sampling_client_async=create_sampling_client_async)

    def get_tokenizer(self, name):
        self.load_threads.add(threading.current_thread())
        time.sleep(LOAD_S)
        return SimpleNamespace(apply_chat_template=lambda *a, **k: [1, 2, 3])

    def get_renderer(self, *args, **kwargs):
        self.load_threads.add(threading.current_thread())
        return SimpleNamespace(
            parse_response=lambda tokens: ({}, True),
            to_openai_message=lambda parsed: {"role": "assistant", "content": "ok"},
        )


@pytest.fixture
def sdk(monkeypatch):
    fake = FakeTinker()
    monkeypatch.setattr(ts, "_require_tinker", lambda: (fake, fake, fake.get_tokenizer))
    monkeypatch.setattr(ts, "_shared", {})
    return fake


def client(sampler_path="tinker://ckpt"):
    return ts.TinkerSamplingChatClient(
        sampler_path=sampler_path, api_key="k", base_model="b", renderer_name="r"
    )


async def ask(c):
    reply = await c.create(messages=[{"role": "user", "content": "hi"}])
    return reply.choices[0].message.content


def test_concurrent_rollouts_share_one_load(sdk):
    async def scenario():
        return await asyncio.gather(*(ask(client()) for _ in range(5)))

    assert asyncio.run(scenario()) == ["ok"] * 5
    assert sdk.sessions == 1
    assert asyncio.run(ask(client())) == "ok"  # a later request, on another event loop
    assert sdk.sessions == 1


def test_checkpoints_do_not_share_a_client(sdk):
    asyncio.run(ask(client("tinker://a")))
    asyncio.run(ask(client("tinker://b")))
    assert sdk.sessions == 2


def test_loading_does_not_block_the_event_loop(sdk):
    async def scenario():
        task = asyncio.ensure_future(ask(client()))
        ticks = 0
        while not task.done():
            await asyncio.sleep(0.01)
            ticks += 1
        return ticks

    assert asyncio.run(scenario()) >= 5
    assert threading.main_thread() not in sdk.load_threads


def test_failed_load_is_reported_then_retried(sdk):
    sdk.connect_error = ConnectionError("down")
    with pytest.raises(ConnectionError):
        asyncio.run(ask(client()))
    sdk.connect_error = None
    assert asyncio.run(ask(client())) == "ok"


def test_stale_session_is_replaced(sdk):
    asyncio.run(ask(client()))
    sdk.stale_sessions.add(1)
    assert asyncio.run(ask(client())) == "ok"
    assert sdk.sessions == 2
    assert asyncio.run(ask(client())) == "ok"
    assert sdk.sessions == 2


def test_cancelled_rollout_does_not_cancel_the_load(sdk):
    async def scenario():
        first = asyncio.ensure_future(ask(client()))
        await asyncio.sleep(0.05)
        second = asyncio.ensure_future(ask(client()))
        await asyncio.sleep(0.05)
        first.cancel()
        return await second

    assert asyncio.run(scenario()) == "ok"
    assert sdk.sessions == 1
