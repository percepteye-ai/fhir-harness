"""Report endpoint: one request, every section, inside the limit."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

import services.backend.app as backend
from percepteye_fhir_harness import SectionResult


async def events(response):
    return [json.loads(chunk[len("data: "):]) async for chunk in response.body_iterator]


def fake_sections(seen, gate=None, error=None):
    async def fake(cfg, patient_id, sections):
        seen.append((patient_id, sections))
        try:
            if gate:
                await gate.wait()
            if error:
                raise error
            for i, name in enumerate(sections):
                yield SectionResult(name, "timeout" if i == 0 else "complete", None if i == 0 else "text", 1.0)
        finally:
            seen.append("closed")

    return fake


@pytest.fixture(autouse=True)
def slots(monkeypatch):
    monkeypatch.setattr(backend, "_report_slots", asyncio.Semaphore(1))


def test_streams_each_section_then_done(monkeypatch):
    seen: list = []
    monkeypatch.setattr(backend, "run_sections", fake_sections(seen))

    async def scenario():
        return await events(await backend.report_run(backend.ReportRequest(patient_id="p-1", sections={"A": "a", "B": "b"})))

    got = asyncio.run(scenario())
    assert [e["type"] for e in got] == ["start", "section", "section", "done"]
    assert (got[1]["name"], got[1]["status"], got[2]["text"]) == ("A", "timeout", "text")
    assert (got[-1]["complete"], got[-1]["total"]) == (1, 2)
    assert seen[0] == ("p-1", {"A": "a", "B": "b"})


def test_sections_default_to_the_configured_file(monkeypatch, tmp_path):
    seen: list = []
    (tmp_path / "s.yaml").write_text("Mine: Do this.\n")
    monkeypatch.setattr(backend, "SECTIONS_FILE", str(tmp_path / "s.yaml"))
    monkeypatch.setattr(backend, "run_sections", fake_sections(seen))

    async def scenario():
        return await events(await backend.report_run(backend.ReportRequest(patient_id="p")))

    asyncio.run(scenario())
    assert seen[0] == ("p", {"Mine": "Do this."})


def test_full_server_refuses_at_once_and_playground_runs_do_not_count(monkeypatch):
    seen: list = []

    async def scenario():
        gate = asyncio.Event()
        monkeypatch.setattr(backend, "run_sections", fake_sections(seen, gate))
        monkeypatch.setattr(backend, "_run_slots", asyncio.Semaphore(0))  # Playground is full
        req = backend.ReportRequest(patient_id="p", sections={"A": "a"})
        late = await backend.report_run(req)  # accepted, but not reading its stream yet
        first = asyncio.ensure_future(events(await backend.report_run(req)))
        await asyncio.sleep(0.05)
        with pytest.raises(HTTPException) as refused:
            await backend.report_run(req)
        late_events = await events(late)
        gate.set()
        return refused.value, late_events, await first

    refused, late, first = asyncio.run(scenario())
    assert refused.status_code == 503 and refused.headers["Retry-After"]
    assert [e["type"] for e in late] == ["error"]
    assert first[-1]["type"] == "done"


def test_disconnect_stops_the_work_and_frees_the_slot(monkeypatch):
    seen: list = []

    async def scenario():
        monkeypatch.setattr(backend, "run_sections", fake_sections(seen, asyncio.Event()))
        response = await backend.report_run(backend.ReportRequest(patient_id="p", sections={"A": "a"}))
        reading = asyncio.ensure_future(events(response))
        await asyncio.sleep(0.05)
        reading.cancel()
        await asyncio.gather(reading, return_exceptions=True)
        return backend._report_slots.locked()

    assert asyncio.run(scenario()) is False
    assert seen[-1] == "closed"


def test_errors_do_not_leak_patient_urls(monkeypatch):
    monkeypatch.setattr(
        backend, "run_sections", fake_sections([], error=RuntimeError("GET https://fhir/Patient/secret-id"))
    )

    async def scenario():
        return await events(await backend.report_run(backend.ReportRequest(patient_id="p", sections={"A": "a"})))

    got = asyncio.run(scenario())
    assert got[-1] == {"type": "error", "message": "report failed (RuntimeError)"}


@pytest.mark.parametrize("bad", ["", "a/b", "x?y=1", "p" * 65])
def test_rejects_ids_that_are_not_fhir_ids(bad):
    with pytest.raises(ValidationError):
        backend.ReportRequest(patient_id=bad)
