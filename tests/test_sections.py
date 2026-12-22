"""run_sections: every section answered or accounted for inside the limit."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from types import SimpleNamespace

import pytest

from percepteye_fhir_harness import Chart, cli, fetch_chart, run_sections
from test_latency import PATIENT, SEARCH, Fhir, config, fhir, reply  # noqa: F401

FIVE = {f"s{i}": f"Write part {i}." for i in range(5)}
CHART = Chart(PATIENT, {SEARCH: {"entries": [{"resourceType": "Condition", "code": {"text": "Asthma"}}]}})


class LLM:
    """Answers with (delay, reply), chosen by whether the call is the full or the short version."""

    def __init__(self, full, brief=(0, reply("short"))):
        self.full, self.brief, self.calls = full, brief, []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs):
        user = kwargs["messages"][1]["content"]
        short = "Time is short" in user
        self.calls.append(("brief" if short else "full", kwargs))
        delay, answer = self.brief if short else self.full
        await asyncio.sleep(delay)
        if isinstance(answer, Exception):
            raise answer
        return answer


def write(cfg, llm, sections=FIVE, chart=CHART):
    async def collect():
        return [r async for r in run_sections(cfg, PATIENT, sections, chart=chart, openai_client=llm)]

    started = time.monotonic()
    results = asyncio.run(collect())
    return results, time.monotonic() - started


@pytest.fixture
def cfg(tmp_path):
    c = config(tmp_path)
    c.sections.total_s, c.sections.backup_after_s, c.sections.chart_s = 1.0, 0.4, 0.5
    return c


def test_sections_run_together_with_one_call_each(cfg):
    llm = LLM((0.3, reply("full")))
    results, took = write(cfg, llm)
    assert sorted(r.name for r in results) == sorted(FIVE)
    assert {(r.status, r.text) for r in results} == {("complete", "full")}
    assert len(llm.calls) == 5
    assert took < 0.6
    for _, kwargs in llm.calls:
        assert "tools" not in kwargs
        assert kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_sections_share_the_chart_as_prompt_prefix(cfg):
    llm = LLM((0, reply("full")))
    write(cfg, llm)
    prefix = CHART.summary(cfg.sections.chart_chars, in_sandbox=False)
    assert "Asthma" in prefix
    assert all(k["messages"][1]["content"].startswith(prefix) for _, k in llm.calls)


def test_slow_section_falls_back_to_the_short_version(cfg):
    results, took = write(cfg, LLM((3600, None), (0.1, reply("short"))))
    assert {(r.status, r.text) for r in results} == {("brief", "short")}
    assert took < 1.3


def test_late_full_version_beats_the_short_one(cfg):
    results, _ = write(cfg, LLM((0.7, reply("full")), (0.05, reply("short"))))
    assert {r.status for r in results} == {"complete"}


def test_hung_model_still_ends_on_time_and_says_so(cfg):
    results, took = write(cfg, LLM((3600, None), (3600, None)))
    assert [(r.status, r.text) for r in results] == [("timeout", None)] * 5
    assert took < 1.3


@pytest.mark.parametrize("bad", [
    RuntimeError("down"), reply(""), reply("<tool_call>x"), reply(call=("code_exec", {"code": "1"})),
])
def test_unusable_reply_is_replaced_at_once(cfg, bad):
    results, took = write(cfg, LLM((0, bad)))
    assert {r.status for r in results} == {"brief"}
    assert took < 0.4  # did not wait for backup_after_s


def test_cut_off_reply_is_labelled_when_nothing_better_arrives(cfg):
    cut = reply("Findings: asth", finish="length")
    assert {r.status for r in write(cfg, LLM((0, cut)))[0]} == {"brief"}
    results, _ = write(cfg, LLM((0, cut), (0, RuntimeError("down"))))
    assert {(r.status, r.text) for r in results} == {("truncated", "Findings: asth")}


def test_errors_do_not_expose_message_text(cfg):
    results, _ = write(cfg, LLM((0, RuntimeError(PATIENT)), (0, RuntimeError(PATIENT))))
    assert {(r.status, r.error) for r in results} == {("failed", "RuntimeError")}


def test_no_section_is_written_without_a_chart(cfg):
    llm = LLM((0, reply("made up")))
    results, took = write(cfg, llm, chart=None)  # nothing listens at the configured server
    assert {(r.status, r.text) for r in results} == {("no_chart", None)}
    assert not llm.calls and took < 1.3
    results, _ = write(cfg, llm, chart=Chart(PATIENT, {"patient": {}}, {SEARCH: "HTTP 503"}))
    assert {r.status for r in results} == {"no_chart"}


def test_slow_chart_server_leaves_time_to_write(tmp_path, fhir):  # noqa: F811
    c = config(tmp_path, fhir.url)
    c.sections.total_s, c.sections.chart_s = 4, 2
    fhir.delay, fhir.endless = 0.6, {"Condition"}
    results, took = write(c, LLM((0.5, reply("full"))), chart=None)
    assert {r.status for r in results} == {"complete"}
    assert took < 3.5


def test_chart_always_includes_allergies_immunizations_encounters(tmp_path, fhir):  # noqa: F811
    chart = asyncio.run(fetch_chart(config(tmp_path, fhir.url), PATIENT))
    assert {"AllergyIntolerance", "Immunization", "Encounter"} <= chart.results.keys()


def test_note_text_is_read_but_only_from_our_own_server(tmp_path, monkeypatch, fhir):  # noqa: F811
    from percepteye_fhir_harness import chart as module

    def doc(**attachment):
        return {"resourceType": "DocumentReference", "content": [{"attachment": attachment}]}

    asked = []
    fake = SimpleNamespace(base="https://ehr.example/r4/", read=lambda kind, rid: (
        asked.append((kind, rid)) or {"data": base64.b64encode(b"from binary").decode()}))
    read = lambda d: module._note_text(fake, d)  # noqa: E731
    assert read(doc(contentType="text/html", data=base64.b64encode(b"<p>Wheeze &amp; cough</p>").decode())) == "Wheeze & cough"
    assert read(doc(contentType="text/plain", url="Binary/b1")) == "from binary"
    assert "NOT AVAILABLE" in read(doc(contentType="application/pdf", url="Binary/b2"))
    assert "NOT AVAILABLE" in read(doc(contentType="text/plain", url="https://evil.example/Binary/b3"))
    assert asked == [("Binary", "b1")]


def test_newest_findings_are_kept_when_space_runs_out():
    entries = [{"resourceType": "Observation", "effectiveDateTime": f"{y}-01-01", "code": {"text": "BMI"}} for y in range(1925, 2025)]
    allergy = {"resourceType": "AllergyIntolerance", "code": {"text": "Peanut"}, "criticality": "high",
               "reaction": [{"manifestation": [{"text": "Anaphylaxis"}]}]}
    text = Chart("p", {"labs": {"entries": entries}, "AllergyIntolerance": {"entries": [allergy]}}).summary(1500, in_sandbox=False)
    assert "2024-01-01" in text and "1925-01-01" not in text
    assert "older entries not shown here" in text
    assert len(text) < 1700
    assert "Peanut | criticality high | reaction Anaphylaxis" in text


def test_cli_writes_sections(tmp_path, monkeypatch, capsys):
    async def fake(cfg, patient, sections):
        from percepteye_fhir_harness import SectionResult
        for name in sections:
            yield SectionResult(name, "complete", "text", 1.0)

    async def ready(cfg):
        pass

    monkeypatch.setattr(cli, "run_sections", fake)
    monkeypatch.setattr(cli, "warm_up", ready)
    from test_latency import REPO
    with pytest.raises(SystemExit) as done:
        cli.main(["--config", str(REPO / "examples/rollout.yaml"), "--sections", str(REPO / "examples/sections.yaml"), "--patient", "p"])
    assert done.value.code == 0
    assert capsys.readouterr().out.count("| complete |") == 5
