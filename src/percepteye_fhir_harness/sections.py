"""Write every section of a report within one time limit.

``run_rollout`` lets the model explore, at one model call per step. Here the harness gathers
the chart itself and each section is a single model call with no tools:

    0s              fetch the chart, all searches at once
    chart ready     one call per section, all at once
    backup_after_s  sections still waiting also ask for a short version
    total_s         stop; every section has a result, or a status saying why not

Nothing is made up to fill a gap: a section that ran out of time says so.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Mapping, Optional

from .chart import Chart, fetch_chart
from .config import HarnessConfig
from .llm import make_client, sampling_args
from .telemetry.genai import AgentTelemetry, record_completion

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a clinical AI assistant. The patient's chart data is in the user message.
You have no tools: do not call any, and do not write code.

- Your reply is the finished section and is shown as is. If the task says to save a file, reply with the file's content.
- Use only facts from the chart data. Never guess a value, date, diagnosis or medication.
- "FAILED", "INCOMPLETE" and "not shown" mean data is missing. If that matters to the section, say what could not be checked. Never report it as absent.
- Be concise and start with the most important findings."""
_BRIEF = "\n\nTime is short. Reply with only the most important findings, in at most 200 words."


@dataclass
class SectionResult:
    name: str
    # complete: the full section
    # brief: the short version, because the full one was not ready in time
    # truncated: cut off at max_tokens
    # timeout, failed, no_chart: no text
    status: str
    text: Optional[str] = None
    seconds: float = 0.0  # since the request started
    error: Optional[str] = None


_RANK = {"complete": 3, "brief": 2, "truncated": 1}


async def warm_up(cfg: HarnessConfig) -> None:
    """Call when your service boots, so the first request does not wait for the model client."""
    client, _ = make_client(_model_cfg(cfg))
    if hasattr(client, "ready"):
        await client.ready()


async def run_sections(
    cfg: HarnessConfig,
    patient_id: str,
    sections: Mapping[str, str],
    *,
    chart: Optional[Chart] = None,
    system_prompt: Optional[str] = None,
    openai_client: Optional[Any] = None,
) -> AsyncIterator[SectionResult]:
    """Yield one result per section (name -> instruction) as each finishes, all within
    ``cfg.sections.total_s``."""
    limits = cfg.sections
    started = time.monotonic()
    deadline = started + limits.total_s
    cfg = _model_cfg(cfg)
    if openai_client is not None:
        client, model = openai_client, cfg.model.model or cfg.model.sampler_path
    else:
        client, model = make_client(cfg)  # starts loading, if needed, during the chart fetch

    if chart is None:
        chart = await fetch_chart(cfg, patient_id, timeout_s=min(limits.chart_s, limits.total_s))
    if not chart.results.keys() - {"patient"}:  # demographics alone are not enough to write from
        for name in sections:
            yield SectionResult(name, "no_chart", None, time.monotonic() - started, "no chart data could be read")
        return

    # The chart comes first and is identical in every section, so the server can reuse the prefix.
    shared = chart.summary(limits.chart_chars, in_sandbox=False)
    run_id = f"sections-{uuid.uuid4().hex[:8]}"

    async def write(name: str, instruction: str) -> SectionResult:
        user = f"{shared}\n\n# Your task: {name}\n\n{instruction.strip()}"
        writer = _Writer(cfg, client, model, system_prompt or SYSTEM_PROMPT, user, f"{run_id}-{name}")
        result = await writer.run(started + limits.backup_after_s, deadline)
        result.name, result.seconds = name, time.monotonic() - started
        logger.info("run=%s section=%s status=%s seconds=%.1f", run_id, name, result.status, result.seconds)
        return result

    tasks = [asyncio.ensure_future(write(name, text)) for name, text in sections.items()]
    try:
        for next_done in asyncio.as_completed(tasks):
            yield await next_done
    finally:
        for task in tasks:
            task.cancel()


class _Writer:
    """One section: a full attempt, and a short one alongside it if the full one is slow or fails."""

    def __init__(self, cfg: HarnessConfig, client: Any, model: str, system: str, user: str, run_id: str):
        self._cfg, self._client, self._model = cfg, client, model
        self._system, self._user = system, user
        self._telemetry = AgentTelemetry(
            rollout_id=run_id,
            provider="tinker" if cfg.model.backend == "tinker" else "openai",
            model=model,
            base_url=cfg.model.base_url,
            rollout=cfg.rollout,
            system_prompt=system,
            instruction=user,
            tools=[],
        )

    async def run(self, backup_at: float, deadline: float) -> SectionResult:
        limits = self._cfg.sections
        best = SectionResult("", "timeout", error=f"no answer within {limits.total_s:g}s")
        running = {asyncio.ensure_future(self._ask(self._user, limits.max_tokens, "complete"))}
        backup_sent = False
        reason = None
        try:
            while running:
                until = deadline if backup_sent else min(backup_at, deadline)
                done, running = await asyncio.wait(
                    running, timeout=max(0.0, until - time.monotonic()), return_when=asyncio.FIRST_COMPLETED
                )
                for result in (task.result() for task in done):
                    if _RANK.get(result.status, 0) > _RANK.get(best.status, 0) or best.status == "timeout":
                        best = result
                if best.status == "complete" or time.monotonic() >= deadline:
                    break
                if not backup_sent:  # the full attempt is slow, failed or was cut off
                    backup_sent = True
                    running.add(
                        asyncio.ensure_future(self._ask(self._user + _BRIEF, limits.backup_max_tokens, "brief"))
                    )
            if best.status == "failed" and running:
                best = SectionResult("", "timeout", error=best.error)
            reason = best.status
            return best
        finally:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            self._telemetry.end(terminating_reason=reason, turns=1 + backup_sent, final_text=best.text)

    async def _ask(self, user: str, max_tokens: int, status: str) -> SectionResult:
        """One model call. Errors become a ``failed`` result, so they never stop other sections."""
        messages = [{"role": "system", "content": self._system}, {"role": "user", "content": user}]
        began = time.monotonic()
        try:
            with self._telemetry.chat(messages) as chat:
                reply = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    **{**sampling_args(self._cfg.rollout), "max_tokens": max_tokens},
                )
                record_completion(chat, reply)
        except Exception as exc:  # noqa: BLE001
            logger.warning("section model call failed: %s", type(exc).__name__)
            return SectionResult("", "failed", error=type(exc).__name__)
        choice, usage = reply.choices[0], reply.usage
        logger.info(
            "section call=%s model_s=%.2f prompt_tokens=%s completion_tokens=%s finish=%s",
            status, time.monotonic() - began, usage and usage.prompt_tokens, usage and usage.completion_tokens,
            choice.finish_reason,
        )
        text = (choice.message.content or "").strip()
        if choice.message.tool_calls or not text or "<tool_call>" in text:
            return SectionResult("", "failed", error="the model tried to use a tool or gave no text")
        return SectionResult("", "truncated" if choice.finish_reason == "length" else status, text)


def _model_cfg(cfg: HarnessConfig) -> HarnessConfig:
    cfg = cfg.model_copy(deep=True)
    cfg.rollout.enable_thinking = cfg.sections.enable_thinking
    return cfg
