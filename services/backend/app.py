"""FastAPI for PerceptEye FHIR Harness — health, live Playground SSE, and time-limited reports.

Every POST /api/playground/run can override system_prompt and instruction.
POST /api/report/run writes all sections of a report within sections.total_s.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import tempfile
import time
import uuid
from contextlib import aclosing, asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from percepteye_fhir_harness import load_config, run_rollout, run_sections
from percepteye_fhir_harness.prompts import default_system_prompt
from percepteye_fhir_harness.telemetry import setup_telemetry, shutdown_telemetry, telemetry_enabled

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pe_harness")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = os.environ.get("PE_CONFIG", str(REPO_ROOT / "examples" / "rollout.yaml"))

# Runs proceed in parallel, each with its own sandbox kernel; beyond this many, new runs queue.
MAX_CONCURRENT_RUNS = max(1, int(os.environ.get("PE_MAX_CONCURRENT_RUNS", "4")))
# The system_prompt event repeats the prompts the browser just sent; cap that echo.
ECHO_LIMIT_CHARS = 20_000

_run_slots = asyncio.Semaphore(MAX_CONCURRENT_RUNS)

# Default report sections (name: instruction), used when a request does not send its own.
SECTIONS_FILE = os.environ.get("PE_SECTIONS", str(REPO_ROOT / "examples" / "sections.yaml"))
# Reports have their own slots, so they never wait behind Playground runs. Beyond this many, a
# report is refused at once: time spent in a queue would break its time limit.
MAX_CONCURRENT_REPORTS = max(1, int(os.environ.get("PE_MAX_CONCURRENT_REPORTS", "4")))
_report_slots = asyncio.Semaphore(MAX_CONCURRENT_REPORTS)
_BUSY = "too many reports in progress, try again shortly"


def _warm_up_model() -> None:
    """Load the Tinker client before the first request needs it. Never blocks or fails startup."""
    try:
        cfg = _base_config()
        if cfg.model.backend == "tinker":
            from percepteye_fhir_harness.llm.tinker_sampling import TinkerSamplingChatClient

            TinkerSamplingChatClient.from_config(cfg).warm_up()
    except Exception as exc:  # noqa: BLE001
        logger.warning("model warm-up skipped: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    telemetry = setup_telemetry()
    logger.info(
        "PerceptEye FHIR Harness backend starting. config=%s telemetry=%s",
        DEFAULT_CONFIG,
        "on" if telemetry else "off",
    )
    _warm_up_model()
    yield
    shutdown_telemetry()


# Recent FastAPI versions export OTLP from OTEL_* on their own. setup_telemetry() owns export
# (the same pipeline as the CLI and sandbox), so FastAPI only contributes its HTTP spans.
_fastapi_options = (
    {"telemetry": {"auto_configure": False}} if "telemetry" in inspect.signature(FastAPI).parameters else {}
)
app = FastAPI(title="PerceptEye FHIR Harness", lifespan=lifespan, **_fastapi_options)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("PE_CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _base_config():
    path = Path(DEFAULT_CONFIG)
    return load_config(path if path.exists() else None)


class PlaygroundRequest(BaseModel):
    instruction: str = ""
    system_prompt: Optional[str] = None
    agent_mode: Optional[Literal["code_exec_only", "hybrid", "tools_only"]] = None
    tools_file: Optional[str] = None
    tools_yaml: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    presence_penalty: Optional[float] = None
    max_response_tokens: Optional[int] = None
    max_main_turns: Optional[int] = None
    enable_thinking: Optional[bool] = None
    virtual_writes: Optional[bool] = None


def _apply_request(cfg, req: PlaygroundRequest, tmp_tools: Optional[str]) -> None:
    if req.agent_mode:
        cfg.rollout.agent_mode = req.agent_mode
    if req.temperature is not None:
        cfg.rollout.temperature = req.temperature
    if req.top_p is not None:
        cfg.rollout.top_p = req.top_p
    if req.top_k is not None:
        cfg.rollout.top_k = req.top_k
    if req.presence_penalty is not None:
        cfg.rollout.presence_penalty = req.presence_penalty
    if req.max_response_tokens is not None:
        cfg.rollout.max_response_tokens = req.max_response_tokens
    if req.max_main_turns is not None:
        cfg.rollout.max_main_turns = req.max_main_turns
    if req.enable_thinking is not None:
        cfg.rollout.enable_thinking = req.enable_thinking
    if req.virtual_writes is not None:
        cfg.fhir.virtual_writes = req.virtual_writes
    if tmp_tools:
        cfg.fhir.tools_file = tmp_tools
    elif req.tools_file:
        cfg.fhir.tools_file = req.tools_file


def _health_payload() -> Dict[str, Any]:
    cfg = _base_config()
    tools_path = cfg.resolved_tools_file()
    return {
        "status": "ok",
        "service": "percepteye-fhir-harness",
        "llm_backend": cfg.model.backend,
        "model_configured": bool(
            (cfg.model.backend == "tinker" and cfg.model.sampler_path)
            or (cfg.model.base_url and cfg.model.model)
        ),
        "model": cfg.model.sampler_path if cfg.model.backend == "tinker" else (cfg.model.model or None),
        "fhir_backend": cfg.fhir.backend,
        "fhir_configured": bool(cfg.fhir.base_url),
        "tools_file": str(tools_path) if tools_path.exists() else None,
        "agent_mode": cfg.rollout.agent_mode,
        "telemetry_enabled": telemetry_enabled(),
    }


@app.get("/health")
@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return _health_payload()


@app.get("/api/prompts")
async def prompts(agent_mode: str = "code_exec_only") -> Dict[str, Any]:
    cfg = _base_config()
    mode = agent_mode or cfg.rollout.agent_mode
    return {
        "agent_mode": mode,
        "system_prompt": cfg.resolved_system_prompt()
        or default_system_prompt(mode, cfg.rollout.max_tool_result_chars),
        "instruction": cfg.resolved_instruction(),
    }


@app.post("/playground/run")
@app.post("/api/playground/run")
async def playground_run(req: PlaygroundRequest):
    tmp_path: Optional[str] = None
    if req.tools_yaml and req.tools_yaml.strip():
        fd, tmp_path = tempfile.mkstemp(prefix="pe-tools-", suffix=".yaml")
        os.close(fd)
        Path(tmp_path).write_text(req.tools_yaml)

    async def event_stream():
        if _run_slots.locked():
            message = f"{MAX_CONCURRENT_RUNS} runs in progress; waiting for one to finish…"
            yield _sse({"type": "queued", "message": message})
        async with _run_slots:
            try:
                cfg = _base_config()
                _apply_request(cfg, req, tmp_path)
                rollout_id = f"playground-{uuid.uuid4().hex[:8]}"
                if cfg.rollout.job_dir:  # a shared job_dir would mix concurrent runs' outputs
                    cfg.rollout.job_dir = str(Path(cfg.rollout.job_dir) / rollout_id)
                instruction = (req.instruction or "").strip() or cfg.resolved_instruction()
                system_prompt = req.system_prompt
                if system_prompt is None:
                    system_prompt = cfg.resolved_system_prompt()
                if not system_prompt:
                    system_prompt = default_system_prompt(
                        cfg.rollout.agent_mode, cfg.rollout.max_tool_result_chars
                    )
                yield _sse({"type": "preparing", "message": "starting rollout…"})
                async for event in run_rollout(
                    cfg,
                    instruction=instruction,
                    system_prompt=system_prompt,
                    rollout_id=rollout_id,
                ):
                    yield _sse(_trim_echo(event))
            except Exception as exc:  # noqa: BLE001
                logger.exception("playground run failed")
                yield _sse({"type": "error", "message": str(exc)})
            finally:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class ReportRequest(BaseModel):
    patient_id: str = Field(pattern=r"^[A-Za-z0-9.\-]{1,64}$")  # the FHIR id format
    sections: Optional[Dict[str, str]] = Field(default=None, min_length=1, max_length=12)


def _default_sections() -> Dict[str, str]:
    return yaml.safe_load(Path(SECTIONS_FILE).read_text())


@app.get("/api/report/sections")
async def report_sections() -> Dict[str, Any]:
    return {"sections": _default_sections(), "total_s": _base_config().sections.total_s}


@app.post("/api/report/run")
async def report_run(req: ReportRequest):
    """Stream one ``section`` event per section as each finishes, then ``done``."""
    if _report_slots.locked():
        raise HTTPException(503, _BUSY, headers={"Retry-After": "15"})
    cfg = _base_config()
    sections = req.sections or _default_sections()

    async def event_stream():
        if _report_slots.locked():  # filled up since the check above
            yield _sse({"type": "error", "message": _BUSY})
            return
        async with _report_slots:
            started, complete = time.monotonic(), 0
            yield _sse({"type": "start", "sections": list(sections), "total_s": cfg.sections.total_s})
            try:
                # aclosing: a client that disconnects also stops the model calls
                async with aclosing(run_sections(cfg, req.patient_id, sections)) as results:
                    async for result in results:
                        complete += result.status == "complete"
                        yield _sse({"type": "section", **asdict(result)})
            except Exception as exc:  # noqa: BLE001
                # Type only: FHIR error messages contain URLs with patient identifiers.
                logger.error("report failed: %s", type(exc).__name__)
                yield _sse({"type": "error", "message": f"report failed ({type(exc).__name__})"})
                return
            seconds = time.monotonic() - started
            logger.info("report done: %d of %d sections complete in %.1fs", complete, len(sections), seconds)
            yield _sse({"type": "done", "complete": complete, "total": len(sections), "seconds": seconds})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _trim_echo(event: Dict[str, Any]) -> Dict[str, Any]:
    if event.get("type") != "system_prompt":
        return event
    trimmed = dict(event)
    for key in ("system_prompt", "instruction"):
        text = trimmed.get(key)
        if isinstance(text, str) and len(text) > ECHO_LIMIT_CHARS:
            trimmed[key] = text[:ECHO_LIMIT_CHARS] + f"\n…[{len(text) - ECHO_LIMIT_CHARS:,} more chars not echoed]"
    return trimmed


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("services.backend.app:app", host="0.0.0.0", port=8010, reload=False)
