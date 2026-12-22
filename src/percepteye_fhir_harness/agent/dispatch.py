"""Dispatch OpenAI tool calls to sandbox or FHIR client."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from ..config import FhirConfig
from ..fhir.client import FhirClient
from ..fhir.spec import ToolSpec
from ..sandbox.executor import ExecResult, TaskSandbox
from ..telemetry.genai import ToolSpan, execute_tool
from .registry import CODE_EXEC_SCHEMA, AgentMode

logger = logging.getLogger(__name__)

WRITE_FILE_DISPATCH_SENTINEL = "__WRITE_FILE_COMPLETE__"


def write_trajectory_entry(job_dir: Path, tool_name: str, input_args: dict, output_str: str) -> None:
    try:
        log_dir = job_dir / "logs" / "agent"
        log_dir.mkdir(parents=True, exist_ok=True)
        entry = json.dumps(
            {
                "type": "tool_call",
                "metadata": {
                    "tool_name": tool_name,
                    "input": input_args,
                    "output": output_str[:8000],
                },
            },
            default=str,
        )
        with open(log_dir / "trajectory.log", "a") as fh:
            fh.write(entry + "\n")
    except Exception as exc:
        logger.warning("Failed to write trajectory entry for %s: %s", tool_name, exc)


def _format_exec_result(res: ExecResult, max_chars: int = 6000) -> str:
    parts = []
    if res.status != "ok":
        parts.append(f"status={res.status}")
    if res.exception_type:
        parts.append(f"exception: {res.exception_type}: {res.exception_message}")
    if res.stdout:
        s = res.stdout
        if len(s) > max_chars:
            half = max_chars // 2
            s = (
                s[:half]
                + f"\n\n[OUTPUT TRUNCATED — {len(s)} chars total]\n\n"
                + s[-half:]
            )
        parts.append(s)
    if res.stderr and res.status != "ok":
        parts.append("stderr:\n" + res.stderr[: max_chars // 2])
    return "\n".join(parts) if parts else "(no output)"


def _search_code(tool_name: str, args: dict[str, Any]) -> str:
    return (
        f"last_result = {tool_name}(**json.loads({json.dumps(json.dumps(args))}))\n"
        "print(json.dumps({k: v for k, v in last_result.items() if k != 'entry'}, default=str))"
    )


def dispatch(
    tool_name: str,
    args: dict[str, Any],
    *,
    sandbox: Optional[TaskSandbox],
    job_dir: Path,
    fhir_cfg: FhirConfig,
    specs: list[ToolSpec],
    agent_mode: AgentMode = AgentMode.CODE_EXEC_ONLY,
    max_tool_result_chars: int = 6000,
    tool_call_id: Optional[str] = None,
    timeout_s: Optional[int] = None,
) -> str:
    spec = {s.name: s for s in specs}.get(tool_name)
    description = CODE_EXEC_SCHEMA["description"] if tool_name == "code_exec" else getattr(spec, "description", None)
    with execute_tool(tool_name, call_id=tool_call_id, description=description, arguments=args) as span:
        result = _run_tool(
            span,
            tool_name,
            args,
            spec,
            sandbox=sandbox,
            job_dir=job_dir,
            fhir_cfg=fhir_cfg,
            agent_mode=agent_mode,
            max_tool_result_chars=max_tool_result_chars,
            timeout_s=timeout_s,
        )
        span.set_result(result)
        return result


def _run_tool(
    span: ToolSpan,
    tool_name: str,
    args: dict[str, Any],
    spec: Optional[ToolSpec],
    *,
    sandbox: Optional[TaskSandbox],
    job_dir: Path,
    fhir_cfg: FhirConfig,
    agent_mode: AgentMode,
    max_tool_result_chars: int,
    timeout_s: Optional[int],
) -> str:
    is_fhir_or_file = tool_name != "code_exec"
    if (
        agent_mode == AgentMode.CODE_EXEC_ONLY
        and sandbox is not None
        and spec is not None
        and spec.kind == "fhir"
        and spec.method == "GET"
    ):
        # The model skipped code_exec. A search is harmless, so run it there instead of
        # refusing, which would cost a whole model turn.
        res = sandbox.execute(_search_code(tool_name, args), timeout_s=timeout_s)
        if res.status != "ok":
            span.fail(res.exception_type or res.status)
        return (
            "[Ran in the sandbox; the full result is in the variable `last_result`. Use code_exec next time.]\n"
            + _format_exec_result(res, max_chars=max_tool_result_chars)
        )
    if agent_mode == AgentMode.CODE_EXEC_ONLY and is_fhir_or_file and tool_name != "write_file":
        span.fail("tool_not_allowed")
        args_repr = ", ".join(f"{k}={v!r}" for k, v in list(args.items())[:3])
        return json.dumps({
            "error": (
                f"Direct tool call not allowed in code_exec_only mode. "
                f"Use code_exec instead:\n"
                f"  result = {tool_name}({args_repr})\n"
                f"  print(json.dumps(result, default=str))"
            )
        })

    if tool_name == "code_exec":
        if sandbox is None:
            span.fail("sandbox_unavailable")
            return json.dumps({"error": "code_exec unavailable in tools_only mode"})
        code = args.get("code", "")
        if not str(code).strip():
            span.fail("invalid_arguments")
            return json.dumps({"error": "code argument is empty"})
        res = sandbox.execute(code, timeout_s=timeout_s)
        if res.status != "ok":
            span.fail(res.exception_type or res.status)
        result = _format_exec_result(res, max_chars=max_tool_result_chars)
        if res.write_file_called:
            result = result + "\n" + WRITE_FILE_DISPATCH_SENTINEL
        return result

    if spec is None:
        span.fail("unknown_tool")
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    try:
        if timeout_s is not None:  # so a search the rollout gave up on does not keep paging
            limit = min(timeout_s, fhir_cfg.search_timeout_s)
            fhir_cfg = fhir_cfg.model_copy(update={"search_timeout_s": limit})
        client = FhirClient(fhir_cfg)
        result = client.call(spec, args, job_dir=str(job_dir))
        result_str = json.dumps(result, default=str)
        write_trajectory_entry(job_dir, tool_name, args, result_str[:8000])
        if len(result_str) > 10_000:
            result_str = (
                result_str[:10_000]
                + f"\n\n[OUTPUT TRUNCATED — showing first 10000 of {len(result_str)} chars.]"
            )
        if tool_name == "write_file" and agent_mode == AgentMode.CODE_EXEC_ONLY:
            result_str += "\n" + WRITE_FILE_DISPATCH_SENTINEL  # same ending as write_file in code_exec
        return result_str
    except Exception as exc:
        span.fail(exc)
        return json.dumps({"error": str(exc)})
