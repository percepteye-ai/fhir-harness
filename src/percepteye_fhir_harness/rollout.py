"""Streaming clinical agent rollout."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from openai import AsyncOpenAI

from .agent.dispatch import WRITE_FILE_DISPATCH_SENTINEL, dispatch
from .agent.registry import AgentMode, openai_tools
from .chart import Chart
from .config import FhirConfig, HarnessConfig
from .fhir.spec import load_tools_file
from .prompts import default_system_prompt
from .sandbox.executor import SandboxConfig, TaskSandbox
from .telemetry.genai import AgentTelemetry, record_completion

logger = logging.getLogger(__name__)


def _choice_to_dict(choice: Any) -> Dict[str, Any]:
    msg = choice.message
    d: Dict[str, Any] = {"role": msg.role or "assistant"}
    if msg.content:
        d["content"] = msg.content
    if msg.tool_calls:
        d["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
    if not d.get("content") and not d.get("tool_calls"):
        d["content"] = ""
    return d


def _to_api_messages(messages_and_choices: List[Any]) -> List[Dict[str, Any]]:
    result = []
    for msg in messages_and_choices:
        if hasattr(msg, "finish_reason"):
            result.append(_choice_to_dict(msg))
        else:
            result.append(msg)
    return result


def _extract_thinking(msg: Any) -> str:
    return (
        getattr(msg, "reasoning_content", None)
        or (getattr(msg, "model_extra", None) or {}).get("reasoning_content", "")
        or ""
    )


def _fhir_env(fhir: FhirConfig, tools_file: Path, job_dir: Path) -> dict[str, str]:
    env = {
        "PE_FHIR_BACKEND": fhir.backend,
        "FHIR_BACKEND": "healthlake" if fhir.backend == "aws" else "open",
        "PE_FHIR_BASE_URL": fhir.base_url,
        "FHIR_BASE_URL": fhir.base_url,
        "PE_TOOLS_FILE": str(tools_file),
        "JOB_DIR": str(job_dir),
        "VIRTUAL_FHIR_MODE": "1" if fhir.virtual_writes else "0",
        "AWS_DEFAULT_REGION": fhir.region,
    }
    if fhir.backend == "aws":
        env["HEALTHLAKE_URL"] = fhir.base_url
        if fhir.access_key_id:
            env["AWS_ACCESS_KEY_ID"] = fhir.access_key_id
        if fhir.secret_access_key:
            env["AWS_SECRET_ACCESS_KEY"] = fhir.secret_access_key
    env["PE_FHIR_TIMEOUT_S"] = str(fhir.timeout_s)
    env["PE_FHIR_SEARCH_TIMEOUT_S"] = str(fhir.search_timeout_s)
    env["PE_FHIR_READ_RETRIES"] = str(fhir.read_retries)
    if fhir.bearer_token:
        env["PE_FHIR_BEARER_TOKEN"] = fhir.bearer_token
    if fhir.api_key:
        env["PE_FHIR_API_KEY"] = fhir.api_key
    return {k: v for k, v in env.items() if v}


class _OutOfTime(Exception):
    """The rollout reached wallclock_cap_s during a model call."""


class _LoopLag:
    """Longest event-loop stall during a call: tells our own blocking apart from a slow model."""

    async def _watch(self) -> None:
        while True:
            before = time.monotonic()
            await asyncio.sleep(0.05)
            self.worst = max(self.worst, time.monotonic() - before - 0.05)

    def __enter__(self) -> "_LoopLag":
        self.worst = 0.0
        self._task = asyncio.ensure_future(self._watch())
        return self

    def __exit__(self, *exc: Any) -> None:
        self._task.cancel()


async def run_rollout(
    cfg: HarnessConfig,
    *,
    instruction: Optional[str] = None,
    system_prompt: Optional[str] = None,
    openai_client: Optional[Any] = None,
    rollout_id: Optional[str] = None,
    chart: Optional[Chart] = None,
) -> AsyncIterator[Dict[str, Any]]:
    r = cfg.rollout
    user = (instruction if instruction is not None else cfg.resolved_instruction()).strip()
    if not user:
        yield {"type": "error", "message": "instruction is required"}
        return

    sys_prompt = system_prompt if system_prompt is not None else cfg.resolved_system_prompt()
    if not sys_prompt:
        sys_prompt = default_system_prompt(r.agent_mode, r.max_tool_result_chars)

    tools_path = cfg.resolved_tools_file()
    specs = load_tools_file(tools_path)
    agent_mode = AgentMode(r.agent_mode)
    tools = openai_tools(agent_mode, specs)
    direct_searches = (
        set() if agent_mode == AgentMode.CODE_EXEC_ONLY
        else {s.name for s in specs if s.kind == "fhir" and s.method == "GET"}
    )

    rid = rollout_id or f"run-{uuid.uuid4().hex[:8]}"
    job_dir = Path(r.job_dir) if r.job_dir else Path.cwd() / "jobs" / rid
    job_dir.mkdir(parents=True, exist_ok=True)

    chart_file: Optional[Path] = None
    if chart is not None:
        in_sandbox = agent_mode != AgentMode.TOOLS_ONLY
        user += "\n\n" + chart.summary(r.chart_summary_chars, in_sandbox=in_sandbox)
        if in_sandbox:
            chart_file = (job_dir / "chart.json").resolve()
            chart.save(chart_file)

    if openai_client is not None:
        client = openai_client
        model_name = cfg.model.model or cfg.model.sampler_path
    elif cfg.model.backend == "tinker":
        from .llm.tinker_sampling import TinkerSamplingChatClient

        client = TinkerSamplingChatClient.from_config(cfg)
        client.warm_up()  # loads while the sandbox starts
        model_name = cfg.model.sampler_path or cfg.model.base_model
    else:
        client = AsyncOpenAI(base_url=cfg.model.base_url, api_key=cfg.model.api_key or "EMPTY")
        model_name = cfg.model.model

    messages_list: List[Any] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
    ]

    telemetry = AgentTelemetry(
        rollout_id=rid,
        provider="tinker" if cfg.model.backend == "tinker" else "openai",
        model=model_name,
        base_url=cfg.model.base_url,
        rollout=r,
        system_prompt=sys_prompt,
        instruction=user,
        tools=tools,
    )
    trace_ref = {"trace_id": telemetry.trace_id} if telemetry.trace_id else {}

    terminating_reason: Optional[str] = None
    n_turns = 0
    final_text: Optional[str] = None
    llm_error: Optional[Exception] = None
    exit_error: Optional[BaseException] = None
    sandbox: Optional[TaskSandbox] = None
    try:
        yield {
            "type": "start",
            "rollout_id": rid,
            "agent_mode": agent_mode.value,
            "model": model_name,
            "max_turns": r.max_main_turns,
            **trace_ref,
        }
        yield {"type": "system_prompt", "system_prompt": sys_prompt, "instruction": user}

        t0 = time.monotonic()
        deadline = t0 + r.wallclock_cap_s
        wrap_up_from = t0 + r.wallclock_cap_s * r.wrap_up_at
        wrap_up_sent = tools_used = tools_nudged = was_truncated = False
        model_s = tool_s = 0.0
        if agent_mode != AgentMode.TOOLS_ONLY:
            sbox_cfg = SandboxConfig(
                code_exec_timeout_s=r.code_exec_timeout_s,
                stdout_truncate_bytes=r.stdout_truncate_bytes,
                job_dir=str(job_dir),
                env=_fhir_env(cfg.fhir, tools_path, job_dir),
                chart_file=str(chart_file) if chart_file else None,
            )
            with telemetry.activate():
                sandbox = await asyncio.to_thread(lambda: TaskSandbox(sbox_cfg).__enter__())

        for turn_idx in range(r.max_main_turns):
            if time.monotonic() >= deadline:
                terminating_reason = "wallclock"
                break
            try:
                extra: Dict[str, Any] = {}
                if r.top_k and r.top_k > 0:
                    extra.setdefault("extra_body", {})["top_k"] = r.top_k
                if r.min_p > 0:
                    extra.setdefault("extra_body", {})["min_p"] = r.min_p
                if not r.enable_thinking:
                    extra.setdefault("extra_body", {}).setdefault("chat_template_kwargs", {})[
                        "enable_thinking"
                    ] = False
                api_messages = _to_api_messages(messages_list)
                call_started = time.monotonic()
                for attempt in range(1, r.llm_attempts + 1):
                    limit = min(r.llm_timeout_s, deadline - time.monotonic())
                    try:
                        with telemetry.chat(api_messages) as chat, _LoopLag() as lag:
                            completion = await asyncio.wait_for(
                                client.chat.completions.create(
                                    model=model_name,
                                    messages=api_messages,
                                    tools=tools,
                                    tool_choice="auto",
                                    temperature=r.temperature,
                                    top_p=r.top_p,
                                    presence_penalty=r.presence_penalty,
                                    max_tokens=r.max_response_tokens,
                                    **extra,
                                ),
                                timeout=max(0.0, limit),
                            )
                            record_completion(chat, completion)
                        break
                    except asyncio.TimeoutError:
                        logger.warning(
                            "rollout=%s turn=%d model call hit its %.0fs limit (attempt %d of %d)",
                            rid, turn_idx + 1, limit, attempt, r.llm_attempts,
                        )
                        if hasattr(client, "reconnect"):
                            client.reconnect()
                        if time.monotonic() >= deadline:
                            raise _OutOfTime from None
                        if attempt == r.llm_attempts:
                            raise TimeoutError(f"no reply within {limit:.0f}s, {attempt} attempts") from None
            except _OutOfTime:
                terminating_reason = "wallclock"
                break
            except Exception as exc:
                terminating_reason = "fatal"
                llm_error = exc
                yield {"type": "error", "turn": turn_idx, "message": f"LLM call failed: {exc}"}
                break

            choice = completion.choices[0]
            messages_list.append(choice)
            msg = choice.message
            tool_calls = msg.tool_calls or []
            n_turns = turn_idx + 1
            call_s = time.monotonic() - call_started
            model_s += call_s
            usage = completion.usage
            timing = {
                "model_s": round(call_s, 3),
                "loop_lag_s": round(lag.worst, 3),
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
            }
            logger.info(
                "rollout=%s turn=%d model_s=%.2f loop_lag_s=%.2f prompt_tokens=%s completion_tokens=%s finish=%s",
                rid, n_turns, call_s, lag.worst, timing["prompt_tokens"], timing["completion_tokens"],
                choice.finish_reason,
            )

            if not tool_calls:
                yield {
                    "type": "assistant",
                    "turn": turn_idx,
                    "text": msg.content or "",
                    "thinking": _extract_thinking(msg),
                    "tool_calls": [],
                    "finish_reason": choice.finish_reason,
                    **timing,
                }
                hint = None
                if choice.finish_reason == "length":  # cut off mid-thought, so not an answer
                    if was_truncated:
                        terminating_reason = "truncated"
                        break
                    was_truncated, hint = True, r.truncated_hint
                elif r.require_tool_use and chart is None and not tools_used and not tools_nudged:
                    tools_nudged, hint = True, r.use_tools_hint
                if hint and turn_idx < r.max_main_turns - 1:
                    messages_list.append({"role": "user", "content": hint})
                    yield {"type": "nudge", "turn": turn_idx, "message": hint}
                    continue
                if choice.finish_reason == "length":
                    terminating_reason = "truncated"
                    break
                terminating_reason = "final_answer"
                final_text = msg.content
                break

            tc_summaries = []
            for tc in tool_calls:
                try:
                    _a = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    _a = {}
                tc_summaries.append(f"{tc.function.name}({list(_a.keys())})")
            yield {
                "type": "assistant",
                "turn": turn_idx,
                "text": msg.content or "",
                "thinking": _extract_thinking(msg),
                "tool_calls": tc_summaries,
                "finish_reason": choice.finish_reason,
                **timing,
            }
            tools_used, was_truncated = True, False

            first_tool = True
            write_file_detected = False
            for tc in tool_calls:
                tool_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                if tool_name == "code_exec":
                    yield {"type": "code", "turn": turn_idx, "code": args.get("code", "")}
                tool_started = time.monotonic()
                # At least 5s, so an answer that arrives right at the deadline still gets saved.
                tool_limit = max(5, min(r.code_exec_timeout_s, int(deadline - tool_started)))
                with telemetry.activate():  # the thread inherits the context, nesting the tool span
                    work = asyncio.to_thread(
                        dispatch,
                        tool_name,
                        args,
                        sandbox=sandbox,
                        job_dir=job_dir,
                        fhir_cfg=cfg.fhir,
                        specs=specs,
                        agent_mode=agent_mode,
                        max_tool_result_chars=r.max_tool_result_chars,
                        tool_call_id=tc.id,
                        timeout_s=tool_limit,
                    )
                    if tool_name in direct_searches:  # paging and retries can outlast tool_limit
                        try:
                            result_str_full = await asyncio.wait_for(work, tool_limit)
                        except asyncio.TimeoutError:
                            result_str_full = json.dumps({"error": f"search timed out after {tool_limit}s"})
                    else:  # the sandbox enforces timeout_s; a write must not be abandoned halfway
                        result_str_full = await work
                call_s = time.monotonic() - tool_started
                tool_s += call_s
                logger.info("rollout=%s turn=%d tool=%s tool_s=%.2f", rid, n_turns, tool_name, call_s)
                if tool_name in ("code_exec", "write_file") and WRITE_FILE_DISPATCH_SENTINEL in result_str_full:
                    write_file_detected = True
                    result_str_full = result_str_full.replace("\n" + WRITE_FILE_DISPATCH_SENTINEL, "").replace(
                        WRITE_FILE_DISPATCH_SENTINEL, ""
                    )
                if first_tool:
                    result_str_full = r.turn_hint.format(turn=turn_idx + 1, max=r.max_main_turns) + result_str_full
                    first_tool = False
                cap = r.max_tool_result_chars
                result_str_hist = (
                    result_str_full[:cap] + f"\n\n[OUTPUT TRUNCATED — {len(result_str_full)} chars]"
                    if len(result_str_full) > cap
                    else result_str_full
                )
                messages_list.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str_hist,
                })
                yield {"type": "tool_result", "turn": turn_idx, "tool": tool_name, "result": result_str_full, "tool_s": round(call_s, 3)}

            if write_file_detected:
                terminating_reason = "write_file_complete"
                break
            if not wrap_up_sent and time.monotonic() >= wrap_up_from:
                wrap_up_sent = True
                messages_list.append({"role": "user", "content": r.wrap_up_hint})
                yield {"type": "nudge", "turn": turn_idx, "message": r.wrap_up_hint}
            elif turn_idx == r.max_main_turns - 2:
                penultimate = r.final_turn_hint.format(turn=turn_idx + 1, max=r.max_main_turns)
                messages_list.append({"role": "user", "content": penultimate})
                yield {"type": "nudge", "turn": turn_idx, "message": penultimate}
        terminating_reason = terminating_reason or "max_turns"
        logger.info(
            "rollout=%s reason=%s turns=%d total_s=%.1f model_s=%.1f tool_s=%.1f",
            rid, terminating_reason, n_turns, time.monotonic() - t0, model_s, tool_s,
        )
    except BaseException as exc:
        exit_error = exc
        raise
    finally:
        if sandbox is not None:
            try:
                await asyncio.to_thread(lambda: sandbox.__exit__(None, None, None))
            except Exception:
                pass
        telemetry.end(
            terminating_reason=terminating_reason,
            turns=n_turns,
            final_text=final_text,
            error=llm_error or exit_error,
        )

    yield {"type": "terminated", "reason": terminating_reason, "turns": n_turns}
    yield {"type": "done", "rollout_id": rid, "terminating_reason": terminating_reason, **trace_ref}
