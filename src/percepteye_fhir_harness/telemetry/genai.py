"""GenAI telemetry for the agent loop, emitted through ``opentelemetry-util-genai``.

util-genai produces the semantic-convention spans and metrics; this module maps the
harness's OpenAI-shaped messages onto it. One rollout produces:

    invoke_agent percepteye-fhir-agent     the whole rollout, with summed token usage
    ├── chat {model}                      each LLM call
    ├── execute_tool {tool}               each tool call
    │   └── FHIR search Condition         see telemetry.fhir (also recorded in the sandbox)
    └── ...

Prompts, completions, tool arguments and tool results can contain PHI. util-genai only
records them when OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT is SPAN_ONLY (or
SPAN_AND_EVENT), and the same switch decides whether exception messages are recorded,
since those can embed patient identifiers too.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Optional, Union
from urllib.parse import urlsplit

from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    Error,
    FunctionToolDefinition,
    InputMessage,
    MessagePart,
    OutputMessage,
    ReasoningPart,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
)
from opentelemetry.util.genai.utils import fq_exception_type, get_content_capturing_mode

from . import attributes
from .sdk import SCOPE_NAME, package_version

if TYPE_CHECKING:
    from ..config import RolloutConfig

logger = logging.getLogger(__name__)

AGENT_NAME = "percepteye-fhir-agent"
AGENT_DESCRIPTION = "Clinical agent that completes tasks against a FHIR R4 server"

_handler: Optional[TelemetryHandler] = None
_capture_content: Optional[bool] = None


def handler() -> TelemetryHandler:
    global _handler
    if _handler is None:
        _handler = TelemetryHandler(
            instrumentation_scope_name=SCOPE_NAME,
            instrumentation_scope_version=package_version(),
        )
    return _handler


def capture_content() -> bool:
    """Whether message content and exception messages may be recorded on spans."""
    global _capture_content
    if _capture_content is None:
        _capture_content = get_content_capturing_mode() in (
            ContentCapturingMode.SPAN_ONLY,
            ContentCapturingMode.SPAN_AND_EVENT,
        )
    return _capture_content


def safe_error(exc: BaseException) -> Error:
    """util-genai Error that keeps the exception message only when content capture is on."""
    if capture_content():
        return Error(type=fq_exception_type(exc), message=str(exc), exception=exc)
    return Error(type=fq_exception_type(exc), message=None)


def server_address(url: str) -> tuple[Optional[str], Optional[int]]:
    try:
        parts = urlsplit(url)
        port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    except ValueError:
        return None, None
    if not parts.hostname:
        return None, None
    return parts.hostname, port


class AgentTelemetry:
    """GenAI telemetry for one rollout: an ``invoke_agent`` span and its children.

    ``run_rollout`` is an async generator, so the agent span stays detached from the
    context while events are yielded; otherwise the caller's own work would be traced
    under it. Child work runs inside ``chat()`` or ``activate()``, which must not
    contain a ``yield``.
    """

    def __init__(
        self,
        *,
        rollout_id: str,
        provider: str,
        model: str,
        base_url: str,
        rollout: RolloutConfig,
        system_prompt: str,
        instruction: str,
        tools: list[dict[str, Any]],
    ) -> None:
        self._provider = provider
        self._model = model
        self._rollout = rollout
        host, port = server_address(base_url) if provider == "openai" else (None, None)
        self._server = {"server_address": host, "server_port": port}
        self._input_tokens = 0
        self._output_tokens = 0

        agent = handler().invoke_local_agent(
            request_model=model, agent_name=AGENT_NAME, conversation_id=rollout_id
        )
        agent.suspend()
        agent.agent_description = AGENT_DESCRIPTION
        agent.output_type = "text"
        _set_request_params(agent, rollout, provider)
        agent.attributes[attributes.AGENT_MODE] = rollout.agent_mode
        agent.attributes[attributes.MAX_TURNS] = rollout.max_main_turns
        if agent.should_capture_content:
            agent.system_instruction = [TextPart(content=system_prompt)]
            agent.input_messages = [InputMessage(role="user", parts=[TextPart(content=instruction)])]
            agent.tool_definitions = [_tool_definition(t) for t in tools]
        self._agent = agent

    @property
    def trace_id(self) -> Optional[str]:
        """Hex trace id when this rollout is sampled, for linking to the trace backend."""
        span_context = self._agent.span.get_span_context()
        if span_context.is_valid and span_context.trace_flags.sampled:
            return format(span_context.trace_id, "032x")
        return None

    def activate(self):
        """Make the agent span current, e.g. around tool work handed to a thread."""
        return self._agent.activate()

    @contextmanager
    def chat(self, messages: list[dict[str, Any]]) -> Iterator[Any]:
        """``chat {model}`` span around one LLM call; errors are recorded and re-raised."""
        chat = handler().inference(
            self._provider, request_model=self._model, context=self._agent.context, **self._server
        )
        _set_request_params(chat, self._rollout, self._provider)
        if self._rollout.top_k > 0:
            chat.top_k = self._rollout.top_k
        chat.output_type = "text"
        if chat.should_capture_content:
            chat.input_messages = _input_messages(messages)
        try:
            yield chat
        except BaseException as exc:
            chat.fail(safe_error(exc))
            raise
        self._input_tokens += chat.input_tokens or 0
        self._output_tokens += chat.output_tokens or 0
        chat.stop()

    def end(
        self,
        *,
        terminating_reason: Optional[str],
        turns: int,
        final_text: Optional[str] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        """End the agent span. A rollout its caller stopped consuming ends as ``cancelled``."""
        agent = self._agent
        cancelled = isinstance(error, (GeneratorExit, asyncio.CancelledError))
        if terminating_reason is None:
            terminating_reason = "cancelled" if cancelled else "error"
        agent.attributes[attributes.TERMINATING_REASON] = terminating_reason
        agent.attributes[attributes.TURNS] = turns
        agent.input_tokens = self._input_tokens
        agent.output_tokens = self._output_tokens
        if final_text and agent.should_capture_content:
            agent.output_messages = [
                OutputMessage(role="assistant", parts=[TextPart(content=final_text)], finish_reason="stop")
            ]
        if error is None or cancelled:
            agent.stop()
        else:
            agent.fail(safe_error(error))


def record_completion(chat: Any, completion: Any) -> None:
    """Copy response id/model, finish reasons, token usage and (opt-in) output onto a chat span."""
    try:
        choices = list(completion.choices or [])
        chat.response_id = completion.id
        chat.response_model_name = completion.model
        chat.finish_reasons = [c.finish_reason for c in choices if c.finish_reason]
        usage = completion.usage
        if usage is not None:
            chat.input_tokens = usage.prompt_tokens
            chat.output_tokens = usage.completion_tokens
            chat.cache_read_input_tokens = getattr(usage.prompt_tokens_details, "cached_tokens", None)
            chat.thinking_tokens = getattr(usage.completion_tokens_details, "reasoning_tokens", None)
        if chat.should_capture_content:
            chat.output_messages = [_output_message(c) for c in choices]
    except Exception:
        logger.debug("could not record LLM response telemetry", exc_info=True)


class ToolSpan:
    """Handle for the ``execute_tool`` span of one dispatched tool call."""

    def __init__(self, invocation: Any) -> None:
        self._invocation = invocation
        self.error: Optional[str] = None

    def fail(self, error: Union[str, BaseException]) -> None:
        """Mark the call failed when the tool reports an error instead of raising."""
        self.error = error if isinstance(error, str) else fq_exception_type(error)

    def set_result(self, result: Any) -> None:
        if self._invocation.should_capture_content:
            self._invocation.tool_result = result


@contextmanager
def execute_tool(
    name: str,
    *,
    call_id: Optional[str] = None,
    description: Optional[str] = None,
    arguments: Any = None,
) -> Iterator[ToolSpan]:
    """``execute_tool {name}`` span, parented to the active span (the agent's)."""
    invocation = handler().tool(name, tool_type="function", agent_name=AGENT_NAME)
    invocation.tool_call_id = call_id
    invocation.tool_description = description
    if invocation.should_capture_content:
        invocation.arguments = arguments
    span = ToolSpan(invocation)
    try:
        yield span
    except BaseException as exc:
        invocation.fail(safe_error(exc))
        raise
    if span.error:
        invocation.fail(Error(type=span.error, message=None))
    else:
        invocation.stop()


def _set_request_params(invocation: Any, rollout: RolloutConfig, provider: str) -> None:
    invocation.temperature = rollout.temperature
    invocation.top_p = rollout.top_p
    invocation.max_tokens = rollout.max_response_tokens
    if provider != "tinker":  # the Tinker sampler ignores presence_penalty
        invocation.presence_penalty = rollout.presence_penalty


def _tool_definition(tool: dict[str, Any]) -> FunctionToolDefinition:
    fn = tool.get("function") or {}
    return FunctionToolDefinition(
        name=fn.get("name", ""), description=fn.get("description"), parameters=fn.get("parameters")
    )


def _input_messages(messages: list[dict[str, Any]]) -> list[InputMessage]:
    converted = []
    for message in messages:
        role = str(message.get("role") or "user")
        if role == "tool":
            parts: list[MessagePart] = [
                ToolCallResponsePart(response=message.get("content", ""), id=message.get("tool_call_id"))
            ]
        else:
            parts = _text_parts(message.get("content"))
            parts.extend(_tool_call_part(tc) for tc in message.get("tool_calls") or [])
        converted.append(InputMessage(role=role, parts=parts))
    return converted


def _output_message(choice: Any) -> OutputMessage:
    message = choice.message
    parts: list[MessagePart] = []
    reasoning = _reasoning(message)
    if reasoning:
        parts.append(ReasoningPart(content=reasoning))
    parts.extend(_text_parts(message.content))
    parts.extend(_tool_call_part(tc) for tc in message.tool_calls or [])
    return OutputMessage(role=message.role or "assistant", parts=parts, finish_reason=choice.finish_reason)


def _text_parts(content: Any) -> list[MessagePart]:
    if not content:
        return []
    return [TextPart(content=content if isinstance(content, str) else json.dumps(content, default=str))]


def _tool_call_part(tool_call: Any) -> ToolCallRequestPart:
    if not isinstance(tool_call, dict):
        tool_call = tool_call.model_dump()
    fn = tool_call.get("function") or {}
    arguments = fn.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            pass
    return ToolCallRequestPart(arguments=arguments, name=fn.get("name", ""), id=tool_call.get("id"))


def _reasoning(message: Any) -> str:
    # Same lookup as rollout._extract_thinking; OpenAI-compatible hosts put it in model_extra.
    return (
        getattr(message, "reasoning_content", None)
        or (getattr(message, "model_extra", None) or {}).get("reasoning_content")
        or ""
    )
