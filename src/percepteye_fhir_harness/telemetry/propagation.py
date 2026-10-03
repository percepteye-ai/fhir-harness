"""Carry trace context into the code_exec sandbox through environment variables.

Uses the OpenTelemetry environment-variable carrier convention (``TRACEPARENT`` and
``TRACESTATE``). Before each code_exec the parent writes the active span context into the
Jupyter kernel's environment; FHIR spans recorded in the kernel use it as their parent,
so they show up under the ``execute_tool code_exec`` span in the same trace.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

_W3C = TraceContextTextMapPropagator()
ENV_KEYS = ("TRACEPARENT", "TRACESTATE")


def current_trace_env() -> dict[str, str]:
    """The active span context as env vars; values are empty when no span is active."""
    carrier: dict[str, str] = {}
    _W3C.inject(carrier)
    return {key: carrier.get(key.lower(), "") for key in ENV_KEYS}


def parent_context(environ: Mapping[str, str] = os.environ) -> Optional[Context]:
    """Parent for a new span: the active span if any, else the context handed over in env."""
    if trace.get_current_span().get_span_context().is_valid:
        return None
    carrier = {key.lower(): environ[key] for key in ENV_KEYS if environ.get(key)}
    return _W3C.extract(carrier) if carrier else None
