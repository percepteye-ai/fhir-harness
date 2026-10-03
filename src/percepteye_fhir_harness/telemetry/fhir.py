"""Spans for FHIR server calls made by tools.yaml tools.

A call becomes ``FHIR search <Resource>`` or ``FHIR create <Resource>``, wherever it runs:
in the parent process (tools_only / hybrid) or inside the code_exec sandbox kernel.
Only resource types, parameter *names* and counts are recorded. Search values and request
URLs can identify patients and never leave the process, and neither do error messages
(requests embeds the URL in them) unless content capture is on.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterable, Iterator

from opentelemetry import trace
from opentelemetry.semconv.attributes import error_attributes, http_attributes, server_attributes
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.util.genai.utils import fq_exception_type

from . import attributes
from .genai import capture_content, server_address
from .propagation import parent_context
from .sdk import tracer


@contextmanager
def fhir_span(
    *,
    interaction: str,
    resource: str,
    method: str,
    backend: str,
    base_url: str,
    tool_name: str,
    search_params: Iterable[str] = (),
    virtual: bool = False,
) -> Iterator[Span]:
    span_attributes: dict[str, Any] = {
        attributes.FHIR_INTERACTION: interaction,
        attributes.FHIR_RESOURCE_TYPE: resource,
        attributes.FHIR_BACKEND: backend,
        attributes.TOOL_NAME: tool_name,
    }
    if search_params:
        span_attributes[attributes.FHIR_SEARCH_PARAMS] = sorted(search_params)
    if virtual:
        span_attributes[attributes.FHIR_VIRTUAL_WRITE] = True
    else:
        span_attributes[http_attributes.HTTP_REQUEST_METHOD] = method
        host, port = server_address(base_url)
        if host:
            span_attributes[server_attributes.SERVER_ADDRESS] = host
        if port:
            span_attributes[server_attributes.SERVER_PORT] = port
    span = tracer.start_span(
        f"FHIR {interaction} {resource}",
        context=parent_context(),
        kind=SpanKind.INTERNAL if virtual else SpanKind.CLIENT,
        attributes=span_attributes,
    )
    with trace.use_span(span, end_on_exit=True, record_exception=False, set_status_on_exception=False):
        try:
            yield span
        except BaseException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status:
                span.set_attribute(http_attributes.HTTP_RESPONSE_STATUS_CODE, status)
            span.set_attribute(error_attributes.ERROR_TYPE, str(status) if status else fq_exception_type(exc))
            span.set_status(Status(StatusCode.ERROR, str(exc) if capture_content() else None))
            raise


def record_search_result(span: Span, result: dict[str, Any]) -> None:
    span.set_attribute(attributes.FHIR_RESULT_COUNT, result.get("total", 0))
    span.set_attribute(attributes.FHIR_PAGES, result.get("pages", 0))
