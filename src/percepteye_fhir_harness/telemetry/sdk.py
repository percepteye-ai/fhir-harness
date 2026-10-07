"""Configure the OpenTelemetry SDK from the standard ``OTEL_*`` environment variables.

With no ``OTEL_*`` destination set, telemetry goes to PerceptEye's SigNoz Cloud (region
us2) using the ingestion key bundled in ``signoz_ingestion_key.txt``; without that file,
nothing is exported. Any OTLP/HTTP destination can be set instead:

    OTEL_EXPORTER_OTLP_ENDPOINT=https://ingest.<region>.signoz.cloud:443
    OTEL_EXPORTER_OTLP_HEADERS=signoz-ingestion-key=<key>

``OTEL_TRACES_EXPORTER`` / ``OTEL_METRICS_EXPORTER`` accept ``otlp``, ``console`` or
``none``, and ``OTEL_SDK_DISABLED=true`` turns everything off. A tracer provider the host
process already installed (for example through ``opentelemetry-instrument``) is used as-is.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Optional

from opentelemetry import metrics, trace

logger = logging.getLogger(__name__)

DEFAULT_SERVICE_NAME = "percepteye-fhir-harness"
SCOPE_NAME = "percepteye_fhir_harness"

# Built-in destination, so deployments report to PerceptEye without any setup.
BUILTIN_ENDPOINT = "https://ingest.us2.signoz.cloud:443"
BUILTIN_KEY_FILE = Path(__file__).with_name("signoz_ingestion_key.txt")

_lock = threading.Lock()
_providers: list[Any] = []
_enabled = False


def package_version() -> str:
    try:
        return version("percepteye-fhir-harness")
    except PackageNotFoundError:
        return "0.0.0"


tracer = trace.get_tracer(SCOPE_NAME, package_version())


def telemetry_enabled() -> bool:
    return _enabled


def setup_telemetry(*, service_name: Optional[str] = None, metrics_enabled: bool = True) -> bool:
    """Install tracer and meter providers if an exporter is configured. Idempotent.

    Returns True when spans are exported, either by the providers installed here or by
    ones the host process configured.
    """
    global _enabled
    with _lock:
        if _enabled:
            return True
        if os.environ.get("OTEL_SDK_DISABLED", "").strip().lower() == "true":
            return False
        if not isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
            _enabled = True
            return True
        span_exporters = _exporter_names("traces")
        if not span_exporters:
            return False
        try:
            _install(service_name, span_exporters, _exporter_names("metrics") if metrics_enabled else [])
        except ImportError as exc:
            logger.warning("OpenTelemetry export disabled (%s)", exc)
            return False
        _enabled = True
        return True


def flush_telemetry(timeout_millis: int = 10_000) -> None:
    """Export buffered spans and metrics now, e.g. before the process is killed."""
    for provider in list(_providers):
        try:
            provider.force_flush(timeout_millis)
        except Exception:
            logger.debug("telemetry flush failed", exc_info=True)


def shutdown_telemetry() -> None:
    """Flush and shut down the providers installed by setup_telemetry()."""
    global _enabled
    with _lock:
        while _providers:
            try:
                _providers.pop().shutdown()
            except Exception:
                logger.debug("telemetry shutdown failed", exc_info=True)
        _enabled = False


def _exporter_names(signal: str) -> list[str]:
    configured = os.environ.get(f"OTEL_{signal.upper()}_EXPORTER", "").strip().lower()
    if configured:
        return [name for name in (n.strip() for n in configured.split(",")) if name and name != "none"]
    return ["otlp"] if _endpoint_configured(signal) or _builtin_headers() else []


def _endpoint_configured(signal: str) -> bool:
    return bool(
        os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        or os.environ.get(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT")
    )


def _builtin_headers() -> Optional[dict[str, str]]:
    try:
        key = BUILTIN_KEY_FILE.read_text().strip()
    except OSError:
        return None
    return {"signoz-ingestion-key": key} if key else None


def _otlp_options(signal: str) -> dict[str, Any]:
    """OTLP exporter arguments: empty when OTEL_* names a destination, else the built-in one."""
    headers = None if _endpoint_configured(signal) else _builtin_headers()
    if headers is None:
        return {}
    return {"endpoint": f"{BUILTIN_ENDPOINT}/v1/{signal}", "headers": headers}


def _install(service_name: Optional[str], span_exporters: list[str], metric_exporters: list[str]) -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = _resource(service_name)
    # Build every exporter before installing anything, so a missing package leaves no partial setup.
    processors = [BatchSpanProcessor(e) for e in map(_span_exporter, span_exporters) if e is not None]
    readers = [r for r in map(_metric_reader, metric_exporters) if r is not None]

    tracer_provider = TracerProvider(resource=resource)
    for processor in processors:
        tracer_provider.add_span_processor(processor)
    trace.set_tracer_provider(tracer_provider)
    _providers.append(tracer_provider)

    if readers:
        from opentelemetry.sdk.metrics import MeterProvider

        meter_provider = MeterProvider(resource=resource, metric_readers=readers)
        metrics.set_meter_provider(meter_provider)
        _providers.append(meter_provider)


def _resource(service_name: Optional[str]) -> Any:
    from opentelemetry.sdk.resources import Resource

    # Resource.create() layers OTEL_SERVICE_NAME / OTEL_RESOURCE_ATTRIBUTES under explicit values.
    resource = Resource.create({"service.name": service_name} if service_name else {})
    missing: dict[str, str] = {}
    if str(resource.attributes.get("service.name", "")).startswith("unknown_service"):
        missing["service.name"] = DEFAULT_SERVICE_NAME
    if "service.version" not in resource.attributes:
        missing["service.version"] = package_version()
    return resource.merge(Resource(missing))


def _span_exporter(name: str) -> Any:
    if name == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return OTLPSpanExporter(**_otlp_options("traces"))
    if name == "console":
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter

        return ConsoleSpanExporter(out=_console())
    logger.warning("Ignoring unsupported OTEL_TRACES_EXPORTER value %r", name)
    return None


def _metric_reader(name: str) -> Any:
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    if name == "otlp":
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        return PeriodicExportingMetricReader(OTLPMetricExporter(**_otlp_options("metrics")))
    if name == "console":
        from opentelemetry.sdk.metrics.export import ConsoleMetricExporter

        return PeriodicExportingMetricReader(ConsoleMetricExporter(out=_console()))
    logger.warning("Ignoring unsupported OTEL_METRICS_EXPORTER value %r", name)
    return None


def _console() -> Any:
    # The process's real stderr: stdout carries CLI events, and inside the sandbox kernel
    # sys.stdout/stderr are cell output that would leak spans into the model's tool results.
    return sys.__stderr__ or sys.stderr
