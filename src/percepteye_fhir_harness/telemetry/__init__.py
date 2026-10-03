"""OpenTelemetry tracing and metrics for the harness (GenAI semantic conventions).

Off unless an OTLP endpoint (or another exporter) is configured; see ``sdk``. GenAI spans
for the agent loop come from ``genai``, FHIR spans from ``fhir``, and ``propagation``
carries the trace into the code_exec sandbox.
"""

from .sdk import flush_telemetry, setup_telemetry, shutdown_telemetry, telemetry_enabled

__all__ = ["flush_telemetry", "setup_telemetry", "shutdown_telemetry", "telemetry_enabled"]
