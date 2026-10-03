"""Span attributes with no OpenTelemetry convention.

GenAI attributes come from ``opentelemetry-util-genai`` and HTTP/server/error ones from
``opentelemetry.semconv.attributes``. FHIR attributes never hold search values, which
can identify patients.
"""

FHIR_BACKEND = "fhir.backend"
FHIR_INTERACTION = "fhir.interaction"
FHIR_RESOURCE_TYPE = "fhir.resource_type"
FHIR_SEARCH_PARAMS = "fhir.search.params"
FHIR_RESULT_COUNT = "fhir.result.count"
FHIR_PAGES = "fhir.pages"
FHIR_VIRTUAL_WRITE = "fhir.virtual_write"

TOOL_NAME = "percepteye.tool.name"
AGENT_MODE = "percepteye.agent_mode"
MAX_TURNS = "percepteye.rollout.max_turns"
TURNS = "percepteye.rollout.turns"
TERMINATING_REASON = "percepteye.rollout.terminating_reason"
