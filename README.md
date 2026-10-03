# PerceptEye FHIR Harness

Installable library for a clinical agent loop against your FHIR server (Open FHIR R4 or AWS HealthLake). FastAPI + Playground UI call the same library. Runs can be traced with OpenTelemetry using the GenAI semantic conventions and exported to SigNoz or any other OTLP backend ([Observability](#observability-opentelemetry-genai)).

## Install

From the repo root, with a Python 3.10+ venv:

```bash
pip install -e .
pip install -e '.[tinker]'   # needed for model.backend: tinker
pip install -e '.[otel]'     # needed to export traces and metrics (SigNoz or any OTLP backend)
cp .env.example .env         # fill TINKER_API_KEY, AWS_* and optionally OTEL_* ; do not commit .env
set -a && source .env && set +a
```

Defaults in `examples/rollout.yaml` and `.env.example` are the tested path: Tinker SamplingClient (ckpt 0077) + HealthLake. Auth keys stay in `.env` only.

## Library

```python
from percepteye_fhir_harness import load_config, run_rollout, setup_telemetry

setup_telemetry()  # optional; exports only when OTEL_* is configured
cfg = load_config("examples/rollout.yaml")
async for event in run_rollout(cfg):
    print(event["type"])
```

`run_rollout` uses `cfg.resolved_instruction()` from `examples/instruction.md` unless you pass `instruction=`. Pass `system_prompt=` to override the `code_exec_only` default. Events include `start`, `assistant`, `code`, `tool_result`, `terminated`, `done`. When tracing is on, `start` and `done` also carry the run's `trace_id`.

Need the config in memory:

```python
cfg = load_config("examples/rollout.yaml")
# cfg.model.backend, cfg.fhir.backend, cfg.rollout.agent_mode, ...
```

## CLI

```bash
set -a && source .env && set +a
pe-harness --config examples/rollout.yaml
pe-harness --config examples/rollout.yaml --instruction "…" --system-prompt "…" -v
```

## Config

| File | Role |
|---|---|
| `examples/rollout.yaml` | Model, FHIR, sampling, instruction path |
| `examples/instruction.md` | Default user prompt (Playground + CLI) |
| `examples/tools.yaml` | 13 FHIR tools + `write_file` |
| `.env` | Keys and env overrides (`PE_*`, `TINKER_API_KEY`, `AWS_*`, `OTEL_*`) |

YAML keys that are **present** (including `""`) win over env. Omit a key in YAML if you want the env default. Tools: add a resource in `tools.yaml`, not in Python.

### Model backends

- **`tinker`** (example default) — Tinker `SamplingClient` + `qwen3_5` renderer. Needs `tinker>=0.23`, `PE_TINKER_SAMPLER_PATH` / `model.sampler_path`, and `TINKER_API_KEY`. Optional: `PE_TINKER_BASE_MODEL`, `PE_TINKER_RENDERER`. If `enable_thinking` is false and renderer is `qwen3_5`, the harness uses `qwen3_5_disable_thinking`. Sampling: `temperature`, `top_p`, `top_k`, `max_response_tokens`. `presence_penalty` / `min_p` apply to `openai` only.
- **`openai`** — hosted OpenAI-compatible `/v1` (`PE_LLM_BASE_URL`, `PE_LLM_MODEL`, `PE_LLM_API_KEY`). Some hosts leave Qwen 3.5 tool XML in `content` instead of `tool_calls`.

### FHIR

- **`aws`** (example default) — HealthLake SigV4. `fhir.base_url` is the datastore R4 root. Keys: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`.
- **`open`** — Open FHIR R4. Optional `PE_FHIR_BEARER_TOKEN` / `PE_FHIR_API_KEY`.
- `virtual_writes: true` keeps POSTs local (no writes to the live server).

## Observability (OpenTelemetry GenAI)

The harness emits OpenTelemetry traces and metrics that follow the [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai), produced through OpenTelemetry's [`opentelemetry-util-genai`](https://pypi.org/project/opentelemetry-util-genai/). Both model backends (Tinker and OpenAI-compatible) are covered. Export is plain OTLP/HTTP, so SigNoz Cloud, self-hosted SigNoz, Grafana Cloud, Jaeger and Langfuse all work with the same build. Nothing is exported until an endpoint is configured.

### Send traces to SigNoz Cloud

Install `.[otel]`, then set in `.env`:

```bash
OTEL_SERVICE_NAME=percepteye-fhir-harness
OTEL_EXPORTER_OTLP_ENDPOINT=https://ingest.<region>.signoz.cloud:443   # no /v1/traces suffix
OTEL_EXPORTER_OTLP_HEADERS=signoz-ingestion-key=<your-ingestion-key>
```

The CLI, the backend and the code_exec sandbox all read these variables. `GET /health` reports `telemetry_enabled`. For another backend, change the endpoint and header; for example, self-hosted SigNoz or a local collector listens on `http://<host>:4318` without a header. For local debugging, `OTEL_TRACES_EXPORTER=console` prints spans to stderr. If your process already configures OpenTelemetry (for example with `opentelemetry-instrument`), the harness records into that setup instead.

### What a run looks like

```
POST /api/playground/run                FastAPI server span (Playground runs)
└── invoke_agent percepteye-fhir-agent  whole rollout: model, summed tokens, terminating reason
    ├── sandbox.start                   Jupyter kernel boot (code_exec_only / hybrid)
    ├── chat <model>                    each LLM call: sampling params, response model, tokens, finish reasons
    ├── execute_tool code_exec          each tool call; error.type when it fails
    │   ├── FHIR search Condition       recorded inside the sandbox kernel, in the same trace
    │   └── FHIR search MedicationRequest
    └── ...
```

| Span | Useful attributes |
|---|---|
| `invoke_agent` | `gen_ai.conversation.id` (rollout id), `gen_ai.request.model`, `gen_ai.usage.input_tokens` / `output_tokens` (summed), `percepteye.agent_mode`, `percepteye.rollout.turns`, `percepteye.rollout.terminating_reason` |
| `chat` | `gen_ai.provider.name` (`openai` / `tinker`), `gen_ai.request.temperature` / `top_p` / `top_k` / `max_tokens`, `gen_ai.response.model`, `gen_ai.response.finish_reasons`, `gen_ai.usage.*`, `server.address` |
| `execute_tool` | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `error.type` |
| `FHIR <interaction> <Resource>` | `fhir.resource_type`, `fhir.interaction`, `fhir.search.params` (names only), `fhir.result.count`, `http.response.status_code` |

Metrics: `gen_ai.client.token.usage`, `gen_ai.client.operation.duration`, `gen_ai.invoke_agent.duration`, `gen_ai.execute_tool.duration`.

The sandbox kernel inherits the `OTEL_*` environment and exports its FHIR spans itself, so configure telemetry through environment variables. If OpenTelemetry is configured only in code, spans from code_exec are not exported.

### PHI and message content

Prompts, completions, tool arguments and tool results contain PHI, so they are **not** recorded by default. Spans then carry metadata only: models, token counts, timings, tool names, FHIR resource types and search parameter *names*, and error types. Exception messages are left out as well, because FHIR errors embed request URLs that contain patient identifiers.

To record content, for example with synthetic data, set `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY`. Spans then also carry `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.system_instructions`, `gen_ai.tool.definitions` and tool arguments and results. Only do this with a telemetry backend approved for PHI (for example, one covered by a BAA). The message history grows every turn; if your backend rejects large spans, cap attribute size with `OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT`.

### Playground trace links

Start the UI with `NEXT_PUBLIC_TRACE_URL_TEMPLATE` to get a **view trace** link on each run, such as `https://<your-signoz-host>/trace/{trace_id}` (Jaeger: `http://localhost:16686/trace/{trace_id}`). Without it, the Playground shows the trace id so you can search for it.

## Launch backend

From the **repo root**, with `.env` sourced (so Tinker, AWS and OTEL settings are in the process):

```bash
cd /path/to/percepteye-fhir-harness
set -a && source .env && set +a
# optional: PE_CONFIG=/path/to/rollout.yaml  (default is examples/rollout.yaml)
uvicorn services.backend.app:app --host 0.0.0.0 --port 8010
```

Check: `curl http://localhost:8010/health`  
Playground API: `GET /api/prompts`, `POST /api/playground/run` (SSE).

## Launch UI

In a second terminal:

```bash
cd /path/to/percepteye-fhir-harness/services/frontend
npm install
NEXT_PUBLIC_API_BASE=http://localhost:8010 \
NEXT_PUBLIC_TRACE_URL_TEMPLATE='https://<your-signoz-host>/trace/{trace_id}' \
npm run dev -- --hostname 0.0.0.0 --port 3000
```

Open **http://localhost:3000** (prefer `localhost` over `127.0.0.1` in Next.js dev). System and user prompts load from `/api/prompts` (package system prompt + `examples/instruction.md`). Edit them and click **Run**. You can paste a tools YAML override per request. `NEXT_PUBLIC_TRACE_URL_TEMPLATE` is optional.

## Tests

```bash
pip install -e '.[dev]'
pytest
```

The telemetry tests run full rollouts against a scripted LLM and a stub FHIR server; one of them starts a real Jupyter kernel.
