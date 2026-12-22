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

### Large files

The harness sets no size limit on FHIR responses, attachments, sandbox data or files written with `write_file`; 35 MB payloads are covered end to end. What the *model* sees is capped instead: each tool result it reads is cut to `max_tool_result_chars` (sandbox stdout to `stdout_truncate_bytes`), while the full data stays in sandbox variables and on disk. So keep large documents in FHIR or the sandbox workspace and let the agent process them with `code_exec`; pasting a file into the instruction sends it to the LLM, whose context window is far smaller than 30 MB. For heavy processing, raise `code_exec_timeout_s` (60 s per cell) and `wallclock_cap_s` (600 s per run) in `rollout.yaml`.

### Reports in under 60 seconds

`run_rollout` explores the chart one model call at a time, which takes minutes. When you know which sections you want, use `run_sections`: the harness reads the whole chart at once, then writes every section at the same time with one model call each.

```python
from percepteye_fhir_harness import run_sections, warm_up

await warm_up(cfg)  # once, when your service boots

async for result in run_sections(cfg, patient_id, {"Summary": "...", "Risk analysis": "..."}):
    show(result.name, result.status, result.text)  # arrives as each section finishes
```

Everything ends by `sections.total_s` (55 s). `status` is `complete`, `brief` (short version, the full one was late), `truncated`, or, with no text, `timeout`, `failed` or `no_chart`. Show anything other than `complete` differently and offer a retry.

| Setting | Default | |
|---|---|---|
| `sections.total_s` | 55 | Hard limit for the request |
| `sections.chart_s` | 10 | Limit for reading the chart |
| `sections.backup_after_s` | 28 | When a section still waiting also asks for a short version |
| `sections.max_tokens`, `backup_max_tokens` | 1800, 500 | Length limits |
| `sections.chart_chars` | 40000 | Chart text given to the model, newest first |
| `sections.enable_thinking` | false | Thinking uses up the time limit |

Try it on one patient: `pe-harness --config examples/rollout.yaml --sections examples/sections.yaml --patient <id>`.

The model works differently here than in `run_rollout`: no tools and no thinking. Have clinicians compare the output before patients rely on it. PDF, RTF and image notes are not read, and the prompt says so.

### Speed and time limits

Every wait has a limit, set in `rollout.yaml`:

| Setting | Default | What it limits |
|---|---|---|
| `rollout.wallclock_cap_s` | 600 | The whole rollout. Model and tool calls in progress are cut off; it ends with reason `wallclock` |
| `rollout.wrap_up_at` | 0.75 | Share of that time after which the model is told to write its answer |
| `rollout.llm_timeout_s`, `llm_attempts` | 120, 2 | One model call, and tries before the rollout ends as `fatal` |
| `rollout.code_exec_timeout_s` | 60 | One `code_exec` cell |
| `fhir.timeout_s`, `search_timeout_s`, `read_retries` | 30, 45, 2 | One FHIR request; one search across its pages; retries (reads only) |

To save turns, fetch the chart once and give it to every section:

```python
chart = await fetch_chart(cfg, patient_id)  # every patient search in tools.yaml, in parallel
async for event in run_rollout(cfg, instruction=section_prompt, chart=chart):
    ...
```

The model gets a compact summary, and the full results are in the sandbox as `chart`. Failed or incomplete searches are marked as such. This changes what the model sees, so compare output quality before using it for patients. Without a chart, `rollout.require_tool_use: true` sends an answer back once if the model gave it before using any tool.

A reply cut off at `max_response_tokens` is retried once and then ends as `truncated`; it is not treated as an answer.

Each turn is logged with `model_s`, `loop_lag_s` and token counts, and each tool call with `tool_s` (also on the `assistant` and `tool_result` events). High `loop_lag_s` means this process was blocked; high `model_s` with few tokens and low lag means the model server was queueing.

## Observability (OpenTelemetry GenAI)

The harness emits OpenTelemetry traces and metrics that follow the [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai), produced through OpenTelemetry's [`opentelemetry-util-genai`](https://pypi.org/project/opentelemetry-util-genai/). Both model backends (Tinker and OpenAI-compatible) are covered.

Telemetry is vendor-neutral. The harness sends standard OTLP over HTTP, and **environment variables alone decide where it goes**, so each deployment can send to its own SigNoz, Grafana, Datadog, Langfuse or other backend without code changes. Nothing is exported until a destination is configured.

### Quick start

1. Install the exporter: `pip install -e '.[otel]'`
2. Set the destination in `.env`, or in your deployment's environment. For SigNoz Cloud:

   ```bash
   OTEL_SERVICE_NAME=percepteye-fhir-harness
   OTEL_EXPORTER_OTLP_ENDPOINT=https://ingest.<region>.signoz.cloud:443   # region from Settings → Ingestion Settings
   OTEL_EXPORTER_OTLP_HEADERS=signoz-ingestion-key=<your-ingestion-key>
   ```

3. Start the CLI or backend with that environment loaded (`set -a && source .env && set +a`). The backend logs `telemetry=on` at startup and `GET /health` reports `"telemetry_enabled": true`.

The CLI, the backend and the code_exec sandbox kernel all read the same variables, so one configuration covers every process. If your process already configures OpenTelemetry (for example with `opentelemetry-instrument`), the harness records into that setup instead.

### Choosing a destination

Set `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_EXPORTER_OTLP_HEADERS` for your backend:

| Destination | `OTEL_EXPORTER_OTLP_ENDPOINT` | `OTEL_EXPORTER_OTLP_HEADERS` | Notes |
|---|---|---|---|
| SigNoz Cloud | `https://ingest.<region>.signoz.cloud:443`, e.g. `us`, `us2`, `eu`, `in` | `signoz-ingestion-key=<ingestion key>` | Key and region from **Settings → Ingestion Settings**. The region must match the key (a mismatch returns 401), and your login password does not work. |
| SigNoz, self-hosted | `http://<signoz-host>:4318` | none | |
| Grafana Cloud | `https://otlp-gateway-<zone>.grafana.net/otlp` | `Authorization=Basic%20<base64 of instance-id:token>` | Copy both values from your stack's **OpenTelemetry → Configure** page. |
| Honeycomb | `https://api.honeycomb.io` (EU: `https://api.eu1.honeycomb.io`) | `x-honeycomb-team=<api key>` | |
| New Relic | `https://otlp.nr-data.net` (EU: `https://otlp.eu01.nr-data.net`) | `api-key=<license key>` | |
| Langfuse | `https://cloud.langfuse.com/api/public/otel` (US: `https://us.cloud.langfuse.com/api/public/otel`) | `Authorization=Basic%20<base64 of public-key:secret-key>,x-langfuse-ingestion-version=4` | Accepts traces only, so also set `OTEL_METRICS_EXPORTER=none`. |
| Datadog | `http://localhost:4318` | none | Point at a Datadog Agent with OTLP ingest enabled; the API key stays in the Agent. |
| Jaeger | `http://<jaeger-host>:4318` | none | Accepts traces only, so also set `OTEL_METRICS_EXPORTER=none`. |
| OpenTelemetry Collector | `http://<collector-host>:4318` | none | Forwards to any vendor, including AWS, Azure, GCP, Elastic and Dynatrace. Recommended for production; see [Keeping keys secure](#keeping-keys-secure). |

These rules apply to every destination:

- Give the **base URL** only. The exporter appends `/v1/traces` and `/v1/metrics` and keeps any base path, such as Langfuse's `/api/public/otel`. The signal-specific variables (`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`) are the exception: they take a full URL and use it as-is.
- The harness exports **OTLP over HTTP** (`http/protobuf`). gRPC-only endpoints, usually on port 4317, will not work.
- Headers are comma-separated `key=value` pairs. Write a space inside a value as `%20` (`Authorization=Basic%20...`), which also avoids quoting problems when `.env` is sourced.
- For Basic-auth headers, Grafana Cloud and Langfuse show the ready-made value in their settings. Copy it from there rather than encoding secrets in your shell, where they end up in shell history.

### Environment variables

| Variable | What it does | Default |
|---|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Destination base URL. Setting it turns export on. | unset (off) |
| `OTEL_EXPORTER_OTLP_HEADERS` | Auth and other headers: `key=value,key2=value2` | none |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` | Full URL for one signal, e.g. to send traces and metrics to different places | derived from the base URL |
| `OTEL_EXPORTER_OTLP_TRACES_HEADERS`, `OTEL_EXPORTER_OTLP_METRICS_HEADERS` | Headers for one signal | `OTEL_EXPORTER_OTLP_HEADERS` |
| `OTEL_TRACES_EXPORTER`, `OTEL_METRICS_EXPORTER` | `otlp`, `console` (prints to stderr) or `none`; comma-separate to use several | `otlp` once an endpoint is set |
| `OTEL_SERVICE_NAME` | Service name shown in your backend | `percepteye-fhir-harness` |
| `OTEL_RESOURCE_ATTRIBUTES` | Tags added to all telemetry, e.g. `deployment.environment.name=prod,service.namespace=<customer>` | none |
| `OTEL_EXPORTER_OTLP_COMPRESSION` | `gzip` to compress uploads | none |
| `OTEL_EXPORTER_OTLP_TIMEOUT` | Export timeout, in **seconds** for the Python exporter | `10` |
| `OTEL_EXPORTER_OTLP_CERTIFICATE` | CA bundle for an endpoint with a private or self-signed certificate | system CAs |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | Keep only a share of runs, e.g. `parentbased_traceidratio` with `0.1` | every run |
| `OTEL_METRIC_EXPORT_INTERVAL` | Milliseconds between metric exports | `60000` |
| `OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE` | `delta` if your backend asks for it (Datadog's OTLP metrics intake does) | `cumulative` |
| `OTEL_SDK_DISABLED` | `true` turns all telemetry off | `false` |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | `SPAN_ONLY` records prompts and tool I/O, which contain PHI ([see below](#phi-and-message-content)) | `NO_CONTENT` |
| `OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT` | Maximum length of any span attribute | unlimited |

### Keeping keys secure

- `.env` is git-ignored. Keep it out of commits and readable only by you (`chmod 600 .env`). Never put keys in `.env.example`, YAML configs or code.
- Use an ingestion or write-only key created for this service, not an account password or personal API key, so it can be rotated or revoked on its own.
- On macOS you can keep the key in the Keychain instead of `.env`. Store it once; the command prompts for the value, so the key stays out of shell history:

  ```bash
  security add-generic-password -U -a "$USER" -s signoz-ingestion-key -w
  ```

  Then have `.env` look it up each time it is sourced:

  ```bash
  OTEL_EXPORTER_OTLP_HEADERS="signoz-ingestion-key=$(security find-generic-password -a "$USER" -s signoz-ingestion-key -w)"
  ```

- In production, inject the key as an environment variable from your secrets manager (AWS Secrets Manager, Kubernetes secrets and so on). Better still, run an OpenTelemetry Collector next to the harness, point the harness at it without a key, and keep the vendor key in the Collector. This also keeps the key away from model-written code: the code_exec sandbox inherits the harness's environment, so any key set there is readable inside the sandbox. The Collector can also drop or redact attributes before anything leaves your network.

### Checking your setup

- Run with `OTEL_TRACES_EXPORTER=console` to print spans to stderr without sending anything.
- A wrong key or endpoint appears on the process's stderr, for example `Failed to export spans batch code: 401, reason: Unauthorized` (bad key) or a 404 (wrong path).
- Each run's `start` and `done` events carry its `trace_id`, which you can search for in your backend.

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

**Report API**, for whole reports in under 60 seconds: `POST /api/report/run` (SSE). Send one request per patient, not one per section:

```bash
curl -N localhost:8010/api/report/run -H 'Content-Type: application/json' -d '{"patient_id": "<id>"}'
```

It streams a `section` event (`name`, `status`, `text`, `seconds`, `error`) as each section finishes, then `done`. Section instructions come from the request (`"sections": {"Summary": "..."}`), or from the YAML file at `PE_SECTIONS` (default `examples/sections.yaml`, generic examples to replace with your own). `PE_MAX_CONCURRENT_REPORTS` (default 4) caps reports at once. Beyond that the API answers 503 with `Retry-After` instead of making the caller wait. The **Report** page in the UI uses the same endpoint. Like the Playground, it has no login of its own, so keep it on a private network or behind your own authentication.

Runs execute in parallel, each with its own sandbox kernel and job directory, so one long or large run does not hold up others. `PE_MAX_CONCURRENT_RUNS` (default 4) caps how many run at once; further runs report `queued` until a slot frees up.

Rollouts in one process share a Tinker client and tokenizer per checkpoint, loaded once in a background thread. The backend starts that load at boot. If you call `run_rollout` from your own service, keep the process alive between requests, and call `TinkerSamplingChatClient.from_config(cfg).warm_up()` at boot to spare the first request the wait.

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
