"""Fetch a patient's chart once, in parallel, and share it between rollouts.

Without this, every rollout spends most of its turns on the same searches, one per model
call. ``fetch_chart`` runs every patient search in tools.yaml at once; pass the result to
``run_rollout(chart=...)`` for each section.
"""

from __future__ import annotations

import asyncio
import base64
import html
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urljoin

from .config import HarnessConfig
from .fhir.client import FhirClient
from .fhir.spec import ToolSpec, load_tools_file

logger = logging.getLogger(__name__)

# Fetched even when tools.yaml has no search for them: missing an allergy is a safety problem.
_ALWAYS = ("AllergyIntolerance", "Immunization", "Encounter")
_NOTES = "note_text"
_MAX_NOTES = 10

_INTRO = """## Chart data already loaded

These searches have already been run for this patient. Do not repeat them.{where}
A search marked FAILED or INCOMPLETE is missing data. Never read it as "none on file"."""
_IN_SANDBOX = """
Full FHIR results are in the sandbox variable `chart`, keyed by the names below, for
example chart['patient'] or chart['{example}']['entries']. If you need data from a FAILED or
INCOMPLETE search, run that search yourself."""


@dataclass
class Chart:
    patient_id: str
    results: dict[str, Any] = field(default_factory=dict)  # tool name -> search result
    errors: dict[str, str] = field(default_factory=dict)  # tool name -> error, without PHI
    seconds: float = 0.0

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({**self.results, "errors": self.errors}, default=str))

    def summary(self, max_chars: int = 16_000, *, in_sandbox: bool = True) -> str:
        """Compact text for the prompt. Anything left out is counted, never dropped silently."""
        searches = {k: v for k, v in self.results.items() if k != "patient"}
        example = next(iter(searches), "tool_name")
        parts = [_INTRO.format(where=_IN_SANDBOX.format(example=example) if in_sandbox else "")]
        if "patient" in self.results:
            parts.append("### patient\n" + _patient_line(self.results["patient"]))
        parts += [f"### {name}: FAILED ({error})" for name, error in self.errors.items()]
        lines_for = {
            name: ["- " + _entry_line(e) for e in sorted(r.get("entries") or [], key=_date, reverse=True)]
            for name, r in searches.items()
        }
        sizes = {name: sum(len(line) + 1 for line in lines) for name, lines in lines_for.items()}
        share = _fair_share(list(sizes.values()), max_chars - sum(map(len, parts)))
        for name, result in searches.items():
            entries = lines_for[name]
            flag = ", INCOMPLETE: more on the server" if result.get("truncated") else ""
            lines, used = [f"### {name} ({len(entries)} entries{flag})"], 0
            for shown, line in enumerate(entries):
                if used + len(line) + 1 > share:
                    if shown == 0 and share > 200:
                        lines.append(line[: share - 100] + " [cut off here]")
                        shown = 1
                        if len(entries) == 1:
                            break
                    lines.append(f"- [{len(entries) - shown} older entries not shown here]")
                    break
                lines.append(line)
                used += len(line) + 1
            parts.append("\n".join(lines))
        return "\n\n".join(parts)


async def fetch_chart(cfg: HarnessConfig, patient_id: str, *, timeout_s: float = 30) -> Chart:
    """Run every patient search in tools.yaml at once. Failures are recorded, not raised."""
    t0 = time.monotonic()
    # Stop paging early enough to keep what has arrived, instead of losing the whole search.
    fhir = cfg.fhir.model_copy(update={
        "search_timeout_s": min(cfg.fhir.search_timeout_s, timeout_s * 0.5),
        "timeout_s": min(cfg.fhir.timeout_s, timeout_s),
    })
    client = FhirClient(fhir)
    jobs: dict[str, Callable[[], Any]] = {"patient": lambda: client.read("Patient", patient_id)}
    specs = load_tools_file(cfg.resolved_tools_file())
    for spec in specs:
        if spec.kind == "fhir" and spec.method == "GET" and "patient" in spec.params:
            jobs[spec.name] = lambda spec=spec: client.call(spec, {"patient": patient_id})

    covered = {s.resource for s in specs}
    for resource in _ALWAYS:
        if resource not in covered:
            spec = ToolSpec(name=resource, description=resource, resource=resource, params={"patient": "patient"})
            jobs[resource] = lambda spec=spec: client.call(spec, {"patient": patient_id})
    for name, job in list(jobs.items()):
        if any(s.name == name and s.resource == "DocumentReference" for s in specs):
            jobs[name] = lambda job=job: _with_note_text(client, job())

    chart = Chart(patient_id)
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="chart")
    try:
        async def run(name: str, job: Callable[[], Any]) -> None:
            try:
                chart.results[name] = await asyncio.wait_for(loop.run_in_executor(pool, job), timeout_s)
            except Exception as exc:  # noqa: BLE001
                chart.errors[name] = _describe(exc)

        await asyncio.gather(*(run(name, job) for name, job in jobs.items()))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    chart.seconds = time.monotonic() - t0
    logger.info(
        "chart fetched in %.1fs: %d searches ok, %d failed", chart.seconds, len(chart.results), len(chart.errors)
    )
    return chart


def _with_note_text(client: FhirClient, result: dict[str, Any]) -> dict[str, Any]:
    """Add the readable text of the newest notes; a search returns only where to find it."""
    notes = sorted(result["entries"], key=_date, reverse=True)[:_MAX_NOTES]
    if notes:
        with ThreadPoolExecutor(max_workers=len(notes)) as pool:
            for note, text in zip(notes, pool.map(lambda n: _note_text(client, n), notes)):
                note[_NOTES] = text
    return result


def _note_text(client: FhirClient, note: dict[str, Any]) -> str:
    for content in note.get("content") or []:
        attachment = content.get("attachment") or {}
        kind = (attachment.get("contentType") or "text/plain").split(";")[0].strip().lower()
        if not kind.startswith("text/") or kind == "text/rtf":
            continue
        data = attachment.get("data")
        url = urljoin(client.base, attachment.get("url") or "")
        try:
            # Only from our own server: the request carries our credentials.
            if not data and url.startswith(client.base + "Binary/"):
                data = client.read("Binary", url[len(client.base + "Binary/"):]).get("data")
            if data:
                text = base64.b64decode(data).decode("utf-8", errors="replace")
                if kind == "text/html":
                    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
                return " ".join(text.split())
        except Exception as exc:  # noqa: BLE001
            return f"[FAILED to read this note: {_describe(exc)}]"
    return "[note text NOT AVAILABLE in a readable format]"


def _fair_share(sizes: list[int], budget: int) -> int:
    """Largest per-search limit that fits the budget: small searches leave room for big ones."""
    left, pending = max(0, budget), sorted(sizes)
    while pending and pending[0] * len(pending) <= left:
        left -= pending.pop(0)
    return max(200, left // len(pending)) if pending else budget + 1


def _describe(exc: Exception) -> str:
    # str(exc) from requests embeds the URL, and with it the patient id.
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return f"HTTP {status}" if status else type(exc).__name__


def _patient_line(patient: dict[str, Any]) -> str:
    name = (patient.get("name") or [{}])[0]
    full = name.get("text") or " ".join([*(name.get("given") or []), name.get("family") or ""]).strip()
    return f"{full or 'name not recorded'}; sex {patient.get('gender', '?')}; born {patient.get('birthDate', '?')}"


def _text(concept: Any) -> Optional[str]:
    if isinstance(concept, list):
        return ", ".join(filter(None, map(_text, concept))) or None
    if not isinstance(concept, dict):
        return None
    coding = (concept.get("coding") or [{}])[0]
    return concept.get("text") or coding.get("display") or coding.get("code") or concept.get("display")


def _value(resource: dict[str, Any]) -> Optional[str]:
    quantity = resource.get("valueQuantity")
    if quantity:
        comparator = quantity.get("comparator", "")
        return f"{comparator}{quantity.get('value')} {quantity.get('unit') or quantity.get('code') or ''}".strip()
    for key, value in resource.items():
        if key.startswith("value"):
            return _text(value) or json.dumps(value, default=str)
    return None


_DATES = (
    "effectiveDateTime", "onsetDateTime", "authoredOn", "performedDateTime", "occurrenceDateTime",
    "date", "recordedDate",
)


def _date(resource: dict[str, Any]) -> str:
    periods = (resource.get(k) or {} for k in ("effectivePeriod", "performedPeriod", "period"))
    found = next((resource[d] for d in _DATES if resource.get(d)), None)
    return str(found or next((p["start"] for p in periods if p.get("start")), ""))


def _entry_line(resource: dict[str, Any]) -> str:
    """Date, what it is, value and status. Fields it does not know stay in the full result."""
    bits = [
        _date(resource) or "undated",
        _text(resource.get("code")) or _text(resource.get("medicationCodeableConcept"))
        or _text(resource.get("medicationReference")) or _text(resource.get("vaccineCode"))
        or _text(resource.get("type"))
        or resource.get("description") or resource.get("resourceType", "unknown"),
    ]
    value = _value(resource)
    if value:
        bits.append(value)
    for part in resource.get("component") or []:
        bits.append(f"{_text(part.get('code'))} {_value(part)}")
    dose = "; ".join(d["text"] for d in resource.get("dosageInstruction") or [] if d.get("text"))
    if dose:
        bits.append(dose)
    if resource.get("criticality"):
        bits.append(f"criticality {resource['criticality']}")
    for reaction in resource.get("reaction") or []:
        bits.append(f"reaction {_text(reaction.get('manifestation'))} {reaction.get('severity', '')}".strip())
    if resource.get("reasonCode"):
        bits.append(f"reason {_text(resource['reasonCode'])}")
    if resource.get("interpretation"):
        bits.append(f"interpretation {_text(resource['interpretation'])}")
    for key in ("clinicalStatus", "verificationStatus"):
        if resource.get(key):
            bits.append(f"{_text(resource[key])}")
    if resource.get("status"):
        bits.append(str(resource["status"]))
    if resource.get("id"):
        bits.append(f"id {resource['id']}")
    if resource.get(_NOTES):
        bits.append(f"text: {resource[_NOTES]}")
    return " | ".join(str(b) for b in bits)
