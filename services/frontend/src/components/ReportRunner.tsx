"use client";

import { useEffect, useRef, useState } from "react";
import { getJSON, postEvents } from "@/lib/api";
import type { ReportEvent, ReportSectionsResponse, SectionResult } from "@/lib/types";

const FIELD =
  "mt-1 w-full bg-[var(--paper-sunken)] border border-[var(--rule)] rounded-[10px] px-3 py-2 text-[13px]";

// What the reader needs to know about anything that is not a full section.
const NOTES: Record<SectionResult["status"], string> = {
  complete: "",
  brief: "Short version. The full section was not ready in time.",
  truncated: "Incomplete. This section was cut off.",
  timeout: "Not ready in time.",
  failed: "Could not be written.",
  no_chart: "The chart could not be read, so nothing was written.",
};

export default function ReportRunner() {
  const [patientId, setPatientId] = useState("");
  const [sections, setSections] = useState<Record<string, string>>({});
  const [results, setResults] = useState<Record<string, SectionResult>>({});
  const [active, setActive] = useState<string[]>([]); // sections being written
  const [shown, setShown] = useState<string[]>([]);
  const [summary, setSummary] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [totalS, setTotalS] = useState<number | null>(null);
  const reportPatient = useRef(""); // retries must use the patient the report is for
  const abortRef = useRef<AbortController | null>(null);
  const running = active.length > 0;

  useEffect(() => {
    getJSON<ReportSectionsResponse>("/api/report/sections")
      .then((d) => {
        setSections(d.sections);
        setTotalS(d.total_s);
      })
      .catch((e) => setError(`Cannot reach backend: ${e.message || e}`));
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    if (!running) return;
    const began = Date.now();
    const timer = setInterval(() => setElapsed((Date.now() - began) / 1000), 200);
    return () => clearInterval(timer);
  }, [running]);

  async function write(names: string[], patient: string) {
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setError(null);
    setSummary("");
    setElapsed(0);
    setActive(names);
    let finished = false;
    try {
      await postEvents<ReportEvent>(
        "/api/report/run",
        { patient_id: patient, sections: Object.fromEntries(names.map((n) => [n, sections[n]])) },
        ctrl.signal,
        (ev) => {
          if (ev.type === "section") {
            setResults((prev) => ({ ...prev, [ev.name]: ev }));
            setActive((prev) => prev.filter((n) => n !== ev.name));
          } else if (ev.type === "done") {
            finished = true;
            setSummary(`${ev.complete} of ${ev.total} full sections in ${ev.seconds.toFixed(1)} s`);
          } else if (ev.type === "error") {
            finished = true;
            setError(ev.message);
          }
        },
      );
      if (!finished) setError("The connection closed before the report finished.");
    } catch (e: unknown) {
      if ((e as Error).name !== "AbortError") setError((e as Error).message || String(e));
    } finally {
      setActive([]);
      abortRef.current = null;
    }
  }

  function run() {
    const names = Object.keys(sections);
    reportPatient.current = patientId.trim();
    setResults({});
    setShown(names);
    write(names, reportPatient.current);
  }

  return (
    <div className="grid lg:grid-cols-[380px_1fr] gap-6">
      <form
        className="clinical-card p-4 space-y-3 self-start"
        onSubmit={(e) => {
          e.preventDefault();
          run();
        }}
      >
        <div>
          <label className="label" htmlFor="pe-patient">Patient ID</label>
          <input
            id="pe-patient"
            className={FIELD}
            value={patientId}
            onChange={(e) => setPatientId(e.target.value)}
            disabled={running}
            autoComplete="off"
            required
          />
        </div>
        {Object.entries(sections).map(([name, text]) => (
          <div key={name}>
            <label className="label" htmlFor={`pe-section-${name}`}>{name}</label>
            <textarea
              id={`pe-section-${name}`}
              className={`${FIELD} leading-relaxed resize-y min-h-[72px]`}
              value={text}
              onChange={(e) => setSections((prev) => ({ ...prev, [name]: e.target.value }))}
              disabled={running}
            />
          </div>
        ))}
        <div className="flex gap-2 pt-1">
          <button
            type="submit"
            className="btn-primary flex-1 justify-center"
            disabled={running || !patientId.trim() || Object.keys(sections).length === 0}
          >
            {running ? "Writing…" : "Write report"}
          </button>
          {running && (
            <button type="button" className="btn-ghost" onClick={() => abortRef.current?.abort()}>
              Stop
            </button>
          )}
        </div>
      </form>

      <div className="space-y-4">
        {(running || summary) && (
          <div className="clinical-card p-3 text-[13px] text-[var(--ink-soft)] tnum" role="status">
            {running ? `${elapsed.toFixed(0)} s${totalS ? ` of ${totalS} s at most` : ""}` : summary}
          </div>
        )}
        {error && (
          <div className="clinical-card p-4" role="alert">
            <div className="font-semibold text-[var(--bad)] mb-1">Error</div>
            <p className="text-[13px] text-[var(--ink-soft)] whitespace-pre-wrap">{error}</p>
          </div>
        )}
        {shown.map((name) => {
          const result = results[name];
          const writing = active.includes(name);
          return (
            <article key={name} className="clinical-card p-4">
              <div className="flex items-center gap-3">
                <h2 className="font-semibold text-[15px] text-[var(--ink)]">{name}</h2>
                <span className="ml-auto text-[12px] text-[var(--ink-faint)] tnum">
                  {writing ? "writing…" : result ? `${result.seconds.toFixed(1)} s` : "not written"}
                </span>
              </div>
              {result && result.status !== "complete" && (
                <p className="mt-2 text-[13px] text-[var(--warn)]">{NOTES[result.status]}</p>
              )}
              {result?.text && (
                <p className="mt-2 text-[14px] leading-relaxed whitespace-pre-wrap text-[var(--ink)]">{result.text}</p>
              )}
              {!running && result?.status !== "complete" && (
                <button
                  type="button"
                  className="btn-ghost mt-3"
                  onClick={() => write([name], reportPatient.current)}
                >
                  Try again
                </button>
              )}
            </article>
          );
        })}
        {shown.length === 0 && !error && (
          <p className="text-[var(--ink-faint)] text-[14px]">Enter a patient ID to write a report.</p>
        )}
      </div>
    </div>
  );
}
