export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8010";

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

// Trace page in your tracing UI, e.g. https://<your-signoz-host>/trace/{trace_id}
const TRACE_URL_TEMPLATE = process.env.NEXT_PUBLIC_TRACE_URL_TEMPLATE || "";

export function traceUrl(traceId: string): string | null {
  return TRACE_URL_TEMPLATE ? TRACE_URL_TEMPLATE.replace("{trace_id}", traceId) : null;
}

export async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(apiUrl(path));
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

/** POST and call onEvent for each server-sent event until the stream ends. */
export async function postEvents<T>(
  path: string,
  body: unknown,
  signal: AbortSignal,
  onEvent: (event: T) => void,
): Promise<void> {
  const res = await fetch(apiUrl(path), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    const detail = await res.json().then((d) => d.detail, () => null);
    throw new Error(typeof detail === "string" ? detail : `${res.status} ${res.statusText}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buf += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const line = buf.slice(0, idx).split("\n").find((l) => l.startsWith("data:"));
      buf = buf.slice(idx + 2);
      if (line) onEvent(JSON.parse(line.slice(5)) as T);
    }
  }
}
