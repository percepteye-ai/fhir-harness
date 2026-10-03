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
