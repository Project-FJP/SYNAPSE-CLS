export interface BackendConnectionStatus {
  mode: 'local' | 'connected' | 'error';
  apiBase: string;
  latencyMs: number | null;
  semanticBackend?: string;
  errorMessage?: string;
}

export async function probeBackendHealth(
  apiBase: string
): Promise<{ ok: boolean; latencyMs: number; semanticBackend?: string }> {
  const cleanBase = apiBase.replace(/\/+$/, '');
  const t0 = performance.now();
  const res = await fetch(`${cleanBase}/health`, {
    signal: AbortSignal.timeout(2500),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  const data = (await res.json().catch(() => ({}))) as { semantic_backend?: string };
  const latencyMs = Math.max(1, Math.round(performance.now() - t0));
  return { ok: true, latencyMs, semanticBackend: data.semantic_backend };
}

export async function postBackendJson<T = Record<string, unknown>>(
  apiBase: string,
  path: string,
  payload: unknown
): Promise<T> {
  const cleanBase = apiBase.replace(/\/+$/, '');
  const res = await fetch(`${cleanBase}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(5000),
  });
  const data = (await res.json()) as T & { detail?: string };
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

export async function getBackendJson<T = Record<string, unknown>>(
  apiBase: string,
  path: string
): Promise<T> {
  const cleanBase = apiBase.replace(/\/+$/, '');
  const res = await fetch(`${cleanBase}${path}`, {
    signal: AbortSignal.timeout(3000),
  });
  const data = (await res.json()) as T & { detail?: string };
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

export async function putBackendJson<T = Record<string, unknown>>(
  apiBase: string,
  path: string,
  payload: unknown
): Promise<T> {
  const cleanBase = apiBase.replace(/\/+$/, '');
  const res = await fetch(`${cleanBase}${path}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(5000),
  });
  const data = (await res.json()) as T & { detail?: string };
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}
