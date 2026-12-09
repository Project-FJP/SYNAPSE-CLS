import type {
  DesktopWindowState,
  DiagnosticCheckResult,
  LogLevel,
  ManagedProcessInfo,
  ObservatorySettings,
  OsFileEntry,
  StructuredLogEntry,
  SystemInfoSnapshot,
} from '../core/types';

async function requestJson<T>(url: string, init?: RequestInit, timeoutMs = 4500): Promise<T> {
  const res = await fetch(url, {
    ...init,
    signal: AbortSignal.timeout(timeoutMs),
  });
  const text = await res.text();
  let data: (T & { error?: string }) | null = null;
  if (text.trim().length > 0) {
    try {
      data = JSON.parse(text) as T & { error?: string };
    } catch {
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      throw new Error(`Ungültige JSON-Antwort von ${url}`);
    }
  }
  if (!res.ok) {
    throw new Error(data?.error || `HTTP ${res.status}`);
  }
  if (!data || typeof data !== 'object') {
    throw new Error(`Leere Antwort von ${url}`);
  }
  return data;
}

export const osClient = {
  getHealth: () =>
    requestJson<{
      status: 'ok' | 'degraded';
      platform: string;
      arch: string;
      nodeVersion: string;
      uptimeSec: number;
      dataDir: string;
      workspaceDir: string;
      activeProcesses: number;
      permissions: { canReadDataDir: boolean; canWriteDataDir: boolean; canReadWorkspace: boolean };
      timestamp: string;
    }>('/api/os/health', undefined, 2500),

  getSystemInfo: () => requestJson<SystemInfoSnapshot>('/api/os/system-info'),

  getSettings: () => requestJson<ObservatorySettings>('/api/os/settings'),
  saveSettings: (settings: ObservatorySettings) =>
    requestJson<ObservatorySettings>('/api/os/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    }),

  getWindows: () =>
    requestJson<{ layout: DesktopWindowState[] | null }>('/api/os/windows'),
  saveWindows: (layout: DesktopWindowState[]) =>
    requestJson<{ ok: boolean; savedAt: string }>('/api/os/windows', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ layout }),
    }),

  getLogs: (params?: { level?: string; q?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params?.level) qs.set('level', params.level);
    if (params?.q) qs.set('q', params.q);
    if (params?.limit) qs.set('limit', String(params.limit));
    return requestJson<{ logs: StructuredLogEntry[]; total: number }>(`/api/os/logs?${qs.toString()}`);
  },

  appendLog: (level: LogLevel, source: string, message: string, details?: string) =>
    requestJson<StructuredLogEntry>('/api/os/logs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ level, source, message, details }),
    }),

  clearLogs: () =>
    requestJson<{ ok: boolean; logs: StructuredLogEntry[] }>('/api/os/logs', { method: 'DELETE' }),

  exportLogs: (format: 'log' | 'json') =>
    requestJson<{ ok: boolean; fileName: string; relativePath: string; bytes: number }>('/api/os/logs/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ format }),
    }),

  listFiles: (scope: 'data' | 'workspace', relPath = '') => {
    const qs = new URLSearchParams({ scope, path: relPath });
    return requestJson<{ scope: string; baseDir: string; currentPath: string; entries: OsFileEntry[] }>(
      `/api/os/files?${qs.toString()}`
    );
  },

  readFile: (scope: 'data' | 'workspace', relPath: string) => {
    const qs = new URLSearchParams({ scope, path: relPath });
    return requestJson<{ scope: string; path: string; size: number; content: string }>(
      `/api/os/file?${qs.toString()}`
    );
  },

  writeFile: (relPath: string, content: string) =>
    requestJson<{ ok: boolean; path: string; bytes: number }>('/api/os/file', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: relPath, content }),
    }),

  getProcesses: () => requestJson<{ processes: ManagedProcessInfo[] }>('/api/os/processes'),
  startProcess: (id: string) =>
    requestJson<ManagedProcessInfo>(`/api/os/processes/${encodeURIComponent(id)}/start`, { method: 'POST' }, 6000),
  stopProcess: (id: string) =>
    requestJson<ManagedProcessInfo>(`/api/os/processes/${encodeURIComponent(id)}/stop`, { method: 'POST' }, 6000),
  restartProcess: (id: string) =>
    requestJson<ManagedProcessInfo>(`/api/os/processes/${encodeURIComponent(id)}/restart`, { method: 'POST' }, 8000),
  sendProcessCommand: (id: string, command: string) =>
    requestJson<{ ok: boolean; sent: string }>(`/api/os/processes/${encodeURIComponent(id)}/command`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command }),
    }),

  runTerminalCommand: (command: string) =>
    requestJson<{ ok: boolean; command: string; output: string; level: LogLevel }>('/api/os/terminal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command }),
    }),

  runDiagnostics: () =>
    requestJson<{ ranAt: string; checks: DiagnosticCheckResult[] }>('/api/os/diagnostics/run', { method: 'POST' }, 10000),
};
