import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { HOST_ADAPTERS } from './adapters/platformAdapter';
import { DesktopShell } from './components/DesktopShell';
import { WindowFrame } from './components/WindowFrame';
import { DashboardWindow } from './components/windows/DashboardWindow';
import { DetachedSessionWindow } from './components/windows/DetachedSessionWindow';
import { HelpDiagnosticsWindow } from './components/windows/HelpDiagnosticsWindow';
import { LogTerminalWindow } from './components/windows/LogTerminalWindow';
import { MainObservatoryWindow } from './components/windows/MainObservatoryWindow';
import { SessionsAgentsWindow } from './components/windows/SessionsAgentsWindow';
import { SettingsWindow } from './components/windows/SettingsWindow';
import { DEFAULT_OBSERVATORY_SETTINGS, validateObservatorySettings } from './core/settingsValidator';
import type {
  AppNotificationItem,
  DesktopWindowState,
  DiagnosticCheckResult,
  HostAdapterMode,
  ManagedProcessInfo,
  ObservatorySettings,
  StructuredLogEntry,
  SystemInfoSnapshot,
  TimeSeriesPoint,
} from './core/types';
import {
  cascadeWindows,
  closeWindow,
  createDefaultWindows,
  focusWindow,
  getTopZIndex,
  mergePersistedWindows,
  moveWindow,
  openDetachedSessionWindow,
  openOrFocusWindow,
  resizeWindow,
  tileOpenWindows,
  toggleMaximizeWindow,
  toggleMinimizeWindow,
  type ViewportBounds,
} from './core/windowManager';
import {
  getBackendJson,
  postBackendJson,
  probeBackendHealth,
  putBackendJson,
  type BackendConnectionStatus,
} from './engine/apiClient';
import { osClient } from './engine/osClient';
import {
  cascadeUnlearnTag,
  createInitialObservatoryState,
  executeSafePruning,
  reconsolidateEpisode,
  rememberTextEpisode,
  runSleepReplay,
  toggleAchMode,
  type ConnectedAgent,
  type EpisodicRecord,
  type HardGuards,
  type ProceduralPolicy,
  type SynapseObservatoryState,
  type VerificationStatus,
} from './engine/synapseEngine';

const LS_WINDOWS_KEY = 'synapse_observatory_windows_v2';
const LS_SETTINGS_KEY = 'synapse_observatory_settings_v2';
const LS_ENGINE_STATE_KEY = 'synapse_observatory_engine_v2';

function getViewportBounds(): ViewportBounds {
  if (typeof window === 'undefined') return { width: 1380, height: 780 };
  return {
    width: Math.max(360, window.innerWidth),
    height: Math.max(320, window.innerHeight - 96),
  };
}

function buildInitialTimeSeries(state: SynapseObservatoryState): TimeSeriesPoint[] {
  const now = Date.now();
  return state.predictionErrorHistory.slice(-20).map((err, idx, arr) => {
    const ts = now - (arr.length - 1 - idx) * 5000;
    return {
      tsLabel: new Date(ts).toISOString().slice(11, 19),
      timestampMs: ts,
      predictionError: err,
      retrievalLatencyMs: Number((4.8 + err * 32).toFixed(1)),
      ca3LoadPct: state.ca3LoadPct,
      throughputOps: Math.round(52 + (0.25 - Math.min(0.24, err)) * 90),
    };
  });
}

function downloadBlob(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export default function App() {
  const [viewport, setViewport] = useState<ViewportBounds>(() => getViewportBounds());
  const isCompactViewport = viewport.width < 960;

  const [settings, setSettings] = useState<ObservatorySettings>(() => {
    try {
      const saved = localStorage.getItem(LS_SETTINGS_KEY);
      if (saved) {
        return validateObservatorySettings(JSON.parse(saved) as Partial<ObservatorySettings>).normalized;
      }
    } catch {
      // ignore invalid storage
    }
    return DEFAULT_OBSERVATORY_SETTINGS;
  });

  const [windows, setWindows] = useState<DesktopWindowState[]>(() => {
    try {
      const saved = localStorage.getItem(LS_WINDOWS_KEY);
      if (saved) {
        return mergePersistedWindows(JSON.parse(saved) as DesktopWindowState[], getViewportBounds());
      }
    } catch {
      // ignore invalid storage
    }
    return createDefaultWindows(getViewportBounds());
  });

  const [state, setState] = useState<SynapseObservatoryState>(() => {
    try {
      const saved = localStorage.getItem(LS_ENGINE_STATE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved) as SynapseObservatoryState;
        if (
          parsed &&
          Array.isArray(parsed.episodes) &&
          Array.isArray(parsed.agents) &&
          Array.isArray(parsed.predictionErrorHistory) &&
          Array.isArray(parsed.policies)
        ) {
          return parsed;
        }
      }
    } catch {
      // ignore
    }
    return createInitialObservatoryState();
  });

  const [timeSeries, setTimeSeries] = useState<TimeSeriesPoint[]>(() => buildInitialTimeSeries(state));
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [lastUpdatedIso, setLastUpdatedIso] = useState(() => new Date().toISOString());

  const [osHealthStatus, setOsHealthStatus] = useState<'ok' | 'degraded' | 'offline'>('ok');
  const [systemInfo, setSystemInfo] = useState<SystemInfoSnapshot | null>(null);
  const [processes, setProcesses] = useState<ManagedProcessInfo[]>([]);
  const [processBusyId, setProcessBusyId] = useState<string | null>(null);
  const [processError, setProcessError] = useState<string | null>(null);
  const [logs, setLogs] = useState<StructuredLogEntry[]>([]);
  const [diagnostics, setDiagnostics] = useState<DiagnosticCheckResult[]>([]);
  const [runningDiagnostics, setRunningDiagnostics] = useState(false);
  const [savingSettings, setSavingSettings] = useState(false);

  const [notifications, setNotifications] = useState<AppNotificationItem[]>([]);
  const [showNotifications, setShowNotifications] = useState(false);
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; windowId?: string } | null>(null);

  const [backend, setBackend] = useState<BackendConnectionStatus>({
    mode: 'local',
    apiBase: settings.backendUrl,
    latencyMs: null,
  });

  const toastTimerRef = useRef<number | null>(null);
  const windowSaveTimerRef = useRef<number | null>(null);
  const broadcastRef = useRef<BroadcastChannel | null>(null);

  const pushNotification = useCallback(
    (level: AppNotificationItem['level'], title: string, detail?: string) => {
      const item: AppNotificationItem = {
        id: `notif_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        timestamp: new Date().toISOString(),
        level,
        title,
        detail,
      };
      setNotifications((prev) => [item, ...prev].slice(0, 30));

      if (
        settings.desktopNotifications &&
        typeof Notification !== 'undefined' &&
        Notification.permission === 'granted'
      ) {
        try {
          new Notification(`SYNAPSE-CLS: ${title}`, { body: detail });
        } catch {
          // ignore browser notification errors
        }
      }
    },
    [settings.desktopNotifications]
  );

  const showToast = useCallback(
    (msg: string, level: AppNotificationItem['level'] = 'info') => {
      setToastMessage(msg);
      pushNotification(level, msg);
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
      toastTimerRef.current = window.setTimeout(() => setToastMessage(null), 3200);
    },
    [pushNotification]
  );

  const persistWindows = useCallback(
    (nextWindows: DesktopWindowState[]) => {
      if (!settings.persistWindowLayout) return;
      try {
        localStorage.setItem(LS_WINDOWS_KEY, JSON.stringify(nextWindows));
      } catch {
        // ignore quota errors
      }
      if (windowSaveTimerRef.current !== null) window.clearTimeout(windowSaveTimerRef.current);
      windowSaveTimerRef.current = window.setTimeout(() => {
        osClient.saveWindows(nextWindows).catch(() => {});
      }, 250);
    },
    [settings.persistWindowLayout]
  );

  const updateWindows = useCallback(
    (updater: (prev: DesktopWindowState[]) => DesktopWindowState[]) => {
      setWindows((prev) => {
        const next = updater(prev);
        persistWindows(next);
        return next;
      });
    },
    [persistWindows]
  );

  // Persist local engine state across restarts
  useEffect(() => {
    try {
      localStorage.setItem(LS_ENGINE_STATE_KEY, JSON.stringify(state));
    } catch {
      // ignore
    }
  }, [state]);

  // Viewport resize listener
  useEffect(() => {
    const onResize = () => setViewport(getViewportBounds());
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  // BroadcastChannel for Hermes multi-window sync
  useEffect(() => {
    if (typeof BroadcastChannel === 'undefined') return;
    const ch = new BroadcastChannel('synapse-observatory-sync');
    broadcastRef.current = ch;
    ch.onmessage = (ev) => {
      const data = ev.data as { type?: string; adapterMode?: HostAdapterMode };
      if (data?.type === 'adapter_changed' && data.adapterMode) {
        setSettings((prev) => ({ ...prev, adapterMode: data.adapterMode! }));
      }
    };
    return () => {
      ch.close();
      broadcastRef.current = null;
    };
  }, []);

  const refreshOsData = useCallback(async () => {
    try {
      const [health, procs, logRes] = await Promise.all([
        osClient.getHealth(),
        osClient.getProcesses(),
        osClient.getLogs({ limit: settings.logRetentionLimit }),
      ]);
      setOsHealthStatus(
        health?.status === 'ok' || health?.status === 'degraded' ? health.status : 'offline'
      );
      if (Array.isArray(procs?.processes)) {
        setProcesses(procs.processes);
      }
      if (Array.isArray(logRes?.logs)) {
        setLogs(logRes.logs);
      }
    } catch {
      setOsHealthStatus('offline');
    }
  }, [settings.logRetentionLimit]);

  // Initial load from OS Bridge + URL query parameters (?window=...&adapter=...)
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const urlWin = params.get('window');
    const urlAdapter = params.get('adapter') as HostAdapterMode | null;

    Promise.all([
      osClient.getSettings().catch(() => null),
      osClient.getWindows().catch(() => null),
      osClient.getSystemInfo().catch(() => null),
    ]).then(([savedSettings, savedWinRes, sys]) => {
      if (savedSettings) {
        const validated = validateObservatorySettings(savedSettings).normalized;
        const effective =
          urlAdapter && ['standalone', 'hermes', 'claude'].includes(urlAdapter)
            ? { ...validated, adapterMode: urlAdapter }
            : validated;
        setSettings(effective);
        localStorage.setItem(LS_SETTINGS_KEY, JSON.stringify(effective));
      } else if (urlAdapter && ['standalone', 'hermes', 'claude'].includes(urlAdapter)) {
        setSettings((prev) => ({ ...prev, adapterMode: urlAdapter }));
      }

      if (savedWinRes?.layout && Array.isArray(savedWinRes.layout) && savedWinRes.layout.length > 0) {
        let merged = mergePersistedWindows(savedWinRes.layout, getViewportBounds());
        if (urlWin) {
          merged = openOrFocusWindow(merged, urlWin, getViewportBounds());
        }
        setWindows(merged);
        localStorage.setItem(LS_WINDOWS_KEY, JSON.stringify(merged));
      } else if (urlWin) {
        setWindows((prev) => openOrFocusWindow(prev, urlWin, getViewportBounds()));
      }

      if (sys) setSystemInfo(sys);
    });

    void refreshOsData();
  }, [refreshOsData]);

  // Live Python backend sync
  const syncFromBackend = useCallback(async (apiBase: string) => {
    try {
      const health = await probeBackendHealth(apiBase);
      const [liveState, recentRes] = await Promise.all([
        getBackendJson<{
          semantic_backend?: string;
          hms_trace_count?: number;
          ca3_pair_refcount_size?: number;
          nsm_node_count?: number;
          nsm_edge_count?: number;
          bgpm_policy_count?: number;
          wm_slot_count?: number;
          conflict_trace_count?: number;
        }>(apiBase, '/api/state'),
        getBackendJson<{
          episodes?: {
            trace_id: string;
            created_at_ms: number;
            source_origin: string;
            verification_status: VerificationStatus;
            source_trust_tier: number;
            summary: string;
            triples: { subject: string; predicate: string; object: string; source_trace_id?: string }[];
            tags: string[];
            salience: number;
            consolidated: boolean;
            conflict_links?: string[];
          }[];
        }>(apiBase, '/api/episodes/recent?limit=20').catch(() => ({ episodes: undefined })),
      ]);

      setBackend({
        mode: 'connected',
        apiBase,
        latencyMs: health.latencyMs,
        semanticBackend: liveState.semantic_backend ?? health.semanticBackend,
      });

      setState((prev) => {
        const mappedEpisodes: EpisodicRecord[] | undefined =
          recentRes.episodes && recentRes.episodes.length > 0
            ? recentRes.episodes.map((ep) => ({
                traceId: ep.trace_id,
                timestamp: new Date(ep.created_at_ms || Date.now()).toISOString().slice(11, 19),
                createdAtMs: ep.created_at_ms || Date.now(),
                sourceOrigin: ep.source_origin,
                placeAnchorId: `trace:${ep.trace_id}`,
                verificationStatus: ep.verification_status,
                sourceTrustTier: ep.source_trust_tier,
                summary: ep.summary || `Trace ${ep.trace_id}`,
                triples: ep.triples,
                tags: ep.tags ?? [],
                salience: ep.salience ?? 0.5,
                consolidated: Boolean(ep.consolidated),
                sha256: `live:${ep.trace_id}`,
                conflictWith: ep.conflict_links?.[0],
              }))
            : undefined;

        return {
          ...prev,
          hmsTraceCount: liveState.hms_trace_count ?? prev.hmsTraceCount,
          ca3PairRefcountSize: liveState.ca3_pair_refcount_size ?? prev.ca3PairRefcountSize,
          nsmNodeCount: liveState.nsm_node_count ?? prev.nsmNodeCount,
          nsmEdgeCount: liveState.nsm_edge_count ?? prev.nsmEdgeCount,
          bgpmPolicyCount: liveState.bgpm_policy_count ?? prev.bgpmPolicyCount,
          wmSlotsUsed: liveState.wm_slot_count ?? prev.wmSlotsUsed,
          conflictCount: liveState.conflict_trace_count ?? prev.conflictCount,
          episodes: mappedEpisodes ?? prev.episodes,
        };
      });
    } catch (err) {
      setBackend({
        mode: 'error',
        apiBase,
        latencyMs: null,
        errorMessage: err instanceof Error ? err.message : 'Verbindung fehlgeschlagen',
      });
    }
  }, []);

  const handleManualRefresh = useCallback(() => {
    const now = Date.now();
    const lastErr = state.predictionErrorHistory[state.predictionErrorHistory.length - 1] ?? 0.08;
    const jitter = Number((((now % 17) - 8) * 0.004).toFixed(3));
    const nextErr = Math.max(0.02, Math.min(0.35, Number((lastErr + jitter).toFixed(3))));
    const nextPoint: TimeSeriesPoint = {
      tsLabel: new Date(now).toISOString().slice(11, 19),
      timestampMs: now,
      predictionError: nextErr,
      retrievalLatencyMs: Number((4.5 + nextErr * 30 + (backend.latencyMs ?? 1.5)).toFixed(1)),
      ca3LoadPct: state.ca3LoadPct,
      throughputOps: Math.round(54 + (0.28 - Math.min(0.25, nextErr)) * 95),
    };
    setTimeSeries((prev) => [...prev.slice(-29), nextPoint]);
    setLastUpdatedIso(new Date(now).toISOString());
    void refreshOsData();
    if (backend.mode === 'connected') {
      void syncFromBackend(backend.apiBase);
    }
  }, [backend.apiBase, backend.latencyMs, backend.mode, refreshOsData, state.ca3LoadPct, state.predictionErrorHistory, syncFromBackend]);

  // Auto-Refresh Timer
  useEffect(() => {
    if (!autoRefresh) return;
    const timer = window.setInterval(() => {
      handleManualRefresh();
    }, Math.max(1000, settings.refreshIntervalMs));
    return () => window.clearInterval(timer);
  }, [autoRefresh, handleManualRefresh, settings.refreshIntervalMs]);

  const handleNewHermesWindow = useCallback(() => {
    const firstAgent = state.agents[0];
    const targetId = `hermes_win_${Date.now().toString(36).slice(-4)}`;
    updateWindows((prev) => {
      const res = openDetachedSessionWindow(
        prev,
        {
          sessionId: targetId,
          title: `Hermes Fenster · ${firstAgent?.name ?? 'Neue Sitzung'}`,
          subtitle: 'Ausgelöste Mehrfenster-Sitzung (Cmd/Ctrl+Shift+N)',
        },
        viewport
      );
      return res.windows;
    });
    void osClient.appendLog('INFO', 'window-manager', `Neues Hermes-Fenster geöffnet (${targetId})`).then(() => refreshOsData());
    showToast('Neues Hermes-Fenster geöffnet', 'success');
  }, [refreshOsData, showToast, state.agents, updateWindows, viewport]);

  // Global Keyboard Shortcuts (Ctrl/Cmd+Shift+N, Ctrl/Cmd+1..6, F1, Escape)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.shiftKey && e.key.toLowerCase() === 'n') {
        e.preventDefault();
        handleNewHermesWindow();
        return;
      }
      if (e.key === 'F1') {
        e.preventDefault();
        updateWindows((prev) => openOrFocusWindow(prev, 'diagnostics', viewport));
        return;
      }
      if (e.key === 'Escape') {
        setContextMenu(null);
        setShowNotifications(false);
        return;
      }
      if (mod && ['1', '2', '3', '4', '5', '6'].includes(e.key)) {
        e.preventDefault();
        const ids = ['main', 'dashboard', 'sessions', 'logs', 'settings', 'diagnostics'];
        const target = ids[Number(e.key) - 1];
        if (target) updateWindows((prev) => openOrFocusWindow(prev, target, viewport));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleNewHermesWindow, updateWindows, viewport]);

  // Dismiss context menu on click
  useEffect(() => {
    if (!contextMenu) return;
    const close = () => setContextMenu(null);
    window.addEventListener('click', close);
    return () => window.removeEventListener('click', close);
  }, [contextMenu]);

  const activeWindowId = useMemo(() => {
    const safeWindows = Array.isArray(windows) ? windows : [];
    const open = safeWindows.filter((w) => w.isOpen && !w.isMinimized);
    if (open.length === 0) return null;
    const topZ = getTopZIndex(open);
    return open.find((w) => w.zIndex === topZ)?.id ?? open[0].id;
  }, [windows]);

  // Handlers
  async function handleSaveSettings(next: ObservatorySettings) {
    setSavingSettings(true);
    try {
      const saved = await osClient.saveSettings(next).catch(() => next);
      setSettings(saved);
      localStorage.setItem(LS_SETTINGS_KEY, JSON.stringify(saved));
      broadcastRef.current?.postMessage({ type: 'adapter_changed', adapterMode: saved.adapterMode });
      void refreshOsData();
      showToast('Einstellungen gespeichert', 'success');
    } finally {
      setSavingSettings(false);
    }
  }

  async function handleReloadSettings() {
    try {
      const loaded = await osClient.getSettings();
      const validated = validateObservatorySettings(loaded).normalized;
      setSettings(validated);
      localStorage.setItem(LS_SETTINGS_KEY, JSON.stringify(validated));
      showToast('Einstellungen vom Datenträger geladen', 'info');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Laden fehlgeschlagen', 'error');
    }
  }

  function handleChangeAdapter(mode: HostAdapterMode) {
    const next = { ...settings, adapterMode: mode };
    void handleSaveSettings(next);
    void osClient.appendLog('INFO', 'adapter', `Host-Adapter gewechselt auf: ${HOST_ADAPTERS[mode].label}`).then(() => refreshOsData());
  }

  async function handleProcessAction(id: string, action: 'start' | 'stop' | 'restart' | 'ping') {
    setProcessBusyId(id);
    setProcessError(null);
    try {
      if (action === 'start') await osClient.startProcess(id);
      else if (action === 'stop') await osClient.stopProcess(id);
      else if (action === 'restart') await osClient.restartProcess(id);
      else await osClient.sendProcessCommand(id, 'status');
      await refreshOsData();
      showToast(`Prozess ${id}: ${action.toUpperCase()} ausgeführt`, 'success');
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Prozessaktion fehlgeschlagen';
      setProcessError(msg);
      showToast(msg, 'error');
    } finally {
      setProcessBusyId(null);
    }
  }

  async function handleRunDiagnostics() {
    setRunningDiagnostics(true);
    try {
      const [sys, diag] = await Promise.all([osClient.getSystemInfo(), osClient.runDiagnostics()]);
      setSystemInfo(sys);
      setDiagnostics(Array.isArray(diag?.checks) ? diag.checks : []);
      await refreshOsData();
      showToast('Systemdiagnose abgeschlossen', 'success');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Diagnose fehlgeschlagen', 'error');
    } finally {
      setRunningDiagnostics(false);
    }
  }

  async function handleExportLogs(format: 'log' | 'json') {
    try {
      const res = await osClient.exportLogs(format);
      const content =
        format === 'json'
          ? JSON.stringify(logs, null, 2)
          : logs.map((l) => `[${l.timestamp}] [${l.level}] [${l.source}] ${l.message}`).join('\n');
      downloadBlob(res.fileName, content, format === 'json' ? 'application/json' : 'text/plain');
      await refreshOsData();
      showToast(`Logs exportiert (${res.fileName})`, 'success');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Log-Export fehlgeschlagen', 'error');
    }
  }

  async function handleExportMetrics(format: 'csv' | 'json', rows: Record<string, unknown>[]) {
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    const filename = `synapse-metrics-${stamp}.${format}`;
    let content = '';
    if (format === 'json') {
      content = JSON.stringify({ exportedAt: new Date().toISOString(), rows }, null, 2);
    } else {
      const headers = rows.length > 0 ? Object.keys(rows[0]) : ['traceId', 'status'];
      const csvRows = rows.map((r) =>
        headers.map((h) => `"${String(r[h] ?? '').replace(/"/g, '""')}"`).join(',')
      );
      content = [headers.join(','), ...csvRows].join('\n');
    }
    downloadBlob(filename, content, format === 'json' ? 'application/json' : 'text/csv');
    try {
      await osClient.writeFile(`${settings.exportSubdir}/${filename}`, content);
      await osClient.appendLog('INFO', 'dashboard', `Metriken exportiert: ${filename}`);
      await refreshOsData();
    } catch {
      // browser download already succeeded
    }
    showToast(`Dashboard-Export gespeichert (${filename})`, 'success');
  }

  function handleDetachAgentSession(agent: ConnectedAgent) {
    updateWindows((prev) => {
      const res = openDetachedSessionWindow(
        prev,
        {
          sessionId: agent.id,
          title: `Sitzung · ${agent.name}`,
          subtitle: `${agent.modelLabel} · ${HOST_ADAPTERS[settings.adapterMode].label}`,
        },
        viewport
      );
      return res.windows;
    });
    showToast(`Sitzung "${agent.name}" in eigenes Fenster gelöst`, 'success');
  }

  // Cognitive engine handlers
  function handleToggleAchMode() {
    setState((prev) => toggleAchMode(prev));
  }

  async function handleRunSleepReplay() {
    if (backend.mode === 'connected') {
      try {
        const res = await postBackendJson<{ episodes_replayed?: number }>(backend.apiBase, '/sleep', {
          batch_size: 50,
          consolidation_step: 0.5,
          cycles: 1,
        });
        await syncFromBackend(backend.apiBase);
        showToast(`Sleep Replay abgeschlossen · ${res.episodes_replayed ?? 0} replayed`, 'success');
        return;
      } catch {
        // fallback to local engine
      }
    }
    setState((prev) => {
      const res = runSleepReplay(prev);
      showToast(`Sleep Replay abgeschlossen · ${res.consolidatedCount} Trace(s) konsolidiert`, 'success');
      return res.nextState;
    });
    void osClient.appendLog('INFO', 'engine', 'Offline Sleep Replay Zyklus ausgeführt').then(() => refreshOsData());
  }

  async function handleExecutePruning() {
    if (backend.mode === 'connected') {
      try {
        const res = await postBackendJson<{
          compressed_episodes?: number;
          pruned_hippocampal_indices?: number;
          rolled_back?: boolean;
        }>(backend.apiBase, '/prune', {
          agent_id: 'system_admin',
        });
        await syncFromBackend(backend.apiBase);
        const total = (res.compressed_episodes ?? 0) + (res.pruned_hippocampal_indices ?? 0);
        showToast(
          res.rolled_back
            ? 'Live-Pruning per 4-%-Circuit-Breaker zurückgerollt'
            : `Live-Pruning abgeschlossen · ${total} komprimiert/bereinigt`,
          res.rolled_back ? 'warn' : 'success'
        );
        return;
      } catch {
        // fallback
      }
    }
    setState((prev) => {
      const res = executeSafePruning(prev);
      showToast(`Safe Pruning abgeschlossen · ${res.prunedCount} bereinigt`, 'success');
      return res.nextState;
    });
    void osClient.appendLog('INFO', 'engine', 'Safe Pruning mit 4%-Circuit-Breaker ausgeführt').then(() => refreshOsData());
  }

  function handleToggleGuard(guardKey: keyof HardGuards) {
    setState((prev) => ({
      ...prev,
      guards: { ...prev.guards, [guardKey]: !prev.guards[guardKey] },
    }));
  }

  async function handleCascadePurge(rawTag: string) {
    const cleanTag = rawTag.replace(/^retention_tag:\s*/i, '').trim() || 'pii_user42';
    if (backend.mode === 'connected') {
      try {
        await postBackendJson(backend.apiBase, '/unlearn', {
          agent_id: 'system_admin',
          tag: cleanTag,
          checkpoint_wal: true,
        });
        await syncFromBackend(backend.apiBase);
      } catch {
        // keep local synchronized
      }
    }
    setState((prev) => {
      const res = cascadeUnlearnTag(prev, cleanTag);
      showToast(`${res.purgedCount} Trace(s) für "${cleanTag}" gelöscht`, 'success');
      return res.nextState;
    });
    void osClient.appendLog('INFO', 'unlearn', `Cascade-Unlearning für Tag "${cleanTag}" ausgeführt`).then(() => refreshOsData());
  }

  function handleReconsolidate(params: {
    traceId: string;
    subject: string;
    predicate: string;
    object: string;
    trustedInternal: boolean;
  }) {
    if (backend.mode === 'connected' && params.trustedInternal) {
      postBackendJson(backend.apiBase, '/reconsolidate', {
        agent_id: 'system_admin',
        target_episode_id: params.traceId,
        new_triples: [{ subject: params.subject, predicate: params.predicate, object: params.object, confidence: 1.0 }],
      })
        .then(() => syncFromBackend(backend.apiBase))
        .catch(() => {});
    }
    let result: { accepted: boolean; reason?: string } = { accepted: false, reason: 'Fehlgeschlagen' };
    setState((prev) => {
      const out = reconsolidateEpisode(prev, params);
      result = { accepted: out.accepted, reason: out.reason };
      showToast(out.accepted ? `${params.traceId} rekonsolidiert` : out.reason ?? 'Blockiert', out.accepted ? 'success' : 'warn');
      return out.nextState;
    });
    return result;
  }

  function handleEncodeFreeText(params: {
    text: string;
    sourceOrigin: string;
    sourceTrustTier: number;
    trustedInternal: boolean;
  }) {
    if (backend.mode === 'connected') {
      postBackendJson(backend.apiBase, '/remember', {
        agent_id: params.trustedInternal ? 'system_admin' : 'hermes',
        text: params.text,
        tags: [params.sourceOrigin],
        requested_trust: params.trustedInternal
          ? 'TRUSTED_INTERNAL'
          : params.sourceTrustTier >= 0.7
            ? 'VERIFIED_AGENT'
            : 'UNVERIFIED_CHAT',
      })
        .then(() => syncFromBackend(backend.apiBase))
        .catch(() => {});
    }
    let traceId: string | null = null;
    let tripleCount = 0;
    setState((prev) => {
      const res = rememberTextEpisode(prev, params);
      traceId = res.createdEpisode?.traceId ?? null;
      tripleCount = res.triples.length;
      showToast(traceId ? `${traceId} kodiert (${tripleCount} Tripel)` : 'Keine gültigen Tripel extrahiert', traceId ? 'success' : 'warn');
      return res.nextState;
    });
    return { traceId, tripleCount };
  }

  const handleRecallText =
    backend.mode === 'connected'
      ? async (query: string) => {
          try {
            const res = await postBackendJson<{
              verdict: string;
              semantic_triples: { subject: string; predicate: string; object: string }[];
              reconstructed_gap_ratio: number;
              provenance: {
                record_id: string;
                agent_id?: string | null;
                trust_bucket: string;
              }[];
              formatted_output?: { formatted?: string } | null;
            }>(backend.apiBase, '/recall', { query_text: query, top_k: 5 });

            const primaryProv = res.provenance?.[0];
            const isVerified = res.verdict === 'gesichert' || res.verdict === 'wahrscheinlich';
            const tripleSummary = res.semantic_triples
              .map((t) => `${t.subject} ${t.predicate} ${t.object}`)
              .join(' · ');

            return {
              matchedTraceId: primaryProv?.record_id ?? null,
              confidence: Number(Math.max(0.1, 1 - (res.reconstructed_gap_ratio ?? 0.2)).toFixed(2)),
              verified: isVerified,
              gapRatioPct: Math.max(0, Math.min(100, Math.round((res.reconstructed_gap_ratio ?? 0.1) * 100))),
              summary: res.formatted_output?.formatted || tripleSummary || 'Kein Treffer in CA3.',
              sourceOrigin: primaryProv?.agent_id || primaryProv?.trust_bucket || 'semantic_prior',
              trustTier: res.verdict === 'gesichert' ? 0.94 : isVerified ? 0.78 : 0.45,
              sequenceEpoch: primaryProv ? `trace:${primaryProv.record_id}` : 'semantic_prior',
              semanticBackend: backend.semanticBackend,
            };
          } catch {
            return null;
          }
        }
      : undefined;

  const handleQueryPolicy =
    backend.mode === 'connected'
      ? async (tokens: string[]): Promise<ProceduralPolicy | null> => {
          try {
            const res = await postBackendJson<{
              policy: {
                policy_id: string;
                expected_reward: number;
                action_sequence: string[];
                trigger_tags: string[];
              } | null;
            }>(backend.apiBase, '/api/policy/select', { context_cues: [], tags: tokens, goal: '' });
            if (!res.policy) return null;
            return {
              policyId: res.policy.policy_id,
              qValueEstimate: res.policy.expected_reward,
              actionSequence: res.policy.action_sequence,
              triggerTags: res.policy.trigger_tags,
            };
          } catch {
            return null;
          }
        }
      : undefined;

  function handleUpdateAgentTrust(agentId: string, trust: number) {
    if (backend.mode === 'connected') {
      const maxTrustBucket =
        trust >= 0.9
          ? 'TRUSTED_INTERNAL'
          : trust >= 0.7
            ? 'VERIFIED_AGENT'
            : 'UNVERIFIED_CHAT';
      void putBackendJson(backend.apiBase, `/agents/${encodeURIComponent(agentId)}/policy`, {
        admin_agent_id: 'dashboard_ui',
        max_trust_bucket: maxTrustBucket,
      }).catch(() => {});
    }
    setState((prev) => ({
      ...prev,
      agents: prev.agents.map((a) => (a.id === agentId ? { ...a, sourceTrustTier: trust } : a)),
    }));
  }

  function handleToggleAgentQuarantine(agentId: string) {
    const target = state.agents.find((a) => a.id === agentId);
    const nextQ = target ? !target.quarantined : true;
    if (backend.mode === 'connected') {
      void putBackendJson(backend.apiBase, `/agents/${encodeURIComponent(agentId)}/policy`, {
        admin_agent_id: 'dashboard_ui',
        is_quarantined: nextQ,
      }).catch(() => {});
    }
    setState((prev) => {
      showToast(`${target?.name ?? agentId} ${nextQ ? 'unter Quarantäne' : 'freigegeben'}`, nextQ ? 'warn' : 'success');
      return {
        ...prev,
        agents: prev.agents.map((a) =>
          a.id === agentId
            ? { ...a, quarantined: nextQ, permissions: nextQ ? 'READ ONLY' : 'READ + WRITE' }
            : a
        ),
      };
    });
  }

  function handleAddClient(name: string, modelLabel: string, trust: number) {
    const id = `agent_${Date.now()}`;
    setState((prev) => ({
      ...prev,
      agents: [
        ...prev.agents,
        {
          id,
          name,
          modelLabel,
          iconKey: 'bot',
          sourceTrustTier: trust,
          permissions: trust >= 0.5 ? 'READ + WRITE' : 'READ ONLY',
          wmQuotaUsed: 0,
          wmQuotaMax: 16,
          quarantined: trust < 0.5,
          online: true,
        },
      ],
    }));
    showToast(`Sitzung registriert: ${name}`, 'success');
  }

  const safeProcesses = Array.isArray(processes) ? processes : [];
  const safeWindows = Array.isArray(windows) ? windows : [];
  const activeProcessCount = safeProcesses.filter((p) => p.status === 'running').length;
  const openVisibleCount = safeWindows.filter((w) => w.isOpen && !w.isMinimized).length;

  return (
    <DesktopShell
      windows={windows}
      activeWindowId={activeWindowId}
      adapterMode={settings.adapterMode}
      osHealthStatus={osHealthStatus}
      pythonConnected={backend.mode === 'connected'}
      activeProcessCount={activeProcessCount}
      notifications={notifications}
      showNotifications={showNotifications}
      onToggleNotifications={() => setShowNotifications((p) => !p)}
      onClearNotifications={() => setNotifications([])}
      onChangeAdapter={handleChangeAdapter}
      onOpenWindow={(id) => updateWindows((prev) => openOrFocusWindow(prev, id, viewport))}
      onTileWindows={() => updateWindows((prev) => tileOpenWindows(prev, viewport))}
      onCascadeWindows={() => updateWindows((prev) => cascadeWindows(prev, viewport))}
      onNewHermesWindow={handleNewHermesWindow}
      onDesktopContextMenu={(e) => {
        if ((e.target as HTMLElement).closest('section[data-testid^="window-"]')) return;
        e.preventDefault();
        setContextMenu({ x: e.clientX, y: e.clientY });
      }}
      toastMessage={toastMessage}
    >
      {openVisibleCount === 0 && (
        <div className="h-full flex items-center justify-center p-6">
          <div className="bg-surface-container-low border border-outline-variant rounded-[8px] p-6 max-w-md text-center flex flex-col gap-3">
            <h2 className="text-[15px] font-semibold text-on-surface">Alle Fenster minimiert oder geschlossen</h2>
            <p className="text-[12px] text-on-surface-variant">
              Wähle unten in der Fensterleiste ein Fenster aus oder stelle die Standardansicht wieder her.
            </p>
            <button
              type="button"
              onClick={() => updateWindows(() => createDefaultWindows(viewport))}
              className="px-4 py-2 rounded-[6px] bg-primary text-on-primary text-[12px] font-medium cursor-pointer"
            >
              Standard-Fensterlayout wiederherstellen
            </button>
          </div>
        </div>
      )}

      <div className={isCompactViewport ? 'flex flex-col gap-4 pb-4' : 'relative w-full h-full'}>
        {windows.map((win) => (
          <WindowFrame
            key={win.id}
            win={win}
            isActive={win.id === activeWindowId}
            isCompactViewport={isCompactViewport}
            popoutUrl={HOST_ADAPTERS[settings.adapterMode].buildPopoutUrl(win.id, win.sessionId)}
            onFocus={(id) => updateWindows((prev) => focusWindow(prev, id))}
            onClose={(id) => updateWindows((prev) => closeWindow(prev, id))}
            onMinimize={(id) => updateWindows((prev) => toggleMinimizeWindow(prev, id))}
            onToggleMaximize={(id) => updateWindows((prev) => toggleMaximizeWindow(prev, id))}
            onMove={(id, x, y) => updateWindows((prev) => moveWindow(prev, id, x, y, viewport))}
            onResize={(id, w, h) => updateWindows((prev) => resizeWindow(prev, id, w, h, viewport))}
            onPopoutWindow={(w) => {
              const res = openDetachedSessionWindow(
                windows,
                {
                  sessionId: w.sessionId ?? w.id,
                  title: `Ausgelöst · ${w.title}`,
                  subtitle: `${HOST_ADAPTERS[settings.adapterMode].label} · Eigenes Fenster`,
                },
                viewport
              );
              updateWindows(() => res.windows);
              showToast(`${w.title} in neues Fenster dupliziert`, 'info');
            }}
            onContextMenu={(e, w) => {
              e.preventDefault();
              e.stopPropagation();
              setContextMenu({ x: e.clientX, y: e.clientY, windowId: w.id });
            }}
          >
            {win.kind === 'main' && (
              <MainObservatoryWindow
                state={state}
                backend={backend}
                adapterMode={settings.adapterMode}
                onConnectBackend={(url) => void syncFromBackend(url.trim() || settings.backendUrl)}
                onDisconnectBackend={() => {
                  setBackend((p) => ({ ...p, mode: 'local', latencyMs: null }));
                  showToast('Auf lokale Engine umgeschaltet', 'info');
                }}
                onToggleAchMode={handleToggleAchMode}
                onRunSleepReplay={() => void handleRunSleepReplay()}
                onExecutePruning={() => void handleExecutePruning()}
                onRecallText={handleRecallText}
                onReconsolidate={handleReconsolidate}
                onToggleGuard={handleToggleGuard}
                onCascadePurge={(tag) => void handleCascadePurge(tag)}
                onEncodeFreeText={handleEncodeFreeText}
                onQueryPolicy={handleQueryPolicy}
                onOpenDesktopWindow={(id) => updateWindows((prev) => openOrFocusWindow(prev, id, viewport))}
                onNotify={(m) => showToast(m, 'info')}
              />
            )}

            {win.kind === 'dashboard' && (
              <DashboardWindow
                state={state}
                timeSeries={timeSeries}
                autoRefreshEnabled={autoRefresh}
                refreshIntervalMs={settings.refreshIntervalMs}
                lastUpdatedIso={lastUpdatedIso}
                onToggleAutoRefresh={() => setAutoRefresh((p) => !p)}
                onManualRefresh={handleManualRefresh}
                onExportMetrics={(fmt, rows) => void handleExportMetrics(fmt, rows)}
              />
            )}

            {win.kind === 'sessions' && (
              <SessionsAgentsWindow
                state={state}
                processes={processes}
                processBusyId={processBusyId}
                processError={processError}
                onStartProcess={(id) => void handleProcessAction(id, 'start')}
                onStopProcess={(id) => void handleProcessAction(id, 'stop')}
                onRestartProcess={(id) => void handleProcessAction(id, 'restart')}
                onPingProcess={(id) => void handleProcessAction(id, 'ping')}
                onRefreshProcesses={() => void refreshOsData()}
                onUpdateAgentTrust={handleUpdateAgentTrust}
                onToggleAgentQuarantine={handleToggleAgentQuarantine}
                onAddClient={handleAddClient}
                onDetachSession={handleDetachAgentSession}
              />
            )}

            {win.kind === 'logs' && (
              <LogTerminalWindow
                logs={logs}
                onRefreshLogs={() => void refreshOsData()}
                onClearLogs={() =>
                  void osClient.clearLogs().then((res) => {
                    setLogs(Array.isArray(res?.logs) ? res.logs : []);
                    showToast('Log-Puffer geleert', 'info');
                  })
                }
                onExportLogs={(fmt) => void handleExportLogs(fmt)}
                onRunTerminalCommand={async (cmd) => {
                  const res = await osClient.runTerminalCommand(cmd);
                  await refreshOsData();
                  return res;
                }}
              />
            )}

            {win.kind === 'settings' && (
              <SettingsWindow
                settings={settings}
                saving={savingSettings}
                onSaveSettings={handleSaveSettings}
                onReloadSettings={handleReloadSettings}
              />
            )}

            {win.kind === 'diagnostics' && (
              <HelpDiagnosticsWindow
                systemInfo={systemInfo}
                diagnostics={diagnostics}
                runningDiagnostics={runningDiagnostics}
                onRunDiagnostics={() => void handleRunDiagnostics()}
                onRefreshSystemInfo={() =>
                  void osClient.getSystemInfo().then((s) => {
                    setSystemInfo(s);
                    showToast('Systemdaten aktualisiert', 'info');
                  })
                }
                onNotify={(m) => showToast(m, 'info')}
              />
            )}

            {win.kind === 'detached_session' && (
              <DetachedSessionWindow
                sessionId={win.sessionId ?? win.id}
                agent={state.agents.find((a) => a.id === win.sessionId)}
                onEncodeEpisode={handleEncodeFreeText}
                onToggleQuarantine={handleToggleAgentQuarantine}
                onNotify={(m) => showToast(m, 'info')}
              />
            )}
          </WindowFrame>
        ))}
      </div>

      {/* Right-Click Context Menu */}
      {contextMenu && (
        <div
          role="menu"
          aria-label="Desktop-Kontextmenü"
          style={{
            left: Math.min(contextMenu.x, Math.max(16, viewport.width - 210)),
            top: Math.min(contextMenu.y, Math.max(16, viewport.height - 180)),
          }}
          className="fixed z-50 w-52 rounded-[8px] bg-surface-container border border-outline shadow-[0_12px_32px_rgba(0,0,0,0.65)] p-1.5 flex flex-col gap-0.5 text-[12px]"
        >
          <button
            type="button"
            role="menuitem"
            onClick={() => updateWindows((prev) => tileOpenWindows(prev, viewport))}
            className="text-left px-2.5 py-1.5 rounded-[5px] hover:bg-surface-container-high text-on-surface cursor-pointer"
          >
            Alle Fenster kacheln
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => updateWindows((prev) => cascadeWindows(prev, viewport))}
            className="text-left px-2.5 py-1.5 rounded-[5px] hover:bg-surface-container-high text-on-surface cursor-pointer"
          >
            Fenster kaskadieren
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={handleNewHermesWindow}
            className="text-left px-2.5 py-1.5 rounded-[5px] hover:bg-surface-container-high text-on-surface cursor-pointer"
          >
            Neues Hermes-Fenster
          </button>
          {contextMenu.windowId && (
            <button
              type="button"
              role="menuitem"
              onClick={() => updateWindows((prev) => closeWindow(prev, contextMenu.windowId!))}
              className="text-left px-2.5 py-1.5 rounded-[5px] hover:bg-quarantined-container text-quarantined cursor-pointer"
            >
              Dieses Fenster schließen
            </button>
          )}
          <div className="my-1 border-t border-outline-variant" />
          <button
            type="button"
            role="menuitem"
            onClick={() => updateWindows((prev) => openOrFocusWindow(prev, 'diagnostics', viewport))}
            className="text-left px-2.5 py-1.5 rounded-[5px] hover:bg-surface-container-high text-on-surface cursor-pointer"
          >
            Hilfe &amp; Diagnose öffnen
          </button>
          <button
            type="button"
            role="menuitem"
            onClick={() => updateWindows(() => createDefaultWindows(viewport))}
            className="text-left px-2.5 py-1.5 rounded-[5px] hover:bg-surface-container-high text-on-surface-variant cursor-pointer"
          >
            Layout zurücksetzen
          </button>
        </div>
      )}
    </DesktopShell>
  );
}
