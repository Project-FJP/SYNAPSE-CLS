import type { HostAdapterMode, ObservatorySettings } from './types';

export const DEFAULT_OBSERVATORY_SETTINGS: ObservatorySettings = {
  adapterMode: 'standalone',
  backendUrl: 'http://127.0.0.1:8000',
  autoConnectBackend: false,
  refreshIntervalMs: 5000,
  pruneRetentionThreshold: 0.28,
  maxPruningErrorDelta: 0.04,
  wmCapacity: 16,
  desktopNotifications: true,
  persistWindowLayout: true,
  logRetentionLimit: 500,
  exportSubdir: 'exports',
  hermesMultiWindow: true,
  claudeConfigTarget: 'auto',
};

export interface SettingsValidationResult {
  valid: boolean;
  errors: Partial<Record<keyof ObservatorySettings, string>>;
  normalized: ObservatorySettings;
}

const VALID_ADAPTERS: HostAdapterMode[] = ['standalone', 'hermes', 'claude'];
const VALID_CLAUDE_TARGETS = ['auto', 'macos', 'windows', 'linux'] as const;

export function validateObservatorySettings(
  raw: Partial<ObservatorySettings>
): SettingsValidationResult {
  const errors: Partial<Record<keyof ObservatorySettings, string>> = {};
  const merged: ObservatorySettings = {
    ...DEFAULT_OBSERVATORY_SETTINGS,
    ...raw,
  };

  if (!VALID_ADAPTERS.includes(merged.adapterMode)) {
    errors.adapterMode = 'Ungültiger Adapter-Modus (erlaubt: standalone, hermes, claude).';
  }

  const trimmedUrl = String(merged.backendUrl ?? '').trim();
  try {
    const parsed = new URL(trimmedUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      errors.backendUrl = 'Backend-URL muss mit http:// oder https:// beginnen.';
    }
  } catch {
    errors.backendUrl = 'Bitte eine gültige HTTP/HTTPS-URL eingeben (z. B. http://127.0.0.1:8000).';
  }

  const refreshMs = Number(merged.refreshIntervalMs);
  if (!Number.isFinite(refreshMs) || refreshMs < 500 || refreshMs > 60000) {
    errors.refreshIntervalMs = 'Aktualisierungsintervall muss zwischen 500 ms und 60.000 ms liegen.';
  }

  const pruneThresh = Number(merged.pruneRetentionThreshold);
  if (!Number.isFinite(pruneThresh) || pruneThresh < 0.05 || pruneThresh > 0.6) {
    errors.pruneRetentionThreshold = 'Pruning-Schwelle muss zwischen 0.05 und 0.60 liegen.';
  }

  const maxErr = Number(merged.maxPruningErrorDelta);
  if (!Number.isFinite(maxErr) || maxErr < 0.01 || maxErr > 0.15) {
    errors.maxPruningErrorDelta = 'Max. Fehleranstieg (Circuit Breaker) muss zwischen 0.01 und 0.15 liegen.';
  }

  const wmCap = Number(merged.wmCapacity);
  if (!Number.isInteger(wmCap) || wmCap < 4 || wmCap > 64) {
    errors.wmCapacity = 'Working-Memory-Kapazität muss eine Ganzzahl zwischen 4 und 64 sein.';
  }

  const logLim = Number(merged.logRetentionLimit);
  if (!Number.isInteger(logLim) || logLim < 50 || logLim > 2000) {
    errors.logRetentionLimit = 'Log-Limit muss zwischen 50 und 2000 Einträgen liegen.';
  }

  const subdir = String(merged.exportSubdir ?? '').trim();
  if (
    !subdir ||
    subdir.includes('..') ||
    subdir.includes('/') ||
    subdir.includes('\\') ||
    subdir.includes('\0') ||
    !/^[a-zA-Z0-9_-]{1,48}$/.test(subdir)
  ) {
    errors.exportSubdir =
      'Export-Unterordner darf nur Buchstaben, Ziffern, "_" oder "-" enthalten (ohne Pfade).';
  }

  if (!VALID_CLAUDE_TARGETS.includes(merged.claudeConfigTarget)) {
    errors.claudeConfigTarget = 'Ungültiges Zielbetriebssystem für Claude-Konfiguration.';
  }

  const normalized: ObservatorySettings = {
    adapterMode: VALID_ADAPTERS.includes(merged.adapterMode) ? merged.adapterMode : 'standalone',
    backendUrl: trimmedUrl.replace(/\/+$/, ''),
    autoConnectBackend: Boolean(merged.autoConnectBackend),
    refreshIntervalMs: Number.isFinite(refreshMs) ? Math.round(refreshMs) : 5000,
    pruneRetentionThreshold: Number.isFinite(pruneThresh) ? Number(pruneThresh.toFixed(2)) : 0.28,
    maxPruningErrorDelta: Number.isFinite(maxErr) ? Number(maxErr.toFixed(2)) : 0.04,
    wmCapacity: Number.isInteger(wmCap) ? wmCap : 16,
    desktopNotifications: Boolean(merged.desktopNotifications),
    persistWindowLayout: Boolean(merged.persistWindowLayout),
    logRetentionLimit: Number.isInteger(logLim) ? logLim : 500,
    exportSubdir: subdir || 'exports',
    hermesMultiWindow: Boolean(merged.hermesMultiWindow),
    claudeConfigTarget: VALID_CLAUDE_TARGETS.includes(merged.claudeConfigTarget)
      ? merged.claudeConfigTarget
      : 'auto',
  };

  return {
    valid: Object.keys(errors).length === 0,
    errors,
    normalized,
  };
}
