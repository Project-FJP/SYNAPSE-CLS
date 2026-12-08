export type HostAdapterMode = 'standalone' | 'hermes' | 'claude';

export type WindowKind =
  | 'main'
  | 'dashboard'
  | 'sessions'
  | 'logs'
  | 'settings'
  | 'diagnostics'
  | 'detached_session';

export interface DesktopWindowState {
  id: string;
  kind: WindowKind;
  title: string;
  subtitle: string;
  x: number;
  y: number;
  width: number;
  height: number;
  minWidth: number;
  minHeight: number;
  isOpen: boolean;
  isMinimized: boolean;
  isMaximized: boolean;
  zIndex: number;
  sessionId?: string;
}

export interface ObservatorySettings {
  adapterMode: HostAdapterMode;
  backendUrl: string;
  autoConnectBackend: boolean;
  refreshIntervalMs: number;
  pruneRetentionThreshold: number;
  maxPruningErrorDelta: number;
  wmCapacity: number;
  desktopNotifications: boolean;
  persistWindowLayout: boolean;
  logRetentionLimit: number;
  exportSubdir: string;
  hermesMultiWindow: boolean;
  claudeConfigTarget: 'auto' | 'macos' | 'windows' | 'linux';
}

export type LogLevel = 'INFO' | 'WARN' | 'ERROR' | 'DEBUG';

export interface StructuredLogEntry {
  id: string;
  timestamp: string;
  level: LogLevel;
  source: string;
  message: string;
  details?: string;
}

export interface ManagedProcessInfo {
  id: string;
  name: string;
  description: string;
  adapter: 'core' | 'hermes' | 'claude';
  status: 'stopped' | 'running' | 'error';
  pid: number | null;
  startedAt: string | null;
  uptimeSec: number;
  exitCode: number | null;
  restartCount: number;
  lastError: string | null;
  outputTail: string[];
}

export interface SystemInfoSnapshot {
  platform: string;
  release: string;
  arch: string;
  hostname: string;
  nodeVersion: string;
  python: { available: boolean; version: string | null };
  cpuModel: string;
  cpuCores: number;
  totalMemMb: number;
  freeMemMb: number;
  uptimeSec: number;
  workspaceDir: string;
  dataDir: string;
  exportsDir: string;
  permissions: {
    canReadDataDir: boolean;
    canWriteDataDir: boolean;
    canReadWorkspace: boolean;
  };
  supportedAdapters: HostAdapterMode[];
}

export interface DiagnosticCheckResult {
  id: string;
  name: string;
  status: 'PASS' | 'WARN' | 'FAIL';
  durationMs: number;
  detail: string;
}

export interface OsFileEntry {
  name: string;
  relativePath: string;
  isDir: boolean;
  size: number;
  modifiedAt: string;
}

export interface TimeSeriesPoint {
  tsLabel: string;
  timestampMs: number;
  predictionError: number;
  retrievalLatencyMs: number;
  ca3LoadPct: number;
  throughputOps: number;
}

export interface AppNotificationItem {
  id: string;
  timestamp: string;
  level: 'info' | 'success' | 'warn' | 'error';
  title: string;
  detail?: string;
}
