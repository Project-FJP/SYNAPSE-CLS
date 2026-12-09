import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import express, { type Request, type Response, type Router } from 'express';

export type LogLevel = 'INFO' | 'WARN' | 'ERROR' | 'DEBUG';

export interface StructuredLogEntry {
  id: string;
  timestamp: string;
  level: LogLevel;
  source: string;
  message: string;
  details?: string;
}

export interface ProcessProfileDef {
  id: string;
  name: string;
  description: string;
  command: string;
  args: string[];
  env?: Record<string, string>;
  adapter: 'core' | 'hermes' | 'claude';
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

export interface OsBridgeOptions {
  workspaceDir: string;
  dataDir: string;
  profiles?: ProcessProfileDef[];
}

export interface OsBridgeHandle {
  router: Router;
  shutdownAll: () => Promise<void>;
  getDataDir: () => string;
}

const DEFAULT_SETTINGS = {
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

function resolveConfinedPath(baseDir: string, unsafeRelativePath: string): string {
  const normalizedInput = (unsafeRelativePath || '').replace(/\0/g, '').trim();
  const baseResolved = path.resolve(baseDir);
  if (!normalizedInput || normalizedInput === '.' || normalizedInput === '/') {
    return baseResolved;
  }
  const candidate = path.resolve(baseResolved, normalizedInput);
  if (candidate !== baseResolved && !candidate.startsWith(baseResolved + path.sep)) {
    throw new Error('Zugriff außerhalb des erlaubten Arbeitsverzeichnisses verweigert (Pfad-Schutz).');
  }
  return candidate;
}

async function ensureDir(dirPath: string): Promise<void> {
  await fs.mkdir(dirPath, { recursive: true });
}

async function atomicWriteJson(filePath: string, data: unknown): Promise<void> {
  await ensureDir(path.dirname(filePath));
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  await fs.writeFile(tmpPath, JSON.stringify(data, null, 2), 'utf8');
  await fs.rename(tmpPath, filePath);
}

async function readJsonOrDefault<T>(filePath: string, fallback: T): Promise<T> {
  try {
    const raw = await fs.readFile(filePath, 'utf8');
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function resolveUnifiedSynapseEnv(): Record<string, string> {
  const home = os.homedir();
  const xdgConfig = (process.env.XDG_CONFIG_HOME || '').trim() || path.join(home, '.config');
  const xdgData = (process.env.XDG_DATA_HOME || '').trim() || path.join(home, '.local', 'share');

  const configDir = (process.env.SYNAPSE_CONFIG_DIR || '').trim() || path.join(xdgConfig, 'synapse-cls');
  const envFromFile: Record<string, string> = {};
  const dotEnvPath = path.join(configDir, '.env');
  try {
    if (fsSync.existsSync(dotEnvPath)) {
      const raw = fsSync.readFileSync(dotEnvPath, 'utf8');
      for (const line of raw.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith('#')) continue;
        const eqIdx = trimmed.indexOf('=');
        if (eqIdx <= 0) continue;
        const key = trimmed.slice(0, eqIdx).trim();
        const val = trimmed.slice(eqIdx + 1).trim().replace(/^["']|["']$/g, '');
        if (key.startsWith('SYNAPSE_') && val) {
          envFromFile[key] = val;
        }
      }
    }
  } catch {
    // ignore unreadable user .env file
  }

  const dataDir =
    (process.env.SYNAPSE_DATA_DIR || envFromFile.SYNAPSE_DATA_DIR || '').trim() ||
    path.join(xdgData, 'synapse-cls');
  const dbPath =
    (process.env.SYNAPSE_DB_PATH || envFromFile.SYNAPSE_DB_PATH || '').trim() ||
    path.join(dataDir, 'synapse.db');
  const backupDir =
    (process.env.SYNAPSE_BACKUP_DIR || envFromFile.SYNAPSE_BACKUP_DIR || '').trim() ||
    path.join(dataDir, 'backups');
  const vaultDir =
    (process.env.SYNAPSE_VAULT_DIR || envFromFile.SYNAPSE_VAULT_DIR || '').trim() ||
    path.join(dataDir, 'vault');

  return {
    SYNAPSE_CONFIG_DIR: configDir,
    SYNAPSE_DATA_DIR: dataDir,
    SYNAPSE_DB_PATH: dbPath,
    SYNAPSE_BACKUP_DIR: backupDir,
    SYNAPSE_VAULT_DIR: vaultDir,
  };
}

export function createDefaultProfiles(workspaceDir: string): ProcessProfileDef[] {
  const workerScript = path.resolve(workspaceDir, 'scripts', 'synapse-worker.mjs');
  const synapsePkgRoot = path.resolve(workspaceDir, 'synapse_cls');
  const pythonBin = process.platform === 'win32' ? 'python' : 'python3';
  const unifiedEnv = resolveUnifiedSynapseEnv();

  return [
    {
      id: 'synapse-memory-worker',
      name: 'SYNAPSE Memory Kernel Worker',
      description: 'Lokaler SDR-Index- & Konsolidierungs-Hintergrundprozess',
      command: process.execPath,
      args: [workerScript, '--role=memory', '--interval=4000'],
      env: unifiedEnv,
      adapter: 'core',
    },
    {
      id: 'synapse-sleep-daemon',
      name: 'Offline Sleep Replay Daemon',
      description: 'Interleaved Neokortex-Konsolidierungsprozess',
      command: process.execPath,
      args: [workerScript, '--role=sleep', '--interval=5000'],
      env: unifiedEnv,
      adapter: 'hermes',
    },
    {
      id: 'synapse-mcp-bridge',
      name: 'Claude / Hermes MCP Bridge',
      description: 'Plattformübergreifender MCP-Transport-Adapter',
      command: process.execPath,
      args: [workerScript, '--role=mcp', '--interval=4500'],
      env: unifiedEnv,
      adapter: 'claude',
    },
    {
      id: 'python-core-selftest',
      name: 'Python Core Engine Check (synapse_cls)',
      description: 'Prüft das modulare Python-Paket synapse_cls (--mode selftest)',
      command: pythonBin,
      args: ['-m', 'synapse_cls', '--mode', 'selftest'],
      env: {
        ...unifiedEnv,
        PYTHONPATH: process.env.PYTHONPATH
          ? `${synapsePkgRoot}${path.delimiter}${process.env.PYTHONPATH}`
          : synapsePkgRoot,
      },
      adapter: 'core',
    },
  ];
}

export function createOsBridge(options: OsBridgeOptions): OsBridgeHandle {
  const workspaceDir = path.resolve(options.workspaceDir);
  const dataDir = path.resolve(options.dataDir);
  const settingsFile = path.join(dataDir, 'settings.json');
  const windowsFile = path.join(dataDir, 'windows.json');
  const logsFile = path.join(dataDir, 'logs.jsonl');
  const exportsDir = path.join(dataDir, 'exports');

  const profiles = options.profiles ?? createDefaultProfiles(workspaceDir);
  const profileMap = new Map<string, ProcessProfileDef>(profiles.map((p) => [p.id, p]));

  interface RuntimeProcState {
    child: ChildProcess | null;
    status: 'stopped' | 'running' | 'error';
    pid: number | null;
    startedAtMs: number | null;
    startedAtIso: string | null;
    exitCode: number | null;
    restartCount: number;
    lastError: string | null;
    outputTail: string[];
  }

  const runtimeMap = new Map<string, RuntimeProcState>();
  for (const p of profiles) {
    runtimeMap.set(p.id, {
      child: null,
      status: 'stopped',
      pid: null,
      startedAtMs: null,
      startedAtIso: null,
      exitCode: null,
      restartCount: 0,
      lastError: null,
      outputTail: [],
    });
  }

  const inMemoryLogs: StructuredLogEntry[] = [];
  let logHydrated = false;

  async function hydrateLogs(): Promise<void> {
    if (logHydrated) return;
    logHydrated = true;
    try {
      await ensureDir(dataDir);
      if (fsSync.existsSync(logsFile)) {
        const content = await fs.readFile(logsFile, 'utf8');
        const lines = content.split('\n').filter((l) => l.trim().length > 0).slice(-300);
        for (const line of lines) {
          try {
            inMemoryLogs.push(JSON.parse(line) as StructuredLogEntry);
          } catch {
            // skip corrupt line
          }
        }
      }
    } catch {
      // ignore initial log read failure
    }
    if (inMemoryLogs.length === 0) {
      await appendLog('INFO', 'os-bridge', `SYNAPSE-CLS OS-Bridge initialisiert (${os.platform()} ${os.arch()})`);
    }
  }

  async function appendLog(level: LogLevel, source: string, message: string, details?: string): Promise<StructuredLogEntry> {
    await hydrateLogs();
    const entry: StructuredLogEntry = {
      id: `log_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date().toISOString(),
      level,
      source,
      message,
      ...(details ? { details } : {}),
    };
    inMemoryLogs.push(entry);
    if (inMemoryLogs.length > 1000) {
      inMemoryLogs.splice(0, inMemoryLogs.length - 1000);
    }
    try {
      await ensureDir(dataDir);
      await fs.appendFile(logsFile, `${JSON.stringify(entry)}\n`, 'utf8');
    } catch {
      // keep in-memory log even if disk write fails
    }
    return entry;
  }

  function pushProcessOutput(state: RuntimeProcState, line: string): void {
    state.outputTail.push(line);
    if (state.outputTail.length > 150) {
      state.outputTail.splice(0, state.outputTail.length - 150);
    }
  }

  function toProcessInfo(def: ProcessProfileDef): ManagedProcessInfo {
    const st = runtimeMap.get(def.id)!;
    const uptimeSec =
      st.status === 'running' && st.startedAtMs !== null
        ? Math.max(0, Math.round((Date.now() - st.startedAtMs) / 1000))
        : 0;
    return {
      id: def.id,
      name: def.name,
      description: def.description,
      adapter: def.adapter,
      status: st.status,
      pid: st.pid,
      startedAt: st.startedAtIso,
      uptimeSec,
      exitCode: st.exitCode,
      restartCount: st.restartCount,
      lastError: st.lastError,
      outputTail: [...st.outputTail],
    };
  }

  async function startProcess(profileId: string): Promise<ManagedProcessInfo> {
    const def = profileMap.get(profileId);
    if (!def) {
      throw new Error(`Unbekanntes Prozess-Profil: ${profileId}`);
    }
    const st = runtimeMap.get(profileId)!;
    if (st.child && st.status === 'running') {
      return toProcessInfo(def);
    }

    st.lastError = null;
    st.exitCode = null;
    st.startedAtMs = Date.now();
    st.startedAtIso = new Date(st.startedAtMs).toISOString();

    return await new Promise<ManagedProcessInfo>((resolve, reject) => {
      let settled = false;
      const child = spawn(def.command, def.args, {
        cwd: workspaceDir,
        env: def.env ? { ...process.env, ...def.env } : process.env,
        shell: false,
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
      });

      st.child = child;
      st.pid = child.pid ?? null;
      st.status = 'running';

      const handleChunk = (sourceTag: 'stdout' | 'stderr', chunk: Buffer) => {
        const text = chunk.toString('utf8');
        for (const rawLine of text.split(/\r?\n/)) {
          const trimmed = rawLine.trim();
          if (!trimmed) continue;
          pushProcessOutput(st, `[${sourceTag}] ${trimmed}`);
          try {
            const parsed = JSON.parse(trimmed) as { level?: LogLevel; message?: string };
            void appendLog(
              parsed.level === 'ERROR' || parsed.level === 'WARN' ? parsed.level : 'INFO',
              def.id,
              parsed.message ?? trimmed
            );
          } catch {
            void appendLog(sourceTag === 'stderr' ? 'WARN' : 'INFO', def.id, trimmed);
          }
        }
      };

      child.stdout?.on('data', (chunk: Buffer) => handleChunk('stdout', chunk));
      child.stderr?.on('data', (chunk: Buffer) => handleChunk('stderr', chunk));

      child.on('error', (err) => {
        st.child = null;
        st.pid = null;
        st.status = 'error';
        st.lastError = err.message;
        void appendLog('ERROR', def.id, `Start fehlgeschlagen: ${err.message}`);
        if (!settled) {
          settled = true;
          reject(err);
        }
      });

      child.on('exit', (code, signal) => {
        st.child = null;
        st.pid = null;
        st.exitCode = code;
        if (code !== 0 && code !== null && st.status !== 'stopped') {
          st.status = 'error';
          st.lastError = `Prozess beendet mit Exit-Code ${code}${signal ? ` (${signal})` : ''}`;
          void appendLog('ERROR', def.id, st.lastError);
        } else {
          st.status = 'stopped';
          void appendLog('INFO', def.id, `Prozess sauber beendet (Code ${code ?? 0})`);
        }
      });

      setTimeout(() => {
        if (!settled) {
          settled = true;
          void appendLog('INFO', 'process-manager', `Prozess gestartet: ${def.name} (PID ${st.pid ?? 'n/a'})`);
          resolve(toProcessInfo(def));
        }
      }, 120);
    });
  }

  async function stopProcess(profileId: string): Promise<ManagedProcessInfo> {
    const def = profileMap.get(profileId);
    if (!def) {
      throw new Error(`Unbekanntes Prozess-Profil: ${profileId}`);
    }
    const st = runtimeMap.get(profileId)!;
    const child = st.child;
    if (!child || st.status !== 'running') {
      st.status = 'stopped';
      st.pid = null;
      return toProcessInfo(def);
    }

    st.status = 'stopped';
    await new Promise<void>((resolve) => {
      let done = false;
      const finish = () => {
        if (!done) {
          done = true;
          st.child = null;
          st.pid = null;
          resolve();
        }
      };
      child.once('exit', finish);
      try {
        if (child.stdin && !child.stdin.destroyed) {
          child.stdin.write('shutdown\n');
        }
        child.kill('SIGTERM');
      } catch {
        // ignore kill error
      }
      setTimeout(() => {
        if (!done) {
          try {
            child.kill('SIGKILL');
          } catch {
            // ignore
          }
          finish();
        }
      }, 1500);
    });

    await appendLog('INFO', 'process-manager', `Prozess gestoppt: ${def.name}`);
    return toProcessInfo(def);
  }

  async function restartProcess(profileId: string): Promise<ManagedProcessInfo> {
    const st = runtimeMap.get(profileId);
    if (!st) {
      throw new Error(`Unbekanntes Prozess-Profil: ${profileId}`);
    }
    await stopProcess(profileId);
    st.restartCount += 1;
    return await startProcess(profileId);
  }

  async function shutdownAll(): Promise<void> {
    const ids = Array.from(profileMap.keys());
    await Promise.all(ids.map((id) => stopProcess(id).catch(() => undefined)));
  }

  function probePermissions(): { canReadDataDir: boolean; canWriteDataDir: boolean; canReadWorkspace: boolean } {
    let canReadDataDir = false;
    let canWriteDataDir = false;
    let canReadWorkspace = false;
    try {
      fsSync.mkdirSync(dataDir, { recursive: true });
      fsSync.accessSync(dataDir, fsSync.constants.R_OK);
      canReadDataDir = true;
      fsSync.accessSync(dataDir, fsSync.constants.W_OK);
      canWriteDataDir = true;
    } catch {
      // keep false
    }
    try {
      fsSync.accessSync(workspaceDir, fsSync.constants.R_OK);
      canReadWorkspace = true;
    } catch {
      // keep false
    }
    return { canReadDataDir, canWriteDataDir, canReadWorkspace };
  }

  function probePython(): { available: boolean; version: string | null } {
    const bin = process.platform === 'win32' ? 'python' : 'python3';
    try {
      const res = spawnSync(bin, ['--version'], { shell: false, timeout: 1500, encoding: 'utf8' });
      if (res.status === 0) {
        return { available: true, version: (res.stdout || res.stderr || '').trim() };
      }
    } catch {
      // ignore
    }
    return { available: false, version: null };
  }

  const router = express.Router();
  router.use(express.json({ limit: '2mb' }));

  router.get('/health', async (_req: Request, res: Response) => {
    const perms = probePermissions();
    const activeProcesses = profiles.filter((p) => runtimeMap.get(p.id)?.status === 'running').length;
    res.json({
      status: perms.canReadDataDir && perms.canWriteDataDir ? 'ok' : 'degraded',
      platform: os.platform(),
      arch: os.arch(),
      nodeVersion: process.version,
      uptimeSec: Math.round(process.uptime()),
      dataDir,
      workspaceDir,
      activeProcesses,
      permissions: perms,
      timestamp: new Date().toISOString(),
    });
  });

  router.get('/system-info', async (_req: Request, res: Response) => {
    const perms = probePermissions();
    const py = probePython();
    const cpus = os.cpus();
    res.json({
      platform: os.platform(),
      release: os.release(),
      arch: os.arch(),
      hostname: os.hostname(),
      nodeVersion: process.version,
      python: py,
      cpuModel: cpus[0]?.model ?? 'Unknown CPU',
      cpuCores: cpus.length,
      totalMemMb: Math.round(os.totalmem() / (1024 * 1024)),
      freeMemMb: Math.round(os.freemem() / (1024 * 1024)),
      uptimeSec: Math.round(os.uptime()),
      workspaceDir,
      dataDir,
      exportsDir,
      permissions: perms,
      supportedAdapters: ['standalone', 'hermes', 'claude'],
    });
  });

  router.get('/settings', async (_req: Request, res: Response) => {
    await ensureDir(dataDir);
    const saved = await readJsonOrDefault(settingsFile, DEFAULT_SETTINGS);
    res.json({ ...DEFAULT_SETTINGS, ...saved });
  });

  router.put('/settings', async (req: Request, res: Response) => {
    try {
      const body = req.body as Record<string, unknown>;
      if (!body || typeof body !== 'object' || Array.isArray(body)) {
        res.status(400).json({ error: 'Ungültiges Einstellungsformat.' });
        return;
      }
      const nextSettings = { ...DEFAULT_SETTINGS, ...body };
      await atomicWriteJson(settingsFile, nextSettings);
      await appendLog('INFO', 'settings', 'Einstellungen dauerhaft auf Datenträger gespeichert.');
      res.json(nextSettings);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Speichern fehlgeschlagen';
      await appendLog('ERROR', 'settings', `Fehler beim Speichern: ${msg}`);
      res.status(500).json({ error: msg });
    }
  });

  router.get('/windows', async (_req: Request, res: Response) => {
    await ensureDir(dataDir);
    const layout = await readJsonOrDefault<unknown>(windowsFile, null);
    res.json({ layout });
  });

  router.put('/windows', async (req: Request, res: Response) => {
    try {
      const { layout } = req.body as { layout?: unknown };
      if (!layout || typeof layout !== 'object') {
        res.status(400).json({ error: 'layout-Objekt erforderlich.' });
        return;
      }
      await atomicWriteJson(windowsFile, layout);
      res.json({ ok: true, savedAt: new Date().toISOString() });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Fehler beim Speichern des Fensterlayouts' });
    }
  });

  router.get('/logs', async (req: Request, res: Response) => {
    await hydrateLogs();
    const levelFilter = typeof req.query.level === 'string' ? req.query.level.toUpperCase() : '';
    const queryFilter = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';
    const limit = Math.min(1000, Math.max(1, Number(req.query.limit) || 250));

    const filtered = inMemoryLogs.filter((entry) => {
      if (levelFilter && levelFilter !== 'ALL' && entry.level !== levelFilter) return false;
      if (queryFilter) {
        const hay = `${entry.source} ${entry.message} ${entry.details ?? ''}`.toLowerCase();
        if (!hay.includes(queryFilter)) return false;
      }
      return true;
    });

    res.json({ logs: filtered.slice(-limit), total: filtered.length });
  });

  router.post('/logs', async (req: Request, res: Response) => {
    const { level = 'INFO', source = 'ui', message, details } = req.body as {
      level?: LogLevel;
      source?: string;
      message?: string;
      details?: string;
    };
    if (!message || typeof message !== 'string') {
      res.status(400).json({ error: 'Log-Nachricht fehlt.' });
      return;
    }
    const validLevel: LogLevel = ['INFO', 'WARN', 'ERROR', 'DEBUG'].includes(level) ? level : 'INFO';
    const entry = await appendLog(validLevel, String(source).slice(0, 48), message.slice(0, 2000), details);
    res.status(201).json(entry);
  });

  router.delete('/logs', async (_req: Request, res: Response) => {
    inMemoryLogs.length = 0;
    try {
      await ensureDir(dataDir);
      await fs.writeFile(logsFile, '', 'utf8');
    } catch {
      // ignore
    }
    const entry = await appendLog('INFO', 'logs', 'Log-Puffer geleert.');
    res.json({ ok: true, logs: [entry] });
  });

  router.post('/logs/export', async (req: Request, res: Response) => {
    await hydrateLogs();
    const format = (req.body as { format?: string })?.format === 'json' ? 'json' : 'log';
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    const fileName = `synapse-logs-${stamp}.${format}`;
    const targetPath = resolveConfinedPath(exportsDir, fileName);
    await ensureDir(exportsDir);
    const content =
      format === 'json'
        ? JSON.stringify(inMemoryLogs, null, 2)
        : inMemoryLogs
            .map((l) => `[${l.timestamp}] [${l.level}] [${l.source}] ${l.message}${l.details ? ` | ${l.details}` : ''}`)
            .join('\n');
    await fs.writeFile(targetPath, content, 'utf8');
    await appendLog('INFO', 'logs', `Logs exportiert nach ${path.relative(dataDir, targetPath)}`);
    res.json({ ok: true, fileName, relativePath: path.relative(dataDir, targetPath), bytes: Buffer.byteLength(content) });
  });

  router.get('/files', async (req: Request, res: Response) => {
    const scope = req.query.scope === 'workspace' ? 'workspace' : 'data';
    const relPath = typeof req.query.path === 'string' ? req.query.path : '';
    const baseDir = scope === 'workspace' ? workspaceDir : dataDir;
    try {
      await ensureDir(dataDir);
      const targetDir = resolveConfinedPath(baseDir, relPath);
      const entries = await fs.readdir(targetDir, { withFileTypes: true });
      const visible = await Promise.all(
        entries
          .filter((e) => !e.name.startsWith('.git') && e.name !== 'node_modules')
          .slice(0, 120)
          .map(async (entry) => {
            const full = path.join(targetDir, entry.name);
            let size = 0;
            let modifiedAt = '';
            try {
              const st = await fs.stat(full);
              size = st.size;
              modifiedAt = st.mtime.toISOString();
            } catch {
              // ignore stat failure
            }
            return {
              name: entry.name,
              relativePath: path.relative(baseDir, full) || '.',
              isDir: entry.isDirectory(),
              size,
              modifiedAt,
            };
          })
      );
      visible.sort((a, b) => Number(b.isDir) - Number(a.isDir) || a.name.localeCompare(b.name));
      res.json({ scope, baseDir, currentPath: path.relative(baseDir, targetDir) || '.', entries: visible });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Dateiauflistung fehlgeschlagen';
      res.status(msg.includes('verweigert') ? 403 : 400).json({ error: msg });
    }
  });

  router.get('/file', async (req: Request, res: Response) => {
    const scope = req.query.scope === 'workspace' ? 'workspace' : 'data';
    const relPath = typeof req.query.path === 'string' ? req.query.path : '';
    if (!relPath) {
      res.status(400).json({ error: 'Dateipfad erforderlich.' });
      return;
    }
    const baseDir = scope === 'workspace' ? workspaceDir : dataDir;
    try {
      const target = resolveConfinedPath(baseDir, relPath);
      const stat = await fs.stat(target);
      if (stat.isDirectory()) {
        res.status(400).json({ error: 'Angegebener Pfad ist ein Verzeichnis.' });
        return;
      }
      if (stat.size > 512 * 1024) {
        res.status(413).json({ error: 'Datei ist größer als das 512 KB Vorschau-Limit.' });
        return;
      }
      const content = await fs.readFile(target, 'utf8');
      res.json({ scope, path: path.relative(baseDir, target), size: stat.size, content });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Datei konnte nicht gelesen werden';
      res.status(msg.includes('verweigert') ? 403 : 404).json({ error: msg });
    }
  });

  router.post('/file', async (req: Request, res: Response) => {
    const { path: relPath, content } = req.body as { path?: string; content?: string };
    if (!relPath || typeof content !== 'string') {
      res.status(400).json({ error: 'Dateipfad und Inhalt erforderlich.' });
      return;
    }
    try {
      const target = resolveConfinedPath(dataDir, relPath);
      await ensureDir(path.dirname(target));
      await fs.writeFile(target, content, 'utf8');
      await appendLog('INFO', 'filesystem', `Datei geschrieben: ${path.relative(dataDir, target)}`);
      res.json({ ok: true, path: path.relative(dataDir, target), bytes: Buffer.byteLength(content) });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Schreiben fehlgeschlagen';
      res.status(msg.includes('verweigert') ? 403 : 400).json({ error: msg });
    }
  });

  router.get('/processes', (_req: Request, res: Response) => {
    res.json({ processes: profiles.map((p) => toProcessInfo(p)) });
  });

  router.post('/processes/:id/start', async (req: Request, res: Response) => {
    try {
      const info = await startProcess(req.params.id);
      res.json(info);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Start fehlgeschlagen' });
    }
  });

  router.post('/processes/:id/stop', async (req: Request, res: Response) => {
    try {
      const info = await stopProcess(req.params.id);
      res.json(info);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Stopp fehlgeschlagen' });
    }
  });

  router.post('/processes/:id/restart', async (req: Request, res: Response) => {
    try {
      const info = await restartProcess(req.params.id);
      res.json(info);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Neustart fehlgeschlagen' });
    }
  });

  router.post('/processes/:id/command', async (req: Request, res: Response) => {
    const def = profileMap.get(req.params.id);
    const st = runtimeMap.get(req.params.id);
    const { command } = req.body as { command?: string };
    if (!def || !st) {
      res.status(404).json({ error: 'Prozess-Profil nicht gefunden.' });
      return;
    }
    if (!st.child || st.status !== 'running' || !st.child.stdin || st.child.stdin.destroyed) {
      res.status(409).json({ error: `Prozess ${def.name} läuft aktuell nicht.` });
      return;
    }
    const cleanCmd = String(command ?? '').trim().slice(0, 128);
    if (!cleanCmd) {
      res.status(400).json({ error: 'Befehl darf nicht leer sein.' });
      return;
    }
    st.child.stdin.write(`${cleanCmd}\n`);
    await appendLog('INFO', def.id, `Befehl gesendet: ${cleanCmd}`);
    res.json({ ok: true, sent: cleanCmd });
  });

  router.post('/terminal', async (req: Request, res: Response) => {
    const raw = String((req.body as { command?: string })?.command ?? '').trim();
    if (!raw) {
      res.status(400).json({ error: 'Leerer Befehl.' });
      return;
    }
    const parts = raw.split(/\s+/);
    const cmd = parts[0].toLowerCase();
    const arg1 = parts[1] ?? '';

    let output = '';
    let level: LogLevel = 'INFO';

    if (cmd === 'help') {
      output = [
        'Verfügbare sichere Terminal-Befehle:',
        '  help            - Zeigt diese Hilfe',
        '  health          - Prüft OS-Bridge & Dateiberechtigungen',
        '  sysinfo         - Zeigt System-, CPU-, RAM- & Python-Daten',
        '  ps              - Listet verwaltete Hintergrundprozesse',
        '  ls [pfad]       - Listet Dateien im geschützten Datenordner',
        '  cat <datei>     - Liest eine Datei aus dem Datenordner',
        '  python-check    - Prüft Python-Verfügbarkeit auf dem System',
      ].join('\n');
    } else if (cmd === 'health') {
      const perms = probePermissions();
      output = `Status: ${perms.canReadDataDir && perms.canWriteDataDir ? 'OK' : 'DEGRADED'} | OS: ${os.platform()} ${os.arch()} | R/W Datenordner: ${perms.canReadDataDir}/${perms.canWriteDataDir}`;
    } else if (cmd === 'sysinfo') {
      const py = probePython();
      output = `Host: ${os.hostname()} (${os.platform()} ${os.release()}) | CPU: ${os.cpus().length} Kerne | RAM frei: ${Math.round(os.freemem() / (1024 * 1024))} / ${Math.round(os.totalmem() / (1024 * 1024))} MB | Node: ${process.version} | Python: ${py.available ? py.version : 'nicht gefunden'}`;
    } else if (cmd === 'ps') {
      output = profiles
        .map((p) => {
          const info = toProcessInfo(p);
          return `${info.id.padEnd(24)} ${info.status.padEnd(10)} PID=${String(info.pid ?? '-').padEnd(8)} Uptime=${info.uptimeSec}s`;
        })
        .join('\n');
    } else if (cmd === 'ls') {
      try {
        await ensureDir(dataDir);
        const dir = resolveConfinedPath(dataDir, arg1);
        const list = await fs.readdir(dir, { withFileTypes: true });
        output = list.length > 0 ? list.map((e) => `${e.isDirectory() ? '[DIR]' : '[FILE]'} ${e.name}`).join('\n') : '(Verzeichnis leer)';
      } catch (err) {
        level = 'ERROR';
        output = err instanceof Error ? err.message : 'ls fehlgeschlagen';
      }
    } else if (cmd === 'cat') {
      if (!arg1) {
        level = 'WARN';
        output = 'Verwendung: cat <dateiname-im-datenordner>';
      } else {
        try {
          const file = resolveConfinedPath(dataDir, arg1);
          output = (await fs.readFile(file, 'utf8')).slice(0, 8000);
        } catch (err) {
          level = 'ERROR';
          output = err instanceof Error ? err.message : 'Datei nicht lesbar';
        }
      }
    } else if (cmd === 'python-check') {
      const py = probePython();
      output = py.available ? `Python verfügbar: ${py.version}` : 'Python nicht installiert oder nicht im PATH.';
      if (!py.available) level = 'WARN';
    } else {
      level = 'WARN';
      output = `Unbekannter Befehl "${cmd}". Tippe "help" für erlaubte Kommandos.`;
    }

    await appendLog(level, 'terminal', `$ ${raw}`, output);
    res.json({ ok: level !== 'ERROR', command: raw, output, level });
  });

  router.post('/diagnostics/run', async (_req: Request, res: Response) => {
    const checks: { id: string; name: string; status: 'PASS' | 'WARN' | 'FAIL'; durationMs: number; detail: string }[] = [];

    // 1. Filesystem read/write roundtrip
    const tFs = Date.now();
    try {
      await ensureDir(dataDir);
      const probeFile = resolveConfinedPath(dataDir, `.diag-${Date.now()}.tmp`);
      const token = `synapse-diag-${Math.random().toString(36).slice(2)}`;
      await fs.writeFile(probeFile, token, 'utf8');
      const readBack = await fs.readFile(probeFile, 'utf8');
      await fs.unlink(probeFile);
      if (readBack !== token) throw new Error('Inhalt stimmt nicht überein');
      checks.push({
        id: 'fs_roundtrip',
        name: 'Dateisystem Schreib-/Lesetest',
        status: 'PASS',
        durationMs: Math.max(1, Date.now() - tFs),
        detail: `Schreiben, Verifizieren und Bereinigen in ${dataDir} erfolgreich.`,
      });
    } catch (err) {
      checks.push({
        id: 'fs_roundtrip',
        name: 'Dateisystem Schreib-/Lesetest',
        status: 'FAIL',
        durationMs: Math.max(1, Date.now() - tFs),
        detail: err instanceof Error ? err.message : 'Dateisystemfehler',
      });
    }

    // 2. Path traversal protection boundary test
    const tSec = Date.now();
    try {
      resolveConfinedPath(dataDir, '../../etc/passwd');
      checks.push({
        id: 'path_guard',
        name: 'Pfad-Schutz & Berechtigungsprüfung',
        status: 'FAIL',
        durationMs: Math.max(1, Date.now() - tSec),
        detail: 'Pfad-Schutz hat ungültigen Zugriff nicht abgefangen.',
      });
    } catch (err) {
      checks.push({
        id: 'path_guard',
        name: 'Pfad-Schutz & Berechtigungsprüfung',
        status: 'PASS',
        durationMs: Math.max(1, Date.now() - tSec),
        detail: err instanceof Error ? err.message : 'Pfad-Grenze verifiziert.',
      });
    }

    // 3. Real child process start & stop test
    const tProc = Date.now();
    try {
      const targetId = 'synapse-memory-worker';
      const wasRunning = runtimeMap.get(targetId)?.status === 'running';
      const started = await startProcess(targetId);
      if (started.status !== 'running' || !started.pid) {
        throw new Error('Prozess hat keine gültige PID gemeldet');
      }
      if (!wasRunning) {
        await stopProcess(targetId);
      }
      checks.push({
        id: 'process_lifecycle',
        name: 'OS-Prozess Start-/Stopp-Test',
        status: 'PASS',
        durationMs: Math.max(1, Date.now() - tProc),
        detail: `Kindprozess mit PID ${started.pid} gestartet${wasRunning ? ' (läuft weiter)' : ' und sauber gestoppt'}.`,
      });
    } catch (err) {
      checks.push({
        id: 'process_lifecycle',
        name: 'OS-Prozess Start-/Stopp-Test',
        status: 'FAIL',
        durationMs: Math.max(1, Date.now() - tProc),
        detail: err instanceof Error ? err.message : 'Prozess-Test fehlgeschlagen',
      });
    }

    // 4. Python runtime availability probe (informational WARN if optional deps absent)
    const tPy = Date.now();
    const py = probePython();
    checks.push({
      id: 'python_probe',
      name: 'Python-Laufzeitprüfung (optional für lokalen Python-Kern)',
      status: py.available ? 'PASS' : 'WARN',
      durationMs: Math.max(1, Date.now() - tPy),
      detail: py.available
        ? `${py.version} gefunden. Lokaler FastAPI/MCP-Server startbar (nach pip install).`
        : 'Kein Python im PATH gefunden – Node/Web-Desktop-Modus voll aktiv.',
    });

    await appendLog('INFO', 'diagnostics', `Systemdiagnose ausgeführt (${checks.filter((c) => c.status === 'PASS').length}/${checks.length} PASS)`);
    res.json({ ranAt: new Date().toISOString(), checks });
  });

  return {
    router,
    shutdownAll,
    getDataDir: () => dataDir,
  };
}
