import { useMemo, useState } from 'react';
import { Download, Play, RefreshCw, Trash2 } from 'lucide-react';
import type { LogLevel, StructuredLogEntry } from '../../core/types';

interface LogTerminalWindowProps {
  logs: StructuredLogEntry[];
  onRefreshLogs: () => void;
  onClearLogs: () => void;
  onExportLogs: (format: 'log' | 'json') => void;
  onRunTerminalCommand: (command: string) => Promise<{ ok: boolean; command: string; output: string }>;
}

const QUICK_COMMANDS = ['help', 'health', 'sysinfo', 'ps', 'ls', 'python-check'];

export function LogTerminalWindow({
  logs,
  onRefreshLogs,
  onClearLogs,
  onExportLogs,
  onRunTerminalCommand,
}: LogTerminalWindowProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [levelFilter, setLevelFilter] = useState<'ALL' | LogLevel>('ALL');
  const [cmdInput, setCmdInput] = useState('sysinfo');
  const [terminalHistory, setTerminalHistory] = useState<{ cmd: string; output: string; ok: boolean }[]>([
    {
      cmd: 'help',
      ok: true,
      output: 'Bereit. Nutze "help", "sysinfo", "ps", "ls", "cat <datei>", "health" oder "python-check".',
    },
  ]);
  const [runningCmd, setRunningCmd] = useState(false);

  const filteredLogs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return logs.filter((entry) => {
      if (levelFilter !== 'ALL' && entry.level !== levelFilter) return false;
      if (q) {
        const hay = `${entry.source} ${entry.message} ${entry.details ?? ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [logs, levelFilter, searchQuery]);

  async function executeCmd(cmdText: string) {
    const clean = cmdText.trim();
    if (!clean) return;
    if (clean.toLowerCase() === 'clear') {
      setTerminalHistory([]);
      setCmdInput('');
      return;
    }
    setRunningCmd(true);
    try {
      const res = await onRunTerminalCommand(clean);
      setTerminalHistory((prev) => [...prev.slice(-24), { cmd: clean, output: res.output, ok: res.ok }]);
    } catch (err) {
      setTerminalHistory((prev) => [
        ...prev.slice(-24),
        {
          cmd: clean,
          output: err instanceof Error ? err.message : 'Befehl fehlgeschlagen',
          ok: false,
        },
      ]);
    } finally {
      setRunningCmd(false);
      setCmdInput('');
    }
  }

  return (
    <div className="flex flex-col gap-4">
      {/* Log Controls */}
      <section className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[220px]">
            <input
              type="search"
              aria-label="Logs durchsuchen"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Logs durchsuchen (Quelle, Nachricht...)"
              className="flex-1 min-w-[180px] bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1.5 text-[12px] text-on-surface focus:border-primary focus:outline-none"
            />
            <select
              aria-label="Log-Level filtern"
              value={levelFilter}
              onChange={(e) => setLevelFilter(e.target.value as 'ALL' | LogLevel)}
              className="bg-surface border border-outline-variant rounded-[5px] px-2 py-1.5 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
            >
              <option value="ALL">Alle Level ({logs.length})</option>
              <option value="INFO">INFO</option>
              <option value="WARN">WARN</option>
              <option value="ERROR">ERROR</option>
              <option value="DEBUG">DEBUG</option>
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={onRefreshLogs}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
            >
              <RefreshCw className="w-3 h-3 text-primary" aria-hidden="true" />
              <span>Aktualisieren</span>
            </button>
            <button
              type="button"
              onClick={() => onExportLogs('log')}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-[5px] bg-primary text-on-primary text-[11px] font-medium cursor-pointer"
            >
              <Download className="w-3 h-3" aria-hidden="true" />
              <span>Export .log</span>
            </button>
            <button
              type="button"
              onClick={() => onExportLogs('json')}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
            >
              <Download className="w-3 h-3 text-primary" aria-hidden="true" />
              <span>Export .json</span>
            </button>
            <button
              type="button"
              onClick={onClearLogs}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-[5px] bg-quarantined-container border border-quarantined text-on-quarantined-container text-[11px] cursor-pointer"
            >
              <Trash2 className="w-3 h-3" aria-hidden="true" />
              <span>Leeren</span>
            </button>
          </div>
        </div>

        {/* Log Stream */}
        <div
          aria-label="Protokollausgabe"
          className="bg-surface border border-outline-variant rounded-[6px] p-2.5 max-h-56 overflow-y-auto font-mono text-[11px] flex flex-col gap-1"
        >
          {filteredLogs.length === 0 ? (
            <p className="text-on-surface-variant py-4 text-center">Keine Log-Einträge für diesen Filter.</p>
          ) : (
            filteredLogs
              .slice()
              .reverse()
              .map((entry) => (
                <div
                  key={entry.id}
                  className="py-1 border-b border-outline-variant/60 last:border-b-0 flex flex-col gap-0.5"
                >
                  <div className="flex flex-wrap items-baseline gap-2">
                    <span className="text-on-surface-variant tabular-nums">
                      {entry.timestamp.replace('T', ' ').slice(0, 19)}
                    </span>
                    <span
                      className={`font-semibold ${
                        entry.level === 'ERROR'
                          ? 'text-quarantined'
                          : entry.level === 'WARN'
                            ? 'text-probable'
                            : entry.level === 'DEBUG'
                              ? 'text-on-surface-variant'
                              : 'text-verified'
                      }`}
                    >
                      [{entry.level}]
                    </span>
                    <span className="text-primary">[{entry.source}]</span>
                    <span className="text-on-surface">{entry.message}</span>
                  </div>
                  {entry.details && (
                    <pre className="text-[10px] text-on-surface-variant whitespace-pre-wrap pl-4">
                      {entry.details}
                    </pre>
                  )}
                </div>
              ))
          )}
        </div>
      </section>

      {/* Interactive Safe System Terminal */}
      <section
        aria-label="Interaktives Diagnose-Terminal"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3 flex flex-col gap-2.5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-[12px] font-semibold text-on-surface">
            System-Terminal (sichere OS- &amp; Engine-Befehle)
          </h3>
          <div className="flex flex-wrap items-center gap-1">
            {QUICK_COMMANDS.map((qCmd) => (
              <button
                key={qCmd}
                type="button"
                onClick={() => void executeCmd(qCmd)}
                className="px-2 py-0.5 rounded-[4px] bg-surface border border-outline-variant font-mono text-[10px] text-primary hover:border-primary cursor-pointer"
              >
                {qCmd}
              </button>
            ))}
          </div>
        </div>

        <div className="bg-surface border border-outline-variant rounded-[6px] p-2.5 max-h-44 overflow-y-auto font-mono text-[11px] flex flex-col gap-2">
          {terminalHistory.map((item, idx) => (
            <div key={idx} className="flex flex-col gap-0.5">
              <div className="text-primary">$ {item.cmd}</div>
              <pre
                className={`whitespace-pre-wrap ${item.ok ? 'text-on-surface' : 'text-quarantined'}`}
              >
                {item.output}
              </pre>
            </div>
          ))}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void executeCmd(cmdInput);
          }}
          className="flex items-center gap-2"
        >
          <label htmlFor="terminal-cmd-input" className="sr-only">
            Terminal-Befehl eingeben
          </label>
          <input
            id="terminal-cmd-input"
            type="text"
            value={cmdInput}
            onChange={(e) => setCmdInput(e.target.value)}
            placeholder="Befehl eingeben (z. B. sysinfo, ps, ls, cat settings.json)..."
            className="flex-1 bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1.5 font-mono text-[12px] text-on-surface focus:border-primary focus:outline-none"
          />
          <button
            type="submit"
            disabled={runningCmd}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[5px] bg-primary text-on-primary text-[12px] font-medium disabled:opacity-50 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Ausführen</span>
          </button>
        </form>
      </section>
    </div>
  );
}
