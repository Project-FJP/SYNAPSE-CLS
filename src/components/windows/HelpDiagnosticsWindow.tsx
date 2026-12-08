import { useState } from 'react';
import { CheckCircle2, FileText, FolderOpen, Play, Save, ShieldAlert } from 'lucide-react';
import { getClaudeDesktopConfigForOs } from '../../adapters/platformAdapter';
import type { DiagnosticCheckResult, OsFileEntry, SystemInfoSnapshot } from '../../core/types';
import { osClient } from '../../engine/osClient';
import { ClaudeSetupPanel } from '../ClaudeSetupPanel';

interface HelpDiagnosticsWindowProps {
  systemInfo: SystemInfoSnapshot | null;
  diagnostics: DiagnosticCheckResult[];
  runningDiagnostics: boolean;
  onRunDiagnostics: () => void;
  onRefreshSystemInfo: () => void;
  onNotify: (msg: string) => void;
}

export function HelpDiagnosticsWindow({
  systemInfo,
  diagnostics,
  runningDiagnostics,
  onRunDiagnostics,
  onRefreshSystemInfo,
  onNotify,
}: HelpDiagnosticsWindowProps) {
  const [files, setFiles] = useState<OsFileEntry[]>([]);
  const [fileScope, setFileScope] = useState<'data' | 'workspace'>('data');
  const [selectedFilePath, setSelectedFilePath] = useState<string>('');
  const [fileContent, setFileContent] = useState<string>('');
  const [fileStatus, setFileStatus] = useState<string | null>(null);
  const [errorTestResult, setErrorTestResult] = useState<string | null>(null);

  async function loadFiles(scope: 'data' | 'workspace') {
    setFileScope(scope);
    try {
      const res = await osClient.listFiles(scope, '');
      setFiles(res.entries);
      setFileStatus(`${res.entries.length} Einträge aus "${scope}" geladen.`);
    } catch (err) {
      setFileStatus(err instanceof Error ? err.message : 'Dateien konnten nicht geladen werden');
    }
  }

  async function handleOpenFile(entry: OsFileEntry) {
    if (entry.isDir) return;
    try {
      const res = await osClient.readFile(fileScope, entry.relativePath);
      setSelectedFilePath(res.path);
      setFileContent(res.content);
      setFileStatus(`Geladen: ${res.path} (${res.size} Bytes)`);
    } catch (err) {
      setFileStatus(err instanceof Error ? err.message : 'Datei nicht lesbar');
    }
  }

  async function handleSaveCustomFile() {
    const target = selectedFilePath && fileScope === 'data' ? selectedFilePath : 'notiz.txt';
    try {
      const res = await osClient.writeFile(target, fileContent || '# SYNAPSE-CLS Notiz\n');
      setSelectedFilePath(res.path);
      setFileStatus(`Gespeichert: ${res.path} (${res.bytes} Bytes)`);
      onNotify(`Datei ${res.path} gespeichert`);
      await loadFiles('data');
    } catch (err) {
      setFileStatus(err instanceof Error ? err.message : 'Speichern fehlgeschlagen');
    }
  }

  async function handleExportClaudeConfig() {
    const osKey =
      systemInfo?.platform === 'win32'
        ? 'windows'
        : systemInfo?.platform === 'darwin'
          ? 'macos'
          : 'linux';
    const json = getClaudeDesktopConfigForOs(osKey, systemInfo?.workspaceDir);
    try {
      const res = await osClient.writeFile('exports/claude_desktop_config.json', json);
      setSelectedFilePath(res.path);
      setFileContent(json);
      setFileStatus(`Claude-Konfiguration geschrieben: ${res.path}`);
      onNotify('claude_desktop_config.json ins Datenverzeichnis exportiert');
      await loadFiles('data');
    } catch (err) {
      setFileStatus(err instanceof Error ? err.message : 'Export fehlgeschlagen');
    }
  }

  async function handleSimulateErrorBoundary() {
    try {
      await osClient.readFile('data', '../../etc/passwd');
      setErrorTestResult('Unerwartet: Pfad-Schutz hat nicht ausgelöst.');
    } catch (err) {
      setErrorTestResult(
        `Fehlerfall sauber abgefangen (kein Absturz): ${err instanceof Error ? err.message : String(err)}`
      );
      onNotify('Fehler-Schutztest bestanden');
    }
  }

  return (
    <div className="flex flex-col gap-4">
      {/* System Information & Diagnostic Tests */}
      <section className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-[13px] font-semibold text-on-surface">
              Systeminformationen &amp; Diagnose-Selbsttests
            </h3>
            <p className="text-[11px] text-on-surface-variant">
              Prüft Dateirechte, Pfadschutz, Kindprozess-Start/Stopp und Laufzeitumgebung.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onRefreshSystemInfo}
              className="px-2.5 py-1.5 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
            >
              Systemdaten laden
            </button>
            <button
              type="button"
              disabled={runningDiagnostics}
              onClick={onRunDiagnostics}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[5px] bg-primary text-on-primary text-[12px] font-medium disabled:opacity-50 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              <span>{runningDiagnostics ? 'Prüfe...' : 'Selbsttest starten'}</span>
            </button>
          </div>
        </div>

        {systemInfo && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 font-mono text-[11px] bg-surface border border-outline-variant rounded-[6px] p-3">
            <div>
              <div className="text-on-surface-variant">Betriebssystem</div>
              <div className="text-on-surface">
                {systemInfo.platform} ({systemInfo.arch})
              </div>
            </div>
            <div>
              <div className="text-on-surface-variant">Node.js / Python</div>
              <div className="text-on-surface">
                {systemInfo.nodeVersion} · {systemInfo.python.available ? systemInfo.python.version : 'Python n/a'}
              </div>
            </div>
            <div>
              <div className="text-on-surface-variant">Arbeitsspeicher</div>
              <div className="text-on-surface tabular-nums">
                {systemInfo.freeMemMb} / {systemInfo.totalMemMb} MB frei ({systemInfo.cpuCores} Kerne)
              </div>
            </div>
            <div className="sm:col-span-3 text-on-surface-variant truncate" title={systemInfo.dataDir}>
              Datenordner: <span className="text-primary">{systemInfo.dataDir}</span> · Rechte (R/W):{' '}
              <span className="text-verified">
                {systemInfo.permissions.canReadDataDir ? 'Lesen OK' : 'Kein Lesen'} /{' '}
                {systemInfo.permissions.canWriteDataDir ? 'Schreiben OK' : 'Kein Schreiben'}
              </span>
            </div>
          </div>
        )}

        {diagnostics.length > 0 && (
          <div className="grid grid-cols-1 gap-2">
            {diagnostics.map((chk) => (
              <div
                key={chk.id}
                className="p-2.5 rounded-[6px] bg-surface border border-outline-variant flex items-center justify-between gap-2"
              >
                <div className="flex flex-col gap-0.5 min-w-0">
                  <div className="flex items-center gap-2">
                    <CheckCircle2
                      className={`w-3.5 h-3.5 shrink-0 ${
                        chk.status === 'PASS'
                          ? 'text-verified'
                          : chk.status === 'WARN'
                            ? 'text-probable'
                            : 'text-quarantined'
                      }`}
                      aria-hidden="true"
                    />
                    <span className="text-[12px] font-medium text-on-surface">{chk.name}</span>
                  </div>
                  <p className="text-[11px] text-on-surface-variant pl-5">{chk.detail}</p>
                </div>
                <span className="font-mono text-[11px] tabular-nums shrink-0 text-on-surface-variant">
                  {chk.status} · {chk.durationMs}ms
                </span>
              </div>
            ))}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void handleSimulateErrorBoundary()}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-probable hover:border-probable cursor-pointer"
          >
            <ShieldAlert className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Fehler- &amp; Berechtigungstest ausführen</span>
          </button>
          {errorTestResult && (
            <span className="font-mono text-[11px] text-verified">{errorTestResult}</span>
          )}
        </div>
      </section>

      {/* Real Filesystem Browser & Editor */}
      <section className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-[13px] font-semibold text-on-surface">
            Dateisystem-Inspektor (Lesen &amp; Schreiben auf Datenträger)
          </h3>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => void loadFiles('data')}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
            >
              <FolderOpen className="w-3 h-3 text-primary" aria-hidden="true" />
              <span>Datenordner</span>
            </button>
            <button
              type="button"
              onClick={() => void loadFiles('workspace')}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
            >
              <FolderOpen className="w-3 h-3 text-primary" aria-hidden="true" />
              <span>Workspace</span>
            </button>
            <button
              type="button"
              onClick={() => void handleExportClaudeConfig()}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-primary text-on-primary text-[11px] font-medium cursor-pointer"
            >
              <Save className="w-3 h-3" aria-hidden="true" />
              <span>Claude-Config schreiben</span>
            </button>
          </div>
        </div>

        {fileStatus && <p className="font-mono text-[11px] text-primary">{fileStatus}</p>}

        <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
          <div className="md:col-span-5 bg-surface border border-outline-variant rounded-[6px] p-2 max-h-44 overflow-y-auto flex flex-col gap-1">
            {files.length === 0 ? (
              <p className="text-[11px] text-on-surface-variant p-2">
                Klicke auf „Datenordner“ oder „Workspace“, um Dateien anzuzeigen.
              </p>
            ) : (
              files.map((f) => (
                <button
                  key={f.relativePath}
                  type="button"
                  onClick={() => void handleOpenFile(f)}
                  className="text-left px-2 py-1 rounded-[4px] hover:bg-surface-container flex items-center justify-between gap-2 text-[11px] font-mono cursor-pointer"
                >
                  <span className="truncate flex items-center gap-1.5 text-on-surface">
                    <FileText className="w-3 h-3 text-primary shrink-0" aria-hidden="true" />
                    {f.isDir ? `[DIR] ${f.name}` : f.name}
                  </span>
                  <span className="text-on-surface-variant tabular-nums shrink-0">{f.size} B</span>
                </button>
              ))
            )}
          </div>

          <div className="md:col-span-7 flex flex-col gap-2">
            <textarea
              aria-label="Dateiinhalt bearbeiten oder erstellen"
              value={fileContent}
              onChange={(e) => setFileContent(e.target.value)}
              rows={6}
              placeholder="Dateiinhalt auswählen oder neue Notiz eingeben..."
              className="w-full bg-surface border border-outline-variant rounded-[6px] p-2.5 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
            />
            <div className="flex items-center justify-between">
              <span className="font-mono text-[10px] text-on-surface-variant">
                Ziel: {fileScope === 'data' && selectedFilePath ? selectedFilePath : 'notiz.txt (Datenordner)'}
              </span>
              <button
                type="button"
                onClick={() => void handleSaveCustomFile()}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
              >
                <Save className="w-3 h-3 text-primary" aria-hidden="true" />
                <span>In Datenordner speichern</span>
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Keyboard Shortcuts */}
      <section className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3 text-[12px] flex flex-col gap-1.5">
        <h3 className="text-[12px] font-semibold text-on-surface">Tastaturkürzel &amp; Bedienung</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 font-mono text-[11px] text-on-surface-variant">
          <div>Ctrl/Cmd + Shift + N : Neues Fenster / Sitzung lösen</div>
          <div>Ctrl/Cmd + 1 .. 6 : Fenster 1 bis 6 öffnen / fokussieren</div>
          <div>F1 : Hilfe &amp; Diagnose öffnen</div>
          <div>Rechtsklick : Desktop-/Fenster-Kontextmenü</div>
        </div>
      </section>

      {/* Claude & GitHub Setup Generator */}
      <ClaudeSetupPanel onNotify={onNotify} />
    </div>
  );
}
