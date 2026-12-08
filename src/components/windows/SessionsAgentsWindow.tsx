import { useState } from 'react';
import { ExternalLink, Play, Plus, RotateCw, Square, Terminal } from 'lucide-react';
import type { ManagedProcessInfo } from '../../core/types';
import type { ConnectedAgent, SynapseObservatoryState } from '../../engine/synapseEngine';

interface SessionsAgentsWindowProps {
  state: SynapseObservatoryState;
  processes: ManagedProcessInfo[];
  processBusyId: string | null;
  processError: string | null;
  onStartProcess: (id: string) => void;
  onStopProcess: (id: string) => void;
  onRestartProcess: (id: string) => void;
  onPingProcess: (id: string) => void;
  onRefreshProcesses: () => void;
  onUpdateAgentTrust: (agentId: string, trust: number) => void;
  onToggleAgentQuarantine: (agentId: string) => void;
  onAddClient: (name: string, modelLabel: string, trust: number) => void;
  onDetachSession: (agent: ConnectedAgent) => void;
}

export function SessionsAgentsWindow({
  state,
  processes,
  processBusyId,
  processError,
  onStartProcess,
  onStopProcess,
  onRestartProcess,
  onPingProcess,
  onRefreshProcesses,
  onUpdateAgentTrust,
  onToggleAgentQuarantine,
  onAddClient,
  onDetachSession,
}: SessionsAgentsWindowProps) {
  const [showAddForm, setShowAddForm] = useState(false);
  const [newName, setNewName] = useState('');
  const [newModel, setNewModel] = useState('');
  const [newTrust, setNewTrust] = useState('0.85');
  const [selectedProcessId, setSelectedProcessId] = useState<string>(processes[0]?.id ?? 'synapse-memory-worker');

  const selectedProcess = processes.find((p) => p.id === selectedProcessId) ?? processes[0];

  function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    if (!newName.trim() || !newModel.trim()) return;
    onAddClient(newName.trim(), newModel.trim(), Math.max(0, Math.min(1, parseFloat(newTrust) || 0.8)));
    setNewName('');
    setNewModel('');
    setNewTrust('0.85');
    setShowAddForm(false);
  }

  return (
    <div className="flex flex-col gap-4">
      {/* OS Background Processes Section */}
      <section
        aria-label="OS-Prozessverwaltung"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-[13px] font-semibold text-on-surface">
              Hintergrundprozesse &amp; System-Dienste
            </h3>
            <p className="text-[11px] text-on-surface-variant">
              Echte OS-Kindprozesse mit Start, Stopp, Neustart und Live-Ausgabe.
            </p>
          </div>
          <button
            type="button"
            onClick={onRefreshProcesses}
            className="px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] font-mono text-on-surface hover:border-primary cursor-pointer"
          >
            Status aktualisieren
          </button>
        </div>

        {processError && (
          <div
            role="alert"
            className="p-2.5 rounded-[6px] bg-quarantined-container border border-quarantined text-on-quarantined-container text-[12px]"
          >
            {processError}
          </div>
        )}

        <div className="grid grid-cols-1 gap-2">
          {processes.map((proc) => {
            const isBusy = processBusyId === proc.id;
            const isRunning = proc.status === 'running';
            return (
              <article
                key={proc.id}
                data-testid={`process-card-${proc.id}`}
                onClick={() => setSelectedProcessId(proc.id)}
                className={`p-3 rounded-[6px] bg-surface border flex flex-wrap items-center justify-between gap-3 cursor-pointer ${
                  selectedProcess?.id === proc.id ? 'border-primary' : 'border-outline-variant'
                }`}
              >
                <div className="flex flex-col gap-0.5 min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[12px] font-semibold text-on-surface">{proc.name}</span>
                    <span
                      className={`font-mono text-[10px] px-1.5 py-0.5 rounded-[4px] border ${
                        proc.status === 'running'
                          ? 'bg-verified-container border-verified text-on-verified-container'
                          : proc.status === 'error'
                            ? 'bg-quarantined-container border-quarantined text-on-quarantined-container'
                            : 'bg-surface-container border-outline text-on-surface-variant'
                      }`}
                    >
                      {proc.status.toUpperCase()}
                    </span>
                    <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                      PID: {proc.pid ?? '—'} · Uptime: {proc.uptimeSec}s · Restarts: {proc.restartCount}
                    </span>
                  </div>
                  <p className="text-[11px] text-on-surface-variant">{proc.description}</p>
                  {proc.lastError && (
                    <p className="font-mono text-[11px] text-quarantined">{proc.lastError}</p>
                  )}
                </div>

                <div
                  className="flex flex-wrap items-center gap-1.5 shrink-0"
                  onClick={(e) => e.stopPropagation()}
                >
                  <button
                    type="button"
                    disabled={isBusy || isRunning}
                    onClick={() => onStartProcess(proc.id)}
                    aria-label={`${proc.name} starten`}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-verified-container border border-verified text-on-verified-container text-[11px] font-medium disabled:opacity-40 cursor-pointer"
                  >
                    <Play className="w-3 h-3" aria-hidden="true" />
                    <span>Start</span>
                  </button>
                  <button
                    type="button"
                    disabled={isBusy || !isRunning}
                    onClick={() => onStopProcess(proc.id)}
                    aria-label={`${proc.name} stoppen`}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-quarantined-container border border-quarantined text-on-quarantined-container text-[11px] font-medium disabled:opacity-40 cursor-pointer"
                  >
                    <Square className="w-3 h-3" aria-hidden="true" />
                    <span>Stopp</span>
                  </button>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onRestartProcess(proc.id)}
                    aria-label={`${proc.name} neu starten`}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-surface-container border border-outline text-on-surface text-[11px] hover:border-primary disabled:opacity-40 cursor-pointer"
                  >
                    <RotateCw className="w-3 h-3 text-primary" aria-hidden="true" />
                    <span>Neustart</span>
                  </button>
                  {isRunning && proc.id !== 'python-core-selftest' && (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => onPingProcess(proc.id)}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] font-mono text-primary hover:border-primary cursor-pointer"
                    >
                      <Terminal className="w-3 h-3" aria-hidden="true" />
                      <span>Status</span>
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </div>

        {/* Selected Process Output Tail */}
        {selectedProcess && (
          <div className="bg-surface border border-outline-variant rounded-[6px] p-2.5">
            <div className="flex items-center justify-between mb-1.5">
              <span className="font-mono text-[11px] text-on-surface-variant">
                Prozess-Ausgabe: {selectedProcess.id}
              </span>
              <span className="font-mono text-[10px] text-on-surface-variant tabular-nums">
                {selectedProcess.outputTail.length} Zeilen
              </span>
            </div>
            <pre className="font-mono text-[11px] text-on-surface whitespace-pre-wrap max-h-28 overflow-y-auto leading-4">
              {selectedProcess.outputTail.length > 0
                ? selectedProcess.outputTail.slice(-12).join('\n')
                : 'Noch keine Ausgabe. Starte den Prozess über "Start".'}
            </pre>
          </div>
        )}
      </section>

      {/* AI Agent Sessions (Hermes / Claude / ChatGPT) */}
      <section
        aria-label="Verbundene Agenten und Sitzungen"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-[13px] font-semibold text-on-surface">
              KI-Agenten-Sitzungen (Hermes &amp; Claude)
            </h3>
            <p className="text-[11px] text-on-surface-variant">
              Trust-Tier verwalten, Quarantäne schalten oder Sitzung in eigenes Fenster herauslösen.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowAddForm((prev) => !prev)}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-[6px] bg-primary text-on-primary text-[12px] font-medium cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Neue Sitzung</span>
          </button>
        </div>

        {showAddForm && (
          <form
            onSubmit={handleCreate}
            className="p-3 rounded-[6px] bg-surface border border-primary grid grid-cols-1 sm:grid-cols-4 gap-2 items-end"
          >
            <div className="flex flex-col gap-1">
              <label htmlFor="session-agent-name" className="text-[11px] text-on-surface-variant">
                Name
              </label>
              <input
                id="session-agent-name"
                required
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Hermes Research"
                className="bg-surface-container-low border border-outline-variant rounded-[5px] px-2 py-1 text-[12px] text-on-surface"
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="session-agent-model" className="text-[11px] text-on-surface-variant">
                Adapter / Transport
              </label>
              <input
                id="session-agent-model"
                required
                value={newModel}
                onChange={(e) => setNewModel(e.target.value)}
                placeholder="Hermes MCP · HTTP"
                className="bg-surface-container-low border border-outline-variant rounded-[5px] px-2 py-1 text-[12px] text-on-surface"
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="session-agent-trust" className="text-[11px] text-on-surface-variant">
                Trust-Tier (0..1)
              </label>
              <input
                id="session-agent-trust"
                type="number"
                min="0"
                max="1"
                step="0.05"
                value={newTrust}
                onChange={(e) => setNewTrust(e.target.value)}
                className="bg-surface-container-low border border-outline-variant rounded-[5px] px-2 py-1 font-mono text-[12px] text-on-surface"
              />
            </div>
            <button
              type="submit"
              className="px-3 py-1.5 rounded-[5px] bg-primary text-on-primary text-[12px] font-medium cursor-pointer"
            >
              Anlegen
            </button>
          </form>
        )}

        <div className="grid grid-cols-1 gap-2">
          {state.agents.map((agent) => (
            <div
              key={agent.id}
              className="p-3 rounded-[6px] bg-surface border border-outline-variant flex flex-wrap items-center justify-between gap-3"
            >
              <div className="flex flex-col gap-0.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[12px] font-semibold text-on-surface">{agent.name}</span>
                  <span className="font-mono text-[11px] text-on-surface-variant">{agent.modelLabel}</span>
                  <span
                    className={`font-mono text-[10px] px-1.5 py-0.5 rounded-[4px] border ${
                      agent.quarantined
                        ? 'bg-quarantined-container border-quarantined text-on-quarantined-container'
                        : 'bg-verified-container border-verified text-on-verified-container'
                    }`}
                  >
                    {agent.quarantined ? 'QUARANTÄNE' : agent.permissions}
                  </span>
                </div>
                <div className="flex items-center gap-3 text-[11px] font-mono text-on-surface-variant tabular-nums">
                  <span>Trust: {agent.sourceTrustTier.toFixed(2)}</span>
                  <span>
                    WM-Slots: {agent.wmQuotaUsed}/{agent.wmQuotaMax}
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="range"
                  aria-label={`Trust-Tier für ${agent.name}`}
                  min={0}
                  max={1}
                  step={0.05}
                  value={agent.sourceTrustTier}
                  onChange={(e) => onUpdateAgentTrust(agent.id, Number(e.target.value))}
                  className="w-20 accent-primary cursor-pointer"
                />
                <button
                  type="button"
                  onClick={() => onToggleAgentQuarantine(agent.id)}
                  className="px-2 py-1 rounded-[5px] bg-surface-container border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
                >
                  {agent.quarantined ? 'Freigeben' : 'Quarantäne'}
                </button>
                <button
                  type="button"
                  onClick={() => onDetachSession(agent)}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-[5px] bg-primary-container border border-primary text-on-primary-container text-[11px] cursor-pointer"
                  title="Sitzung in eigenes Fenster herauslösen (Hermes)"
                >
                  <ExternalLink className="w-3 h-3" aria-hidden="true" />
                  <span>Herauslösen</span>
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
