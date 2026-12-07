import { useState } from 'react';
import { Bot, Brain, Plus, Server, Sparkles, Terminal } from 'lucide-react';
import type { ConnectedAgent, SynapseObservatoryState } from '../engine/synapseEngine';
import { ClaudeSetupPanel } from './ClaudeSetupPanel';

interface ConnectedAgentsProps {
  state: SynapseObservatoryState;
  onUpdateAgentTrust: (agentId: string, trust: number) => void;
  onToggleAgentQuarantine: (agentId: string) => void;
  onAddClient: (name: string, modelLabel: string, trust: number) => void;
  onNotify: (msg: string) => void;
}

const AGENT_ICONS: Record<ConnectedAgent['iconKey'], React.ComponentType<{ className?: string }>> = {
  bot: Bot,
  brain: Brain,
  sparkles: Sparkles,
  terminal: Terminal,
};

export function ConnectedAgents({
  state,
  onUpdateAgentTrust,
  onToggleAgentQuarantine,
  onAddClient,
  onNotify,
}: ConnectedAgentsProps) {
  const [showAddForm, setShowAddForm] = useState(false);
  const [newName, setNewName] = useState('');
  const [newModel, setNewModel] = useState('');
  const [newTrust, setNewTrust] = useState('0.80');

  function handleCreateClient(e: React.FormEvent) {
    e.preventDefault();
    if (!newName.trim() || !newModel.trim()) return;
    onAddClient(newName.trim(), newModel.trim(), Math.max(0, Math.min(1, parseFloat(newTrust) || 0.8)));
    setNewName('');
    setNewModel('');
    setNewTrust('0.80');
    setShowAddForm(false);
  }

  return (
    <div className="flex flex-col gap-5 flex-1">
      {/* Top Section: MCP Memory Server Endpoint Card */}
      <section
        aria-label="MCP Memory Server Endpoint"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] px-5 py-4 flex flex-wrap items-center justify-between gap-4"
      >
        <div className="flex items-center gap-4 min-w-0">
          <div className="w-9 h-9 rounded-[6px] bg-primary-container border border-primary flex items-center justify-center shrink-0">
            <Server className="w-4 h-4 text-primary" aria-hidden="true" />
          </div>
          <div className="flex flex-col gap-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-[14px] font-semibold text-on-surface">MCP Memory Server Endpoint</h2>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-verified-container border border-verified text-on-verified-container">
                <span className="w-1.5 h-1.5 rounded-full bg-verified shrink-0" aria-hidden="true" />
                <span className="font-mono text-[11px]">CONNECTED · TLS 1.3</span>
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-[11px] text-on-surface-variant">Local / Cloud MCP URL:</span>
              <code className="font-mono text-[11px] text-primary bg-surface border border-outline-variant rounded-[4px] px-2 py-0.5">
                mcp://127.0.0.1:8742/synapse-cls/v2
              </code>
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setShowAddForm((prev) => !prev)}
          className="shrink-0 inline-flex items-center justify-center gap-2 px-4 py-2 rounded-[6px] bg-primary text-on-primary text-[13px] font-medium whitespace-nowrap transition-colors duration-120 hover:bg-on-primary-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
        >
          <Plus className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>Add AI Client</span>
        </button>
      </section>

      {/* Add AI Client Inline Panel */}
      {showAddForm && (
        <form
          onSubmit={handleCreateClient}
          className="bg-surface-container-low border border-primary rounded-[8px] p-4 grid grid-cols-1 md:grid-cols-4 gap-3 items-end"
        >
          <div className="flex flex-col gap-1">
            <label htmlFor="new-agent-name" className="font-mono text-[11px] text-on-surface-variant">
              Client Name
            </label>
            <input
              id="new-agent-name"
              type="text"
              required
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="Cursor Agent"
              className="bg-surface border border-outline-variant rounded-[6px] px-3 py-1.5 font-mono text-[12px] text-on-surface focus:border-primary focus:outline-none"
            />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="new-agent-model" className="font-mono text-[11px] text-on-surface-variant">
              Model / Transport
            </label>
            <input
              id="new-agent-model"
              type="text"
              required
              value={newModel}
              onChange={(e) => setNewModel(e.target.value)}
              placeholder="Claude 3.7 · stdio"
              className="bg-surface border border-outline-variant rounded-[6px] px-3 py-1.5 font-mono text-[12px] text-on-surface focus:border-primary focus:outline-none"
            />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="new-agent-trust" className="font-mono text-[11px] text-on-surface-variant">
              Initial source_trust_tier
            </label>
            <input
              id="new-agent-trust"
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={newTrust}
              onChange={(e) => setNewTrust(e.target.value)}
              className="bg-surface border border-outline-variant rounded-[6px] px-3 py-1.5 font-mono text-[12px] text-on-surface tabular-nums focus:border-primary focus:outline-none"
            />
          </div>
          <div className="flex items-center gap-2">
            <button
              type="submit"
              className="flex-1 px-3 py-1.5 rounded-[6px] bg-primary text-on-primary text-[12px] font-medium hover:bg-on-primary-container transition-colors cursor-pointer"
            >
              Register Client
            </button>
            <button
              type="button"
              onClick={() => setShowAddForm(false)}
              className="px-3 py-1.5 rounded-[6px] bg-surface border border-outline-variant text-on-surface-variant text-[12px] hover:text-on-surface transition-colors cursor-pointer"
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {/* Grid of Connected AI Cards */}
      <section aria-label="Connected AI Agents" className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 items-stretch">
        {state.agents.map((agent) => {
          const Icon = AGENT_ICONS[agent.iconKey];
          return (
            <article
              key={agent.id}
              className="h-full bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col justify-between gap-4"
            >
              <div className="flex flex-col gap-3">
                <header className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <div className="w-8 h-8 rounded-[6px] bg-surface border border-outline-variant flex items-center justify-center shrink-0">
                      <Icon
                        className={`w-4 h-4 ${agent.quarantined ? 'text-probable' : 'text-primary'}`}
                        aria-hidden="true"
                      />
                    </div>
                    <div className="flex flex-col min-w-0">
                      <h3 className="text-[14px] font-semibold text-on-surface truncate">{agent.name}</h3>
                      <span className="font-mono text-[11px] text-on-surface-variant truncate">
                        {agent.modelLabel}
                      </span>
                    </div>
                  </div>
                  <span
                    className={`w-2 h-2 rounded-full shrink-0 ${
                      agent.quarantined ? 'bg-quarantined' : 'bg-verified'
                    }`}
                    aria-hidden="true"
                  />
                </header>

                <div className="flex flex-col gap-1">
                  <div className="flex items-center justify-between gap-1">
                    <label
                      htmlFor={`trust-${agent.id}`}
                      className="font-mono text-[11px] text-on-surface-variant"
                    >
                      source_trust_tier
                    </label>
                    <span
                      className={`font-mono text-[11px] tabular-nums ${
                        agent.quarantined ? 'text-probable' : 'text-primary'
                      }`}
                    >
                      {agent.sourceTrustTier.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id={`trust-${agent.id}`}
                    type="range"
                    min="0"
                    max="1"
                    step="0.01"
                    value={agent.sourceTrustTier}
                    onChange={(e) => onUpdateAgentTrust(agent.id, parseFloat(e.target.value))}
                    className="w-full h-1.5 bg-surface-container-high rounded-full accent-primary cursor-pointer"
                  />
                </div>

                <div className="bg-surface border border-outline-variant rounded-[6px] p-2.5 flex flex-col gap-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[12px] text-on-surface-variant">Permissions</span>
                    <span
                      className={`font-mono text-[11px] ${
                        agent.quarantined ? 'text-probable' : 'text-verified'
                      }`}
                    >
                      {agent.quarantined ? 'READ ONLY' : agent.permissions}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-[12px] text-on-surface-variant">WM Quota</span>
                    <span className="font-mono text-[11px] text-on-surface tabular-nums">
                      {agent.wmQuotaUsed} / {agent.wmQuotaMax} slots
                    </span>
                  </div>
                </div>
              </div>

              <footer className="pt-2 border-t border-outline-variant flex items-center justify-between gap-2">
                <span className="text-[12px] text-on-surface-variant">Quarantine Client Writes</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={agent.quarantined}
                  aria-label={`Quarantine ${agent.name} Client Writes`}
                  onClick={() => onToggleAgentQuarantine(agent.id)}
                  className={`w-9 h-5 rounded-full p-0.5 flex items-center transition-colors duration-120 shrink-0 cursor-pointer ${
                    agent.quarantined
                      ? 'bg-quarantined justify-end'
                      : 'bg-surface-container-high justify-start'
                  }`}
                >
                  <span
                    className={`w-3.5 h-3.5 rounded-full ${
                      agent.quarantined ? 'bg-on-quarantined' : 'bg-on-surface-variant'
                    }`}
                  />
                </button>
              </footer>
            </article>
          );
        })}
      </section>

      {/* Interactive Claude MCP & GitHub v2.1.0 Setup Generator */}
      <ClaudeSetupPanel onNotify={onNotify} />

      {/* Bottom Table: Cross-Model Memory Audit Log */}
      <section
        aria-label="Cross-Model Memory Audit Log"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] overflow-hidden flex flex-col"
      >
        <header className="px-5 py-3 border-b border-outline-variant flex items-center justify-between gap-3">
          <h2 className="text-[14px] font-semibold text-on-surface">Cross-Model Memory Audit Log</h2>
          <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
            {state.auditLog.length} RECENT EVENTS
          </span>
        </header>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-outline-variant bg-surface">
                <th className="px-5 py-2.5 text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                  AI Model
                </th>
                <th className="px-5 py-2.5 text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                  Operation
                </th>
                <th className="px-5 py-2.5 text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                  Memory Trace
                </th>
                <th className="px-5 py-2.5 text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                  Timestamp
                </th>
                <th className="px-5 py-2.5 text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant text-right">
                  Audit Status
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-outline-variant">
              {state.auditLog.slice(0, 12).map((ev) => {
                const isBad =
                  ev.status === 'QUARANTINED' || ev.status === 'CONFLICTING';
                const badgeCls = isBad
                  ? 'bg-quarantined-container border-quarantined text-on-quarantined-container'
                  : ev.status === 'UNVERIFIED'
                    ? 'bg-probable-container border-probable text-on-probable-container'
                    : 'bg-verified-container border-verified text-on-verified-container';
                return (
                  <tr key={ev.id} className="hover:bg-surface-container transition-colors duration-120">
                    <td className="px-5 py-3 text-[13px] font-medium text-on-surface">{ev.model}</td>
                    <td
                      className={`px-5 py-3 font-mono text-[11px] ${
                        ev.operation === 'ENCODED' ? 'text-primary' : 'text-on-surface-variant'
                      }`}
                    >
                      {ev.operation}
                    </td>
                    <td className="px-5 py-3 font-mono text-[11px] text-on-surface">{ev.traceId}</td>
                    <td className="px-5 py-3 font-mono text-[11px] text-on-surface-variant tabular-nums">
                      {ev.timestamp}
                    </td>
                    <td className="px-5 py-3 text-right">
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded-full border font-mono text-[11px] ${badgeCls}`}
                      >
                        {ev.status}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
