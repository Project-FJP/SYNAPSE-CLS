import React, { useState } from 'react';
import {
  Activity,
  Brain,
  Cpu,
  Layers,
  Moon,
  Network,
  Search,
  Wand2,
} from 'lucide-react';
import type { NavView, SynapseObservatoryState } from '../engine/synapseEngine';
import type { BackendConnectionStatus } from '../engine/apiClient';

interface ObservatoryShellProps {
  activeView: NavView;
  onSelectView: (view: NavView) => void;
  state: SynapseObservatoryState;
  backend: BackendConnectionStatus;
  onConnectBackend: (url: string) => void;
  onDisconnectBackend: () => void;
  onToggleAchMode: () => void;
  onRunSleepReplay: () => void;
  onExecutePruning: () => void;
  toastMessage: string | null;
  children: React.ReactNode;
}

const NAV_ITEMS: { id: NavView; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'overview', label: 'Cognitive Overview', icon: Brain },
  { id: 'retrieval', label: 'Retrieval & Source Audit', icon: Search },
  { id: 'consolidation', label: 'Consolidation & Pruning', icon: Layers },
  { id: 'agents', label: 'Connected AI Agents (MCP)', icon: Network },
  { id: 'simulator', label: 'Trace Simulator', icon: Activity },
];

const VIEW_TITLES: Record<NavView, string> = {
  overview: 'Cognitive Overview / Live Memory State',
  retrieval: 'Retrieval & Source Audit',
  consolidation: 'Consolidation & Pruning',
  agents: 'Connected AI Agents (MCP)',
  simulator: 'Trace Simulator',
};

export function ObservatoryShell({
  activeView,
  onSelectView,
  state,
  backend,
  onConnectBackend,
  onDisconnectBackend,
  onToggleAchMode,
  onRunSleepReplay,
  onExecutePruning,
  toastMessage,
  children,
}: ObservatoryShellProps) {
  const [showBackendForm, setShowBackendForm] = useState(false);
  const [urlInput, setUrlInput] = useState(backend.apiBase);

  const vramPct = Math.min(100, Math.round((state.hardware.vramUsedGb / state.hardware.vramTotalGb) * 100));
  const ramPct = Math.min(100, Math.round((state.hardware.ramUsedGb / state.hardware.ramTotalGb) * 1000) / 10);
  const nvmePct = Math.min(100, Math.round((state.hardware.nvmeUsedGb / state.hardware.nvmeTotalGb) * 100));

  const statusBadgeClasses =
    backend.mode === 'connected'
      ? 'bg-verified-container border-verified text-on-verified-container'
      : backend.mode === 'error'
        ? 'bg-quarantined-container border-quarantined text-on-quarantined-container'
        : 'bg-primary-container border-primary text-on-primary-container';

  const statusDotClass =
    backend.mode === 'connected'
      ? 'bg-verified'
      : backend.mode === 'error'
        ? 'bg-quarantined'
        : 'bg-primary';

  const statusLabel =
    backend.mode === 'connected'
      ? `ONLINE · ${backend.latencyMs ?? 1}ms Latency`
      : backend.mode === 'error'
        ? 'API UNREACHABLE · Local'
        : 'LOCAL ENGINE · Ready';

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-surface text-on-surface">
      {/* Persistent Left Navigation Sidebar (240px on desktop) */}
      <aside className="w-full lg:w-[240px] shrink-0 bg-surface-container-low border-b lg:border-b-0 lg:border-r border-outline-variant flex flex-col justify-between p-4 gap-6">
        <div className="flex flex-col gap-6">
          {/* App Logo & Status Indicator */}
          <div className="flex flex-col gap-2 pb-4 border-b border-outline-variant">
            <div className="flex items-center gap-2">
              <div className="w-7 h-7 rounded-[6px] bg-primary-container border border-primary flex items-center justify-center shrink-0">
                <Cpu className="w-4 h-4 text-primary" aria-hidden="true" />
              </div>
              <span className="font-mono text-[13px] font-semibold tracking-tight text-on-surface">
                SYNAPSE-CLS
              </span>
            </div>

            <button
              type="button"
              onClick={() => setShowBackendForm((prev) => !prev)}
              aria-expanded={showBackendForm}
              className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-full border w-fit transition-colors duration-120 hover:opacity-90 focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer ${statusBadgeClasses}`}
              title="Configure live synapse_server.py connection"
            >
              <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${statusDotClass}`} aria-hidden="true" />
              <span className="font-mono text-[11px] tabular-nums whitespace-nowrap">{statusLabel}</span>
            </button>

            {showBackendForm && (
              <div className="mt-1 p-2.5 rounded-[6px] bg-surface border border-outline-variant flex flex-col gap-2">
                <label htmlFor="backend-url-input" className="font-mono text-[11px] text-on-surface-variant">
                  Python Server URL
                </label>
                <input
                  id="backend-url-input"
                  type="url"
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  className="w-full bg-surface-container-low border border-outline-variant rounded-[4px] px-2 py-1 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
                  placeholder="http://127.0.0.1:8000"
                />
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      onConnectBackend(urlInput);
                      setShowBackendForm(false);
                    }}
                    className="flex-1 px-2 py-1 rounded-[4px] bg-primary text-on-primary font-mono text-[11px] font-medium hover:bg-on-primary-container transition-colors"
                  >
                    Connect
                  </button>
                  {backend.mode !== 'local' && (
                    <button
                      type="button"
                      onClick={() => {
                        onDisconnectBackend();
                        setShowBackendForm(false);
                      }}
                      className="px-2 py-1 rounded-[4px] bg-surface-container border border-outline-variant text-on-surface-variant font-mono text-[11px] hover:text-on-surface transition-colors"
                    >
                      Local
                    </button>
                  )}
                </div>
                {backend.mode === 'connected' && backend.semanticBackend && (
                  <p className="font-mono text-[10px] text-verified truncate" title={backend.semanticBackend}>
                    Encoder: {backend.semanticBackend}
                  </p>
                )}
              </div>
            )}
          </div>

          {/* Primary Navigation */}
          <nav aria-label="Primary Navigation" className="flex flex-row lg:flex-col gap-1 overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeView === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectView(item.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`flex items-center gap-2 px-2.5 py-2 rounded-[6px] border text-left whitespace-nowrap shrink-0 transition-colors duration-120 focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary ${
                    isActive
                      ? 'bg-surface-container border-outline text-on-surface'
                      : 'border-transparent text-on-surface-variant hover:text-on-surface hover:bg-surface-container'
                  }`}
                >
                  <Icon
                    className={`w-4 h-4 shrink-0 ${isActive ? 'text-primary' : 'text-on-surface-variant'}`}
                  />
                  <span className="text-[12px] leading-4">{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Bottom Hardware Tier Gauge */}
        <section
          aria-label="Hardware Tier Allocation"
          className="hidden lg:flex bg-surface border border-outline-variant rounded-[8px] p-3 flex-col gap-3"
        >
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
              Hardware Tier
            </span>
            <span className="font-mono text-[11px] text-primary">L40S-NODE</span>
          </div>

          <div className="flex flex-col gap-2">
            <div className="flex flex-col gap-1">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] text-on-surface-variant">VRAM</span>
                <span className="font-mono text-[11px] text-on-surface tabular-nums">
                  {state.hardware.vramUsedGb.toFixed(1)} / {state.hardware.vramTotalGb} GB
                </span>
              </div>
              <div className="w-full h-1.5 rounded-full bg-surface-container-high overflow-hidden">
                <div className="h-full bg-primary rounded-full" style={{ width: `${vramPct}%` }} />
              </div>
            </div>

            <div className="flex flex-col gap-1">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] text-on-surface-variant">RAM</span>
                <span className="font-mono text-[11px] text-on-surface tabular-nums">
                  {state.hardware.ramUsedGb} / {state.hardware.ramTotalGb} GB
                </span>
              </div>
              <div className="w-full h-1.5 rounded-full bg-surface-container-high overflow-hidden">
                <div className="h-full bg-verified rounded-full" style={{ width: `${ramPct}%` }} />
              </div>
            </div>

            <div className="flex flex-col gap-1">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] text-on-surface-variant">NVMe</span>
                <span className="font-mono text-[11px] text-on-surface tabular-nums">
                  {state.hardware.nvmeUsedGb} / {state.hardware.nvmeTotalGb} GB
                </span>
              </div>
              <div className="w-full h-1.5 rounded-full bg-surface-container-high overflow-hidden">
                <div className="h-full bg-on-surface-variant rounded-full" style={{ width: `${nvmePct}%` }} />
              </div>
            </div>
          </div>
        </section>
      </aside>

      {/* Main Observatory Content */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Header Bar */}
        <header className="px-5 py-4 border-b border-outline-variant bg-surface flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 min-w-0">
            <h1 className="text-[14px] font-semibold leading-5 tracking-[-0.01em] text-on-surface sm:whitespace-nowrap">
              {VIEW_TITLES[activeView]}
            </h1>

            <button
              type="button"
              onClick={onToggleAchMode}
              className="shrink-0 inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-primary-container border border-primary text-on-primary-container transition-colors duration-120 hover:bg-surface-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
              title="Toggle Acetylcholine Encoding / Retrieval mode"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-primary shrink-0" aria-hidden="true" />
              <span className="font-mono text-[11px] tabular-nums whitespace-nowrap">
                {state.achEncodingMode
                  ? 'Acetylcholine Mode: Encoding (0.88)'
                  : 'Acetylcholine Mode: Retrieval (0.24)'}
              </span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2 max-w-full">
            {toastMessage && (
              <span
                role="status"
                className="font-mono text-[11px] text-verified px-2.5 py-1 rounded-[6px] bg-verified-container border border-verified whitespace-nowrap"
              >
                {toastMessage}
              </span>
            )}

            <button
              type="button"
              onClick={onRunSleepReplay}
              className="shrink-0 inline-flex items-center justify-center gap-2 px-3 py-1.5 rounded-[6px] bg-surface-container-low border border-outline-variant text-on-surface text-[13px] font-medium whitespace-nowrap transition-colors duration-120 hover:bg-surface-container hover:border-outline focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
            >
              <Moon className="w-4 h-4 text-primary shrink-0" aria-hidden="true" />
              <span>Run Sleep Replay Cycle</span>
            </button>

            <button
              type="button"
              onClick={onExecutePruning}
              className="shrink-0 inline-flex items-center justify-center gap-2 px-3 py-1.5 rounded-[6px] bg-primary text-on-primary text-[13px] font-medium whitespace-nowrap transition-colors duration-120 hover:bg-on-primary-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
            >
              <Wand2 className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Execute Safe Pruning</span>
            </button>
          </div>
        </header>

        {/* Active View Content */}
        <main className="flex-1 p-6 flex flex-col gap-5">{children}</main>
      </div>
    </div>
  );
}
