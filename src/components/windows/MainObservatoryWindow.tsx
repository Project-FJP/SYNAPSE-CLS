import { useState } from 'react';
import {
  Activity,
  Brain,
  Layers,
  LifeBuoy,
  Moon,
  Search,
  Settings,
  Terminal,
  Wand2,
  Network,
  GitBranch,
} from 'lucide-react';
import type { BackendConnectionStatus } from '../../engine/apiClient';
import type { HostAdapterMode } from '../../core/types';
import type { HardGuards, ProceduralPolicy, SynapseObservatoryState } from '../../engine/synapseEngine';
import { CognitiveOverview } from '../CognitiveOverview';
import { CognitiveObservatoryPanel } from '../CognitiveObservatoryPanel';
import { RetrievalAudit } from '../RetrievalAudit';
import { ConsolidationPruning } from '../ConsolidationPruning';
import { TraceSimulator } from '../TraceSimulator';

type ObservatorySubView = 'overview' | 'retrieval' | 'consolidation' | 'simulator' | 'cognitive';

interface MainObservatoryWindowProps {
  state: SynapseObservatoryState;
  backend: BackendConnectionStatus;
  adapterMode: HostAdapterMode;
  onConnectBackend: (url: string) => void;
  onDisconnectBackend: () => void;
  onToggleAchMode: () => void;
  onRunSleepReplay: () => void;
  onExecutePruning: () => void;
  onRecallText?: (query: string) => Promise<{
    matchedTraceId: string | null;
    confidence: number;
    verified: boolean;
    gapRatioPct: number;
    summary: string;
    sourceOrigin: string;
    trustTier: number;
    sequenceEpoch: string;
    semanticBackend?: string;
  } | null>;
  onReconsolidate: (params: {
    traceId: string;
    subject: string;
    predicate: string;
    object: string;
    trustedInternal: boolean;
  }) => { accepted: boolean; reason?: string };
  onToggleGuard: (guardKey: keyof HardGuards) => void;
  onCascadePurge: (rawTag: string) => void;
  onEncodeFreeText: (params: {
    text: string;
    sourceOrigin: string;
    sourceTrustTier: number;
    trustedInternal: boolean;
  }) => { traceId: string | null; tripleCount: number };
  onQueryPolicy?: (tokens: string[]) => Promise<ProceduralPolicy | null>;
  onOpenDesktopWindow: (windowId: string) => void;
  onNotify: (msg: string) => void;
}

const SUB_TABS: { id: ObservatorySubView; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'overview', label: 'Übersicht & Topologie', icon: Brain },
  { id: 'retrieval', label: 'Retrieval & Audit', icon: Search },
  { id: 'consolidation', label: 'Schlaf & Pruning', icon: Layers },
  { id: 'simulator', label: 'Trace-Simulator', icon: Activity },
  { id: 'cognitive', label: 'Kognition v4.0', icon: GitBranch },
];

export function MainObservatoryWindow({
  state,
  backend,
  adapterMode,
  onConnectBackend,
  onDisconnectBackend,
  onToggleAchMode,
  onRunSleepReplay,
  onExecutePruning,
  onRecallText,
  onReconsolidate,
  onToggleGuard,
  onCascadePurge,
  onEncodeFreeText,
  onQueryPolicy,
  onOpenDesktopWindow,
  onNotify,
}: MainObservatoryWindowProps) {
  const [subView, setSubView] = useState<ObservatorySubView>('overview');
  const [urlInput, setUrlInput] = useState(backend.apiBase);

  return (
    <div className="flex flex-col gap-4">
      {/* Central Observatory Action & Navigation Bar */}
      <section
        aria-label="Zentrale Observatory-Steuerung"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3 flex flex-wrap items-center justify-between gap-3"
      >
        <div role="tablist" aria-label="Observatory-Ansichten" className="flex flex-wrap items-center gap-1">
          {SUB_TABS.map((tab) => {
            const Icon = tab.icon;
            const active = subView === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setSubView(tab.id)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[6px] text-[12px] font-medium whitespace-nowrap cursor-pointer transition-colors ${
                  active
                    ? 'bg-primary text-on-primary'
                    : 'bg-surface border border-outline-variant text-on-surface-variant hover:text-on-surface'
                }`}
              >
                <Icon className="w-3.5 h-3.5" aria-hidden="true" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onToggleAchMode}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[6px] bg-primary-container border border-primary text-on-primary-container font-mono text-[11px] whitespace-nowrap cursor-pointer"
          >
            {state.achEncodingMode ? 'ACh: Encoding (0.88)' : 'ACh: Retrieval (0.24)'}
          </button>

          <button
            type="button"
            onClick={onRunSleepReplay}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[6px] bg-surface border border-outline-variant text-[12px] text-on-surface hover:border-primary whitespace-nowrap cursor-pointer"
          >
            <Moon className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
            <span>Sleep Replay</span>
          </button>

          <button
            type="button"
            onClick={onExecutePruning}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[6px] bg-primary text-on-primary text-[12px] font-medium hover:bg-on-primary-container whitespace-nowrap cursor-pointer"
          >
            <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Safe Pruning</span>
          </button>
        </div>
      </section>

      {/* Quick Desktop Window Launcher & Live Python API Connector */}
      <section
        aria-label="Fenster-Schnellstart und Backend-Verbindung"
        className="flex flex-col gap-2.5 bg-surface-container-low border border-outline-variant rounded-[8px] p-3"
      >
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] font-medium text-on-surface-variant mr-1">Fenster öffnen:</span>
          {[
            { id: 'dashboard', label: 'Dashboard', icon: Activity },
            { id: 'sessions', label: 'Sitzungen', icon: Network },
            { id: 'logs', label: 'Logs & Terminal', icon: Terminal },
            { id: 'settings', label: 'Einstellungen', icon: Settings },
            { id: 'diagnostics', label: 'Diagnose', icon: LifeBuoy },
          ].map((btn) => {
            const Icon = btn.icon;
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => onOpenDesktopWindow(btn.id)}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer whitespace-nowrap"
              >
                <Icon className="w-3 h-3 text-primary" aria-hidden="true" />
                <span>{btn.label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label htmlFor="main-python-url" className="text-[11px] text-on-surface-variant whitespace-nowrap">
            Python API:
          </label>
          <input
            id="main-python-url"
            type="url"
            value={urlInput}
            onChange={(e) => setUrlInput(e.target.value)}
            placeholder="http://127.0.0.1:8000"
            className="flex-1 min-w-[180px] bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
          />
          <button
            type="button"
            onClick={() => onConnectBackend(urlInput)}
            className="px-2.5 py-1 rounded-[5px] bg-primary text-on-primary font-mono text-[11px] font-medium whitespace-nowrap cursor-pointer"
          >
            {backend.mode === 'connected' ? `Verbunden (${backend.latencyMs ?? 1}ms)` : 'Python API verbinden'}
          </button>
          {backend.mode !== 'local' && (
            <button
              type="button"
              onClick={onDisconnectBackend}
              className="px-2 py-1 rounded-[5px] bg-surface border border-outline-variant font-mono text-[11px] text-on-surface-variant hover:text-on-surface cursor-pointer"
            >
              Trennen
            </button>
          )}
        </div>
      </section>

      <div className="text-[11px] font-mono text-on-surface-variant flex flex-wrap items-center gap-2 px-1">
        <span>Aktiver Host-Adapter: {adapterMode.toUpperCase()}</span>
        <span aria-hidden="true">·</span>
        <span>
          Backend-Status:{' '}
          {backend.mode === 'connected'
            ? `Verbunden (${backend.apiBase})`
            : backend.mode === 'error'
              ? `Nicht erreichbar (${backend.errorMessage ?? 'Timeout'}) – lokaler Engine-Modus aktiv`
              : 'Lokale Engine aktiv'}
        </span>
      </div>

      {/* Sub-View Content */}
      {subView === 'overview' && <CognitiveOverview state={state} />}
      {subView === 'retrieval' && (
        <RetrievalAudit
          state={state}
          onRecallText={onRecallText}
          onReconsolidate={onReconsolidate}
          onNotify={onNotify}
        />
      )}
      {subView === 'consolidation' && (
        <ConsolidationPruning
          state={state}
          onToggleGuard={onToggleGuard}
          onCascadePurge={onCascadePurge}
        />
      )}
      {subView === 'simulator' && (
        <TraceSimulator
          state={state}
          onEncodeFreeText={onEncodeFreeText}
          onQueryPolicy={onQueryPolicy}
          onNotify={onNotify}
        />
      )}
      {subView === 'cognitive' && (
        <CognitiveObservatoryPanel
          state={state}
          backend={backend}
          onNotify={onNotify}
        />
      )}
    </div>
  );
}
