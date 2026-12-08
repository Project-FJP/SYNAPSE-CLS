import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Download,
  FileText,
  GitBranch,
  RefreshCw,
  Scale,
  SlidersHorizontal,
  Sparkles,
  XCircle,
} from 'lucide-react';
import type { BackendConnectionStatus } from '../engine/apiClient';
import type { SynapseObservatoryState } from '../engine/synapseEngine';
import type {
  ConflictResolutionDecision,
  FormattedMemoryExport,
  MemoryPresetConfig,
  MemoryPresetName,
  MultiHopReasoningResult,
  OpenConflictDetail,
  OutputFormatMode,
  QuantumStatusPayload,
  TemporalEventRecord,
  TemporalSemanticTripleRecord,
  TrustBucketName,
} from '../types/synapse';
import {
  buildLocalBriefingText,
  buildLocalHypotheses,
  buildLocalMarkdownExport,
  buildLocalOpenConflicts,
  buildLocalTimelineEvents,
  DEFAULT_LOCAL_QUANTUM_STATUS,
  formatTriplesLocally,
  PRESET_CONFIGS,
  runLocalMultiHopReason,
} from '../utils/cognitiveSeed';

type CognitiveTab = 'timeline' | 'reason' | 'conflicts' | 'hypotheses';

interface CognitiveObservatoryPanelProps {
  state: SynapseObservatoryState;
  backend: BackendConnectionStatus;
  onNotify: (msg: string) => void;
}

const TRUST_BADGE_CLASS: Record<TrustBucketName, string> = {
  TRUSTED_INTERNAL: 'bg-verified-container border-verified text-on-verified-container',
  SYSTEM_UI: 'bg-primary-container border-primary text-on-primary-container',
  VERIFIED_AGENT: 'bg-surface-container-high border-outline text-on-surface',
  UNVERIFIED_CHAT: 'bg-quarantined-container border-quarantined text-on-quarantined-container',
};

const PRESET_LABELS: Record<MemoryPresetName, string> = {
  synapse_cls: 'synapse_cls (Standard)',
  mem0_add_update: 'mem0_add_update',
  graphiti_bitemporal: 'graphiti_bitemporal',
  letta_sleep: 'letta_sleep',
};

function downloadMarkdownFile(filename: string, content: string) {
  const blob = new Blob([content], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}

export function CognitiveObservatoryPanel({
  state,
  backend,
  onNotify,
}: CognitiveObservatoryPanelProps) {
  const isLive = backend.mode === 'connected';
  const apiBase = backend.apiBase.replace(/\/+$/, '');

  const [activeTab, setActiveTab] = useState<CognitiveTab>('timeline');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Header State: Preset, Briefing & Formatted Export
  const [preset, setPreset] = useState<MemoryPresetConfig>(PRESET_CONFIGS.synapse_cls);
  const [exportFormat, setExportFormat] = useState<OutputFormatMode>('auto');
  const [briefingText, setBriefingText] = useState<string | null>(null);
  const [formattedExport, setFormattedExport] = useState<FormattedMemoryExport | null>(null);

  // Tab 1: Timeline
  const nowSec = Math.floor(Date.now() / 1000);
  const [startTsInput, setStartTsInput] = useState<number>(0);
  const [endTsInput, setEndTsInput] = useState<number>(nowSec + 86400);
  const [locationFilter, setLocationFilter] = useState<string>('');
  const [timelineEvents, setTimelineEvents] = useState<TemporalEventRecord[]>(() =>
    buildLocalTimelineEvents(state, 0, nowSec + 86400)
  );

  // Tab 2: Graph Reasoning
  const [reasonQuery, setReasonQuery] = useState('Firmware-Update');
  const [reasonSymbols, setReasonSymbols] = useState('');
  const [maxHops, setMaxHops] = useState(3);
  const [useQuantumWalk, setUseQuantumWalk] = useState(true);
  const [quantumStatus, setQuantumStatus] = useState<QuantumStatusPayload>(
    DEFAULT_LOCAL_QUANTUM_STATUS
  );
  const [reasonResult, setReasonResult] = useState<MultiHopReasoningResult>(() =>
    runLocalMultiHopReason('Firmware-Update', 3, 0.25, true)
  );

  // Tab 3: Conflicts
  const [conflicts, setConflicts] = useState<OpenConflictDetail[]>(() =>
    buildLocalOpenConflicts(state)
  );
  const [actorAgentId, setActorAgentId] = useState('system_admin');

  // Tab 4: Sleep Hypotheses
  const [hypotheses, setHypotheses] = useState<TemporalSemanticTripleRecord[]>(() =>
    buildLocalHypotheses()
  );

  const allLocalTriples = useMemo(
    () =>
      state.episodes.flatMap((ep) =>
        ep.triples.map((t) => ({
          subject: t.subject,
          predicate: t.predicate,
          object: t.object,
          confidence: ep.sourceTrustTier,
        }))
      ),
    [state.episodes]
  );

  const loadPresetAndQueues = useCallback(async () => {
    if (!isLive) {
      setTimelineEvents(buildLocalTimelineEvents(state, startTsInput, endTsInput, locationFilter));
      setConflicts(buildLocalOpenConflicts(state));
      setQuantumStatus(DEFAULT_LOCAL_QUANTUM_STATUS);
      return;
    }
    setLoading(true);
    setErrorMsg(null);
    try {
      const [pRes, cRes, hRes, qRes] = await Promise.all([
        fetch(`${apiBase}/preset`, { signal: AbortSignal.timeout(3000) }),
        fetch(`${apiBase}/api/conflicts/detailed`, { signal: AbortSignal.timeout(3000) }),
        fetch(`${apiBase}/api/hypotheses?status=hypothesis`, { signal: AbortSignal.timeout(3000) }),
        fetch(`${apiBase}/api/quantum/status`, { signal: AbortSignal.timeout(3000) }),
      ]);
      if (pRes.ok) {
        setPreset((await pRes.json()) as MemoryPresetConfig);
      }
      if (cRes.ok) {
        setConflicts((await cRes.json()) as OpenConflictDetail[]);
      }
      if (hRes.ok) {
        setHypotheses((await hRes.json()) as TemporalSemanticTripleRecord[]);
      }
      if (qRes.ok) {
        setQuantumStatus((await qRes.json()) as QuantumStatusPayload);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Fehler beim Laden der API-Daten');
    } finally {
      setLoading(false);
    }
  }, [apiBase, endTsInput, isLive, locationFilter, startTsInput, state]);

  useEffect(() => {
    void loadPresetAndQueues();
  }, [loadPresetAndQueues]);

  async function handleChangePreset(nextName: MemoryPresetName) {
    setErrorMsg(null);
    if (!isLive) {
      setPreset(PRESET_CONFIGS[nextName]);
      onNotify(`Preset auf ${nextName} (lokal) umgestellt`);
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(`${apiBase}/preset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset_name: nextName }),
        signal: AbortSignal.timeout(4000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const updated = (await res.json()) as MemoryPresetConfig;
      setPreset(updated);
      onNotify(`Preset auf ${updated.name} umgestellt`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Preset-Wechsel fehlgeschlagen');
    } finally {
      setLoading(false);
    }
  }

  async function handleLoadBriefing() {
    setErrorMsg(null);
    setFormattedExport(null);
    if (!isLive) {
      setBriefingText(
        buildLocalBriefingText(state, preset.name, conflicts.length, hypotheses.length)
      );
      onNotify('Live-Briefing (lokale Engine) erzeugt');
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(`${apiBase}/api/briefing?max_chars=2400`, {
        signal: AbortSignal.timeout(4000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setBriefingText(await res.text());
      onNotify('Live-Briefing vom Server geladen');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Briefing konnte nicht geladen werden');
    } finally {
      setLoading(false);
    }
  }

  async function handleFormattedExport() {
    setErrorMsg(null);
    setBriefingText(null);
    if (!isLive) {
      const localFmt = formatTriplesLocally(allLocalTriples, exportFormat);
      setFormattedExport(localFmt);
      onNotify(`Formatierter Export (${localFmt.format}) erstellt`);
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(
        `${apiBase}/api/formatted-export?format=${encodeURIComponent(exportFormat)}&purpose=uniform_table`,
        { signal: AbortSignal.timeout(4000) }
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as FormattedMemoryExport;
      setFormattedExport(data);
      onNotify(`Export (${data.format}): ${data.token_savings_vs_json_pct}% Token-Ersparnis`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Format-Export fehlgeschlagen');
    } finally {
      setLoading(false);
    }
  }

  async function handleDownloadObsidian() {
    setErrorMsg(null);
    if (!isLive) {
      downloadMarkdownFile('synapse_knowledge.md', buildLocalMarkdownExport(state));
      onNotify('Obsidian Markdown-Export heruntergeladen');
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(`${apiBase}/api/export/markdown`, {
        signal: AbortSignal.timeout(4000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const md = await res.text();
      downloadMarkdownFile('synapse_knowledge.md', md);
      onNotify('Obsidian Markdown-Export vom Server heruntergeladen');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Markdown-Download fehlgeschlagen');
    } finally {
      setLoading(false);
    }
  }

  async function handleQueryTimeline() {
    setErrorMsg(null);
    if (!isLive) {
      const items = buildLocalTimelineEvents(state, startTsInput, endTsInput, locationFilter);
      setTimelineEvents(items);
      onNotify(`Timeline: ${items.length} Episoden im Zeitfenster`);
      return;
    }
    setLoading(true);
    try {
      const params = new URLSearchParams({
        start_ts: String(startTsInput),
        end_ts: String(endTsInput),
        limit: '25',
      });
      if (locationFilter.trim()) {
        params.set('location', locationFilter.trim());
      }
      const res = await fetch(`${apiBase}/api/timeline?${params.toString()}`, {
        signal: AbortSignal.timeout(4000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const items = (await res.json()) as TemporalEventRecord[];
      setTimelineEvents(items);
      onNotify(`Timeline geladen (${items.length} Ereignisse)`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Timeline-Abruf fehlgeschlagen');
    } finally {
      setLoading(false);
    }
  }

  async function handleMultiHopReason() {
    setErrorMsg(null);
    if (!isLive) {
      const res = runLocalMultiHopReason(reasonQuery, maxHops, 0.25, useQuantumWalk);
      setReasonResult(res);
      onNotify(`Graph-Suche: ${res.paths.length} Kausalpfade gefunden`);
      return;
    }
    setLoading(true);
    try {
      const syms = reasonSymbols
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await fetch(`${apiBase}/api/reason`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query_text: reasonQuery.trim() || null,
          symbols: syms.length > 0 ? syms : null,
          max_hops: maxHops,
          min_edge_weight: 0.25,
          max_paths: 10,
          use_quantum_walk: useQuantumWalk,
          evolution_time: 1.5,
        }),
        signal: AbortSignal.timeout(5000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as MultiHopReasoningResult;
      setReasonResult(data);
      onNotify(`Multi-Hop-Reasoning: ${data.paths.length} Pfade`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Multi-Hop-Reasoning fehlgeschlagen');
    } finally {
      setLoading(false);
    }
  }

  async function handleResolveConflict(conflictId: string, decision: ConflictResolutionDecision) {
    setErrorMsg(null);
    if (!isLive) {
      setConflicts((prev) => prev.filter((c) => c.conflict_id !== conflictId));
      onNotify(`Konflikt ${conflictId} lokal aufgelöst (${decision})`);
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(`${apiBase}/api/conflicts/resolve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          agent_id: actorAgentId.trim() || 'system_admin',
          conflict_id: conflictId,
          decision,
        }),
        signal: AbortSignal.timeout(5000),
      });
      const data = (await res.json()) as { detail?: string };
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      setConflicts((prev) => prev.filter((c) => c.conflict_id !== conflictId));
      onNotify(`Konflikt ${conflictId}: ${decision}`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Konfliktauflösung abgelehnt');
    } finally {
      setLoading(false);
    }
  }

  async function handleReviewHypothesis(tripleId: string, approve: boolean) {
    setErrorMsg(null);
    if (!isLive) {
      setHypotheses((prev) => prev.filter((h) => h.triple_id !== tripleId));
      onNotify(
        approve
          ? `Hypothese ${tripleId} freigegeben und aktiviert`
          : `Hypothese ${tripleId} verworfen`
      );
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(
        `${apiBase}/api/hypotheses/${encodeURIComponent(tripleId)}/review`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            agent_id: actorAgentId.trim() || 'system_admin',
            approve,
          }),
          signal: AbortSignal.timeout(4000),
        }
      );
      const data = (await res.json()) as { detail?: string };
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      setHypotheses((prev) => prev.filter((h) => h.triple_id !== tripleId));
      onNotify(
        approve ? `Hypothese ${tripleId} freigegeben` : `Hypothese ${tripleId} abgelehnt`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Hypothesen-Prüfung fehlgeschlagen');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex flex-col gap-4" data-testid="cognitive-observatory-panel">
      {/* 1. Header: Briefing, Preset & Export */}
      <section
        aria-label="Kognitive Steuerung, Preset und Export"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3.5 flex flex-col gap-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <SlidersHorizontal className="w-4 h-4 text-primary" aria-hidden="true" />
            <label htmlFor="memory-preset-select" className="text-[12px] font-medium text-on-surface">
              Memory-Preset:
            </label>
            <select
              id="memory-preset-select"
              value={preset.name}
              onChange={(e) => void handleChangePreset(e.target.value as MemoryPresetName)}
              className="bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none cursor-pointer"
            >
              {(Object.keys(PRESET_LABELS) as MemoryPresetName[]).map((key) => (
                <option key={key} value={key}>
                  {PRESET_LABELS[key]}
                </option>
              ))}
            </select>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded-[5px] bg-surface border border-outline-variant text-on-surface-variant tabular-nums">
              History: {preset.keep_invalidated_history ? 'Bi-Temporal' : 'Soft-Delete'} · t½={preset.recency_half_life_hours}h
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleLoadBriefing()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer disabled:opacity-50"
            >
              <FileText className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
              <span>Live-Briefing</span>
            </button>

            <div className="inline-flex items-center gap-1">
              <label htmlFor="export-format-select" className="sr-only">
                Export-Format wählen
              </label>
              <select
                id="export-format-select"
                value={exportFormat}
                onChange={(e) => setExportFormat(e.target.value as OutputFormatMode)}
                className="bg-surface border border-outline-variant rounded-[5px] px-2 py-1 font-mono text-[11px] text-on-surface cursor-pointer"
              >
                <option value="auto">auto</option>
                <option value="markdown">markdown</option>
                <option value="yaml">yaml</option>
                <option value="json">json</option>
                <option value="toon">toon</option>
              </select>
              <button
                type="button"
                onClick={() => void handleFormattedExport()}
                disabled={loading}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer disabled:opacity-50"
              >
                <Sparkles className="w-3.5 h-3.5 text-primary" aria-hidden="true" />
                <span>Token-Export</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => void handleDownloadObsidian()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[5px] bg-primary text-on-primary text-[11px] font-medium hover:bg-on-primary-container cursor-pointer disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Obsidian .md</span>
            </button>
          </div>
        </div>

        {/* v5.0 Runtime Math & Encoder Summary */}
        <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-outline-variant/60 font-mono text-[10px] text-on-surface-variant">
          <span className="px-1.5 py-0.5 rounded-[4px] bg-surface border border-outline-variant">
            Semantik: {quantumStatus.semantic_backend}
          </span>
          <span className="px-1.5 py-0.5 rounded-[4px] bg-surface border border-outline-variant tabular-nums">
            Low-Rank: {quantumStatus.low_rank_enabled ? `Aktiv (${quantumStatus.low_rank_compression_ratio.toFixed(1)}x)` : 'Standard'}
          </span>
          <span className="px-1.5 py-0.5 rounded-[4px] bg-surface border border-outline-variant">
            Phasor: {quantumStatus.phasor_active ? `Aktiv (${quantumStatus.phasor_dim}d)` : 'Aus'}
          </span>
          <span className="px-1.5 py-0.5 rounded-[4px] bg-surface border border-outline-variant">
            QUBO-Replay: {quantumStatus.config.use_qubo_replay ? 'Aktiv' : 'Aus'}
          </span>
          <span className="px-1.5 py-0.5 rounded-[4px] bg-surface border border-outline-variant">
            MarginGuard: {quantumStatus.margin_guard.enabled ? (quantumStatus.margin_guard.ready ? 'Bereit' : 'Lernt') : 'Aus'}
          </span>
          <span className="px-1.5 py-0.5 rounded-[4px] bg-surface border border-outline-variant">
            Hash: {quantumStatus.config.hash_algorithm}
          </span>
        </div>

        {/* Status / Loading / Error Banners */}
        {loading && (
          <div
            role="status"
            className="flex items-center gap-2 text-[11px] font-mono text-primary bg-primary-container/50 border border-primary rounded-[5px] px-2.5 py-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
            <span>Synchronisiere kognitive Endpunkte...</span>
          </div>
        )}
        {errorMsg && (
          <div
            role="alert"
            className="flex items-center justify-between gap-2 text-[11px] font-mono bg-quarantined-container border border-quarantined text-on-quarantined-container rounded-[5px] px-2.5 py-1.5"
          >
            <span>Fehler: {errorMsg}</span>
            <button
              type="button"
              onClick={() => setErrorMsg(null)}
              className="underline cursor-pointer"
            >
              Schließen
            </button>
          </div>
        )}

        {/* Collapsible Output Preview (Briefing or Formatted Token Export) */}
        {briefingText && (
          <div className="bg-surface border border-outline-variant rounded-[6px] p-2.5 flex flex-col gap-1.5">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] text-primary font-semibold">
                Agenten-Briefing ({briefingText.length} Zeichen)
              </span>
              <button
                type="button"
                onClick={() => setBriefingText(null)}
                className="text-[11px] text-on-surface-variant hover:text-on-surface cursor-pointer"
              >
                Ausblenden
              </button>
            </div>
            <pre className="font-mono text-[11px] text-on-surface whitespace-pre-wrap leading-relaxed max-h-40 overflow-y-auto">
              {briefingText}
            </pre>
          </div>
        )}

        {formattedExport && (
          <div className="bg-surface border border-outline-variant rounded-[6px] p-2.5 flex flex-col gap-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-mono text-[11px]">
                <span className="text-primary font-semibold">
                  Format: {formattedExport.format.toUpperCase()}
                </span>
                <span className="text-on-surface-variant tabular-nums">
                  {formattedExport.tokens} Tokens (JSON: {formattedExport.json_baseline_tokens})
                </span>
                <span className="px-1.5 py-0.5 rounded-[4px] bg-verified-container border border-verified text-on-verified-container tabular-nums">
                  Ersparnis: {formattedExport.token_savings_vs_json_pct}%
                </span>
              </div>
              <button
                type="button"
                onClick={() => setFormattedExport(null)}
                className="text-[11px] text-on-surface-variant hover:text-on-surface cursor-pointer"
              >
                Ausblenden
              </button>
            </div>
            <pre className="font-mono text-[11px] text-on-surface whitespace-pre-wrap leading-relaxed max-h-40 overflow-y-auto">
              {formattedExport.content}
            </pre>
          </div>
        )}
      </section>

      {/* Navigation Tabs */}
      <div
        role="tablist"
        aria-label="Kognitive Module"
        className="flex flex-wrap items-center gap-1.5"
      >
        {[
          { id: 'timeline' as CognitiveTab, label: 'Timeline', icon: Clock, badge: timelineEvents.length },
          { id: 'reason' as CognitiveTab, label: 'Graph Reasoning', icon: GitBranch, badge: reasonResult.paths.length },
          { id: 'conflicts' as CognitiveTab, label: 'Konfliktlöser', icon: Scale, badge: conflicts.length },
          { id: 'hypotheses' as CognitiveTab, label: 'Schlaf-Hypothesen', icon: Sparkles, badge: hypotheses.length },
        ].map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[6px] text-[12px] font-medium cursor-pointer transition-colors ${
                active
                  ? 'bg-primary text-on-primary'
                  : 'bg-surface-container-low border border-outline-variant text-on-surface-variant hover:text-on-surface'
              }`}
            >
              <Icon className="w-3.5 h-3.5" aria-hidden="true" />
              <span>{tab.label}</span>
              <span
                className={`font-mono text-[10px] px-1.5 py-0.5 rounded-[4px] tabular-nums ${
                  active ? 'bg-on-primary/15 text-on-primary' : 'bg-surface text-on-surface-variant'
                }`}
              >
                {tab.badge}
              </span>
            </button>
          );
        })}
      </div>

      {/* 2. Timeline Tab */}
      {activeTab === 'timeline' && (
        <section
          aria-label="Episodische Timeline"
          className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3"
        >
          <div className="flex flex-wrap items-end gap-2.5">
            <div className="flex flex-col gap-1">
              <label htmlFor="tl-start-ts" className="text-[11px] text-on-surface-variant">
                Start-Timestamp (Unix)
              </label>
              <input
                id="tl-start-ts"
                type="number"
                value={startTsInput}
                onChange={(e) => setStartTsInput(Number(e.target.value) || 0)}
                className="w-36 bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1 font-mono text-[11px] text-on-surface"
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="tl-end-ts" className="text-[11px] text-on-surface-variant">
                Ende-Timestamp (Unix)
              </label>
              <input
                id="tl-end-ts"
                type="number"
                value={endTsInput}
                onChange={(e) => setEndTsInput(Number(e.target.value) || 0)}
                className="w-36 bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1 font-mono text-[11px] text-on-surface"
              />
            </div>
            <div className="flex flex-col gap-1 flex-1 min-w-[160px]">
              <label htmlFor="tl-location" className="text-[11px] text-on-surface-variant">
                Ort / Datacenter (optional)
              </label>
              <input
                id="tl-location"
                type="text"
                value={locationFilter}
                onChange={(e) => setLocationFilter(e.target.value)}
                placeholder="z.B. datacenter_b2"
                className="bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1 font-mono text-[11px] text-on-surface"
              />
            </div>
            <button
              type="button"
              onClick={() => void handleQueryTimeline()}
              className="px-3 py-1.5 rounded-[5px] bg-primary text-on-primary text-[11px] font-medium hover:bg-on-primary-container cursor-pointer"
            >
              Zeitfenster abrufen
            </button>
          </div>

          {timelineEvents.length === 0 ? (
            <p className="text-[12px] text-on-surface-variant py-6 text-center bg-surface rounded-[6px] border border-outline-variant">
              Keine aktiven Episoden im ausgewählten Zeitfenster gefunden.
            </p>
          ) : (
            <div className="flex flex-col gap-2">
              {timelineEvents.map((ev) => (
                <article
                  key={ev.episode_id}
                  className="bg-surface border border-outline-variant rounded-[6px] p-3 flex flex-col gap-1.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 font-mono text-[11px]">
                      <span className="text-primary font-semibold">{ev.episode_id}</span>
                      <span className="text-on-surface-variant tabular-nums">
                        {new Date(ev.event_timestamp * 1000).toISOString().replace('T', ' ').slice(0, 19)} UTC
                      </span>
                      {ev.location && (
                        <span className="px-1.5 py-0.5 rounded-[4px] bg-surface-container border border-outline-variant text-on-surface-variant">
                          @{ev.location}
                        </span>
                      )}
                    </div>
                    <span
                      className={`font-mono text-[10px] px-2 py-0.5 rounded-[4px] border ${
                        TRUST_BADGE_CLASS[ev.trust_bucket]
                      }`}
                    >
                      {ev.trust_bucket}
                    </span>
                  </div>
                  <p className="text-[12px] text-on-surface">{ev.summary ?? 'Keine Zusammenfassung'}</p>
                  {ev.triples.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {ev.triples.map((t, i) => (
                        <span
                          key={i}
                          className="font-mono text-[10px] px-1.5 py-0.5 rounded-[4px] bg-surface-container-low border border-outline-variant text-on-surface-variant"
                        >
                          {t.subject} · {t.predicate} → {t.object}
                        </span>
                      ))}
                    </div>
                  )}
                  <div className="font-mono text-[10px] text-on-surface-variant">
                    Sequenzkette: {ev.sequence_chain.join(' → ')}
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      )}

      {/* 3. Graph Reasoning Tab */}
      {activeTab === 'reason' && (
        <section
          aria-label="Multi-Hop Graph Reasoning"
          className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3"
        >
          <div className="flex flex-wrap items-end gap-2.5">
            <div className="flex flex-col gap-1 flex-1 min-w-[200px]">
              <label htmlFor="reason-query-input" className="text-[11px] text-on-surface-variant">
                Anfrage / Startkonzept
              </label>
              <input
                id="reason-query-input"
                type="text"
                value={reasonQuery}
                onChange={(e) => setReasonQuery(e.target.value)}
                placeholder="z.B. Firmware-Update"
                className="bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1 text-[12px] text-on-surface"
              />
            </div>
            <div className="flex flex-col gap-1 min-w-[160px]">
              <label htmlFor="reason-symbols-input" className="text-[11px] text-on-surface-variant">
                Symbole (Komma-getrennt)
              </label>
              <input
                id="reason-symbols-input"
                type="text"
                value={reasonSymbols}
                onChange={(e) => setReasonSymbols(e.target.value)}
                placeholder="service:gateway, port:8443"
                className="bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1 font-mono text-[11px] text-on-surface"
              />
            </div>
            <div className="flex flex-col gap-1 w-24">
              <label htmlFor="reason-hops-select" className="text-[11px] text-on-surface-variant">
                max_hops
              </label>
              <select
                id="reason-hops-select"
                value={maxHops}
                onChange={(e) => setMaxHops(Number(e.target.value))}
                className="bg-surface border border-outline-variant rounded-[5px] px-2 py-1 font-mono text-[11px] text-on-surface cursor-pointer"
              >
                {[1, 2, 3, 4, 5].map((h) => (
                  <option key={h} value={h}>
                    {h} Hops
                  </option>
                ))}
              </select>
            </div>
            <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface cursor-pointer select-none">
              <input
                type="checkbox"
                checked={useQuantumWalk}
                onChange={(e) => setUseQuantumWalk(e.target.checked)}
                className="accent-primary cursor-pointer"
              />
              <span className="font-mono">Quantum Walk</span>
            </label>
            <button
              type="button"
              onClick={() => void handleMultiHopReason()}
              className="px-3 py-1.5 rounded-[5px] bg-primary text-on-primary text-[11px] font-medium hover:bg-on-primary-container cursor-pointer"
            >
              Pfade berechnen
            </button>
          </div>

          {useQuantumWalk && (reasonResult.quantum_walk_discoveries?.length ?? 0) > 0 && (
            <div className="bg-surface border border-outline-variant rounded-[6px] p-2.5 flex flex-col gap-1.5">
              <span className="font-mono text-[11px] font-semibold text-primary">
                Quantum-Walk-Interferenz (Hubs &amp; verdeckte Nachbarn, quarantaenisierte Knoten gesperrt)
              </span>
              <div className="flex flex-wrap gap-1.5">
                {reasonResult.quantum_walk_discoveries?.map((hit) => (
                  <span
                    key={hit.node_id}
                    className="font-mono text-[10px] px-2 py-0.5 rounded-[4px] bg-primary-container/60 border border-primary/40 text-on-surface tabular-nums"
                  >
                    {hit.label} · p={(hit.probability * 100).toFixed(1)}%
                  </span>
                ))}
              </div>
            </div>
          )}

          {reasonResult.paths.length === 0 ? (
            <p className="text-[12px] text-on-surface-variant py-6 text-center bg-surface rounded-[6px] border border-outline-variant">
              Keine Kausalpfade für diese Anfrage gefunden.
            </p>
          ) : (
            <div className="flex flex-col gap-2">
              {reasonResult.paths.map((p, idx) => (
                <article
                  key={`${idx}_${p.readable_chain}`}
                  className="bg-surface border border-outline-variant rounded-[6px] p-3 flex flex-col gap-1.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                      {p.hops} Hop{p.hops > 1 ? 's' : ''} · Path-Score: {p.path_score.toFixed(3)}
                    </span>
                    <div className="flex items-center gap-1.5">
                      {p.min_trust_bucket === 'UNVERIFIED_CHAT' && (
                        <span className="inline-flex items-center gap-1 font-mono text-[10px] px-2 py-0.5 rounded-[4px] bg-probable-container border border-probable text-on-probable-container">
                          <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                          <span>Warnung: schwächste Kante UNVERIFIED_CHAT</span>
                        </span>
                      )}
                      <span
                        className={`font-mono text-[10px] px-2 py-0.5 rounded-[4px] border ${
                          TRUST_BADGE_CLASS[p.min_trust_bucket]
                        }`}
                      >
                        min_trust: {p.min_trust_bucket}
                      </span>
                    </div>
                  </div>
                  <p className="font-mono text-[12px] text-primary break-words">
                    {p.readable_chain}
                  </p>
                </article>
              ))}
            </div>
          )}
        </section>
      )}

      {/* 4. Conflict Resolver Tab */}
      {activeTab === 'conflicts' && (
        <section
          aria-label="Human-in-the-Loop Konfliktauflösung"
          className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <label htmlFor="conflict-actor-input" className="text-[11px] text-on-surface-variant">
                Freigabe-Agent:
              </label>
              <input
                id="conflict-actor-input"
                type="text"
                value={actorAgentId}
                onChange={(e) => setActorAgentId(e.target.value)}
                className="w-40 bg-surface border border-outline-variant rounded-[5px] px-2 py-1 font-mono text-[11px] text-on-surface"
              />
            </div>
            <button
              type="button"
              onClick={() => void loadPresetAndQueues()}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
            >
              <RefreshCw className="w-3 h-3 text-primary" aria-hidden="true" />
              <span>Konflikte aktualisieren</span>
            </button>
          </div>

          {conflicts.length === 0 ? (
            <p className="text-[12px] text-verified py-6 text-center bg-surface rounded-[6px] border border-outline-variant">
              Keine offenen Widersprüche vorhanden. Alle Speicherpfade sind konsistent.
            </p>
          ) : (
            <div className="flex flex-col gap-3">
              {conflicts.map((c) => (
                <article
                  key={c.conflict_id}
                  className="bg-surface border border-outline-variant rounded-[8px] p-3 flex flex-col gap-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-semibold text-probable">
                      {c.conflict_id} · {c.conflict_reason}
                    </span>
                    <span className="font-mono text-[10px] px-2 py-0.5 rounded-[4px] bg-probable-container border border-probable text-on-probable-container">
                      {c.resolution_state}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {/* Bestehende Spur */}
                    <div className="bg-surface-container-low border border-outline-variant rounded-[6px] p-2.5 flex flex-col gap-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold text-on-surface">
                          Bestehende Spur ({c.existing_target?.target_id ?? 'unbekannt'})
                        </span>
                        {c.existing_target && (
                          <span
                            className={`font-mono text-[10px] px-1.5 py-0.5 rounded-[4px] border ${
                              TRUST_BADGE_CLASS[c.existing_target.trust_bucket]
                            }`}
                          >
                            {c.existing_target.trust_bucket}
                          </span>
                        )}
                      </div>
                      <p className="text-[11px] text-on-surface-variant">
                        {c.existing_target?.summary ?? 'Keine Beschreibung'}
                      </p>
                      <div className="flex flex-wrap gap-1">
                        {(c.existing_target?.triples ?? []).map((t, i) => (
                          <span
                            key={i}
                            className="font-mono text-[10px] px-1.5 py-0.5 rounded-[4px] bg-verified-container border border-verified text-on-verified-container"
                          >
                            {t.subject}.{t.predicate} = {t.object}
                          </span>
                        ))}
                      </div>
                    </div>

                    {/* Challenger */}
                    <div className="bg-surface-container-low border border-outline-variant rounded-[6px] p-2.5 flex flex-col gap-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold text-on-surface">
                          Challenger ({c.new_episode?.target_id ?? 'unbekannt'})
                        </span>
                        {c.new_episode && (
                          <span
                            className={`font-mono text-[10px] px-1.5 py-0.5 rounded-[4px] border ${
                              TRUST_BADGE_CLASS[c.new_episode.trust_bucket]
                            }`}
                          >
                            {c.new_episode.trust_bucket}
                          </span>
                        )}
                      </div>
                      <p className="text-[11px] text-on-surface-variant">
                        {c.new_episode?.summary ?? 'Keine Beschreibung'}
                      </p>
                      <div className="flex flex-wrap gap-1">
                        {(c.new_episode?.triples ?? []).map((t, i) => (
                          <span
                            key={i}
                            className="font-mono text-[10px] px-1.5 py-0.5 rounded-[4px] bg-quarantined-container border border-quarantined text-on-quarantined-container"
                          >
                            {t.subject}.{t.predicate} = {t.object}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <button
                      type="button"
                      onClick={() =>
                        void handleResolveConflict(c.conflict_id, 'keep_existing_quarantine_new')
                      }
                      className="px-2.5 py-1 rounded-[5px] bg-surface-container-high border border-outline text-[11px] text-on-surface hover:border-primary cursor-pointer"
                    >
                      Bestehende behalten
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void handleResolveConflict(c.conflict_id, 'accept_new_reconsolidate')
                      }
                      className="px-2.5 py-1 rounded-[5px] bg-primary text-on-primary text-[11px] font-medium hover:bg-on-primary-container cursor-pointer"
                    >
                      Neu rekonsolidieren
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void handleResolveConflict(c.conflict_id, 'keep_both_separate')
                      }
                      className="px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface-variant hover:text-on-surface cursor-pointer"
                    >
                      Beide getrennt behalten
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      )}

      {/* 5. Sleep Hypotheses Tab */}
      {activeTab === 'hypotheses' && (
        <section
          aria-label="REM-Schlaf-Hypothesen zur Freigabe"
          className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[12px] text-on-surface-variant">
              Phase-3 REM-Hypothesen benötigen mindestens 3 unabhängige Stütz-Episoden und eine explizite Freigabe.
            </span>
            <button
              type="button"
              onClick={() => void loadPresetAndQueues()}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] text-on-surface hover:border-primary cursor-pointer"
            >
              <RefreshCw className="w-3 h-3 text-primary" aria-hidden="true" />
              <span>Warteschlange laden</span>
            </button>
          </div>

          {hypotheses.length === 0 ? (
            <p className="text-[12px] text-on-surface-variant py-6 text-center bg-surface rounded-[6px] border border-outline-variant">
              Keine offenen Schlaf-Hypothesen in der Prüfliste.
            </p>
          ) : (
            <div className="flex flex-col gap-2.5">
              {hypotheses.map((h) => (
                <article
                  key={h.triple_id}
                  className="bg-surface border border-outline-variant rounded-[6px] p-3 flex flex-col gap-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="font-mono text-[12px] text-on-surface">
                      <span className="text-primary font-semibold">{h.subject}</span>{' '}
                      <span className="text-on-surface-variant">[{h.predicate}]</span>{' '}
                      <span className="text-verified font-semibold">{h.obj}</span>
                    </p>
                    <span className="font-mono text-[10px] px-2 py-0.5 rounded-[4px] bg-probable-container border border-probable text-on-probable-container tabular-nums">
                      Trust {h.trust_tier.toFixed(2)} · {h.status}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-on-surface-variant">
                    <span>Provenienz: {h.provenance}</span>
                    <span>Belege ({h.tags.length}): {h.tags.join(', ')}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleReviewHypothesis(h.triple_id, true)}
                      aria-label={`Hypothese ${h.subject} freigeben`}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-verified-container border border-verified text-on-verified-container text-[11px] font-medium cursor-pointer"
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Freigeben</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleReviewHypothesis(h.triple_id, false)}
                      aria-label={`Hypothese ${h.subject} ablehnen`}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-quarantined-container border border-quarantined text-on-quarantined-container text-[11px] font-medium cursor-pointer"
                    >
                      <XCircle className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Ablehnen</span>
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
