import { useCallback, useEffect, useRef, useState } from 'react';
import {
  cascadeUnlearnTag,
  createInitialObservatoryState,
  executeSafePruning,
  reconsolidateEpisode,
  rememberTextEpisode,
  runSleepReplay,
  toggleAchMode,
  type HardGuards,
  type NavView,
  type SynapseObservatoryState,
} from './engine/synapseEngine';
import {
  getBackendJson,
  postBackendJson,
  probeBackendHealth,
  type BackendConnectionStatus,
} from './engine/apiClient';
import { ObservatoryShell } from './components/ObservatoryShell';
import { CognitiveOverview } from './components/CognitiveOverview';
import { RetrievalAudit } from './components/RetrievalAudit';
import { ConsolidationPruning } from './components/ConsolidationPruning';
import { ConnectedAgents } from './components/ConnectedAgents';
import { TraceSimulator } from './components/TraceSimulator';

export default function App() {
  const [activeView, setActiveView] = useState<NavView>('overview');
  const [state, setState] = useState<SynapseObservatoryState>(() => createInitialObservatoryState());
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const [backend, setBackend] = useState<BackendConnectionStatus>({
    mode: 'local',
    apiBase: 'http://127.0.0.1:8000',
    latencyMs: null,
  });

  const showToast = useCallback((msg: string) => {
    setToastMessage(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setToastMessage(null);
    }, 3000);
  }, []);

  const syncFromBackend = useCallback(async (apiBase: string) => {
    try {
      const health = await probeBackendHealth(apiBase);
      const liveState = await getBackendJson<{
        hms_trace_count?: number;
        ca3_pair_refcount_size?: number;
        nsm_node_count?: number;
        bgpm_policy_count?: number;
        wm_slot_count?: number;
        conflict_trace_count?: number;
      }>(apiBase, '/api/state');

      setBackend({
        mode: 'connected',
        apiBase,
        latencyMs: health.latencyMs,
      });

      setState((prev) => ({
        ...prev,
        hmsTraceCount: liveState.hms_trace_count ?? prev.hmsTraceCount,
        ca3PairRefcountSize: liveState.ca3_pair_refcount_size ?? prev.ca3PairRefcountSize,
        nsmNodeCount: liveState.nsm_node_count ?? prev.nsmNodeCount,
        bgpmPolicyCount: liveState.bgpm_policy_count ?? prev.bgpmPolicyCount,
        wmSlotsUsed: liveState.wm_slot_count ?? prev.wmSlotsUsed,
        conflictCount: liveState.conflict_trace_count ?? prev.conflictCount,
      }));
    } catch (err) {
      setBackend({
        mode: 'error',
        apiBase,
        latencyMs: null,
        errorMessage: err instanceof Error ? err.message : 'Connection failed',
      });
    }
  }, []);

  useEffect(() => {
    if (backend.mode !== 'connected') return;
    const timer = window.setInterval(() => {
      syncFromBackend(backend.apiBase);
    }, 4000);
    return () => window.clearInterval(timer);
  }, [backend.mode, backend.apiBase, syncFromBackend]);

  function handleConnectBackend(url: string) {
    const cleanUrl = url.trim() || 'http://127.0.0.1:8000';
    syncFromBackend(cleanUrl).then(() => {
      showToast(`Backend probe completed (${cleanUrl})`);
    });
  }

  function handleDisconnectBackend() {
    setBackend((prev) => ({ ...prev, mode: 'local', latencyMs: null }));
    showToast('Switched to local browser engine');
  }

  function handleToggleAchMode() {
    setState((prev) => toggleAchMode(prev));
  }

  async function handleRunSleepReplay() {
    if (backend.mode === 'connected') {
      try {
        const res = await postBackendJson<{ consolidated_count?: number }>(
          backend.apiBase,
          '/api/sleep',
          { replay_steps: 8 }
        );
        await syncFromBackend(backend.apiBase);
        showToast(`Sleep replay complete · consolidated ${res.consolidated_count ?? 0}`);
        return;
      } catch {
        // fall through to local engine
      }
    }
    setState((prev) => {
      const res = runSleepReplay(prev);
      showToast(`Sleep replay complete · consolidated ${res.consolidatedCount} trace(s)`);
      return res.nextState;
    });
  }

  function handleExecutePruning() {
    setState((prev) => {
      const res = executeSafePruning(prev);
      showToast(`Safe pruning complete · ${res.prunedCount} stale items pruned`);
      return res.nextState;
    });
  }

  function handleToggleGuard(guardKey: keyof HardGuards) {
    setState((prev) => ({
      ...prev,
      guards: {
        ...prev.guards,
        [guardKey]: !prev.guards[guardKey],
      },
    }));
  }

  async function handleCascadePurge(rawTag: string) {
    const cleanTag = rawTag.replace(/^retention_tag:\s*/i, '').trim() || 'pii_user42';
    if (backend.mode === 'connected') {
      try {
        await postBackendJson(backend.apiBase, '/api/forget', { tag: cleanTag });
        await syncFromBackend(backend.apiBase);
      } catch {
        // keep local state synchronized too
      }
    }
    setState((prev) => {
      const res = cascadeUnlearnTag(prev, cleanTag);
      showToast(`Purged ${res.purgedCount} trace(s) for ${cleanTag}`);
      return res.nextState;
    });
  }

  function handleReconsolidate(params: {
    traceId: string;
    subject: string;
    predicate: string;
    object: string;
    trustedInternal: boolean;
  }) {
    if (backend.mode === 'connected' && params.trustedInternal) {
      postBackendJson(backend.apiBase, '/api/reconsolidate', {
        trace_id: params.traceId,
        new_facts: [{ subject: params.subject, predicate: params.predicate, object: params.object }],
        trusted_internal: params.trustedInternal,
      }).catch(() => {});
    }

    let result: { accepted: boolean; reason?: string } = { accepted: false, reason: 'Failed' };
    setState((prev) => {
      const out = reconsolidateEpisode(prev, params);
      result = { accepted: out.accepted, reason: out.reason };
      if (out.accepted) {
        showToast(`Reconsolidated ${params.traceId}`);
      } else {
        showToast(out.reason ?? 'Reconsolidation blocked');
      }
      return out.nextState;
    });
    return result;
  }

  function handleEncodeFreeText(params: {
    text: string;
    sourceOrigin: string;
    sourceTrustTier: number;
    trustedInternal: boolean;
  }) {
    if (backend.mode === 'connected') {
      postBackendJson(backend.apiBase, '/api/remember_text', {
        text: params.text,
        tags: [params.sourceOrigin],
        trusted_internal: params.trustedInternal,
      }).catch(() => {});
    }

    let traceId: string | null = null;
    let tripleCount = 0;
    setState((prev) => {
      const res = rememberTextEpisode(prev, params);
      traceId = res.createdEpisode?.traceId ?? null;
      tripleCount = res.triples.length;
      if (traceId) {
        showToast(`Encoded ${traceId} (${tripleCount} triples)`);
      } else {
        showToast('No valid triples extracted');
      }
      return res.nextState;
    });
    return { traceId, tripleCount };
  }

  function handleUpdateAgentTrust(agentId: string, trust: number) {
    setState((prev) => ({
      ...prev,
      agents: prev.agents.map((a) => (a.id === agentId ? { ...a, sourceTrustTier: trust } : a)),
    }));
  }

  function handleToggleAgentQuarantine(agentId: string) {
    setState((prev) => {
      const target = prev.agents.find((a) => a.id === agentId);
      const nextQuarantined = target ? !target.quarantined : true;
      showToast(`${target?.name ?? agentId} ${nextQuarantined ? 'quarantined' : 'restored'}`);
      return {
        ...prev,
        agents: prev.agents.map((a) =>
          a.id === agentId
            ? {
                ...a,
                quarantined: !a.quarantined,
                permissions: !a.quarantined ? 'READ ONLY' : 'READ + WRITE',
              }
            : a
        ),
      };
    });
  }

  function handleAddClient(name: string, modelLabel: string, trust: number) {
    const id = `agent_${Date.now()}`;
    setState((prev) => ({
      ...prev,
      agents: [
        ...prev.agents,
        {
          id,
          name,
          modelLabel,
          iconKey: 'bot',
          sourceTrustTier: trust,
          permissions: trust >= 0.5 ? 'READ + WRITE' : 'READ ONLY',
          wmQuotaUsed: 0,
          wmQuotaMax: 16,
          quarantined: trust < 0.5,
          online: true,
        },
      ],
    }));
    showToast(`Registered MCP client: ${name}`);
  }

  return (
    <ObservatoryShell
      activeView={activeView}
      onSelectView={setActiveView}
      state={state}
      backend={backend}
      onConnectBackend={handleConnectBackend}
      onDisconnectBackend={handleDisconnectBackend}
      onToggleAchMode={handleToggleAchMode}
      onRunSleepReplay={handleRunSleepReplay}
      onExecutePruning={handleExecutePruning}
      toastMessage={toastMessage}
    >
      {activeView === 'overview' && <CognitiveOverview state={state} />}
      {activeView === 'retrieval' && (
        <RetrievalAudit
          state={state}
          onReconsolidate={handleReconsolidate}
          onNotify={showToast}
        />
      )}
      {activeView === 'consolidation' && (
        <ConsolidationPruning
          state={state}
          onToggleGuard={handleToggleGuard}
          onCascadePurge={handleCascadePurge}
        />
      )}
      {activeView === 'agents' && (
        <ConnectedAgents
          state={state}
          onUpdateAgentTrust={handleUpdateAgentTrust}
          onToggleAgentQuarantine={handleToggleAgentQuarantine}
          onAddClient={handleAddClient}
          onNotify={showToast}
        />
      )}
      {activeView === 'simulator' && (
        <TraceSimulator
          state={state}
          onEncodeFreeText={handleEncodeFreeText}
          onNotify={showToast}
        />
      )}
    </ObservatoryShell>
  );
}
