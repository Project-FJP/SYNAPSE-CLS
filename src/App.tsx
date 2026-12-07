import { useCallback, useEffect, useRef, useState } from 'react';
import {
  cascadeUnlearnTag,
  createInitialObservatoryState,
  executeSafePruning,
  reconsolidateEpisode,
  rememberTextEpisode,
  runSleepReplay,
  toggleAchMode,
  type ConnectedAgent,
  type EpisodicRecord,
  type HardGuards,
  type NavView,
  type ProceduralPolicy,
  type SynapseObservatoryState,
  type VerificationStatus,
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
      const [liveState, recentRes, agentsRes] = await Promise.all([
        getBackendJson<{
          semantic_backend?: string;
          hms_trace_count?: number;
          ca3_pair_refcount_size?: number;
          nsm_node_count?: number;
          nsm_edge_count?: number;
          bgpm_policy_count?: number;
          wm_slot_count?: number;
          conflict_trace_count?: number;
        }>(apiBase, '/api/state'),
        getBackendJson<{
          episodes?: {
            trace_id: string;
            created_at_ms: number;
            source_origin: string;
            verification_status: VerificationStatus;
            source_trust_tier: number;
            summary: string;
            triples: { subject: string; predicate: string; object: string; source_trace_id?: string }[];
            tags: string[];
            salience: number;
            consolidated: boolean;
            conflict_links?: string[];
          }[];
        }>(apiBase, '/api/episodes/recent?limit=20').catch(() => ({ episodes: undefined })),
        getBackendJson<{
          agents?: {
            id: string;
            name: string;
            model_label: string;
            icon_key?: 'bot' | 'brain' | 'sparkles' | 'terminal';
            source_trust_tier: number;
            permissions: 'READ + WRITE' | 'READ ONLY';
            wm_quota_used: number;
            wm_quota_max: number;
            quarantined: boolean;
            online: boolean;
          }[];
        }>(apiBase, '/api/agents').catch(() => ({ agents: undefined })),
      ]);

      setBackend({
        mode: 'connected',
        apiBase,
        latencyMs: health.latencyMs,
        semanticBackend: liveState.semantic_backend ?? health.semanticBackend,
      });

      setState((prev) => {
        const mappedEpisodes: EpisodicRecord[] | undefined =
          recentRes.episodes && recentRes.episodes.length > 0
            ? recentRes.episodes.map((ep) => {
                const tripleSummary = ep.triples
                  .map((t) => `${t.subject} ${t.predicate} ${t.object}`)
                  .join(' · ');
                return {
                  traceId: ep.trace_id,
                  timestamp: new Date(ep.created_at_ms || Date.now()).toISOString().slice(11, 19),
                  createdAtMs: ep.created_at_ms || Date.now(),
                  sourceOrigin: ep.source_origin,
                  placeAnchorId: `trace:${ep.trace_id}`,
                  verificationStatus: ep.verification_status,
                  sourceTrustTier: ep.source_trust_tier,
                  summary: ep.summary || tripleSummary || `Trace ${ep.trace_id}`,
                  triples: ep.triples.map((t) => ({
                    subject: t.subject,
                    predicate: t.predicate,
                    object: t.object,
                    sourceTraceId: t.source_trace_id ?? ep.trace_id,
                  })),
                  tags: ep.tags ?? [],
                  salience: ep.salience ?? 0.5,
                  consolidated: Boolean(ep.consolidated),
                  sha256: `live:${ep.trace_id}`,
                  conflictWith: ep.conflict_links?.[0],
                };
              })
            : undefined;

        const mappedAgents: ConnectedAgent[] | undefined =
          agentsRes.agents && agentsRes.agents.length > 0
            ? agentsRes.agents.map((ag) => ({
                id: ag.id,
                name: ag.name,
                modelLabel: ag.model_label,
                iconKey: ag.icon_key ?? 'bot',
                sourceTrustTier: ag.source_trust_tier,
                permissions: ag.permissions,
                wmQuotaUsed: ag.wm_quota_used,
                wmQuotaMax: ag.wm_quota_max,
                quarantined: ag.quarantined,
                online: ag.online,
              }))
            : undefined;

        return {
          ...prev,
          hmsTraceCount: liveState.hms_trace_count ?? prev.hmsTraceCount,
          ca3PairRefcountSize: liveState.ca3_pair_refcount_size ?? prev.ca3PairRefcountSize,
          nsmNodeCount: liveState.nsm_node_count ?? prev.nsmNodeCount,
          nsmEdgeCount: liveState.nsm_edge_count ?? prev.nsmEdgeCount,
          bgpmPolicyCount: liveState.bgpm_policy_count ?? prev.bgpmPolicyCount,
          wmSlotsUsed: liveState.wm_slot_count ?? prev.wmSlotsUsed,
          conflictCount: liveState.conflict_trace_count ?? prev.conflictCount,
          episodes: mappedEpisodes ?? prev.episodes,
          agents: mappedAgents ?? prev.agents,
        };
      });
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

  async function handleExecutePruning() {
    if (backend.mode === 'connected') {
      try {
        const res = await postBackendJson<{ pruned_trace_ids?: string[] }>(
          backend.apiBase,
          '/api/prune',
          {}
        );
        await syncFromBackend(backend.apiBase);
        const count = res.pruned_trace_ids?.length ?? 0;
        showToast(`Live pruning complete · ${count} trace(s) pruned`);
        return;
      } catch {
        // fall through to local engine
      }
    }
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
      })
        .then(() => syncFromBackend(backend.apiBase))
        .catch(() => {});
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
      })
        .then(() => syncFromBackend(backend.apiBase))
        .catch(() => {});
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

  const handleRecallText =
    backend.mode === 'connected'
      ? async (query: string) => {
          try {
            const res = await postBackendJson<{
              matched_trace_id: string | null;
              confidence: string;
              semantic_triples: { subject: string; predicate: string; object: string; source_trace_id?: string }[];
              llm_context: string;
              ca3_score: number;
              reconstructed_gap_ratio: number;
              matched_text: string;
              semantic_backend?: string;
            }>(backend.apiBase, '/api/recall_text', { text: query, top_k: 5 });

            const tripleText = (res.semantic_triples ?? [])
              .map((t) => `${t.subject} ${t.predicate} ${t.object}`)
              .join(' · ');
            const matchedEp = res.matched_trace_id
              ? state.episodes.find((ep) => ep.traceId === res.matched_trace_id)
              : undefined;

            return {
              matchedTraceId: res.matched_trace_id,
              confidence: Number((res.ca3_score || 0.72).toFixed(2)),
              verified: res.confidence === 'VERIFIED' || res.confidence === 'PROBABLE',
              gapRatioPct: Math.max(0, Math.min(100, Math.round((res.reconstructed_gap_ratio ?? 0.1) * 100))),
              summary:
                res.matched_text ||
                tripleText ||
                res.llm_context ||
                'No matching episodic trace found in live CA3 store.',
              sourceOrigin: matchedEp?.sourceOrigin ?? (res.matched_trace_id ? 'TRUSTED_INTERNAL' : 'semantic_prior'),
              trustTier: matchedEp?.sourceTrustTier ?? (res.confidence === 'VERIFIED' ? 0.94 : 0.65),
              sequenceEpoch: res.matched_trace_id ? `trace:${res.matched_trace_id}` : 'semantic_prior',
              semanticBackend: res.semantic_backend,
            };
          } catch {
            return null;
          }
        }
      : undefined;

  const handleQueryPolicy =
    backend.mode === 'connected'
      ? async (tokens: string[]): Promise<ProceduralPolicy | null> => {
          try {
            const res = await postBackendJson<{
              status: string;
              policy: {
                policy_id: string;
                expected_reward: number;
                action_sequence: string[];
                trigger_tags: string[];
              } | null;
            }>(backend.apiBase, '/api/policy/select', {
              context_cues: [],
              tags: tokens,
              goal: '',
            });
            if (!res.policy) return null;
            return {
              policyId: res.policy.policy_id,
              qValueEstimate: res.policy.expected_reward,
              actionSequence: res.policy.action_sequence,
              triggerTags: res.policy.trigger_tags,
            };
          } catch {
            return null;
          }
        }
      : undefined;

  function handleUpdateAgentTrust(agentId: string, trust: number) {
    setState((prev) => ({
      ...prev,
      agents: prev.agents.map((a) => (a.id === agentId ? { ...a, sourceTrustTier: trust } : a)),
    }));
    if (backend.mode === 'connected') {
      postBackendJson(backend.apiBase, '/api/agents', {
        agent_id: agentId,
        source_trust_tier: trust,
      }).catch(() => {});
    }
  }

  function handleToggleAgentQuarantine(agentId: string) {
    let nextQuarantined = true;
    setState((prev) => {
      const target = prev.agents.find((a) => a.id === agentId);
      nextQuarantined = target ? !target.quarantined : true;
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
    if (backend.mode === 'connected') {
      postBackendJson(backend.apiBase, '/api/agents', {
        agent_id: agentId,
        quarantined: nextQuarantined,
      }).catch(() => {});
    }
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
    if (backend.mode === 'connected') {
      postBackendJson(backend.apiBase, '/api/agents', {
        agent_id: id,
        name,
        model_label: modelLabel,
        source_trust_tier: trust,
        quarantined: trust < 0.5,
      }).catch(() => {});
    }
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
          onRecallText={handleRecallText}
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
          onQueryPolicy={handleQueryPolicy}
          onNotify={showToast}
        />
      )}
    </ObservatoryShell>
  );
}
