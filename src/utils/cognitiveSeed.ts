import type { SynapseObservatoryState } from '../engine/synapseEngine';
import type {
  FormattedMemoryExport,
  MemoryPresetConfig,
  MemoryPresetName,
  MultiHopReasoningResult,
  OpenConflictDetail,
  OutputFormatMode,
  QuantumStatusPayload,
  QuantumWalkHit,
  ReasoningPathRecord,
  SemanticTripleRecord,
  TemporalEventRecord,
  TemporalSemanticTripleRecord,
  TrustBucketName,
} from '../types/synapse';

export const DEFAULT_LOCAL_QUANTUM_STATUS: QuantumStatusPayload = {
  semantic_backend: 'char_ngram_fallback',
  low_rank_enabled: false,
  low_rank_compression_ratio: 1.0,
  embedding_cache_size: 0,
  phasor_active: false,
  phasor_dim: 512,
  margin_guard: {
    enabled: false,
    ready: false,
    pos_updates: 0,
    neg_updates: 0,
  },
  config: {
    semantic_backend: 'ngram',
    use_low_rank_projection: false,
    use_phasor_binding: false,
    use_qubo_replay: false,
    use_quantum_walk_reasoning: false,
    use_sdr_margin_guard: false,
    hash_algorithm: 'sha256',
  },
};

export const PRESET_CONFIGS: Record<MemoryPresetName, MemoryPresetConfig> = {
  synapse_cls: {
    name: 'synapse_cls',
    auto_supersede_functional: true,
    keep_invalidated_history: true,
    recency_half_life_hours: 168,
    enable_sleep_llm: false,
    sleep_idle_seconds: 300,
    soft_delete_grace_hours: 24,
    output_format: 'auto',
  },
  mem0_add_update: {
    name: 'mem0_add_update',
    auto_supersede_functional: true,
    keep_invalidated_history: false,
    recency_half_life_hours: 72,
    enable_sleep_llm: false,
    sleep_idle_seconds: 300,
    soft_delete_grace_hours: 24,
    output_format: 'auto',
  },
  graphiti_bitemporal: {
    name: 'graphiti_bitemporal',
    auto_supersede_functional: true,
    keep_invalidated_history: true,
    recency_half_life_hours: 720,
    enable_sleep_llm: false,
    sleep_idle_seconds: 300,
    soft_delete_grace_hours: 72,
    output_format: 'auto',
  },
  letta_sleep: {
    name: 'letta_sleep',
    auto_supersede_functional: true,
    keep_invalidated_history: true,
    recency_half_life_hours: 168,
    enable_sleep_llm: true,
    sleep_idle_seconds: 60,
    soft_delete_grace_hours: 24,
    output_format: 'markdown',
  },
};

const TRUST_RANK: Record<TrustBucketName, number> = {
  UNVERIFIED_CHAT: 1,
  VERIFIED_AGENT: 2,
  SYSTEM_UI: 3,
  TRUSTED_INTERNAL: 4,
};

export function weakestTrustBucket(a: TrustBucketName, b: TrustBucketName): TrustBucketName {
  return TRUST_RANK[a] <= TRUST_RANK[b] ? a : b;
}

export function mapTierToTrustBucket(tier: number, sourceOrigin?: string): TrustBucketName {
  if (sourceOrigin?.includes('sensor') || tier >= 0.9) return 'TRUSTED_INTERNAL';
  if (tier >= 0.8) return 'SYSTEM_UI';
  if (tier >= 0.6) return 'VERIFIED_AGENT';
  return 'UNVERIFIED_CHAT';
}

export function countTokensApprox(text: string): number {
  if (!text) return 0;
  return Math.max(1, Math.ceil(text.length / 3.6));
}

export function formatTriplesLocally(
  triples: SemanticTripleRecord[],
  mode: OutputFormatMode = 'auto'
): FormattedMemoryExport {
  const jsonContent = JSON.stringify({ triples }, null, 2);
  const mdContent =
    triples.length === 0
      ? '_Keine Fakten._'
      : triples
          .map(
            (t) =>
              `- **${t.subject}** \`${t.predicate}\` ${t.object} (active, ${t.confidence.toFixed(2)})`
          )
          .join('\n');
  const yamlContent =
    triples.length === 0
      ? 'triples: []'
      : [
          'triples:',
          ...triples.flatMap((t) => [
            `  - s: ${t.subject}`,
            `    p: ${t.predicate}`,
            `    o: ${t.object}`,
            `    tr: ${t.confidence.toFixed(2)}`,
          ]),
        ].join('\n');
  const toonContent =
    triples.length === 0
      ? 'triples[0]{subject,predicate,object,trust}:'
      : [
          `triples[${triples.length}]{subject,predicate,object,trust}:`,
          ...triples.map(
            (t) => `  ${t.subject},${t.predicate},${t.object},${t.confidence.toFixed(2)}`
          ),
        ].join('\n');

  const candidates = {
    json: jsonContent,
    markdown: mdContent,
    yaml: yamlContent,
    toon: toonContent,
  };

  const baselineTokens = Math.max(1, countTokensApprox(jsonContent));
  let chosen: 'markdown' | 'yaml' | 'json' | 'toon';
  if (mode !== 'auto') {
    chosen = mode;
  } else if (triples.length >= 5) {
    chosen = (['toon', 'markdown', 'yaml', 'json'] as const).reduce((best, fmt) =>
      countTokensApprox(candidates[fmt]) < countTokensApprox(candidates[best]) ? fmt : best
    );
  } else {
    chosen = (['markdown', 'yaml', 'json'] as const).reduce((best, fmt) =>
      countTokensApprox(candidates[fmt]) < countTokensApprox(candidates[best]) ? fmt : best
    );
  }

  const content = candidates[chosen];
  const tokens = countTokensApprox(content);
  const savings = Number((((baselineTokens - tokens) / baselineTokens) * 100).toFixed(2));
  return {
    format: chosen,
    tokens,
    json_baseline_tokens: baselineTokens,
    token_savings_vs_json_pct: savings,
    content,
  };
}

export function buildLocalTimelineEvents(
  state: SynapseObservatoryState,
  startTs: number,
  endTs: number,
  locationFilter?: string
): TemporalEventRecord[] {
  const normLoc = locationFilter?.trim().toLowerCase() || '';
  return state.episodes
    .map((ep, idx) => {
      const eventTs =
        ep.createdAtMs > 0 ? Math.floor(ep.createdAtMs / 1000) : 1700000000 + idx * 3600;
      const locMatch = /loc:([^:\s]+)/.exec(ep.placeAnchorId);
      const location = locMatch ? locMatch[1] : null;
      const tb = mapTierToTrustBucket(ep.sourceTrustTier, ep.sourceOrigin);
      const prevEp = idx > 0 ? state.episodes[idx - 1].traceId : null;
      const nextEp = idx < state.episodes.length - 1 ? state.episodes[idx + 1].traceId : null;
      return {
        episode_id: ep.traceId,
        agent_id: ep.sourceOrigin,
        event_timestamp: eventTs,
        created_at: eventTs,
        location,
        session_id: 'obs_local',
        summary: ep.summary,
        trust_bucket: tb,
        status:
          ep.verificationStatus === 'QUARANTINED'
            ? ('QUARANTINED' as const)
            : ('ACTIVE' as const),
        triples: ep.triples.map((t) => ({
          subject: t.subject,
          predicate: t.predicate,
          object: t.object,
          source_episode_ids: [ep.traceId],
          confidence: ep.sourceTrustTier,
        })),
        prev_episode_id: prevEp,
        next_episode_id: nextEp,
        sequence_chain: [prevEp, ep.traceId, nextEp].filter(Boolean) as string[],
      };
    })
    .filter((ev) => ev.status === 'ACTIVE')
    .filter((ev) => ev.event_timestamp >= startTs && ev.event_timestamp <= endTs)
    .filter((ev) => !normLoc || (ev.location ?? '').toLowerCase() === normLoc)
    .sort((a, b) => a.event_timestamp - b.event_timestamp);
}

interface LocalGraphEdge {
  to: string;
  relation: string;
  weight: number;
  trust: TrustBucketName;
}

const LOCAL_GRAPH_EDGES: Record<string, LocalGraphEdge[]> = {
  'Firmware-Update': [
    { to: 'Druckabfall', relation: 'causes', weight: 0.92, trust: 'TRUSTED_INTERNAL' },
    { to: 'Ventil V-14', relation: 'affects', weight: 0.85, trust: 'VERIFIED_AGENT' },
  ],
  Druckabfall: [
    { to: 'Notabschaltung', relation: 'causes', weight: 0.88, trust: 'VERIFIED_AGENT' },
    { to: 'Forum-Gerücht', relation: 'related_to', weight: 0.61, trust: 'UNVERIFIED_CHAT' },
  ],
  Notabschaltung: [
    { to: 'Ticket AUTH-4711', relation: 'references_ticket', weight: 0.91, trust: 'TRUSTED_INTERNAL' },
  ],
  'Ticket AUTH-4711': [
    { to: 'Firmware-Update', relation: 'mitigates', weight: 0.78, trust: 'TRUSTED_INTERNAL' },
  ],
  'Ventil V-14': [
    { to: 'Kavitation', relation: 'causes', weight: 0.89, trust: 'TRUSTED_INTERNAL' },
  ],
  Kavitation: [
    { to: 'Druckabfall', relation: 'causes', weight: 0.94, trust: 'TRUSTED_INTERNAL' },
  ],
};

export function runLocalMultiHopReason(
  queryText: string,
  maxHops = 3,
  minEdgeWeight = 0.25,
  useQuantumWalk = false
): MultiHopReasoningResult {
  const qLower = queryText.trim().toLowerCase();
  const seeds = Object.keys(LOCAL_GRAPH_EDGES).filter(
    (label) => !qLower || label.toLowerCase().includes(qLower) || qLower.includes(label.toLowerCase())
  );
  const startNodes = seeds.length > 0 ? seeds : ['Firmware-Update'];
  const paths: ReasoningPathRecord[] = [];

  const queue: Array<{
    labels: string[];
    relations: string[];
    score: number;
    minTrust: TrustBucketName;
  }> = startNodes.map((s) => ({
    labels: [s],
    relations: [],
    score: 1.0,
    minTrust: 'TRUSTED_INTERNAL',
  }));

  while (queue.length > 0 && paths.length < 12) {
    const cur = queue.shift()!;
    const head = cur.labels[cur.labels.length - 1];
    if (cur.relations.length >= maxHops) continue;
    for (const edge of LOCAL_GRAPH_EDGES[head] ?? []) {
      if (edge.weight < minEdgeWeight) continue;
      if (cur.labels.includes(edge.to)) continue;
      const nextLabels = [...cur.labels, edge.to];
      const nextRels = [...cur.relations, `${edge.relation} (${edge.weight.toFixed(2)})`];
      const nextScore = Number((cur.score * edge.weight).toFixed(4));
      const nextTrust = weakestTrustBucket(cur.minTrust, edge.trust);
      const chainParts = nextLabels.map((lbl, idx) =>
        idx < nextRels.length ? `${lbl} --[${nextRels[idx]}]--> ` : lbl
      );
      paths.push({
        node_ids: nextLabels.map((l) => `node_${l.toLowerCase().replace(/\s+/g, '_')}`),
        node_labels: nextLabels,
        relations: nextRels,
        hops: nextRels.length,
        readable_chain: chainParts.join(''),
        path_score: nextScore,
        min_trust_bucket: nextTrust,
        end_triples: [
          {
            subject: head,
            predicate: edge.relation,
            object: edge.to,
            confidence: edge.weight,
          },
        ],
      });
      queue.push({
        labels: nextLabels,
        relations: nextRels,
        score: nextScore,
        minTrust: nextTrust,
      });
    }
  }

  let quantumWalkDiscoveries: QuantumWalkHit[] = [];
  if (useQuantumWalk) {
    const startSet = new Set(startNodes);
    const amplitude = new Map<string, number>();
    for (const path of paths) {
      const targetLabel = path.node_labels[path.node_labels.length - 1];
      if (!targetLabel || startSet.has(targetLabel) || path.min_trust_bucket === 'UNVERIFIED_CHAT') {
        continue;
      }
      amplitude.set(targetLabel, (amplitude.get(targetLabel) ?? 0) + path.path_score);
    }
    const total = Array.from(amplitude.values()).reduce((acc, v) => acc + v, 0);
    if (total > 0) {
      quantumWalkDiscoveries = Array.from(amplitude.entries())
        .map(([label, score]) => ({
          node_id: `node_${label.toLowerCase().replace(/\s+/g, '_')}`,
          label,
          probability: Number((score / total).toFixed(4)),
          is_seed: false,
        }))
        .sort((a, b) => b.probability - a.probability)
        .slice(0, 6);
    }
  }

  return {
    query_text: queryText || null,
    seed_node_ids: startNodes.map((s) => `node_${s.toLowerCase()}`),
    paths: paths.sort((a, b) => b.path_score - a.path_score),
    latency_ms: 1.4,
    quantum_walk_discoveries: quantumWalkDiscoveries,
  };
}

export function buildLocalOpenConflicts(state: SynapseObservatoryState): OpenConflictDetail[] {
  const conflicting = state.episodes.filter(
    (ep) => ep.verificationStatus === 'CONFLICTING' || Boolean(ep.conflictWith)
  );
  if (conflicting.length > 0) {
    return conflicting.map((challenger, idx) => {
      const target =
        state.episodes.find((ep) => ep.traceId === challenger.conflictWith) ?? state.episodes[0];
      return {
        conflict_id: `cfl_local_${idx + 1}`,
        conflict_reason: state.conflictDetail || 'SYMBOL_CONTRADICTION',
        resolution_state: 'OPEN' as const,
        created_at: Math.floor(Date.now() / 1000) - 180,
        existing_target: target
          ? {
              target_id: target.traceId,
              target_type: 'episode' as const,
              summary: target.summary,
              trust_bucket: mapTierToTrustBucket(target.sourceTrustTier, target.sourceOrigin),
              location: 'datacenter_b2',
              triples: target.triples.map((t) => ({
                subject: t.subject,
                predicate: t.predicate,
                object: t.object,
                confidence: target.sourceTrustTier,
              })),
            }
          : null,
        new_episode: {
          target_id: challenger.traceId,
          target_type: 'episode' as const,
          summary: challenger.summary,
          trust_bucket: mapTierToTrustBucket(challenger.sourceTrustTier, challenger.sourceOrigin),
          location: 'external_chat',
          triples: challenger.triples.map((t) => ({
            subject: t.subject,
            predicate: t.predicate,
            object: t.object,
            confidence: challenger.sourceTrustTier,
          })),
        },
      };
    });
  }

  return [
    {
      conflict_id: 'cfl_local_port_8443',
      conflict_reason: 'SYMBOL_CONTRADICTION: Billing-Gateway.uses_port=8443 vs 9001',
      resolution_state: 'OPEN',
      created_at: Math.floor(Date.now() / 1000) - 240,
      existing_target: {
        target_id: 'ep_billing_prod_1',
        target_type: 'episode',
        summary: 'Billing-Gateway läuft produktiv auf Port 8443 in datacenter_b2',
        trust_bucket: 'TRUSTED_INTERNAL',
        location: 'datacenter_b2',
        triples: [
          { subject: 'Billing-Gateway', predicate: 'uses_port', object: '8443', confidence: 0.98 },
        ],
      },
      new_episode: {
        target_id: 'ep_chat_hint_9001',
        target_type: 'episode',
        summary: 'Chat-Nachricht behauptet Billing-Gateway nutzt jetzt port:9001',
        trust_bucket: 'UNVERIFIED_CHAT',
        location: 'chat_thread_9',
        triples: [
          { subject: 'Billing-Gateway', predicate: 'uses_port', object: '9001', confidence: 0.4 },
        ],
      },
    },
  ];
}

export function buildLocalHypotheses(): TemporalSemanticTripleRecord[] {
  const nowIso = new Date().toISOString();
  return [
    {
      triple_id: 'hyp_local_cooling_1',
      subject: 'Kühlkreislauf B2',
      predicate: 'depends_on',
      obj: 'Ventil V-14 Drucksensor',
      tags: ['ep_seq_410', 'ep_seq_412', 'ep_seq_419'],
      functional: false,
      negated: false,
      created_at_iso: nowIso,
      last_verified_iso: nowIso,
      valid_from_iso: nowIso,
      valid_to_iso: null,
      expires_at_iso: null,
      soft_deleted_at_iso: null,
      trust_tier: 0.85,
      provenance: 'sleep-rem:qwen2.5:7b@v4.0:slp_local01',
      source_trace_id: 'ep_seq_412',
      superseded_by_id: null,
      status: 'hypothesis',
    },
    {
      triple_id: 'hyp_local_auth_2',
      subject: 'Auth-Gateway',
      predicate: 'mitigates',
      obj: 'AUTH-123 Token-Spike',
      tags: ['ep_auth_1', 'ep_auth_2', 'ep_auth_3'],
      functional: false,
      negated: false,
      created_at_iso: nowIso,
      last_verified_iso: nowIso,
      valid_from_iso: nowIso,
      valid_to_iso: null,
      expires_at_iso: null,
      soft_deleted_at_iso: null,
      trust_tier: 0.78,
      provenance: 'sleep-rem:qwen2.5:7b@v4.0:slp_local01',
      source_trace_id: 'ep_auth_1',
      superseded_by_id: null,
      status: 'hypothesis',
    },
  ];
}

export function buildLocalBriefingText(
  state: SynapseObservatoryState,
  preset: MemoryPresetName,
  openConflictCount: number,
  hypothesisCount: number
): string {
  const topTriples = state.episodes
    .flatMap((ep) => ep.triples)
    .slice(0, 5)
    .map((t) => `- ${t.subject} ${t.predicate} ${t.object}`)
    .join('\n');
  return [
    '# SYNAPSE-CLS Briefing',
    `Preset: ${preset} | Episoden: ${state.hmsTraceCount} | Semantik-Knoten: ${state.nsmNodeCount} | Offene Konflikte: ${openConflictCount} | Hypothesen: ${hypothesisCount}`,
    '## Gesicherte Fakten',
    topTriples || '- Keine Fakten geladen',
  ].join('\n');
}

export function buildLocalMarkdownExport(state: SynapseObservatoryState): string {
  const lines = ['# SYNAPSE-CLS Wissensgraph-Export', '', '## Semantische Konzepte'];
  for (const ep of state.episodes.slice(0, 8)) {
    for (const tr of ep.triples) {
      lines.push(`- [[${tr.subject}]] \`${tr.predicate}\` [[${tr.object}]] (Quelle: \`${ep.sourceOrigin}\`)`);
    }
  }
  lines.push('', '## Kausale Relationen', '- [[Firmware-Update]] --[causes (0.92)]--> [[Druckabfall]]');
  return lines.join('\n') + '\n';
}
