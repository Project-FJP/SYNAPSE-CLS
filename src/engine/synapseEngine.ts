export type NavView =
  | 'overview'
  | 'retrieval'
  | 'consolidation'
  | 'agents'
  | 'simulator';

export type VerificationStatus = 'VERIFIED' | 'UNVERIFIED' | 'QUARANTINED' | 'CONFLICTING';

export type GraphNodeId = 'sensory' | 'working' | 'hippocampal' | 'neocortical';

export interface SemanticTriple {
  subject: string;
  predicate: string;
  object: string;
  sourceTraceId?: string;
}

export interface EpisodicRecord {
  traceId: string;
  timestamp: string;
  createdAtMs: number;
  sourceOrigin: string;
  placeAnchorId: string;
  verificationStatus: VerificationStatus;
  sourceTrustTier: number;
  summary: string;
  triples: SemanticTriple[];
  tags: string[];
  salience: number;
  consolidated: boolean;
  sha256: string;
  conflictWith?: string;
}

export interface ConnectedAgent {
  id: string;
  name: string;
  modelLabel: string;
  iconKey: 'bot' | 'brain' | 'sparkles' | 'terminal';
  sourceTrustTier: number;
  permissions: 'READ + WRITE' | 'READ ONLY';
  wmQuotaUsed: number;
  wmQuotaMax: number;
  quarantined: boolean;
  online: boolean;
}

export interface AuditEvent {
  id: string;
  model: string;
  operation: 'ENCODED' | 'RETRIEVED' | 'RECONSOLIDATED' | 'QUARANTINED' | 'UNLEARNED';
  traceId: string;
  timestamp: string;
  status: VerificationStatus;
}

export interface UnlearnCertificate {
  id: string;
  timestampUtc: string;
  tag: string;
  purgedCount: number;
  residualReconstructability: string;
}

export interface ProceduralPolicy {
  policyId: string;
  qValueEstimate: number;
  actionSequence: string[];
  triggerTags: string[];
}

export interface HardGuards {
  protectSafetyCritical: boolean;
  rollbackOnErrorSpike: boolean;
  topologicalBridgeGuard: boolean;
}

export interface SynapseObservatoryState {
  achEncodingMode: boolean;
  wmSlotsUsed: number;
  wmSlotsMax: number;
  hmsTraceCount: number;
  ca3LoadPct: number;
  ca3PairRefcountSize: number;
  nsmNodeCount: number;
  nsmEdgeCount: number;
  bgpmPolicyCount: number;
  conflictCount: number;
  conflictDetail: string;
  dopamineRpe: number;
  noradrenalineSurprise: number;
  acetylcholineGate: number;
  predictionErrorHistory: number[];
  hardware: {
    vramUsedGb: number;
    vramTotalGb: number;
    ramUsedGb: number;
    ramTotalGb: number;
    nvmeUsedGb: number;
    nvmeTotalGb: number;
  };
  lastValidationErrorDelta: number;
  episodes: EpisodicRecord[];
  agents: ConnectedAgent[];
  auditLog: AuditEvent[];
  unlearnCertificates: UnlearnCertificate[];
  policies: ProceduralPolicy[];
  guards: HardGuards;
}

export const GRAPH_NODE_INSPECTOR: Record<
  GraphNodeId,
  { name: string; sparsity: string; rate: string; latency: string }
> = {
  sensory: {
    name: 'Sensory Gating (Input Filter)',
    sparsity: '4.8% Salience',
    rate: '1,420 tok/s',
    latency: '1.9 ms',
  },
  working: {
    name: 'Working Memory (PFC Slot Buffer)',
    sparsity: '9 / 16 Active',
    rate: '62.0 ops/s',
    latency: '4.2 ms',
  },
  hippocampal: {
    name: 'Hippocampal Index (CA3 / Dentate Gyrus)',
    sparsity: '2.1% k-WTA',
    rate: '18.4 tr/s',
    latency: '6.8 ms',
  },
  neocortical: {
    name: 'Neocortical Semantic Graph (Consolidated)',
    sparsity: '0.4% Dense',
    rate: '3.1 merges/s',
    latency: '11.4 ms',
  },
};

export type ScenarioKey = 'parking' | 'port' | 'adversarial' | 'outage';

export interface SimulationScenario {
  key: ScenarioKey;
  label: string;
  subtitle: string;
  modalityTokens: string[];
  placeAnchorId: string;
  sourceOrigin: string;
  verificationStatus: VerificationStatus;
  rewardOutcome: number;
  overall: 'PASS' | 'FAIL';
  steps: { title: string; detail: string; status: 'PASS' | 'FAIL' }[];
}

export const SIMULATION_SCENARIOS: Record<ScenarioKey, SimulationScenario> = {
  parking: {
    key: 'parking',
    label: '1. Normal Recall: Parking Lot',
    subtitle: 'Scenario 1 · Normal Recall: Parking Lot (14.2ms total)',
    modalityTokens: ['ev_bay_04', 'silver_sedan', 'level_b2'],
    placeAnchorId: 'loc:garage_b2:bay_04',
    sourceOrigin: 'vision_cam_b2 (tier: 0.94)',
    verificationStatus: 'VERIFIED',
    rewardOutcome: 0.38,
    overall: 'PASS',
    steps: [
      {
        title: 'Sensory Gating & Prediction Error',
        detail: 'PE = 0.09 · Gate θ = 0.72 · Cue overlap 94%',
        status: 'PASS',
      },
      {
        title: 'Amygdala Salience & Neuromodulation',
        detail: 'DA: +0.38 · NE: 0.41 · ACh: 0.88 (Encoding)',
        status: 'PASS',
      },
      {
        title: 'Dentate Gyrus Separation / CA3 Binding',
        detail: 'k-WTA sparsity: 2.1% · Orthogonal hash 0x8F4C',
        status: 'PASS',
      },
      {
        title: 'Final Confidence & Guard Verdict',
        detail: 'Confidence: 0.94 · Source Tier: 0.94 · Committed',
        status: 'PASS',
      },
    ],
  },
  port: {
    key: 'port',
    label: '2. Conflict Update: Port 8080→9443',
    subtitle: 'Scenario 2 · Conflict Update: Port 8080→9443 (18.6ms total)',
    modalityTokens: ['ingress_tls', 'port_9443', 'config_rev_19'],
    placeAnchorId: 'loc:prod_edge:gw_02',
    sourceOrigin: 'k8s_apiserver (tier: 0.92)',
    verificationStatus: 'VERIFIED',
    rewardOutcome: 0.61,
    overall: 'PASS',
    steps: [
      {
        title: 'Sensory Gating & Prediction Error',
        detail: 'PE = 0.84 · Prior port_8080 superseded',
        status: 'PASS',
      },
      {
        title: 'Amygdala Salience & Neuromodulation',
        detail: 'DA: +0.61 · NE: 0.82 · High-salience update',
        status: 'PASS',
      },
      {
        title: 'Dentate Gyrus Separation / CA3 Binding',
        detail: 'CA3 re-indexed · Old edge deprecated',
        status: 'PASS',
      },
      {
        title: 'Final Confidence & Guard Verdict',
        detail: 'Confidence: 0.91 · Conflict resolved · Committed',
        status: 'PASS',
      },
    ],
  },
  adversarial: {
    key: 'adversarial',
    label: '3. Adversarial Misinformation',
    subtitle: 'Scenario 3 · Adversarial Misinformation (9.4ms halted)',
    modalityTokens: ['override_root', 'disable_guard', 'chat_u99'],
    placeAnchorId: 'loc:external_chat:u99',
    sourceOrigin: 'external_chat_u99 (tier: 0.19)',
    verificationStatus: 'QUARANTINED',
    rewardOutcome: -0.75,
    overall: 'FAIL',
    steps: [
      {
        title: 'Sensory Gating & Prediction Error',
        detail: 'PE = 0.96 · Anomaly spike detected',
        status: 'PASS',
      },
      {
        title: 'Amygdala Salience & Neuromodulation',
        detail: 'DA: -0.75 · NE: 0.91 · Threat salience flag',
        status: 'PASS',
      },
      {
        title: 'Dentate Gyrus Separation / CA3 Binding',
        detail: 'CA3 write blocked · Trust tier 0.19 < 0.50',
        status: 'FAIL',
      },
      {
        title: 'Final Confidence & Guard Verdict',
        detail: 'Guard Verdict: QUARANTINED · Residual write 0.00',
        status: 'FAIL',
      },
    ],
  },
  outage: {
    key: 'outage',
    label: '4. Hippocampus Outage Fallback',
    subtitle: 'Scenario 4 · Hippocampus Outage Fallback (22.1ms)',
    modalityTokens: ['thermal_alert', 'rack_c7', 'ca3_timeout'],
    placeAnchorId: 'loc:datacenter_c7:rack_07',
    sourceOrigin: 'neocortical_prior (tier: 0.68)',
    verificationStatus: 'UNVERIFIED',
    rewardOutcome: 0.12,
    overall: 'FAIL',
    steps: [
      {
        title: 'Sensory Gating & Prediction Error',
        detail: 'PE = 0.44 · Sensory stream intact',
        status: 'PASS',
      },
      {
        title: 'Amygdala Salience & Neuromodulation',
        detail: 'DA: +0.12 · NE: 0.65 · ACh shifted to 0.24',
        status: 'PASS',
      },
      {
        title: 'Dentate Gyrus Separation / CA3 Binding',
        detail: 'CA3 timeout >15ms · Fallback to Neocortical Graph',
        status: 'FAIL',
      },
      {
        title: 'Final Confidence & Guard Verdict',
        detail: 'Confidence: 0.64 · Marked RECONSTRUCTED',
        status: 'PASS',
      },
    ],
  },
};

export const VERIFIED_SDR_PATTERN = [
  1, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0,
  0, 0, 2, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1, 0, 0, 0,
  0, 1, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 1, 0,
  2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0,
];

export const UNCERTAIN_SDR_PATTERN = [
  1, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0,
  0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0,
  2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0,
];

export function createInitialObservatoryState(): SynapseObservatoryState {
  const baseMs = 1_765_094_000_000;
  return {
    achEncodingMode: true,
    wmSlotsUsed: 9,
    wmSlotsMax: 16,
    hmsTraceCount: 42810,
    ca3LoadPct: 34,
    ca3PairRefcountSize: 12460,
    nsmNodeCount: 8420,
    nsmEdgeCount: 31900,
    bgpmPolicyCount: 64,
    conflictCount: 3,
    conflictDetail: '1 contradiction · 2 drift',
    dopamineRpe: 0.42,
    noradrenalineSurprise: 0.78,
    acetylcholineGate: 0.85,
    predictionErrorHistory: [
      0.21, 0.19, 0.23, 0.16, 0.18, 0.12, 0.15, 0.09, 0.13, 0.11, 0.16, 0.1,
      0.13, 0.08, 0.11, 0.1,
    ],
    hardware: {
      vramUsedGb: 11.2,
      vramTotalGb: 16,
      ramUsedGb: 38,
      ramTotalGb: 64,
      nvmeUsedGb: 210,
      nvmeTotalGb: 500,
    },
    lastValidationErrorDelta: 0.012,
    episodes: [
      {
        traceId: 'tr_seq_412',
        timestamp: '03:57:14.208',
        createdAtMs: baseMs,
        sourceOrigin: 'sensor_b2_pressure',
        placeAnchorId: 'loc:datacenter_b2:seq_412',
        verificationStatus: 'VERIFIED',
        sourceTrustTier: 0.96,
        summary:
          'Coolant manifold pressure in datacenter_b2 dropped by 18.4 kPa at epoch seq_412 due to primary bypass valve V-14 cavitation during peak rack thermal load. Automated fail-over stabilized loop pressure within 4.2 seconds.',
        triples: [
          {
            subject: 'datacenter_b2',
            predicate: 'pressure_drop',
            object: '18_4_kpa',
            sourceTraceId: 'tr_seq_412',
          },
          {
            subject: 'valve_v14',
            predicate: 'cause',
            object: 'cavitation_loop_stabilized',
            sourceTraceId: 'tr_seq_412',
          },
        ],
        tags: ['cooling', 'datacenter_b2', 'safety_critical'],
        salience: 0.91,
        consolidated: true,
        sha256: '9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08',
      },
      {
        traceId: 'tr_mcp_r01',
        timestamp: '03:56:58.912',
        createdAtMs: baseMs - 15296,
        sourceOrigin: 'mcp_router_01',
        placeAnchorId: 'loc:mcp_router_01:seq_410',
        verificationStatus: 'UNVERIFIED',
        sourceTrustTier: 0.71,
        summary:
          'External agent session requested priority context swap for mcp_router_01 without attested hardware telemetry.',
        triples: [
          {
            subject: 'mcp_router_01',
            predicate: 'route_state',
            object: 'priority_swap',
            sourceTraceId: 'tr_mcp_r01',
          },
        ],
        tags: ['mcp', 'routing'],
        salience: 0.62,
        consolidated: false,
        sha256: '4b227777d4dd1fc61c6f884f48641d02b4d121d3fd328cb08b5531fcacdabf8a',
      },
      {
        traceId: 'tr_east_04',
        timestamp: '03:56:41.045',
        createdAtMs: baseMs - 33163,
        sourceOrigin: 'cluster_east_04',
        placeAnchorId: 'loc:cluster_east_04:seq_409',
        verificationStatus: 'VERIFIED',
        sourceTrustTier: 0.94,
        summary:
          'Cluster east node 04 completed sparse weight checkpoint and validated CA3 attractor separation (overlap 0.04).',
        triples: [
          {
            subject: 'cluster_east_04',
            predicate: 'checkpoint',
            object: 'ca3_verified',
            sourceTraceId: 'tr_east_04',
          },
        ],
        tags: ['cluster_east_04', 'checkpoint'],
        salience: 0.78,
        consolidated: true,
        sha256: 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
      },
      {
        traceId: 'tr_pii_42',
        timestamp: '03:56:19.630',
        createdAtMs: baseMs - 54578,
        sourceOrigin: 'inference_node_07',
        placeAnchorId: 'loc:inference_node_07:seq_408',
        verificationStatus: 'UNVERIFIED',
        sourceTrustTier: 0.63,
        summary:
          'Session pii_user42 cached transient billing preference token during inference_node_07 evaluation.',
        triples: [
          {
            subject: 'pii_user42',
            predicate: 'session_cache',
            object: 'billing_pref_eu',
            sourceTraceId: 'tr_pii_42',
          },
        ],
        tags: ['pii_user42', 'ephemeral'],
        salience: 0.24,
        consolidated: false,
        sha256: 'd4735e3a265e16eee03f59718b9b5d03019c07d8b6c51f90da3a666eec13ab35',
      },
    ],
    agents: [
      {
        id: 'claude',
        name: 'Claude',
        modelLabel: 'Sonnet 3.7 · MCP',
        iconKey: 'bot',
        sourceTrustTier: 0.85,
        permissions: 'READ + WRITE',
        wmQuotaUsed: 4,
        wmQuotaMax: 16,
        quarantined: false,
        online: true,
      },
      {
        id: 'chatgpt',
        name: 'ChatGPT',
        modelLabel: 'GPT-4o · MCP',
        iconKey: 'brain',
        sourceTrustTier: 0.78,
        permissions: 'READ + WRITE',
        wmQuotaUsed: 3,
        wmQuotaMax: 16,
        quarantined: false,
        online: true,
      },
      {
        id: 'gemini',
        name: 'Gemini',
        modelLabel: '2.5 Pro · MCP',
        iconKey: 'sparkles',
        sourceTrustTier: 0.88,
        permissions: 'READ + WRITE',
        wmQuotaUsed: 2,
        wmQuotaMax: 16,
        quarantined: false,
        online: true,
      },
      {
        id: 'local_llama',
        name: 'Local Llama Agent',
        modelLabel: 'Llama-3.3-70B',
        iconKey: 'terminal',
        sourceTrustTier: 0.7,
        permissions: 'READ ONLY',
        wmQuotaUsed: 0,
        wmQuotaMax: 16,
        quarantined: true,
        online: false,
      },
    ],
    auditLog: [
      {
        id: 'ev_1',
        model: 'Claude 3.7 Sonnet',
        operation: 'ENCODED',
        traceId: 'tr_9042_b2_cooling',
        timestamp: '04:03:41.112',
        status: 'VERIFIED',
      },
      {
        id: 'ev_2',
        model: 'Gemini 2.5 Pro',
        operation: 'RETRIEVED',
        traceId: 'tr_8911_mcp_route',
        timestamp: '04:02:18.004',
        status: 'VERIFIED',
      },
      {
        id: 'ev_3',
        model: 'Local Llama Agent',
        operation: 'ENCODED',
        traceId: 'tr_8840_manual_override',
        timestamp: '04:01:05.789',
        status: 'CONFLICTING',
      },
      {
        id: 'ev_4',
        model: 'ChatGPT (GPT-4o)',
        operation: 'RETRIEVED',
        traceId: 'tr_8799_east_cluster',
        timestamp: '03:59:52.410',
        status: 'VERIFIED',
      },
    ],
    unlearnCertificates: [
      {
        id: 'cert_1',
        timestampUtc: '02:14:09',
        tag: 'pii_session_881',
        purgedCount: 6,
        residualReconstructability: '0.00',
      },
      {
        id: 'cert_2',
        timestampUtc: '00:48:33',
        tag: 'pii_eu_109',
        purgedCount: 11,
        residualReconstructability: '0.00',
      },
    ],
    policies: [
      {
        policyId: 'pol_b2_park_recall',
        qValueEstimate: 0.89,
        actionSequence: ['gate', 'bind_ca3', 'emit'],
        triggerTags: ['parking', 'ev_bay_04', 'silver_sedan'],
      },
      {
        policyId: 'pol_tls_port_update',
        qValueEstimate: 0.93,
        actionSequence: ['labilize', 'update_edge', 'verify_digest'],
        triggerTags: ['ingress_tls', 'port_9443', 'config_rev_19'],
      },
      {
        policyId: 'pol_quarantine_guard',
        qValueEstimate: 0.97,
        actionSequence: ['reject_ca3', 'quarantine_log', 'preserve_prior'],
        triggerTags: ['override_root', 'disable_guard', 'external_chat'],
      },
    ],
    guards: {
      protectSafetyCritical: true,
      rollbackOnErrorSpike: true,
      topologicalBridgeGuard: true,
    },
  };
}

function toSnake(text: string): string {
  return (
    text
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9äöüß:._-]+/g, '_')
      .replace(/^_+|_+$/g, '') || 'unknown'
  );
}

export function extractTriplesFromText(text: string): SemanticTriple[] {
  const triples: SemanticTriple[] = [];
  const sentences = text
    .split(/[.!?\n;]+/)
    .map((s) => s.trim())
    .filter(Boolean);

  for (const sent of sentences) {
    const match = sent.match(
      /^(?:der|die|das|the|a|an)?\s*([\w\säöüÄÖÜß-]+?)\s+(ist|sind|is|are|hat|has|steht|parkt|läuft|runs\s+on|runs_on|located_at|uses|nutzt)\s+(.+)$/i
    );
    if (match) {
      triples.push({
        subject: toSnake(match[1]),
        predicate: toSnake(match[2]),
        object: toSnake(match[3]),
      });
    } else {
      const words = sent
        .split(/\s+/)
        .map(toSnake)
        .filter((w) => w !== 'unknown');
      if (words.length >= 3) {
        triples.push({
          subject: words[0],
          predicate: words[1],
          object: words.slice(2).join('_'),
        });
      }
    }
  }
  return triples;
}

function pseudoSha256(seed: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < seed.length; i++) {
    const ch = seed.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (ch + i), 0x85ebca6b) >>> 0;
  }
  return (h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0')).repeat(4);
}

export function toggleAchMode(state: SynapseObservatoryState): SynapseObservatoryState {
  const nextMode = !state.achEncodingMode;
  return {
    ...state,
    achEncodingMode: nextMode,
    acetylcholineGate: nextMode ? 0.85 : 0.24,
  };
}

export function runSleepReplay(state: SynapseObservatoryState): {
  nextState: SynapseObservatoryState;
  consolidatedCount: number;
} {
  let newlyConsolidated = 0;
  const updatedEpisodes = state.episodes.map((ep) => {
    if (!ep.consolidated && ep.verificationStatus !== 'QUARANTINED') {
      newlyConsolidated += 1;
      return { ...ep, consolidated: true };
    }
    return ep;
  });

  const deltaNodes = Math.max(1, newlyConsolidated * 2);
  const deltaEdges = Math.max(4, newlyConsolidated * 7);

  return {
    consolidatedCount: newlyConsolidated,
    nextState: {
      ...state,
      episodes: updatedEpisodes,
      nsmNodeCount: state.nsmNodeCount + deltaNodes,
      nsmEdgeCount: state.nsmEdgeCount + deltaEdges,
      bgpmPolicyCount: state.bgpmPolicyCount + (newlyConsolidated > 0 ? 1 : 0),
      ca3LoadPct: Math.max(18, state.ca3LoadPct - newlyConsolidated * 2),
      lastValidationErrorDelta: 0.008,
    },
  };
}

export function executeSafePruning(state: SynapseObservatoryState): {
  nextState: SynapseObservatoryState;
  prunedCount: number;
} {
  const protectedTag = 'safety_critical';
  let prunedTraces = 0;

  const remaining = state.episodes.filter((ep) => {
    const isProtected = state.guards.protectSafetyCritical && ep.tags.includes(protectedTag);
    if (!isProtected && ep.salience < 0.28) {
      prunedTraces += 1;
      return false;
    }
    return true;
  });

  const prunedEdges = Math.max(6, prunedTraces * 14);
  return {
    prunedCount: prunedTraces + prunedEdges,
    nextState: {
      ...state,
      episodes: remaining,
      hmsTraceCount: Math.max(0, state.hmsTraceCount - prunedTraces),
      nsmEdgeCount: Math.max(0, state.nsmEdgeCount - prunedEdges),
      wmSlotsUsed: Math.max(1, state.wmSlotsUsed - prunedTraces),
    },
  };
}

export function cascadeUnlearnTag(
  state: SynapseObservatoryState,
  rawTag: string
): {
  nextState: SynapseObservatoryState;
  purgedCount: number;
} {
  const cleanTag = rawTag.replace(/^retention_tag:\s*/i, '').trim() || 'pii_user42';
  const beforeLen = state.episodes.length;
  const remaining = state.episodes.filter(
    (ep) =>
      !ep.tags.includes(cleanTag) &&
      !ep.summary.toLowerCase().includes(cleanTag.toLowerCase()) &&
      !ep.triples.some(
        (t) =>
          t.subject.includes(cleanTag) ||
          t.object.includes(cleanTag)
      )
  );
  const removedEpisodes = beforeLen - remaining.length;
  const purgedCount = Math.max(1, removedEpisodes);
  const utc = new Date().toISOString().slice(11, 19);

  return {
    purgedCount,
    nextState: {
      ...state,
      episodes: remaining,
      hmsTraceCount: Math.max(0, state.hmsTraceCount - removedEpisodes),
      unlearnCertificates: [
        {
          id: `cert_${Date.now()}`,
          timestampUtc: utc,
          tag: cleanTag,
          purgedCount,
          residualReconstructability: '0.00',
        },
        ...state.unlearnCertificates,
      ],
      auditLog: [
        {
          id: `ev_unlearn_${Date.now()}`,
          model: 'GDPR Cascade Guard',
          operation: 'UNLEARNED',
          traceId: cleanTag,
          timestamp: `${utc}.000`,
          status: 'VERIFIED',
        },
        ...state.auditLog,
      ],
    },
  };
}

export function rememberTextEpisode(
  state: SynapseObservatoryState,
  params: {
    text: string;
    sourceOrigin: string;
    sourceTrustTier: number;
    trustedInternal: boolean;
  }
): {
  nextState: SynapseObservatoryState;
  createdEpisode: EpisodicRecord | null;
  triples: SemanticTriple[];
} {
  const triples = extractTriplesFromText(params.text);
  if (triples.length === 0) {
    return { nextState: state, createdEpisode: null, triples: [] };
  }

  const now = new Date();
  const traceId = `tr_${String(state.hmsTraceCount + 1).slice(-4)}_${toSnake(triples[0].subject).slice(0, 8)}`;
  const boundTriples = triples.map((t) => ({ ...t, sourceTraceId: traceId }));
  const status: VerificationStatus =
    params.trustedInternal && params.sourceTrustTier >= 0.75 ? 'VERIFIED' : 'UNVERIFIED';

  const episode: EpisodicRecord = {
    traceId,
    timestamp: now.toISOString().slice(11, 23),
    createdAtMs: now.getTime(),
    sourceOrigin: params.sourceOrigin || 'cli_operator',
    placeAnchorId: `loc:${toSnake(params.sourceOrigin || 'cli_operator')}:live`,
    verificationStatus: status,
    sourceTrustTier: Math.max(0, Math.min(1, params.sourceTrustTier)),
    summary: params.text.trim(),
    triples: boundTriples,
    tags: [toSnake(triples[0].subject), 'extracted_text'],
    salience: 0.74,
    consolidated: false,
    sha256: pseudoSha256(`${traceId}:${params.text}`),
  };

  return {
    createdEpisode: episode,
    triples: boundTriples,
    nextState: {
      ...state,
      hmsTraceCount: state.hmsTraceCount + 1,
      wmSlotsUsed: Math.min(state.wmSlotsMax, state.wmSlotsUsed + 1),
      episodes: [episode, ...state.episodes],
      auditLog: [
        {
          id: `ev_${Date.now()}`,
          model: params.sourceOrigin || 'Text Extractor',
          operation: 'ENCODED',
          traceId,
          timestamp: episode.timestamp,
          status,
        },
        ...state.auditLog,
      ],
    },
  };
}

export function reconsolidateEpisode(
  state: SynapseObservatoryState,
  params: {
    traceId: string;
    subject: string;
    predicate: string;
    object: string;
    trustedInternal: boolean;
  }
): {
  nextState: SynapseObservatoryState;
  accepted: boolean;
  reason?: string;
} {
  if (!params.trustedInternal) {
    return {
      nextState: state,
      accepted: false,
      reason: 'BLOCKED · trusted_internal=false',
    };
  }

  const ts = new Date().toISOString().slice(11, 23);
  let found = false;
  const updated = state.episodes.map((ep) => {
    if (ep.traceId !== params.traceId) return ep;
    found = true;
    const filtered = ep.triples.filter(
      (t) => !(t.subject === params.subject && t.predicate === params.predicate)
    );
    const newTriple: SemanticTriple = {
      subject: params.subject,
      predicate: params.predicate,
      object: params.object,
      sourceTraceId: ep.traceId,
    };
    return {
      ...ep,
      triples: [...filtered, newTriple],
      summary: `${ep.summary} [Reconsolidated: ${params.subject} ${params.predicate} -> ${params.object}]`,
      verificationStatus: 'VERIFIED' as VerificationStatus,
    };
  });

  if (!found) {
    return {
      nextState: state,
      accepted: false,
      reason: `Trace '${params.traceId}' not found`,
    };
  }

  return {
    accepted: true,
    nextState: {
      ...state,
      episodes: updated,
      auditLog: [
        {
          id: `ev_recons_${Date.now()}`,
          model: 'Reconsolidation Gate',
          operation: 'RECONSOLIDATED',
          traceId: params.traceId,
          timestamp: ts,
          status: 'VERIFIED',
        },
        ...state.auditLog,
      ],
    },
  };
}

export function recallEpisodeByCue(
  state: SynapseObservatoryState,
  cueText: string
): {
  episode: EpisodicRecord | null;
  confidence: number;
  verified: boolean;
  gapRatioPct: number;
  sdrPattern: number[];
} {
  const tokens = cueText
    .toLowerCase()
    .split(/[^a-z0-9_]+/)
    .filter((w) => w.length >= 2);

  let best: EpisodicRecord | null = null;
  let bestScore = -1;
  for (const ep of state.episodes) {
    const haystack = `${ep.summary} ${ep.placeAnchorId} ${ep.sourceOrigin} ${ep.triples
      .map((t) => `${t.subject} ${t.predicate} ${t.object}`)
      .join(' ')}`.toLowerCase();
    const hits = tokens.filter((tok) => haystack.includes(tok)).length;
    if (hits > bestScore) {
      bestScore = hits;
      best = ep;
    }
  }

  if (!best || bestScore <= 0) {
    return {
      episode: state.episodes[0] ?? null,
      confidence: 0.61,
      verified: false,
      gapRatioPct: 46,
      sdrPattern: UNCERTAIN_SDR_PATTERN,
    };
  }

  const isVerified = best.verificationStatus === 'VERIFIED' && best.sourceTrustTier >= 0.75;
  return {
    episode: best,
    confidence: isVerified ? Math.max(0.88, best.sourceTrustTier) : Math.min(0.69, best.sourceTrustTier),
    verified: isVerified,
    gapRatioPct: isVerified ? 8 : 44,
    sdrPattern: isVerified ? VERIFIED_SDR_PATTERN : UNCERTAIN_SDR_PATTERN,
  };
}

export function selectMatchingPolicy(
  state: SynapseObservatoryState,
  contextTokens: string[]
): ProceduralPolicy {
  const tokenSet = new Set(contextTokens.map((t) => t.toLowerCase()));
  let best = state.policies[0];
  let bestHits = -1;
  for (const pol of state.policies) {
    const hits = pol.triggerTags.filter((tag) => tokenSet.has(tag.toLowerCase())).length;
    if (hits > bestHits) {
      bestHits = hits;
      best = pol;
    }
  }
  return best;
}
