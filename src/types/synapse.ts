export type MemoryPresetName =
  | 'synapse_cls'
  | 'mem0_add_update'
  | 'graphiti_bitemporal'
  | 'letta_sleep';

export type OutputFormatMode = 'auto' | 'markdown' | 'yaml' | 'json' | 'toon';

export type TrustBucketName =
  | 'UNVERIFIED_CHAT'
  | 'VERIFIED_AGENT'
  | 'SYSTEM_UI'
  | 'TRUSTED_INTERNAL';

export type ConflictResolutionDecision =
  | 'keep_existing_quarantine_new'
  | 'accept_new_reconsolidate'
  | 'keep_both_separate';

export interface MemoryPresetConfig {
  name: MemoryPresetName;
  auto_supersede_functional: boolean;
  keep_invalidated_history: boolean;
  recency_half_life_hours: number;
  enable_sleep_llm: boolean;
  sleep_idle_seconds: number;
  soft_delete_grace_hours: number;
  output_format: OutputFormatMode;
}

export interface SemanticTripleRecord {
  subject: string;
  predicate: string;
  object: string;
  source_episode_ids?: string[];
  confidence: number;
}

export interface TemporalEventRecord {
  episode_id: string;
  agent_id: string;
  event_timestamp: number;
  created_at: number;
  location: string | null;
  session_id: string | null;
  summary: string | null;
  trust_bucket: TrustBucketName;
  status: 'ACTIVE' | 'QUARANTINED' | 'CORRUPTED';
  triples: SemanticTripleRecord[];
  prev_episode_id: string | null;
  next_episode_id: string | null;
  sequence_chain: string[];
}

export interface ReasoningPathRecord {
  node_ids: string[];
  node_labels: string[];
  relations: string[];
  hops: number;
  readable_chain: string;
  path_score: number;
  min_trust_bucket: TrustBucketName;
  end_triples: SemanticTripleRecord[];
}

export interface QuantumWalkHit {
  node_id: string;
  label: string;
  probability: number;
  is_seed: boolean;
}

export interface MultiHopReasoningResult {
  query_text: string | null;
  seed_node_ids: string[];
  paths: ReasoningPathRecord[];
  latency_ms: number;
  quantum_walk_discoveries?: QuantumWalkHit[];
}

export interface QuantumStatusPayload {
  semantic_backend: string;
  low_rank_enabled: boolean;
  low_rank_compression_ratio: number;
  embedding_cache_size: number;
  phasor_active: boolean;
  phasor_dim: number;
  margin_guard: {
    enabled: boolean;
    ready: boolean;
    pos_updates: number;
    neg_updates: number;
  };
  config: {
    semantic_backend: 'auto' | 'onnx' | 'ngram';
    use_low_rank_projection: boolean;
    use_phasor_binding: boolean;
    use_qubo_replay: boolean;
    use_quantum_walk_reasoning: boolean;
    use_sdr_margin_guard: boolean;
    hash_algorithm: 'sha256' | 'sha3_256' | 'blake2b';
  };
}

export interface ConflictEndpointSummary {
  target_id: string;
  target_type: 'episode' | 'semantic';
  summary: string | null;
  trust_bucket: TrustBucketName;
  location: string | null;
  triples: SemanticTripleRecord[];
}

export interface OpenConflictDetail {
  conflict_id: string;
  conflict_reason: string;
  resolution_state: 'OPEN' | 'RECONSOLIDATED' | 'REJECTED';
  created_at: number;
  new_episode: ConflictEndpointSummary | null;
  existing_target: ConflictEndpointSummary | null;
}

export interface ConflictResolutionResult {
  conflict_id: string;
  decision: ConflictResolutionDecision;
  resolution_state: 'OPEN' | 'RECONSOLIDATED' | 'REJECTED';
  quarantined_episode_id: string | null;
  reconsolidated_target_id: string | null;
  affected_triple_ids: string[];
  audit_log_id: number | null;
}

export interface TemporalSemanticTripleRecord {
  triple_id: string;
  subject: string;
  predicate: string;
  obj: string;
  tags: string[];
  functional: boolean;
  negated: boolean;
  created_at_iso: string;
  last_verified_iso: string;
  valid_from_iso: string;
  valid_to_iso: string | null;
  expires_at_iso: string | null;
  soft_deleted_at_iso: string | null;
  trust_tier: number;
  provenance: string;
  source_trace_id: string;
  superseded_by_id: string | null;
  status: 'active' | 'superseded' | 'hypothesis' | 'quarantined';
}

export interface FormattedMemoryExport {
  format: 'markdown' | 'yaml' | 'json' | 'toon';
  tokens: number;
  json_baseline_tokens: number;
  token_savings_vs_json_pct: number;
  content: string;
}
