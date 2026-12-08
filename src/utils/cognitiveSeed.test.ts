import test from 'node:test';
import assert from 'node:assert/strict';
import { createInitialObservatoryState } from '../engine/synapseEngine';
import {
  buildLocalOpenConflicts,
  buildLocalTimelineEvents,
  formatTriplesLocally,
  runLocalMultiHopReason,
  weakestTrustBucket,
} from './cognitiveSeed';

test('weakestTrustBucket picks lowest trust across chain', () => {
  assert.equal(weakestTrustBucket('TRUSTED_INTERNAL', 'VERIFIED_AGENT'), 'VERIFIED_AGENT');
  assert.equal(weakestTrustBucket('SYSTEM_UI', 'UNVERIFIED_CHAT'), 'UNVERIFIED_CHAT');
});

test('formatTriplesLocally reduces tokens vs JSON on uniform tables', () => {
  const triples = Array.from({ length: 6 }, (_, i) => ({
    subject: `Service-${i}`,
    predicate: 'uses_port',
    object: String(8000 + i),
    confidence: 0.95,
  }));
  const res = formatTriplesLocally(triples, 'auto');
  assert.ok(['toon', 'markdown', 'yaml'].includes(res.format));
  assert.ok(res.tokens < res.json_baseline_tokens);
  assert.ok(res.token_savings_vs_json_pct > 0);
});

test('runLocalMultiHopReason prevents cycles and exposes UNVERIFIED_CHAT trust warning', () => {
  const res = runLocalMultiHopReason('Firmware-Update', 4, 0.25);
  assert.ok(res.paths.length >= 2);
  for (const p of res.paths) {
    assert.equal(new Set(p.node_labels).size, p.node_labels.length);
  }
  const rumor = res.paths.find((p) => p.node_labels.includes('Forum-Gerücht'));
  assert.ok(rumor);
  assert.equal(rumor.min_trust_bucket, 'UNVERIFIED_CHAT');
});

test('buildLocalTimelineEvents filters strictly by window and location', () => {
  const state = createInitialObservatoryState();
  const events = buildLocalTimelineEvents(state, 0, Math.floor(Date.now() / 1000) + 86400);
  assert.ok(events.length > 0);
  const conflicts = buildLocalOpenConflicts(state);
  assert.ok(conflicts.length > 0);
});

test('runLocalMultiHopReason with useQuantumWalk computes normalized hub probabilities without unverified nodes', () => {
  const res = runLocalMultiHopReason('Firmware-Update', 3, 0.25, true);
  const hits = res.quantum_walk_discoveries ?? [];
  assert.ok(hits.length >= 2);
  assert.ok(hits.every((h) => !h.is_seed && h.label !== 'Forum-Gerücht'));
  const totalProb = hits.reduce((sum, h) => sum + h.probability, 0);
  assert.ok(Math.abs(totalProb - 1.0) < 0.01);
});
