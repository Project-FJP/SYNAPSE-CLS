import test from 'node:test';
import assert from 'node:assert/strict';
import {
  cascadeUnlearnTag,
  createInitialObservatoryState,
  executeSafePruning,
  extractTriplesFromText,
  recallEpisodeByCue,
  reconsolidateEpisode,
  rememberTextEpisode,
  runSleepReplay,
  selectMatchingPolicy,
  toggleAchMode,
} from './synapseEngine';

test('toggleAchMode flips between Encoding and Retrieval gates', () => {
  const s0 = createInitialObservatoryState();
  assert.equal(s0.achEncodingMode, true);
  assert.equal(s0.acetylcholineGate, 0.85);

  const s1 = toggleAchMode(s0);
  assert.equal(s1.achEncodingMode, false);
  assert.equal(s1.acetylcholineGate, 0.24);
});

test('rememberTextEpisode extracts triples and defaults untrusted input to UNVERIFIED', () => {
  const s0 = createInitialObservatoryState();
  const res = rememberTextEpisode(s0, {
    text: 'Server rack B2 runs on port 9443.',
    sourceOrigin: 'cli_operator',
    sourceTrustTier: 0.72,
    trustedInternal: false,
  });
  assert.ok(res.createdEpisode !== null);
  assert.equal(res.createdEpisode.verificationStatus, 'UNVERIFIED');
  assert.ok(res.triples.length >= 1);
  assert.equal(res.nextState.hmsTraceCount, s0.hmsTraceCount + 1);
});

test('cascadeUnlearnTag removes all matching episodes and logs audit certificate', () => {
  const s0 = createInitialObservatoryState();
  const { nextState, purgedCount } = cascadeUnlearnTag(s0, 'retention_tag: pii_user42');
  assert.ok(purgedCount >= 1);
  assert.equal(
    nextState.episodes.some((ep) => ep.tags.includes('pii_user42')),
    false
  );
  assert.equal(nextState.unlearnCertificates[0].tag, 'pii_user42');
  assert.equal(nextState.unlearnCertificates[0].residualReconstructability, '0.00');
});

test('reconsolidateEpisode blocks untrusted updates and updates matching triples when trusted', () => {
  const s0 = createInitialObservatoryState();
  const blocked = reconsolidateEpisode(s0, {
    traceId: 'tr_seq_412',
    subject: 'valve_v14',
    predicate: 'cause',
    object: 'spoofed',
    trustedInternal: false,
  });
  assert.equal(blocked.accepted, false);

  const ok = reconsolidateEpisode(s0, {
    traceId: 'tr_seq_412',
    subject: 'valve_v14',
    predicate: 'cause',
    object: 'stabilized_v2',
    trustedInternal: true,
  });
  assert.equal(ok.accepted, true);
  const updatedEp = ok.nextState.episodes.find((e) => e.traceId === 'tr_seq_412');
  assert.equal(
    updatedEp?.triples.find((t) => t.subject === 'valve_v14' && t.predicate === 'cause')?.object,
    'stabilized_v2'
  );
});

test('sleep replay, safe pruning, cue recall, and policy selection work deterministically', () => {
  const s0 = createInitialObservatoryState();
  const sleep = runSleepReplay(s0);
  assert.ok(sleep.consolidatedCount >= 1);
  assert.ok(sleep.nextState.nsmNodeCount > s0.nsmNodeCount);

  const pruned = executeSafePruning(s0);
  assert.ok(pruned.prunedCount >= 1);
  // Safety-critical episode must survive pruning
  assert.ok(pruned.nextState.episodes.some((e) => e.traceId === 'tr_seq_412'));

  const recall = recallEpisodeByCue(s0, 'Why did pressure drop in B2?');
  assert.equal(recall.verified, true);
  assert.equal(recall.episode?.traceId, 'tr_seq_412');

  const pol = selectMatchingPolicy(s0, ['port_9443', 'ingress_tls']);
  assert.equal(pol.policyId, 'pol_tls_port_update');

  const extracted = extractTriplesFromText('Das Auto parkt auf lot_14.');
  assert.equal(extracted[0]?.subject, 'auto');
});
