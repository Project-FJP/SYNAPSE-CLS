import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_OBSERVATORY_SETTINGS, validateObservatorySettings } from './settingsValidator';

test('validateObservatorySettings accepts and normalizes valid configuration', () => {
  const res = validateObservatorySettings({
    adapterMode: 'hermes',
    backendUrl: 'http://127.0.0.1:8000/',
    refreshIntervalMs: 3000,
    pruneRetentionThreshold: 0.3,
    maxPruningErrorDelta: 0.04,
    wmCapacity: 24,
    logRetentionLimit: 750,
    exportSubdir: 'custom_exports',
  });
  assert.equal(res.valid, true);
  assert.deepEqual(res.errors, {});
  assert.equal(res.normalized.backendUrl, 'http://127.0.0.1:8000');
  assert.equal(res.normalized.adapterMode, 'hermes');
});

test('validateObservatorySettings rejects invalid URLs, out-of-range metrics, and path traversal subdirs', () => {
  const res = validateObservatorySettings({
    ...DEFAULT_OBSERVATORY_SETTINGS,
    backendUrl: 'ftp://invalid-host',
    refreshIntervalMs: 100,
    pruneRetentionThreshold: 0.99,
    maxPruningErrorDelta: 0.5,
    wmCapacity: 2,
    logRetentionLimit: 10,
    exportSubdir: '../escape',
  });

  assert.equal(res.valid, false);
  assert.ok(res.errors.backendUrl);
  assert.ok(res.errors.refreshIntervalMs);
  assert.ok(res.errors.pruneRetentionThreshold);
  assert.ok(res.errors.maxPruningErrorDelta);
  assert.ok(res.errors.wmCapacity);
  assert.ok(res.errors.logRetentionLimit);
  assert.ok(res.errors.exportSubdir);
});
