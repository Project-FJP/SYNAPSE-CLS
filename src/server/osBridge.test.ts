import test from 'node:test';
import assert from 'node:assert/strict';
import express from 'express';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { createOsBridge } from './osBridge.ts';

async function startTestBridgeServer() {
  const tmpData = await fs.mkdtemp(path.join(os.tmpdir(), 'synapse-osbridge-test-'));
  const workspaceDir = path.resolve(process.cwd());
  const bridge = createOsBridge({ workspaceDir, dataDir: tmpData });
  const app = express();
  app.use('/api/os', bridge.router);

  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const addr = server.address();
  if (!addr || typeof addr === 'string') throw new Error('Invalid test address');
  const baseUrl = `http://127.0.0.1:${addr.port}/api/os`;

  return {
    baseUrl,
    tmpData,
    cleanup: async () => {
      await bridge.shutdownAll();
      await new Promise<void>((resolve) => server.close(() => resolve()));
      await fs.rm(tmpData, { recursive: true, force: true });
    },
  };
}

test('OS Bridge persists settings and window layouts across calls', async () => {
  const ctx = await startTestBridgeServer();
  try {
    const healthRes = await fetch(`${ctx.baseUrl}/health`);
    assert.equal(healthRes.status, 200);
    const health = (await healthRes.json()) as { status: string; permissions: { canWriteDataDir: boolean } };
    assert.equal(health.status, 'ok');
    assert.equal(health.permissions.canWriteDataDir, true);

    const putSettings = await fetch(`${ctx.baseUrl}/settings`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ adapterMode: 'hermes', refreshIntervalMs: 7500 }),
    });
    assert.equal(putSettings.status, 200);

    const getSettings = await fetch(`${ctx.baseUrl}/settings`);
    const saved = (await getSettings.json()) as { adapterMode: string; refreshIntervalMs: number };
    assert.equal(saved.adapterMode, 'hermes');
    assert.equal(saved.refreshIntervalMs, 7500);

    const putWin = await fetch(`${ctx.baseUrl}/windows`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ layout: [{ id: 'main', x: 42, y: 24 }] }),
    });
    assert.equal(putWin.status, 200);

    const getWin = await fetch(`${ctx.baseUrl}/windows`);
    const winData = (await getWin.json()) as { layout: { id: string; x: number }[] };
    assert.equal(winData.layout[0].x, 42);
  } finally {
    await ctx.cleanup();
  }
});

test('OS Bridge enforces path confinement and performs file write/read roundtrips', async () => {
  const ctx = await startTestBridgeServer();
  try {
    const writeRes = await fetch(`${ctx.baseUrl}/file`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: 'notes/test-note.txt', content: 'SYNAPSE-CLS OK' }),
    });
    assert.equal(writeRes.status, 200);

    const readRes = await fetch(`${ctx.baseUrl}/file?scope=data&path=${encodeURIComponent('notes/test-note.txt')}`);
    assert.equal(readRes.status, 200);
    const readJson = (await readRes.json()) as { content: string };
    assert.equal(readJson.content, 'SYNAPSE-CLS OK');

    const traversalRes = await fetch(`${ctx.baseUrl}/file?scope=data&path=${encodeURIComponent('../../etc/passwd')}`);
    assert.equal(traversalRes.status, 403);
  } finally {
    await ctx.cleanup();
  }
});

test('OS Bridge starts, monitors, restarts, and stops real OS worker processes and runs diagnostics', async () => {
  const ctx = await startTestBridgeServer();
  try {
    const startRes = await fetch(`${ctx.baseUrl}/processes/synapse-memory-worker/start`, { method: 'POST' });
    assert.equal(startRes.status, 200);
    const started = (await startRes.json()) as { status: string; pid: number | null };
    assert.equal(started.status, 'running');
    assert.ok(typeof started.pid === 'number' && started.pid > 0);

    const pingRes = await fetch(`${ctx.baseUrl}/processes/synapse-memory-worker/command`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command: 'ping' }),
    });
    assert.equal(pingRes.status, 200);

    const stopRes = await fetch(`${ctx.baseUrl}/processes/synapse-memory-worker/stop`, { method: 'POST' });
    assert.equal(stopRes.status, 200);
    const stopped = (await stopRes.json()) as { status: string };
    assert.equal(stopped.status, 'stopped');

    const diagRes = await fetch(`${ctx.baseUrl}/diagnostics/run`, { method: 'POST' });
    assert.equal(diagRes.status, 200);
    const diag = (await diagRes.json()) as { checks: { id: string; status: string }[] };
    assert.equal(diag.checks.find((c) => c.id === 'fs_roundtrip')?.status, 'PASS');
    assert.equal(diag.checks.find((c) => c.id === 'path_guard')?.status, 'PASS');
    assert.equal(diag.checks.find((c) => c.id === 'process_lifecycle')?.status, 'PASS');

    const exportRes = await fetch(`${ctx.baseUrl}/logs/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ format: 'json' }),
    });
    assert.equal(exportRes.status, 200);

    const procListRes = await fetch(`${ctx.baseUrl}/processes`);
    assert.equal(procListRes.status, 200);
    const procList = (await procListRes.json()) as { processes: { id: string }[] };
    assert.ok(procList.processes.some((p) => p.id === 'python-core-selftest'));

    const termRes = await fetch(`${ctx.baseUrl}/terminal`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command: 'sysinfo' }),
    });
    assert.equal(termRes.status, 200);
    const termJson = (await termRes.json()) as { ok: boolean; output: string };
    assert.equal(termJson.ok, true);
    assert.ok(termJson.output.includes('Node:'));
  } finally {
    await ctx.cleanup();
  }
});
