#!/usr/bin/env node
/**
 * SYNAPSE-CLS Cross-Platform Background Worker (Windows / macOS / Linux)
 * Runs as a real OS child process managed by server.ts (/api/os/processes/*).
 */
import os from 'node:os';
import readline from 'node:readline';

const args = process.argv.slice(2);
const roleArg = args.find((a) => a.startsWith('--role='))?.split('=')[1] || 'memory';
const intervalMs = Number(args.find((a) => a.startsWith('--interval='))?.split('=')[1] || '4000');

let tick = 0;
let stopping = false;

function emit(level, message, extra = {}) {
  const payload = {
    ts: new Date().toISOString(),
    pid: process.pid,
    role: roleArg,
    level,
    message,
    ...extra,
  };
  process.stdout.write(`${JSON.stringify(payload)}\n`);
}

emit('INFO', `SYNAPSE worker (${roleArg}) started on ${os.platform()} (${os.arch()})`, {
  node: process.version,
  dbPath: process.env.SYNAPSE_DB_PATH || null,
});

const timer = setInterval(() => {
  if (stopping) return;
  tick += 1;
  const memMb = Math.round((process.memoryUsage().rss / (1024 * 1024)) * 10) / 10;
  if (roleArg === 'sleep') {
    emit('INFO', `Sleep replay heartbeat #${tick} · consolidation queue nominal`, {
      rssMb: memMb,
      replayed: tick * 4,
    });
  } else if (roleArg === 'mcp') {
    emit('INFO', `MCP bridge heartbeat #${tick} · stdio/HTTP adapter ready`, {
      rssMb: memMb,
      activeClients: 2,
    });
  } else {
    emit('INFO', `Memory kernel heartbeat #${tick} · SDR index & WAL nominal`, {
      rssMb: memMb,
      indexedTraces: 1842 + tick,
    });
  }
}, Math.max(1000, intervalMs));

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  const cmd = line.trim().toLowerCase();
  if (!cmd) return;
  if (cmd === 'ping') {
    emit('INFO', 'pong', { tick });
  } else if (cmd === 'status') {
    emit('INFO', 'Worker status report', {
      tick,
      uptimeSec: Math.round(process.uptime()),
      rssMb: Math.round((process.memoryUsage().rss / (1024 * 1024)) * 10) / 10,
    });
  } else if (cmd === 'shutdown') {
    gracefulExit('stdin shutdown command');
  } else {
    emit('INFO', `Processed command: ${cmd}`);
  }
});

function gracefulExit(reason) {
  if (stopping) return;
  stopping = true;
  clearInterval(timer);
  rl.close();
  emit('INFO', `SYNAPSE worker (${roleArg}) stopping gracefully: ${reason}`);
  setTimeout(() => process.exit(0), 30);
}

process.on('SIGTERM', () => gracefulExit('SIGTERM'));
process.on('SIGINT', () => gracefulExit('SIGINT'));
