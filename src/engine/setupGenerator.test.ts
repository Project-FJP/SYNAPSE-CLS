import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildClaudeCodeCommand,
  buildClaudeDesktopConfig,
  buildGitHubReleaseNotes,
  buildVenvQuickstartCommands,
  getClaudePaths,
  GITHUB_TOPICS,
  normalizeRepoPath,
  RELEASE_VERSION,
} from './setupGenerator.ts';

test('normalizeRepoPath strips trailing separators and normalizes OS slashes', () => {
  assert.equal(normalizeRepoPath('macos', '/Users/alice/SYNAPSE-CLS-0.01///'), '/Users/alice/SYNAPSE-CLS-0.01');
  assert.equal(
    normalizeRepoPath('windows', 'C:/Users/alice/SYNAPSE-CLS-0.01/'),
    'C:\\Users\\alice\\SYNAPSE-CLS-0.01'
  );
  assert.equal(normalizeRepoPath('linux', ''), '/home/dev/SYNAPSE-CLS-0.01');
});

test('buildClaudeDesktopConfig emits valid JSON pointing to python -m synapse_cls with --db-path', () => {
  const winJson = buildClaudeDesktopConfig('windows', 'C:\\dev\\SYNAPSE-CLS-0.01\\', true);
  const parsedWin = JSON.parse(winJson) as {
    mcpServers: { 'synapse-cls': { command: string; args: string[] } };
  };
  assert.equal(parsedWin.mcpServers['synapse-cls'].command, 'C:\\dev\\SYNAPSE-CLS-0.01\\.venv\\Scripts\\python.exe');
  assert.deepEqual(parsedWin.mcpServers['synapse-cls'].args, [
    '-m',
    'synapse_cls',
    '--mode',
    'mcp',
    '--db-path',
    'C:\\dev\\SYNAPSE-CLS-0.01\\synapse_memory.db',
  ]);

  const macNoFlag = buildClaudeDesktopConfig('macos', '/Users/dev/SYNAPSE-CLS-0.01', false);
  const parsedMac = JSON.parse(macNoFlag) as {
    mcpServers: { 'synapse-cls': { command: string; args: string[] } };
  };
  assert.equal(parsedMac.mcpServers['synapse-cls'].command, '/Users/dev/SYNAPSE-CLS-0.01/.venv/bin/python');
  assert.deepEqual(parsedMac.mcpServers['synapse-cls'].args, [
    '-m',
    'synapse_cls',
    '--db-path',
    '/Users/dev/SYNAPSE-CLS-0.01/synapse_memory.db',
  ]);
});

test('buildClaudeCodeCommand formats -m synapse_cls CLI command and quotes paths containing spaces', () => {
  const cmd = buildClaudeCodeCommand('macos', '/Users/My Name/SYNAPSE-CLS-0.01', true);
  assert.equal(
    cmd,
    'claude mcp add synapse-cls -s user -- "/Users/My Name/SYNAPSE-CLS-0.01/.venv/bin/python" -m synapse_cls --mode mcp --db-path "/Users/My Name/SYNAPSE-CLS-0.01/synapse_memory.db"'
  );

  const cmdNoMode = buildClaudeCodeCommand('linux', '/opt/synapse', false);
  assert.equal(
    cmdNoMode,
    'claude mcp add synapse-cls -s user -- /opt/synapse/.venv/bin/python -m synapse_cls --db-path /opt/synapse/synapse_memory.db'
  );
});

test('getClaudePaths, quickstart commands, GITHUB_TOPICS, and release notes reflect v5.0.0 configuration', () => {
  assert.equal(RELEASE_VERSION, 'v5.0.0');
  assert.equal(getClaudePaths('windows').configPath, '%APPDATA%\\Claude\\claude_desktop_config.json');
  assert.ok(GITHUB_TOPICS.includes('mcp-server'));

  const quickstart = buildVenvQuickstartCommands('linux');
  assert.match(quickstart, /pip install -e "\.\/synapse_cls\[api,mcp\]"/);
  assert.match(quickstart, /python -m synapse_cls --mode selftest/);

  const notes = buildGitHubReleaseNotes();
  assert.match(notes, /SYNAPSE-CLS v5\.0\.0/);
  assert.match(notes, /python -m synapse_cls/);
});
