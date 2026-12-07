import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildClaudeCodeCommand,
  buildClaudeDesktopConfig,
  buildGitHubReleaseNotes,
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

test('buildClaudeDesktopConfig emits valid JSON with escaped Windows paths and optional --mode mcp', () => {
  const winJson = buildClaudeDesktopConfig('windows', 'C:\\dev\\SYNAPSE-CLS-0.01\\', true);
  const parsedWin = JSON.parse(winJson) as {
    mcpServers: { 'synapse-cls': { command: string; args: string[] } };
  };
  assert.equal(parsedWin.mcpServers['synapse-cls'].command, 'C:\\dev\\SYNAPSE-CLS-0.01\\.venv\\Scripts\\python.exe');
  assert.deepEqual(parsedWin.mcpServers['synapse-cls'].args, [
    'C:\\dev\\SYNAPSE-CLS-0.01\\synapse_server.py',
    '--mode',
    'mcp',
  ]);

  const macNoFlag = buildClaudeDesktopConfig('macos', '/Users/dev/SYNAPSE-CLS-0.01', false);
  const parsedMac = JSON.parse(macNoFlag) as {
    mcpServers: { 'synapse-cls': { command: string; args: string[] } };
  };
  assert.equal(parsedMac.mcpServers['synapse-cls'].command, '/Users/dev/SYNAPSE-CLS-0.01/.venv/bin/python');
  assert.deepEqual(parsedMac.mcpServers['synapse-cls'].args, ['/Users/dev/SYNAPSE-CLS-0.01/synapse_server.py']);
});

test('buildClaudeCodeCommand formats CLI command and quotes paths containing spaces', () => {
  const cmd = buildClaudeCodeCommand('macos', '/Users/My Name/SYNAPSE-CLS-0.01', true);
  assert.equal(
    cmd,
    'claude mcp add synapse-cls -s user -- "/Users/My Name/SYNAPSE-CLS-0.01/.venv/bin/python" "/Users/My Name/SYNAPSE-CLS-0.01/synapse_server.py" --mode mcp'
  );

  const cmdNoMode = buildClaudeCodeCommand('linux', '/opt/synapse', false);
  assert.equal(
    cmdNoMode,
    'claude mcp add synapse-cls -s user -- /opt/synapse/.venv/bin/python /opt/synapse/synapse_server.py'
  );
});

test('getClaudePaths, GITHUB_TOPICS, and release notes reflect v2.1.0 configuration', () => {
  assert.equal(RELEASE_VERSION, 'v2.1.0');
  assert.equal(getClaudePaths('windows').configPath, '%APPDATA%\\Claude\\claude_desktop_config.json');
  assert.ok(GITHUB_TOPICS.includes('mcp-server'));
  const notes = buildGitHubReleaseNotes();
  assert.match(notes, /SYNAPSE-CLS v2\.1\.0/);
  assert.match(notes, /synapse_server\.py/);
});
