export type TargetOS = 'macos' | 'linux' | 'windows';

export type SetupTab = 'desktop' | 'claude_code' | 'github';

export const RELEASE_VERSION = 'v2.1.0';

export const GITHUB_TOPICS = [
  'ai-memory',
  'continual-learning',
  'mcp-server',
  'computational-neuroscience',
  'fastapi',
  'sparse-distributed-representations',
  'machine-unlearning',
] as const;

export interface RepoChecklistItem {
  id: string;
  fileName: string;
  summaryDe: string;
  ready: boolean;
}

export const REPO_CHECKLIST_ITEMS: RepoChecklistItem[] = [
  {
    id: 'gitignore',
    fileName: '.gitignore',
    summaryDe: 'Schützt .venv/, *.pkl, synapse_state.pkl*, node_modules/ & .env',
    ready: true,
  },
  {
    id: 'requirements',
    fileName: 'requirements.txt',
    summaryDe: 'fastapi, uvicorn, mcp, pydantic, httpx, psutil',
    ready: true,
  },
  {
    id: 'license',
    fileName: 'LICENSE',
    summaryDe: 'MIT-Lizenz · Copyright (c) 2026 Project-FJP',
    ready: true,
  },
  {
    id: 'readme',
    fileName: 'README.md',
    summaryDe: 'Englische GitHub-Doku für Vite/src/, FastAPI & Claude MCP (v2.1.0)',
    ready: true,
  },
];

export const CORE_MCP_TOOLS = [
  { name: 'remember_episode', descDe: 'Strukturierte Fakten-Tripel speichern' },
  { name: 'remember_text', descDe: 'Freitext-Extraktion (Standard: unverified)' },
  { name: 'recall_memory', descDe: 'CA3-Pattern-Completion aus Teil-Cues' },
  { name: 'run_sleep_cycle', descDe: 'Offline-Replay in den Neokortex' },
  { name: 'forget_tag', descDe: 'Deterministisches Cascade-Unlearning' },
  { name: 'get_memory_state', descDe: 'Live-Metriken & Konfliktstatus lesen' },
  { name: 'correct_or_update_episode', descDe: 'Episode labilisieren & rekonsolidieren' },
  { name: 'select_action_policy', descDe: 'Prozedurale BGPM-Policy abrufen' },
] as const;

export function getDefaultRepoPath(os: TargetOS): string {
  switch (os) {
    case 'macos':
      return '/Users/dev/SYNAPSE-CLS-0.01';
    case 'linux':
      return '/home/dev/SYNAPSE-CLS-0.01';
    case 'windows':
      return 'C:\\Users\\dev\\SYNAPSE-CLS-0.01';
  }
}

export function normalizeRepoPath(os: TargetOS, rawPath: string): string {
  const trimmed = rawPath.trim();
  if (!trimmed) {
    return getDefaultRepoPath(os);
  }
  if (os === 'windows') {
    const withBackslashes = trimmed.replace(/\//g, '\\').replace(/\\+$/, '');
    return withBackslashes || getDefaultRepoPath('windows');
  }
  const withForwardSlashes = trimmed.replace(/\\/g, '/').replace(/\/+$/, '');
  return withForwardSlashes || getDefaultRepoPath(os);
}

export function getClaudePaths(os: TargetOS): {
  configPath: string;
  logPath: string;
  pythonBinRel: string;
  venvActivateCmd: string;
} {
  switch (os) {
    case 'macos':
      return {
        configPath: '~/Library/Application Support/Claude/claude_desktop_config.json',
        logPath: '~/Library/Logs/Claude/mcp-server-synapse-cls.log',
        pythonBinRel: '.venv/bin/python',
        venvActivateCmd: 'source .venv/bin/activate',
      };
    case 'linux':
      return {
        configPath: '~/.config/Claude/claude_desktop_config.json',
        logPath: '~/.config/Claude/logs/mcp-server-synapse-cls.log',
        pythonBinRel: '.venv/bin/python',
        venvActivateCmd: 'source .venv/bin/activate',
      };
    case 'windows':
      return {
        configPath: '%APPDATA%\\Claude\\claude_desktop_config.json',
        logPath: '%LOCALAPPDATA%\\Claude\\logs\\mcp-server-synapse-cls.log',
        pythonBinRel: '.venv\\Scripts\\python.exe',
        venvActivateCmd: '.venv\\Scripts\\Activate.ps1',
      };
  }
}

function joinOsPath(os: TargetOS, base: string, rel: string): string {
  const sep = os === 'windows' ? '\\' : '/';
  return `${base}${sep}${rel}`;
}

function quoteIfNeeded(value: string): string {
  return /\s/.test(value) ? `"${value}"` : value;
}

export function buildClaudeDesktopConfig(
  os: TargetOS,
  rawRepoPath: string,
  includeMcpMode: boolean
): string {
  const base = normalizeRepoPath(os, rawRepoPath);
  const { pythonBinRel } = getClaudePaths(os);
  const command = joinOsPath(os, base, pythonBinRel);
  const serverScript = joinOsPath(os, base, 'synapse_server.py');
  const args = includeMcpMode ? [serverScript, '--mode', 'mcp'] : [serverScript];

  return JSON.stringify(
    {
      mcpServers: {
        'synapse-cls': {
          command,
          args,
        },
      },
    },
    null,
    2
  );
}

export function buildClaudeCodeCommand(
  os: TargetOS,
  rawRepoPath: string,
  includeMcpMode: boolean
): string {
  const base = normalizeRepoPath(os, rawRepoPath);
  const { pythonBinRel } = getClaudePaths(os);
  const command = quoteIfNeeded(joinOsPath(os, base, pythonBinRel));
  const serverScript = quoteIfNeeded(joinOsPath(os, base, 'synapse_server.py'));
  const tail = includeMcpMode ? ' --mode mcp' : '';
  return `claude mcp add synapse-cls -s user -- ${command} ${serverScript}${tail}`;
}

export function buildVenvQuickstartCommands(os: TargetOS): string {
  const { venvActivateCmd } = getClaudePaths(os);
  return [
    'git clone https://github.com/Project-FJP/SYNAPSE-CLS-0.01.git',
    'cd SYNAPSE-CLS-0.01',
    'python3 -m venv .venv',
    venvActivateCmd,
    'pip install -r requirements.txt',
    'python3 synapse_cls.py',
  ].join('\n');
}

export function buildGitHubPushCommands(): string {
  return [
    'git add .gitignore requirements.txt LICENSE README.md package.json src/',
    `git commit -m "release(${RELEASE_VERSION}): add MIT license, requirements.txt, README & Claude setup generator"`,
    'git push origin main',
  ].join('\n');
}

export function buildGitHubReleaseNotes(version: string = RELEASE_VERSION): string {
  return [
    `## SYNAPSE-CLS ${version}`,
    '',
    '### Highlights',
    '- **SYNAPSE-CLS v2.1 Core (`synapse_cls.py`):** Sparse SDR memory kernel with hippocampal CA3 pattern completion, neocortical semantic consolidation, basal ganglia procedural policies, and deterministic GDPR cascade unlearning.',
    '- **FastAPI + FastMCP Server (`synapse_server.py`):** Atomic persistence (`os.replace`), thread-safe locking, LLM-to-triple extraction, REST telemetry endpoints, and 8 MCP tools for Claude Desktop / Claude Code.',
    '- **Observatory UI (`src/`):** 5-view clinical observability console with Cognitive Overview, Retrieval & Source Audit, Consolidation & Pruning, Connected AI Agents (MCP) including interactive Claude Setup Generator, and Trace Simulator.',
    '- **Repository Readiness:** Hardened `.gitignore`, `requirements.txt`, MIT `LICENSE` (Project-FJP), and full English `README.md`.',
  ].join('\n');
}
