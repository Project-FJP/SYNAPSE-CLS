import type { HostAdapterMode } from '../core/types';
import { buildClaudeDesktopConfig, getClaudePaths, getDefaultRepoPath, type TargetOS } from '../engine/setupGenerator';

export interface HostPlatformAdapter {
  id: HostAdapterMode;
  label: string;
  tagline: string;
  supportsMultiWindowPopout: boolean;
  supportsSessionDetach: boolean;
  newWindowShortcut: string;
  transportProtocol: string;
  detectHostEnvironment: () => string;
  buildPopoutUrl: (windowId: string, sessionId?: string) => string;
  getIntegrationHint: (os: TargetOS, repoPath?: string) => string;
}

function getCurrentOriginSafe(): string {
  if (typeof window !== 'undefined' && window.location?.origin) {
    return window.location.origin;
  }
  return 'http://127.0.0.1:3000';
}

export const HOST_ADAPTERS: Record<HostAdapterMode, HostPlatformAdapter> = {
  standalone: {
    id: 'standalone',
    label: 'Standalone Desktop',
    tagline: 'Eigenständige Desktop-Konsole für Windows 10/11, macOS & Linux',
    supportsMultiWindowPopout: true,
    supportsSessionDetach: true,
    newWindowShortcut: 'Ctrl/Cmd + Shift + N',
    transportProtocol: 'Local Express OS-Bridge + Web/Electron Window Manager',
    detectHostEnvironment: () =>
      typeof navigator !== 'undefined' ? navigator.platform || 'Desktop Browser' : 'Node Runtime',
    buildPopoutUrl: (windowId, sessionId) => {
      const url = new URL(getCurrentOriginSafe());
      url.searchParams.set('adapter', 'standalone');
      url.searchParams.set('window', windowId);
      if (sessionId) url.searchParams.set('session', sessionId);
      return url.toString();
    },
    getIntegrationHint: (os) =>
      `Direktstart über lokalen Desktop-Launcher (${os === 'windows' ? 'SYNAPSE-Observatory.bat' : 'start.sh'}) auf Port 3000.`,
  },
  hermes: {
    id: 'hermes',
    label: 'Hermes Desktop',
    tagline: 'Mehrfenster-Workspace mit Sitzungs-Auslagerung & BroadcastChannel-Sync',
    supportsMultiWindowPopout: true,
    supportsSessionDetach: true,
    newWindowShortcut: 'Cmd/Ctrl + Shift + N',
    transportProtocol: 'Hermes Multi-Window IPC / BroadcastChannel + HTTP MCP',
    detectHostEnvironment: () =>
      typeof window !== 'undefined' && 'BroadcastChannel' in window
        ? 'Hermes Multi-Window Ready (BroadcastChannel)'
        : 'Hermes Fallback',
    buildPopoutUrl: (windowId, sessionId) => {
      const url = new URL(getCurrentOriginSafe());
      url.searchParams.set('adapter', 'hermes');
      url.searchParams.set('window', windowId);
      url.searchParams.set('detached', '1');
      if (sessionId) url.searchParams.set('session', sessionId);
      return url.toString();
    },
    getIntegrationHint: () =>
      'In Hermes Desktop lassen sich Sitzungen direkt über "Herauslösen" oder Cmd/Ctrl+Shift+N in eigene Fenster auslagern und synchron halten.',
  },
  claude: {
    id: 'claude',
    label: 'Claude Desktop / Code',
    tagline: 'MCP-stdio/HTTP-Adapter für Claude Desktop (Windows, macOS, Linux Beta)',
    supportsMultiWindowPopout: true,
    supportsSessionDetach: true,
    newWindowShortcut: 'Ctrl/Cmd + Shift + N',
    transportProtocol: 'FastMCP (stdio) + claude_desktop_config.json',
    detectHostEnvironment: () => 'Claude MCP Host Adapter',
    buildPopoutUrl: (windowId, sessionId) => {
      const url = new URL(getCurrentOriginSafe());
      url.searchParams.set('adapter', 'claude');
      url.searchParams.set('window', windowId);
      if (sessionId) url.searchParams.set('session', sessionId);
      return url.toString();
    },
    getIntegrationHint: (os, repoPath) => {
      const paths = getClaudePaths(os);
      const effectivePath = repoPath || getDefaultRepoPath(os);
      return `Konfigurationsdatei: ${paths.configPath} · MCP-Server verweist auf ${effectivePath}`;
    },
  },
};

export function getClaudeDesktopConfigForOs(os: TargetOS, repoPath?: string): string {
  return buildClaudeDesktopConfig(os, repoPath || getDefaultRepoPath(os), true);
}

export function detectTargetOsClient(): TargetOS {
  if (typeof navigator === 'undefined') return 'linux';
  const plat = `${navigator.platform} ${navigator.userAgent}`.toLowerCase();
  if (plat.includes('win')) return 'windows';
  if (plat.includes('mac')) return 'macos';
  return 'linux';
}
