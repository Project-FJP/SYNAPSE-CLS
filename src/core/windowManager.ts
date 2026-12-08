import type { DesktopWindowState, WindowKind } from './types';

export interface ViewportBounds {
  width: number;
  height: number;
}

const DEFAULT_VIEWPORT: ViewportBounds = { width: 1380, height: 780 };

export const CORE_WINDOW_KINDS: WindowKind[] = [
  'main',
  'dashboard',
  'sessions',
  'logs',
  'settings',
  'diagnostics',
];

export function createDefaultWindows(viewport: ViewportBounds = DEFAULT_VIEWPORT): DesktopWindowState[] {
  const vw = Math.max(760, viewport.width);
  const vh = Math.max(520, viewport.height);
  const leftW = Math.min(820, Math.max(560, Math.round(vw * 0.57)));
  const rightW = Math.min(540, Math.max(400, vw - leftW - 36));
  const fullH = Math.max(460, vh - 24);

  return [
    {
      id: 'main',
      kind: 'main',
      title: 'Hauptfenster · SYNAPSE-CLS Observatory',
      subtitle: 'Kognitive Übersicht, Source-Audit, Konsolidierung & Trace-Simulator',
      x: 12,
      y: 12,
      width: leftW,
      height: fullH,
      minWidth: 520,
      minHeight: 360,
      isOpen: true,
      isMinimized: false,
      isMaximized: false,
      zIndex: 11,
    },
    {
      id: 'dashboard',
      kind: 'dashboard',
      title: 'Dashboard · Live-Metriken & Zeitreihen',
      subtitle: 'Echtzeit-Telemetrie, Filter, Zeitreihen & CSV/JSON-Export',
      x: 12 + leftW + 12,
      y: 12,
      width: rightW,
      height: Math.max(360, Math.round(fullH * 0.56)),
      minWidth: 420,
      minHeight: 300,
      isOpen: true,
      isMinimized: false,
      isMaximized: false,
      zIndex: 10,
    },
    {
      id: 'sessions',
      kind: 'sessions',
      title: 'Sitzungen & Agenten · Prozesssteuerung',
      subtitle: 'Hermes/Claude-Sitzungen & OS-Worker (Start, Stopp, Neustart)',
      x: 12 + leftW + 12,
      y: 12 + Math.round(fullH * 0.56) + 12,
      width: rightW,
      height: Math.max(260, fullH - Math.round(fullH * 0.56) - 12),
      minWidth: 420,
      minHeight: 250,
      isOpen: true,
      isMinimized: false,
      isMaximized: false,
      zIndex: 9,
    },
    {
      id: 'logs',
      kind: 'logs',
      title: 'Log & Terminal · Systemausgaben',
      subtitle: 'Strukturierte Zeitstempel-Logs, Suche, Befehle & Export',
      x: 96,
      y: 64,
      width: Math.min(820, vw - 140),
      height: Math.min(540, vh - 96),
      minWidth: 460,
      minHeight: 300,
      isOpen: false,
      isMinimized: false,
      isMaximized: false,
      zIndex: 8,
    },
    {
      id: 'settings',
      kind: 'settings',
      title: 'Einstellungen · Konfiguration & Adapter',
      subtitle: 'Dauerhafte Optionen, Validierung & Pfadverwaltung',
      x: 148,
      y: 84,
      width: Math.min(720, vw - 180),
      height: Math.min(560, vh - 110),
      minWidth: 440,
      minHeight: 340,
      isOpen: false,
      isMinimized: false,
      isMaximized: false,
      zIndex: 7,
    },
    {
      id: 'diagnostics',
      kind: 'diagnostics',
      title: 'Hilfe & Diagnose · System-Selbsttests',
      subtitle: 'Betriebssystem-Info, Dateisystem-/Prozesstests & Claude/Hermes-Setup',
      x: 190,
      y: 52,
      width: Math.min(840, vw - 220),
      height: Math.min(600, vh - 90),
      minWidth: 480,
      minHeight: 340,
      isOpen: false,
      isMinimized: false,
      isMaximized: false,
      zIndex: 6,
    },
  ];
}

export function getTopZIndex(windows: DesktopWindowState[]): number {
  return windows.reduce((max, w) => Math.max(max, w.zIndex), 10);
}

export function clampWindowToViewport(
  win: DesktopWindowState,
  viewport: ViewportBounds = DEFAULT_VIEWPORT
): DesktopWindowState {
  const vw = Math.max(360, viewport.width);
  const vh = Math.max(320, viewport.height);
  const width = Math.max(Math.min(win.minWidth, vw - 16), Math.min(win.width, vw - 16));
  const height = Math.max(Math.min(win.minHeight, vh - 16), Math.min(win.height, vh - 16));
  const x = Math.max(0, Math.min(win.x, Math.max(0, vw - Math.min(width, 160))));
  const y = Math.max(0, Math.min(win.y, Math.max(0, vh - 48)));
  return { ...win, x, y, width, height };
}

export function focusWindow(windows: DesktopWindowState[], windowId: string): DesktopWindowState[] {
  const nextZ = getTopZIndex(windows) + 1;
  return windows.map((w) =>
    w.id === windowId
      ? { ...w, isOpen: true, isMinimized: false, zIndex: nextZ }
      : w
  );
}

export function openOrFocusWindow(
  windows: DesktopWindowState[],
  windowId: string,
  viewport: ViewportBounds = DEFAULT_VIEWPORT
): DesktopWindowState[] {
  const nextZ = getTopZIndex(windows) + 1;
  return windows.map((w) => {
    if (w.id !== windowId) return w;
    return clampWindowToViewport({ ...w, isOpen: true, isMinimized: false, zIndex: nextZ }, viewport);
  });
}

export function closeWindow(windows: DesktopWindowState[], windowId: string): DesktopWindowState[] {
  const target = windows.find((w) => w.id === windowId);
  if (!target) return windows;
  if (target.kind === 'detached_session') {
    return windows.filter((w) => w.id !== windowId);
  }
  return windows.map((w) =>
    w.id === windowId ? { ...w, isOpen: false, isMinimized: false, isMaximized: false } : w
  );
}

export function toggleMinimizeWindow(windows: DesktopWindowState[], windowId: string): DesktopWindowState[] {
  const nextZ = getTopZIndex(windows) + 1;
  return windows.map((w) => {
    if (w.id !== windowId) return w;
    const nextMinimized = !w.isMinimized;
    return {
      ...w,
      isMinimized: nextMinimized,
      zIndex: nextMinimized ? w.zIndex : nextZ,
    };
  });
}

export function toggleMaximizeWindow(windows: DesktopWindowState[], windowId: string): DesktopWindowState[] {
  const nextZ = getTopZIndex(windows) + 1;
  return windows.map((w) =>
    w.id === windowId
      ? { ...w, isMaximized: !w.isMaximized, isMinimized: false, zIndex: nextZ }
      : w
  );
}

export function moveWindow(
  windows: DesktopWindowState[],
  windowId: string,
  x: number,
  y: number,
  viewport: ViewportBounds = DEFAULT_VIEWPORT
): DesktopWindowState[] {
  return windows.map((w) => {
    if (w.id !== windowId || w.isMaximized) return w;
    return clampWindowToViewport({ ...w, x, y }, viewport);
  });
}

export function resizeWindow(
  windows: DesktopWindowState[],
  windowId: string,
  width: number,
  height: number,
  viewport: ViewportBounds = DEFAULT_VIEWPORT
): DesktopWindowState[] {
  return windows.map((w) => {
    if (w.id !== windowId || w.isMaximized) return w;
    const clampedW = Math.max(w.minWidth, Math.min(width, Math.max(w.minWidth, viewport.width - w.x - 8)));
    const clampedH = Math.max(w.minHeight, Math.min(height, Math.max(w.minHeight, viewport.height - w.y - 8)));
    return { ...w, width: Math.round(clampedW), height: Math.round(clampedH) };
  });
}

export function cascadeWindows(
  windows: DesktopWindowState[],
  viewport: ViewportBounds = DEFAULT_VIEWPORT
): DesktopWindowState[] {
  const openWindows = windows.filter((w) => w.isOpen);
  let z = 10;
  let offset = 0;
  const openIds = new Set(openWindows.map((w) => w.id));
  return windows.map((w) => {
    if (!openIds.has(w.id)) return w;
    const x = 18 + offset * 34;
    const y = 16 + offset * 28;
    const width = Math.min(Math.max(w.minWidth, 680), viewport.width - x - 24);
    const height = Math.min(Math.max(w.minHeight, 480), viewport.height - y - 24);
    offset += 1;
    z += 1;
    return clampWindowToViewport(
      { ...w, x, y, width, height, isMinimized: false, isMaximized: false, zIndex: z },
      viewport
    );
  });
}

export function tileOpenWindows(
  windows: DesktopWindowState[],
  viewport: ViewportBounds = DEFAULT_VIEWPORT
): DesktopWindowState[] {
  const open = windows.filter((w) => w.isOpen && !w.isMinimized);
  if (open.length === 0) return windows;
  const cols = open.length === 1 ? 1 : open.length <= 4 ? 2 : 3;
  const rows = Math.ceil(open.length / cols);
  const pad = 10;
  const cellW = Math.max(320, Math.floor((viewport.width - pad * (cols + 1)) / cols));
  const cellH = Math.max(180, Math.floor((viewport.height - pad * (rows + 1)) / rows));

  const indexMap = new Map<string, number>();
  open.forEach((w, idx) => indexMap.set(w.id, idx));

  return windows.map((w) => {
    const idx = indexMap.get(w.id);
    if (idx === undefined) return w;
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    return {
      ...w,
      x: pad + col * (cellW + pad),
      y: pad + row * (cellH + pad),
      width: cellW,
      height: cellH,
      isMaximized: false,
    };
  });
}

export function openDetachedSessionWindow(
  windows: DesktopWindowState[],
  params: { sessionId: string; title: string; subtitle: string },
  viewport: ViewportBounds = DEFAULT_VIEWPORT
): { windows: DesktopWindowState[]; createdId: string } {
  const existing = windows.find((w) => w.kind === 'detached_session' && w.sessionId === params.sessionId);
  if (existing) {
    return {
      windows: openOrFocusWindow(windows, existing.id, viewport),
      createdId: existing.id,
    };
  }
  const detachedCount = windows.filter((w) => w.kind === 'detached_session').length;
  const id = `detached_${params.sessionId}_${Date.now().toString(36)}`;
  const nextZ = getTopZIndex(windows) + 1;
  const newWin = clampWindowToViewport(
    {
      id,
      kind: 'detached_session',
      title: params.title,
      subtitle: params.subtitle,
      x: 120 + (detachedCount % 5) * 32,
      y: 72 + (detachedCount % 5) * 28,
      width: Math.min(620, viewport.width - 160),
      height: Math.min(460, viewport.height - 120),
      minWidth: 380,
      minHeight: 280,
      isOpen: true,
      isMinimized: false,
      isMaximized: false,
      zIndex: nextZ,
      sessionId: params.sessionId,
    },
    viewport
  );
  return { windows: [...windows, newWin], createdId: id };
}

export function mergePersistedWindows(
  persisted: DesktopWindowState[] | null | undefined,
  viewport: ViewportBounds = DEFAULT_VIEWPORT
): DesktopWindowState[] {
  const defaults = createDefaultWindows(viewport);
  if (!Array.isArray(persisted) || persisted.length === 0) {
    return defaults;
  }
  const persistedMap = new Map(persisted.map((w) => [w.id, w]));
  const mergedCore = defaults.map((def) => {
    const saved = persistedMap.get(def.id);
    if (!saved) return def;
    return clampWindowToViewport(
      {
        ...def,
        x: Number.isFinite(saved.x) ? saved.x : def.x,
        y: Number.isFinite(saved.y) ? saved.y : def.y,
        width: Number.isFinite(saved.width) ? saved.width : def.width,
        height: Number.isFinite(saved.height) ? saved.height : def.height,
        isOpen: typeof saved.isOpen === 'boolean' ? saved.isOpen : def.isOpen,
        isMinimized: typeof saved.isMinimized === 'boolean' ? saved.isMinimized : def.isMinimized,
        isMaximized: typeof saved.isMaximized === 'boolean' ? saved.isMaximized : def.isMaximized,
        zIndex: Number.isFinite(saved.zIndex) ? saved.zIndex : def.zIndex,
      },
      viewport
    );
  });

  const detached = persisted
    .filter((w) => w.kind === 'detached_session' && w.isOpen)
    .map((w) => clampWindowToViewport(w, viewport));

  return [...mergedCore, ...detached];
}
