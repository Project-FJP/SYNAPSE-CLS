import React, { useRef } from 'react';
import { ExternalLink, Maximize2, Minimize2, Minus, X } from 'lucide-react';
import type { DesktopWindowState } from '../core/types';

interface WindowFrameProps {
  win: DesktopWindowState;
  isActive: boolean;
  isCompactViewport: boolean;
  popoutUrl?: string;
  onFocus: (id: string) => void;
  onClose: (id: string) => void;
  onMinimize: (id: string) => void;
  onToggleMaximize: (id: string) => void;
  onMove: (id: string, x: number, y: number) => void;
  onResize: (id: string, width: number, height: number) => void;
  onPopoutWindow?: (win: DesktopWindowState) => void;
  onContextMenu?: (e: React.MouseEvent, win: DesktopWindowState) => void;
  children: React.ReactNode;
}

export function WindowFrame({
  win,
  isActive,
  isCompactViewport,
  popoutUrl,
  onFocus,
  onClose,
  onMinimize,
  onToggleMaximize,
  onMove,
  onResize,
  onPopoutWindow,
  onContextMenu,
  children,
}: WindowFrameProps) {
  const dragOriginRef = useRef<{ startX: number; startY: number; winX: number; winY: number } | null>(null);
  const resizeOriginRef = useRef<{
    startX: number;
    startY: number;
    winW: number;
    winH: number;
  } | null>(null);

  if (!win.isOpen || win.isMinimized) {
    return null;
  }

  function handleTitlePointerDown(e: React.PointerEvent<HTMLDivElement>) {
    if (isCompactViewport || win.isMaximized) return;
    if ((e.target as HTMLElement).closest('button, a')) return;
    e.preventDefault();
    onFocus(win.id);
    dragOriginRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      winX: win.x,
      winY: win.y,
    };

    const handleMove = (ev: PointerEvent) => {
      const origin = dragOriginRef.current;
      if (!origin) return;
      onMove(win.id, origin.winX + (ev.clientX - origin.startX), origin.winY + (ev.clientY - origin.startY));
    };

    const handleUp = () => {
      dragOriginRef.current = null;
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleUp);
    };

    window.addEventListener('pointermove', handleMove);
    window.addEventListener('pointerup', handleUp);
  }

  function handleResizePointerDown(e: React.PointerEvent<HTMLDivElement>) {
    if (isCompactViewport || win.isMaximized) return;
    e.preventDefault();
    e.stopPropagation();
    onFocus(win.id);
    resizeOriginRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      winW: win.width,
      winH: win.height,
    };

    const handleMove = (ev: PointerEvent) => {
      const origin = resizeOriginRef.current;
      if (!origin) return;
      onResize(win.id, origin.winW + (ev.clientX - origin.startX), origin.winH + (ev.clientY - origin.startY));
    };

    const handleUp = () => {
      resizeOriginRef.current = null;
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleUp);
    };

    window.addEventListener('pointermove', handleMove);
    window.addEventListener('pointerup', handleUp);
  }

  const desktopStyle: React.CSSProperties = isCompactViewport
    ? {}
    : win.isMaximized
      ? {
          position: 'absolute',
          left: 8,
          top: 8,
          right: 8,
          bottom: 8,
          zIndex: win.zIndex,
        }
      : {
          position: 'absolute',
          left: win.x,
          top: win.y,
          width: win.width,
          height: win.height,
          zIndex: win.zIndex,
        };

  return (
    <section
      aria-label={win.title}
      data-testid={`window-${win.id}`}
      data-window-active={isActive ? 'true' : 'false'}
      style={desktopStyle}
      onMouseDown={() => onFocus(win.id)}
      className={`flex flex-col rounded-[8px] bg-surface-container-low border transition-colors ${
        isActive ? 'border-primary shadow-[0_12px_36px_rgba(0,0,0,0.55)]' : 'border-outline shadow-[0_6px_20px_rgba(0,0,0,0.35)]'
      } ${isCompactViewport ? 'w-full min-h-[420px]' : ''} overflow-hidden`}
    >
      {/* Window Title Bar (Drag Handle) */}
      <div
        onPointerDown={handleTitlePointerDown}
        onDoubleClick={() => {
          if (!isCompactViewport) onToggleMaximize(win.id);
        }}
        onContextMenu={(e) => {
          if (onContextMenu) onContextMenu(e, win);
        }}
        className={`flex items-center justify-between gap-2 px-3 py-2 border-b select-none shrink-0 ${
          isActive
            ? 'bg-surface-container border-outline text-on-surface'
            : 'bg-surface border-outline-variant text-on-surface-variant'
        } ${!isCompactViewport && !win.isMaximized ? 'cursor-move' : ''}`}
      >
        <div className="flex items-center gap-2.5 flex-1 min-w-0 overflow-hidden">
          <span
            className={`w-2 h-2 rounded-[2px] shrink-0 ${isActive ? 'bg-primary' : 'bg-outline'}`}
            aria-hidden="true"
          />
          <div className="flex items-baseline gap-2 flex-1 min-w-0 overflow-hidden">
            <h2 className="text-[12px] font-semibold tracking-tight truncate">{win.title}</h2>
            <span className="hidden sm:inline text-[11px] text-on-surface-variant truncate min-w-0">
              {win.subtitle}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {onPopoutWindow && (
            <button
              type="button"
              onClick={() => onPopoutWindow(win)}
              aria-label={`${win.title} in eigenes Fenster lösen`}
              title="In eigenes Fenster lösen (Hermes / Multi-Window)"
              className="p-1 rounded-[4px] text-on-surface-variant hover:text-primary hover:bg-surface-container-high transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
            >
              <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          )}
          {popoutUrl && (
            <a
              href={popoutUrl}
              target="_blank"
              rel="noopener noreferrer"
              aria-label={`${win.title} im separaten Browser-Fenster öffnen`}
              title="Als separates Browser-/OS-Fenster öffnen"
              className="hidden sm:inline-flex p-1 rounded-[4px] text-on-surface-variant hover:text-primary hover:bg-surface-container-high transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary"
            >
              <Maximize2 className="w-3 h-3 rotate-45" aria-hidden="true" />
            </a>
          )}
          <button
            type="button"
            onClick={() => onMinimize(win.id)}
            aria-label={`${win.title} minimieren`}
            title="Minimieren"
            className="p-1 rounded-[4px] text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
          >
            <Minus className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
          {!isCompactViewport && (
            <button
              type="button"
              onClick={() => onToggleMaximize(win.id)}
              aria-label={win.isMaximized ? `${win.title} wiederherstellen` : `${win.title} maximieren`}
              title={win.isMaximized ? 'Wiederherstellen' : 'Maximieren'}
              className="p-1 rounded-[4px] text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
            >
              {win.isMaximized ? (
                <Minimize2 className="w-3.5 h-3.5" aria-hidden="true" />
              ) : (
                <Maximize2 className="w-3.5 h-3.5" aria-hidden="true" />
              )}
            </button>
          )}
          <button
            type="button"
            onClick={() => onClose(win.id)}
            aria-label={`${win.title} schließen`}
            title="Schließen"
            className="p-1 rounded-[4px] text-on-surface-variant hover:text-quarantined hover:bg-quarantined-container transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
          >
            <X className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Window Body */}
      <div className="flex-1 min-h-0 overflow-y-auto p-4 bg-surface">{children}</div>

      {/* Resize Corner Handle */}
      {!isCompactViewport && !win.isMaximized && (
        <div
          role="separator"
          aria-label={`${win.title} skalieren`}
          onPointerDown={handleResizePointerDown}
          title="Größe ändern"
          className="absolute bottom-0 right-0 w-4 h-4 cursor-nwse-resize flex items-end justify-end p-0.5 text-outline hover:text-primary"
        >
          <svg viewBox="0 0 12 12" className="w-3 h-3" aria-hidden="true">
            <path d="M11 3L3 11M11 7L7 11" stroke="currentColor" strokeWidth="1.5" />
          </svg>
        </div>
      )}
    </section>
  );
}
