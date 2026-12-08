import { useState } from 'react';
import { Send, ShieldAlert, ShieldCheck } from 'lucide-react';
import type { ConnectedAgent } from '../../engine/synapseEngine';

interface DetachedSessionWindowProps {
  sessionId: string;
  agent: ConnectedAgent | undefined;
  onEncodeEpisode: (params: {
    text: string;
    sourceOrigin: string;
    sourceTrustTier: number;
    trustedInternal: boolean;
  }) => { traceId: string | null; tripleCount: number };
  onToggleQuarantine: (agentId: string) => void;
  onNotify: (msg: string) => void;
}

export function DetachedSessionWindow({
  sessionId,
  agent,
  onEncodeEpisode,
  onToggleQuarantine,
  onNotify,
}: DetachedSessionWindowProps) {
  const [noteText, setNoteText] = useState('');
  const [sessionEvents, setSessionEvents] = useState<string[]>([
    `Sitzung "${agent?.name ?? sessionId}" in eigenes Fenster ausgelöst (Hermes Multi-Window).`,
  ]);

  function handleSendMemory(e: React.FormEvent) {
    e.preventDefault();
    if (!noteText.trim()) return;
    const res = onEncodeEpisode({
      text: noteText.trim(),
      sourceOrigin: agent?.name ?? sessionId,
      sourceTrustTier: agent?.sourceTrustTier ?? 0.8,
      trustedInternal: (agent?.sourceTrustTier ?? 0.8) >= 0.75 && !agent?.quarantined,
    });
    const entry = res.traceId
      ? `Gespeichert als ${res.traceId} (${res.tripleCount} Tripel)`
      : 'Gespeichert als episodischer Kontext';
    setSessionEvents((prev) => [...prev, entry]);
    setNoteText('');
    onNotify(entry);
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="p-3 rounded-[6px] bg-surface-container-low border border-outline-variant flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-col gap-0.5">
          <span className="text-[13px] font-semibold text-on-surface">
            {agent?.name ?? `Sitzung ${sessionId}`}
          </span>
          <span className="font-mono text-[11px] text-on-surface-variant">
            {agent?.modelLabel ?? 'Hermes Detached Session'} · Trust:{' '}
            {(agent?.sourceTrustTier ?? 0.8).toFixed(2)}
          </span>
        </div>

        {agent && (
          <button
            type="button"
            onClick={() => onToggleQuarantine(agent.id)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[5px] border text-[11px] font-medium cursor-pointer ${
              agent.quarantined
                ? 'bg-quarantined-container border-quarantined text-on-quarantined-container'
                : 'bg-verified-container border-verified text-on-verified-container'
            }`}
          >
            {agent.quarantined ? (
              <>
                <ShieldAlert className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Quarantäne aktiv</span>
              </>
            ) : (
              <>
                <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Vertrauenswürdig</span>
              </>
            )}
          </button>
        )}
      </div>

      <div className="bg-surface-container-low border border-outline-variant rounded-[6px] p-3 max-h-48 overflow-y-auto font-mono text-[11px] flex flex-col gap-1.5">
        {sessionEvents.map((ev, idx) => (
          <div key={idx} className="text-on-surface">
            {ev}
          </div>
        ))}
      </div>

      <form onSubmit={handleSendMemory} className="flex items-center gap-2">
        <label htmlFor={`detached-input-${sessionId}`} className="sr-only">
          Sitzungs-Notiz in Gedächtnis schreiben
        </label>
        <input
          id={`detached-input-${sessionId}`}
          type="text"
          value={noteText}
          onChange={(e) => setNoteText(e.target.value)}
          placeholder="Fakt oder Episode direkt aus diesem Fenster speichern..."
          className="flex-1 bg-surface-container-low border border-outline-variant rounded-[6px] px-3 py-1.5 text-[12px] text-on-surface focus:border-primary focus:outline-none"
        />
        <button
          type="submit"
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[6px] bg-primary text-on-primary text-[12px] font-medium cursor-pointer"
        >
          <Send className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Senden</span>
        </button>
      </form>
    </div>
  );
}
