import { useState } from 'react';
import { Copy, HelpCircle, RefreshCw, ShieldAlert, Zap } from 'lucide-react';
import {
  recallEpisodeByCue,
  VERIFIED_SDR_PATTERN,
  type SynapseObservatoryState,
} from '../engine/synapseEngine';

interface LiveRecallResult {
  matchedTraceId: string | null;
  confidence: number;
  verified: boolean;
  gapRatioPct: number;
  summary: string;
  sourceOrigin: string;
  trustTier: number;
  sequenceEpoch: string;
  semanticBackend?: string;
}

interface RetrievalAuditProps {
  state: SynapseObservatoryState;
  onRecallText?: (query: string) => Promise<LiveRecallResult | null>;
  onReconsolidate: (params: {
    traceId: string;
    subject: string;
    predicate: string;
    object: string;
    trustedInternal: boolean;
  }) => { accepted: boolean; reason?: string };
  onNotify: (msg: string) => void;
}

export function RetrievalAudit({ state, onRecallText, onReconsolidate, onNotify }: RetrievalAuditProps) {
  const defaultEp = state.episodes[0];
  const [cueQuery, setCueQuery] = useState('Why did pressure drop in B2?');
  const [verified, setVerified] = useState(true);
  const [confidence, setConfidence] = useState(0.91);
  const [gapPct, setGapPct] = useState(8);
  const [sdrPattern, setSdrPattern] = useState<number[]>(VERIFIED_SDR_PATTERN);
  const [answerText, setAnswerText] = useState(
    defaultEp?.summary ??
      'Coolant manifold pressure in datacenter_b2 dropped by 18.4 kPa at epoch seq_412 due to primary bypass valve V-14 cavitation.'
  );
  const [sourceOrigin, setSourceOrigin] = useState(defaultEp?.sourceOrigin ?? 'sensor_b2_pressure');
  const [trustTier, setTrustTier] = useState(defaultEp?.sourceTrustTier ?? 0.95);
  const [sequenceEpoch, setSequenceEpoch] = useState(defaultEp?.placeAnchorId ?? 'loc:datacenter_b2:seq_412');
  const [shaDigest, setShaDigest] = useState(
    defaultEp?.sha256 ?? '9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08'
  );
  const [bitInspector, setBitInspector] = useState('Hover or click any bit cell to inspect Cue vs CA3 state');

  // Reconsolidation state
  const [reconTraceId, setReconTraceId] = useState(defaultEp?.traceId ?? 'tr_seq_412');
  const [reconSubject, setReconSubject] = useState('valve_v14');
  const [reconPredicate, setReconPredicate] = useState('cause');
  const [reconObject, setReconObject] = useState('stabilized_v2');
  const [reconTrusted, setReconTrusted] = useState(true);
  const [reconStatus, setReconStatus] = useState<{ text: string; ok: boolean | null }>({
    text: 'POST /api/reconsolidate',
    ok: null,
  });

  async function handleSimulateCompletion() {
    if (onRecallText) {
      const live = await onRecallText(cueQuery);
      if (live) {
        setVerified(live.verified);
        setConfidence(live.confidence);
        setGapPct(live.gapRatioPct);
        setAnswerText(live.summary);
        setSourceOrigin(live.sourceOrigin);
        setTrustTier(live.trustTier);
        setSequenceEpoch(live.sequenceEpoch);
        if (live.matchedTraceId) {
          setReconTraceId(live.matchedTraceId);
        }
        onNotify(
          live.semanticBackend
            ? `CA3 + FlyHash (${live.semanticBackend}) retrieved`
            : 'Live CA3 pattern completion retrieved'
        );
        return;
      }
    }

    const res = recallEpisodeByCue(state, cueQuery);
    setVerified(res.verified);
    setConfidence(res.confidence);
    setGapPct(res.gapRatioPct);
    setSdrPattern(res.sdrPattern);
    if (res.episode) {
      setAnswerText(res.episode.summary);
      setSourceOrigin(res.episode.sourceOrigin);
      setTrustTier(res.episode.sourceTrustTier);
      setSequenceEpoch(res.episode.placeAnchorId);
      setShaDigest(res.episode.sha256);
      setReconTraceId(res.episode.traceId);
    }
    onNotify('CA3 pattern completion retrieved');
  }

  function handleReconsolidate() {
    const outcome = onReconsolidate({
      traceId: reconTraceId.trim(),
      subject: reconSubject.trim(),
      predicate: reconPredicate.trim(),
      object: reconObject.trim(),
      trustedInternal: reconTrusted,
    });
    if (outcome.accepted) {
      setReconStatus({ text: `RECONSOLIDATED · ${reconTraceId.trim()}`, ok: true });
      const refreshed = state.episodes.find((e) => e.traceId === reconTraceId.trim());
      if (refreshed) {
        setAnswerText(`${refreshed.summary} [Reconsolidated: ${reconSubject} ${reconPredicate} -> ${reconObject}]`);
      }
    } else {
      setReconStatus({ text: outcome.reason ?? 'BLOCKED', ok: false });
    }
  }

  function handleCopyHash() {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      navigator.clipboard.writeText(shaDigest).catch(() => {});
    }
    onNotify('SHA-256 digest copied');
  }

  const episodicPct = Math.max(0, 100 - gapPct);

  return (
    <div className="flex flex-col gap-5 flex-1">
      {/* Top Search / Cue Bar */}
      <section
        aria-label="Memory Cue Query"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-wrap items-center gap-3"
      >
        <div className="flex items-center gap-2 shrink-0">
          <HelpCircle className="w-4 h-4 text-primary" aria-hidden="true" />
          <label
            htmlFor="cue-query-input"
            className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant whitespace-nowrap"
          >
            Partial Cue
          </label>
        </div>
        <input
          id="cue-query-input"
          type="text"
          value={cueQuery}
          onChange={(e) => setCueQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') handleSimulateCompletion();
          }}
          className="flex-1 min-w-[220px] bg-surface border border-outline-variant rounded-[6px] px-3 py-2 font-mono text-[13px] text-on-surface placeholder:text-on-surface-variant focus:border-primary focus:outline-none"
          placeholder="Enter partial memory cue or sequence anchor..."
        />
        <button
          type="button"
          onClick={handleSimulateCompletion}
          className="shrink-0 inline-flex items-center justify-center gap-2 px-4 py-2 rounded-[6px] bg-primary text-on-primary text-[13px] font-medium whitespace-nowrap transition-colors duration-120 hover:bg-on-primary-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
        >
          <Zap className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>Simulate Pattern Completion</span>
        </button>
      </section>

      {/* Main 2-Column Workspace */}
      <section aria-label="Pattern Completion and Source Lineage" className="grid grid-cols-1 xl:grid-cols-11 gap-5 flex-1 items-stretch">
        {/* Left Panel (6/11): Reconstructed Memory Output */}
        <article className="xl:col-span-6 bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col justify-between gap-5">
          <div className="flex flex-col gap-4">
            <header className="flex items-center justify-between gap-3">
              <div className="flex flex-col gap-0.5">
                <h2 className="text-[14px] font-semibold text-on-surface">Reconstructed Memory Output</h2>
                <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">CA3 Recall · 11.4ms</span>
              </div>

              <span
                role="status"
                className={`shrink-0 inline-flex items-center gap-1.5 px-3 py-1 rounded-full border ${
                  verified
                    ? 'bg-verified-container border-verified text-on-verified-container'
                    : 'bg-probable-container border-probable text-on-probable-container'
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${verified ? 'bg-verified' : 'bg-probable'}`}
                  aria-hidden="true"
                />
                <span className="font-mono text-[11px] tabular-nums">
                  {verified ? `VERIFIED · ${confidence.toFixed(2)}` : `RECONSTRUCTED / UNCERTAIN · ${confidence.toFixed(2)}`}
                </span>
              </span>
            </header>

            <div className="bg-surface border border-outline-variant rounded-[8px] p-4 flex flex-col gap-2">
              <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                Retrieved Episodic Trace
              </span>
              <p className="text-[13px] leading-5 text-on-surface">{answerText}</p>
            </div>

            {/* Labilize & Reconsolidate Drawer */}
            <section
              aria-label="Labilize and Reconsolidate Trace"
              className="bg-surface border border-outline-variant rounded-[8px] p-3 flex flex-col gap-2"
            >
              <header className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                  Labilize &amp; Reconsolidate
                </span>
                <span
                  className={`font-mono text-[11px] tabular-nums ${
                    reconStatus.ok === true
                      ? 'text-verified'
                      : reconStatus.ok === false
                        ? 'text-quarantined'
                        : 'text-primary'
                  }`}
                >
                  {reconStatus.text}
                </span>
              </header>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                <input
                  type="text"
                  value={reconTraceId}
                  onChange={(e) => setReconTraceId(e.target.value)}
                  aria-label="Trace ID"
                  className="bg-surface-container-low border border-outline-variant rounded-[4px] px-2 py-1 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
                  placeholder="trace_id"
                />
                <input
                  type="text"
                  value={reconSubject}
                  onChange={(e) => setReconSubject(e.target.value)}
                  aria-label="Subject"
                  className="bg-surface-container-low border border-outline-variant rounded-[4px] px-2 py-1 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
                  placeholder="subject"
                />
                <input
                  type="text"
                  value={reconPredicate}
                  onChange={(e) => setReconPredicate(e.target.value)}
                  aria-label="Predicate"
                  className="bg-surface-container-low border border-outline-variant rounded-[4px] px-2 py-1 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
                  placeholder="predicate"
                />
                <input
                  type="text"
                  value={reconObject}
                  onChange={(e) => setReconObject(e.target.value)}
                  aria-label="Object"
                  className="bg-surface-container-low border border-outline-variant rounded-[4px] px-2 py-1 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
                  placeholder="object"
                />
              </div>
              <div className="flex items-center justify-between gap-2">
                <label className="inline-flex items-center gap-1.5 font-mono text-[11px] text-on-surface-variant cursor-pointer">
                  <input
                    type="checkbox"
                    checked={reconTrusted}
                    onChange={(e) => setReconTrusted(e.target.checked)}
                    className="rounded bg-surface-container-low border-outline-variant accent-primary"
                  />
                  <span>trusted_internal</span>
                </label>
                <button
                  type="button"
                  onClick={handleReconsolidate}
                  className="inline-flex items-center gap-1.5 px-3 py-1 rounded-[6px] bg-primary-container border border-primary text-on-primary-container font-mono text-[11px] hover:bg-surface-container transition-colors duration-120 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Reconsolidate Trace</span>
                </button>
              </div>
            </section>

            {/* Reconstructed Gap Ratio Bar */}
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                  Reconstructed Gap Ratio
                </span>
                <span className="font-mono text-[11px] text-on-surface tabular-nums">
                  {gapPct}% semantic prior vs {episodicPct}% episodic trace
                </span>
              </div>
              <div className="w-full h-2.5 rounded-full bg-surface-container-high overflow-hidden flex">
                <div className="h-full bg-probable" style={{ width: `${gapPct}%` }} />
                <div className="h-full bg-verified" style={{ width: `${episodicPct}%` }} />
              </div>
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-probable">
                  <span className="w-2 h-2 rounded-[2px] bg-probable" aria-hidden="true" /> Semantic Prior ({gapPct}%)
                </span>
                <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-verified">
                  <span className="w-2 h-2 rounded-[2px] bg-verified" aria-hidden="true" /> Episodic Trace ({episodicPct}%)
                </span>
              </div>
            </div>
          </div>

          {/* 64-Bit SDR Activation Grid */}
          <section
            aria-label="64-bit Sparse Distributed Representation"
            className="bg-surface border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3"
          >
            <header className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-col gap-0.5">
                <h3 className="text-[14px] font-semibold text-on-surface">64-Bit SDR Activation Grid</h3>
                <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">{bitInspector}</span>
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-primary">
                  <span className="w-2.5 h-2.5 rounded-[2px] bg-primary" aria-hidden="true" /> Cue Bits
                </span>
                <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-verified">
                  <span className="w-2.5 h-2.5 rounded-[2px] bg-verified" aria-hidden="true" /> Completed CA3
                </span>
              </div>
            </header>

            <div className="grid gap-1" style={{ gridTemplateColumns: 'repeat(16, minmax(0, 1fr))' }}>
              {sdrPattern.map((bitState, idx) => {
                const padded = String(idx).padStart(2, '0');
                const stateLabel =
                  bitState === 1 ? 'CUE_ACTIVE' : bitState === 2 ? 'CA3_COMPLETED' : 'INACTIVE';
                const cls =
                  bitState === 1
                    ? 'bg-primary border-primary'
                    : bitState === 2
                      ? 'bg-verified border-verified'
                      : 'bg-surface-container-low border-outline-variant hover:border-outline';
                return (
                  <button
                    key={idx}
                    type="button"
                    aria-label={`Bit ${idx} ${stateLabel}`}
                    onMouseEnter={() => setBitInspector(`bit[${padded}] · ${stateLabel}`)}
                    onClick={() => setBitInspector(`bit[${padded}] · ${stateLabel} (locked)`)}
                    className={`h-6 rounded-[3px] border transition-colors duration-120 cursor-pointer ${cls}`}
                  />
                );
              })}
            </div>
          </section>
        </article>

        {/* Right Panel (5/11): Source-Monitoring & Conflict Lineage */}
        <article className="xl:col-span-5 bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col justify-between gap-5">
          <div className="flex flex-col gap-4">
            <header className="flex items-center justify-between gap-2">
              <h2 className="text-[14px] font-semibold text-on-surface">Source-Monitoring &amp; Conflict Lineage</h2>
              <span className="font-mono text-[11px] text-verified">ATTESTED</span>
            </header>

            <div className="bg-surface border border-outline-variant rounded-[8px] p-4 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                  Immutable SHA-256 Digest
                </span>
                <button
                  type="button"
                  onClick={handleCopyHash}
                  className="inline-flex items-center gap-1 font-mono text-[11px] text-primary hover:text-on-primary-container transition-colors cursor-pointer"
                >
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy</span>
                </button>
              </div>
              <p className="font-mono text-[11px] text-on-surface break-all tabular-nums">{shaDigest}</p>
            </div>

            <div className="bg-surface border border-outline-variant rounded-[8px] divide-y divide-outline-variant">
              <div className="px-4 py-3 flex items-center justify-between gap-3">
                <span className="text-[12px] text-on-surface-variant">Source Origin</span>
                <span className="font-mono text-[11px] text-on-surface">{sourceOrigin}</span>
              </div>
              <div className="px-4 py-3 flex items-center justify-between gap-3">
                <span className="text-[12px] text-on-surface-variant">Trust Tier</span>
                <span className="font-mono text-[11px] text-verified tabular-nums">
                  {trustTier.toFixed(2)} · {trustTier >= 0.75 ? 'Tier 1 Hardware' : 'External Unverified'}
                </span>
              </div>
              <div className="px-4 py-3 flex items-center justify-between gap-3">
                <span className="text-[12px] text-on-surface-variant">Sequence Epoch</span>
                <span className="font-mono text-[11px] text-primary tabular-nums">{sequenceEpoch}</span>
              </div>
              <div className="px-4 py-3 flex items-center justify-between gap-3">
                <span className="text-[12px] text-on-surface-variant">Replay Consolidation</span>
                <span className="font-mono text-[11px] text-on-surface tabular-nums">2 cycles · 0 drift</span>
              </div>
            </div>
          </div>

          <section
            aria-label="Conflict Quarantine Alert"
            className="bg-quarantined-container border border-quarantined rounded-[8px] p-4 flex flex-col gap-2"
          >
            <header className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <ShieldAlert className="w-4 h-4 text-quarantined shrink-0" aria-hidden="true" />
                <h3 className="text-[14px] font-semibold text-on-quarantined-container">
                  Conflict Link: external_chat_u99 quarantined
                </h3>
              </div>
              <span className="font-mono text-[11px] text-on-quarantined-container shrink-0">BLOCKED</span>
            </header>
            <p className="text-[12px] text-on-quarantined-container leading-4">
              Unverified external assertion claimed manual maintenance shutdown at seq_412 (Trust Tier: 0.19).
              Rejected by source-monitoring gate due to cryptographic mismatch with sensor_b2_pressure.
            </p>
            <div className="flex items-center justify-between pt-2 border-t border-quarantined">
              <span className="font-mono text-[11px] text-on-quarantined-container tabular-nums">
                Policy: Strict-Attestation
              </span>
              <span className="font-mono text-[11px] text-on-quarantined-container tabular-nums">
                Delta: -0.76 trust
              </span>
            </div>
          </section>
        </article>
      </section>
    </div>
  );
}
