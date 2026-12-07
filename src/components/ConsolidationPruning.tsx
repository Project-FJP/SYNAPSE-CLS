import { useState } from 'react';
import { Clock, Trash2 } from 'lucide-react';
import type { HardGuards, SynapseObservatoryState } from '../engine/synapseEngine';

interface ConsolidationPruningProps {
  state: SynapseObservatoryState;
  onToggleGuard: (guardKey: keyof HardGuards) => void;
  onCascadePurge: (rawTag: string) => void;
}

export function ConsolidationPruning({
  state,
  onToggleGuard,
  onCascadePurge,
}: ConsolidationPruningProps) {
  const [tagInput, setTagInput] = useState('retention_tag: pii_user42');

  const cleanTag = tagInput.replace(/^retention_tag:\s*/i, '').trim() || 'pii_user42';
  const affectedEpisodes = state.episodes.filter(
    (ep) =>
      ep.tags.includes(cleanTag) ||
      ep.summary.toLowerCase().includes(cleanTag.toLowerCase()) ||
      ep.triples.some((t) => t.subject.includes(cleanTag) || t.object.includes(cleanTag))
  ).length;
  const blastEpisodes = affectedEpisodes > 0 ? affectedEpisodes : 0;
  const blastNodes = affectedEpisodes > 0 ? affectedEpisodes * 3 : 0;
  const blastEdges = affectedEpisodes > 0 ? affectedEpisodes * 8 : 0;

  return (
    <div className="flex flex-col gap-5 flex-1">
      {/* Top Control Banner: Offline "Sleep" Replay Scheduler */}
      <section
        aria-label="Offline Sleep Replay Scheduler"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] px-5 py-4 flex flex-wrap items-center justify-between gap-4"
      >
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-8 h-8 rounded-[6px] bg-primary-container border border-primary flex items-center justify-center shrink-0">
            <Clock className="w-4 h-4 text-primary" aria-hidden="true" />
          </div>
          <div className="flex flex-col gap-0.5 min-w-0">
            <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
              Offline “Sleep” Replay Scheduler
            </span>
            <p className="font-mono text-[13px] text-on-surface tabular-nums">
              Next Macro-Cycle in 03:42h · Last Validation Error Delta: +
              {state.lastValidationErrorDelta.toFixed(3)}
            </p>
          </div>
        </div>

        <span
          role="status"
          className="shrink-0 inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-verified-container border border-verified text-on-verified-container"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-verified shrink-0" aria-hidden="true" />
          <span className="font-mono text-[11px]">PASS</span>
        </span>
      </section>

      {/* Split View */}
      <section aria-label="Pruning Policy and Machine Unlearning" className="grid grid-cols-1 xl:grid-cols-12 gap-5 flex-1 items-stretch">
        {/* Left Card: Retention Score & Pruning Policy */}
        <article className="xl:col-span-6 bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col justify-between gap-5">
          <div className="flex flex-col gap-4">
            <header className="flex items-center justify-between gap-2">
              <div className="flex flex-col gap-0.5">
                <h2 className="text-[14px] font-semibold text-on-surface">
                  Retention Score &amp; Pruning Policy
                </h2>
                <p className="text-[12px] text-on-surface-variant">
                  Memory items plotted by retention score against prune threshold (0.28).
                </p>
              </div>
              <span className="font-mono text-[11px] text-probable tabular-nums shrink-0">θ = 0.28</span>
            </header>

            <div className="bg-surface border border-outline-variant rounded-[8px] p-4 flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] text-on-surface-variant">Items / Retention Bin</span>
                <div className="flex items-center gap-4">
                  <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-probable">
                    <span className="w-2 h-2 rounded-[2px] bg-probable" aria-hidden="true" /> Prune (&lt;0.28)
                  </span>
                  <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-primary">
                    <span className="w-2 h-2 rounded-[2px] bg-primary" aria-hidden="true" /> Retain (≥0.28)
                  </span>
                </div>
              </div>

              <svg
                viewBox="0 0 480 150"
                className="w-full h-40 overflow-visible"
                role="img"
                aria-label="Retention score histogram with 0.28 prune threshold"
              >
                <line x1="0" y1="30" x2="480" y2="30" stroke="#1E293B" strokeWidth="1" />
                <line x1="0" y1="75" x2="480" y2="75" stroke="#1E293B" strokeWidth="1" />
                <line x1="0" y1="120" x2="480" y2="120" stroke="#334155" strokeWidth="1" />

                <rect x="12" y="96" width="24" height="24" rx="2" fill="#F59E0B" opacity="0.85" />
                <rect x="44" y="82" width="24" height="38" rx="2" fill="#F59E0B" opacity="0.85" />
                <rect x="76" y="70" width="24" height="50" rx="2" fill="#F59E0B" opacity="0.85" />
                <rect x="108" y="88" width="24" height="32" rx="2" fill="#F59E0B" opacity="0.85" />

                <rect x="148" y="64" width="24" height="56" rx="2" fill="#06B6D4" opacity="0.85" />
                <rect x="180" y="52" width="24" height="68" rx="2" fill="#06B6D4" opacity="0.85" />
                <rect x="212" y="42" width="24" height="78" rx="2" fill="#06B6D4" opacity="0.85" />
                <rect x="244" y="28" width="24" height="92" rx="2" fill="#06B6D4" opacity="0.9" />
                <rect x="276" y="20" width="24" height="100" rx="2" fill="#06B6D4" opacity="0.95" />
                <rect x="308" y="34" width="24" height="86" rx="2" fill="#06B6D4" opacity="0.9" />
                <rect x="340" y="48" width="24" height="72" rx="2" fill="#10B981" opacity="0.85" />
                <rect x="372" y="58" width="24" height="62" rx="2" fill="#10B981" opacity="0.85" />
                <rect x="404" y="72" width="24" height="48" rx="2" fill="#10B981" opacity="0.85" />
                <rect x="436" y="86" width="24" height="34" rx="2" fill="#10B981" opacity="0.85" />

                <line x1="140" y1="8" x2="140" y2="128" stroke="#F43F5E" strokeWidth="2" strokeDasharray="4 3" />
                <rect x="108" y="0" width="64" height="18" rx="4" fill="#67001B" stroke="#F43F5E" strokeWidth="1" />
                <text x="140" y="12" textAnchor="middle" fill="#FFDADB" fontFamily="JetBrains Mono, monospace" fontSize="10">
                  0.28
                </text>
              </svg>

              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">0.00</span>
                <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">0.50</span>
                <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">1.00</span>
              </div>
            </div>
          </div>

          {/* Hard Guards Toggle List */}
          <section aria-label="Pruning Hard Guards" className="flex flex-col gap-2">
            <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
              Hard Guards
            </span>

            <div className="bg-surface border border-outline-variant rounded-[8px] divide-y divide-outline-variant">
              {[
                {
                  key: 'protectSafetyCritical' as const,
                  title: 'Protect Safety-Critical Tags',
                  desc: 'Exempts Tier-1 sensor & incident traces from decay',
                },
                {
                  key: 'rollbackOnErrorSpike' as const,
                  title: 'Rollback on >4% Error Spike',
                  desc: 'Auto-restores pre-prune snapshot if recall RMSE spikes',
                },
                {
                  key: 'topologicalBridgeGuard' as const,
                  title: 'Topological Bridge Guard',
                  desc: 'Preserves articulation edges in Neocortical Graph',
                },
              ].map((g) => {
                const enabled = state.guards[g.key];
                return (
                  <div key={g.key} className="px-4 py-3 flex items-center justify-between gap-3">
                    <div className="flex flex-col gap-0.5">
                      <span className="text-[13px] font-medium text-on-surface">{g.title}</span>
                      <span className="text-[12px] text-on-surface-variant">{g.desc}</span>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={enabled}
                      aria-label={g.title}
                      onClick={() => onToggleGuard(g.key)}
                      className={`w-10 h-5 rounded-full p-0.5 flex items-center transition-colors duration-120 shrink-0 cursor-pointer ${
                        enabled ? 'bg-primary justify-end' : 'bg-surface-container-high justify-start'
                      }`}
                    >
                      <span
                        className={`w-3.5 h-3.5 rounded-full ${
                          enabled ? 'bg-on-primary' : 'bg-on-surface-variant'
                        }`}
                      />
                    </button>
                  </div>
                );
              })}
            </div>
          </section>
        </article>

        {/* Right Card: GDPR / Machine Unlearning Console */}
        <article className="xl:col-span-6 bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col justify-between gap-5">
          <div className="flex flex-col gap-4">
            <header className="flex items-center justify-between gap-2">
              <div className="flex flex-col gap-0.5">
                <h2 className="text-[14px] font-semibold text-on-surface">
                  GDPR / Machine Unlearning Console
                </h2>
                <p className="text-[12px] text-on-surface-variant">
                  Deterministic cascade removal across episodic &amp; neocortical stores.
                </p>
              </div>
              <span className="font-mono text-[11px] text-quarantined shrink-0">IRREVERSIBLE</span>
            </header>

            <div className="flex flex-col gap-1">
              <label
                htmlFor="unlearn-tag-input"
                className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant"
              >
                Target Tag Selector
              </label>
              <input
                id="unlearn-tag-input"
                type="text"
                value={tagInput}
                onChange={(e) => setTagInput(e.target.value)}
                className="w-full bg-surface border border-outline-variant rounded-[6px] px-3 py-2 font-mono text-[13px] text-on-surface focus:border-primary focus:outline-none"
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                Affected Memory Blast Radius
              </span>
              <div className="grid grid-cols-3 gap-3">
                <div className="bg-surface border border-outline-variant rounded-[8px] p-3 flex flex-col gap-0.5">
                  <span className="font-mono text-[22px] font-semibold text-on-surface tabular-nums">
                    {blastEpisodes}
                  </span>
                  <span className="text-[12px] text-on-surface-variant">Episodes</span>
                </div>
                <div className="bg-surface border border-outline-variant rounded-[8px] p-3 flex flex-col gap-0.5">
                  <span className="font-mono text-[22px] font-semibold text-on-surface tabular-nums">
                    {blastNodes}
                  </span>
                  <span className="text-[12px] text-on-surface-variant">Concept Nodes</span>
                </div>
                <div className="bg-surface border border-outline-variant rounded-[8px] p-3 flex flex-col gap-0.5">
                  <span className="font-mono text-[22px] font-semibold text-on-surface tabular-nums">
                    {blastEdges}
                  </span>
                  <span className="text-[12px] text-on-surface-variant">Graph Edges</span>
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onCascadePurge(tagInput)}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-[6px] bg-quarantined text-on-quarantined text-[13px] font-medium transition-colors duration-120 hover:bg-on-quarantined-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-quarantined cursor-pointer"
            >
              <Trash2 className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Cascade Purge &amp; Verify</span>
            </button>
          </div>

          <section
            aria-label="Unlearning Audit Certificate Log"
            className="bg-surface border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3"
          >
            <header className="flex items-center justify-between gap-2 pb-2 border-b border-outline-variant">
              <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                Audit Certificate Log
              </span>
              <span className="font-mono text-[11px] text-verified tabular-nums">
                Residual Reconstructability = 0.00
              </span>
            </header>
            <ul className="flex flex-col gap-2">
              {state.unlearnCertificates.slice(0, 5).map((cert) => (
                <li key={cert.id} className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                    {cert.timestampUtc} UTC · {cert.tag}
                  </span>
                  <span className="font-mono text-[11px] text-verified tabular-nums">
                    VERIFIED · {cert.purgedCount} purged · {cert.residualReconstructability}
                  </span>
                </li>
              ))}
            </ul>
          </section>
        </article>
      </section>
    </div>
  );
}
