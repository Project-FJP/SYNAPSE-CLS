import { useState } from 'react';
import {
  GRAPH_NODE_INSPECTOR,
  type GraphNodeId,
  type SynapseObservatoryState,
} from '../engine/synapseEngine';

interface CognitiveOverviewProps {
  state: SynapseObservatoryState;
}

export function CognitiveOverview({ state }: CognitiveOverviewProps) {
  const [selectedNode, setSelectedNode] = useState<GraphNodeId>('hippocampal');
  const inspector = GRAPH_NODE_INSPECTOR[selectedNode];

  const wmPct = ((state.wmSlotsUsed / state.wmSlotsMax) * 100).toFixed(1);
  const avgDegree = (state.nsmEdgeCount / Math.max(1, state.nsmNodeCount)).toFixed(2);

  // Sparkline points
  const vals = state.predictionErrorHistory.slice(-30);
  const w = 360;
  const h = 54;
  const maxV = Math.max(0.25, ...vals);
  const pts = vals.map((v, i) => {
    const x = vals.length > 1 ? Math.round((i / (vals.length - 1)) * w) : 0;
    const y = Math.round(h - 6 - (Math.min(v, maxV) / maxV) * (h - 14));
    return [x, y] as const;
  });
  const polylinePts = pts.map((p) => `${p[0]},${p[1]}`).join(' ');
  const areaPath =
    pts.length > 0
      ? `M ${pts.map((p) => `${p[0]} ${p[1]}`).join(' L ')} L ${w} ${h} L 0 ${h} Z`
      : '';
  const lastPt = pts[pts.length - 1] ?? [w, 15];
  const rmse = Math.sqrt(vals.reduce((acc, v) => acc + v * v, 0) / Math.max(1, vals.length));

  const daWidth = Math.max(5, Math.min(100, Math.round((state.dopamineRpe + 1) * 50)));
  const naWidth = Math.max(5, Math.min(100, Math.round(state.noradrenalineSurprise * 100)));
  const achWidth = Math.max(5, Math.min(100, Math.round(state.acetylcholineGate * 100)));

  return (
    <div className="flex flex-col gap-5 flex-1">
      {/* Top KPI Strip (2x2 compact cards inside window width) */}
      <section aria-label="Memory Subsystem KPIs" className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 items-stretch">
        {/* KPI 1: Working Memory Slots */}
        <article className="h-full bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col justify-between gap-3">
          <header className="flex items-center justify-between gap-2">
            <h2 className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
              Working Memory Slots
            </h2>
            <span className="font-mono text-[11px] text-primary tabular-nums">{wmPct}%</span>
          </header>
          <div className="flex flex-col gap-2">
            <p className="font-mono text-[22px] font-semibold leading-7 tracking-[-0.02em] text-on-surface tabular-nums">
              {state.wmSlotsUsed} / {state.wmSlotsMax}{' '}
              <span className="font-sans text-[12px] font-normal text-on-surface-variant">active slots</span>
            </p>
            <div className="flex items-center gap-1" aria-label={`${state.wmSlotsUsed} of ${state.wmSlotsMax} slots active`}>
              {Array.from({ length: state.wmSlotsMax }).map((_, i) => (
                <span
                  key={i}
                  className={`flex-1 h-3 rounded-[3px] ${
                    i < state.wmSlotsUsed ? 'bg-primary' : 'bg-surface-container-high'
                  }`}
                />
              ))}
            </div>
          </div>
        </article>

        {/* KPI 2: Hippocampal Index */}
        <article className="h-full bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col justify-between gap-3">
          <header className="flex items-center justify-between gap-2">
            <h2 className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
              Hippocampal Index
            </h2>
            <span className="font-mono text-[11px] text-verified">Healthy</span>
          </header>
          <div className="flex flex-col gap-1">
            <p className="font-mono text-[22px] font-semibold leading-7 tracking-[-0.02em] text-on-surface tabular-nums">
              {state.hmsTraceCount.toLocaleString()}{' '}
              <span className="font-sans text-[12px] font-normal text-on-surface-variant">sparse entries</span>
            </p>
            <p className="font-mono text-[11px] text-on-surface-variant tabular-nums">
              CA3 Load: {state.ca3LoadPct}% · Refcounts: {state.ca3PairRefcountSize.toLocaleString()}
            </p>
          </div>
        </article>

        {/* KPI 3: Semantic Graph */}
        <article className="h-full bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col justify-between gap-3">
          <header className="flex items-center justify-between gap-2">
            <h2 className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
              Semantic Graph
            </h2>
            <span className="font-mono text-[11px] text-on-surface-variant">CONSOLIDATED</span>
          </header>
          <div className="flex flex-col gap-1">
            <p className="font-mono text-[22px] font-semibold leading-7 tracking-[-0.02em] text-on-surface tabular-nums">
              {state.nsmNodeCount.toLocaleString()}{' '}
              <span className="font-sans text-[12px] font-normal text-on-surface-variant">Concept Nodes</span>
            </p>
            <p className="font-mono text-[11px] text-on-surface-variant tabular-nums">
              {state.nsmEdgeCount.toLocaleString()} Edges · {avgDegree} avg degree · {state.bgpmPolicyCount} policies
            </p>
          </div>
        </article>

        {/* KPI 4: Active Conflicts / Quarantined */}
        <article className="h-full bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col justify-between gap-3">
          <header className="flex items-center justify-between gap-2">
            <h2 className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant whitespace-nowrap">
              Active Conflicts / Quarantined
            </h2>
          </header>
          <div className="flex flex-col gap-1">
            <div className="flex items-center justify-between gap-2">
              <p className="font-mono text-[22px] font-semibold leading-7 tracking-[-0.02em] text-probable tabular-nums">
                {state.conflictCount}{' '}
                <span className="font-sans text-[12px] font-normal text-on-surface-variant">flagged traces</span>
              </p>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-probable-container border border-probable text-on-probable-container shrink-0">
                <span className="w-1.5 h-1.5 rounded-full bg-probable shrink-0" aria-hidden="true" />
                <span className="font-mono text-[11px]">QUARANTINED</span>
              </span>
            </div>
            <p className="font-mono text-[11px] text-quarantined tabular-nums">{state.conflictDetail}</p>
          </div>
        </article>
      </section>

      {/* Main 2-Column Workspace (7 / 5 cols on xl) */}
      <section aria-label="Live Memory Architecture and Telemetry" className="grid grid-cols-1 xl:grid-cols-12 gap-5 flex-1 items-stretch">
        {/* Left Column: Dual-Memory Architecture & Live Flow */}
        <article className="xl:col-span-7 bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col justify-between gap-4">
          <header className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-col gap-0.5">
              <h2 className="text-[14px] font-semibold leading-5 tracking-[-0.01em] text-on-surface">
                Dual-Memory Architecture &amp; Live Flow
              </h2>
              <p className="text-[12px] text-on-surface-variant">
                Click any cognitive subsystem node to inspect sparse-bit activation and flow rate.
              </p>
            </div>
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-primary">
                <span className="w-2 h-2 rounded-full bg-primary" aria-hidden="true" /> Fast Encoding
              </span>
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-verified">
                <span className="w-2 h-2 rounded-full bg-verified" aria-hidden="true" /> Consolidation
              </span>
            </div>
          </header>

          {/* Interactive Node-Graph Visualization */}
          <div className="relative flex-1 min-h-[340px] bg-surface border border-outline-variant rounded-[8px] p-4 flex items-center justify-center overflow-hidden">
            <svg className="absolute inset-0 w-full h-full opacity-20 pointer-events-none" aria-hidden="true">
              <defs>
                <pattern id="clinical-grid" width="24" height="24" patternUnits="userSpaceOnUse">
                  <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#1E293B" strokeWidth="1" />
                </pattern>
              </defs>
              <rect width="100%" height="100%" fill="url(#clinical-grid)" />
            </svg>

            <svg
              viewBox="0 0 1000 400"
              preserveAspectRatio="none"
              className="hidden md:block absolute inset-0 w-full h-full pointer-events-none z-0"
              aria-hidden="true"
            >
              <path d="M 310 200 L 355 200" stroke="#06B6D4" strokeWidth="2.5" fill="none" className="flow-line-active" />
              <circle cx="333" cy="200" r="4" fill="#06B6D4" />
              <path d="M 645 182 C 668 182, 668 122, 695 122" stroke="#06B6D4" strokeWidth="2.5" fill="none" className="flow-line-active" />
              <path d="M 645 218 C 668 218, 668 278, 695 278" stroke="#10B981" strokeWidth="2.5" fill="none" className="flow-line-active" />
            </svg>

            <div className="relative z-10 grid grid-cols-1 md:grid-cols-3 items-center gap-4 w-full">
              {/* Sensory Gating */}
              <div className="flex justify-start">
                <button
                  type="button"
                  onClick={() => setSelectedNode('sensory')}
                  className={`w-full text-left rounded-[8px] p-3 border flex flex-col gap-1 transition-colors duration-120 cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary ${
                    selectedNode === 'sensory'
                      ? 'bg-surface-container border-primary'
                      : 'bg-surface-container-low border-outline-variant hover:border-primary'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-[11px] text-primary">INPUT GATE</span>
                    <span className="w-2 h-2 rounded-full bg-primary" aria-hidden="true" />
                  </div>
                  <span className="text-[14px] font-semibold text-on-surface">Sensory Gating</span>
                  <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">1,420 tok/s · θ=0.72</span>
                  <div className="flex items-center gap-1 pt-1">
                    {[1, 0, 1, 0, 0, 1].map((b, i) => (
                      <span
                        key={i}
                        className={`w-1.5 h-2.5 rounded-[2px] ${b ? 'bg-primary' : 'bg-surface-container-high'}`}
                      />
                    ))}
                  </div>
                </button>
              </div>

              {/* Working Memory */}
              <div className="flex justify-center">
                <button
                  type="button"
                  onClick={() => setSelectedNode('working')}
                  className={`w-full text-left rounded-[8px] p-3 border flex flex-col gap-1 transition-colors duration-120 cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary ${
                    selectedNode === 'working'
                      ? 'bg-surface-container border-primary'
                      : 'bg-surface-container-low border-outline-variant hover:border-primary'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-[11px] text-primary">PFC BUFFER</span>
                    <span className="w-2 h-2 rounded-full bg-primary" aria-hidden="true" />
                  </div>
                  <span className="text-[14px] font-semibold text-on-surface">Working Memory</span>
                  <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                    {state.wmSlotsUsed} / {state.wmSlotsMax} slots · 4.2ms
                  </span>
                  <div className="flex items-center gap-1 pt-1">
                    {[1, 1, 0, 1, 1, 0].map((b, i) => (
                      <span
                        key={i}
                        className={`w-1.5 h-2.5 rounded-[2px] ${b ? 'bg-primary' : 'bg-surface-container-high'}`}
                      />
                    ))}
                  </div>
                </button>
              </div>

              {/* Hippocampal Index & Neocortical Graph */}
              <div className="flex flex-col justify-between">
                <button
                  type="button"
                  onClick={() => setSelectedNode('hippocampal')}
                  className={`w-full text-left rounded-[8px] p-3 border flex flex-col gap-1 transition-colors duration-120 cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary ${
                    selectedNode === 'hippocampal'
                      ? 'bg-surface-container border-primary'
                      : 'bg-surface-container-low border-outline-variant hover:border-primary'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-[11px] text-primary">FAST ENCODING</span>
                    <span className="w-2 h-2 rounded-full bg-primary" aria-hidden="true" />
                  </div>
                  <span className="text-[14px] font-semibold text-on-surface">Hippocampal Index</span>
                  <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                    {state.hmsTraceCount.toLocaleString()} · CA3 {state.ca3LoadPct}%
                  </span>
                  <div className="flex items-center gap-1 pt-1">
                    {[1, 0, 0, 1, 1, 0].map((b, i) => (
                      <span
                        key={i}
                        className={`w-1.5 h-2.5 rounded-[2px] ${b ? 'bg-primary' : 'bg-surface-container-high'}`}
                      />
                    ))}
                  </div>
                </button>

                <div className="flex justify-center py-0.5" aria-hidden="true">
                  <svg width="14" height="24" viewBox="0 0 14 24">
                    <line x1="7" y1="0" x2="7" y2="17" stroke="#10B981" strokeWidth="2" strokeDasharray="3 3" />
                    <polygon points="3,16 11,16 7,23" fill="#10B981" />
                  </svg>
                </div>

                <button
                  type="button"
                  onClick={() => setSelectedNode('neocortical')}
                  className={`w-full text-left rounded-[8px] p-3 border flex flex-col gap-1 transition-colors duration-120 cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary ${
                    selectedNode === 'neocortical'
                      ? 'bg-surface-container border-primary'
                      : 'bg-surface-container-low border-outline-variant hover:border-verified'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-[11px] text-verified">CONSOLIDATED</span>
                    <span className="w-2 h-2 rounded-full bg-verified" aria-hidden="true" />
                  </div>
                  <span className="text-[14px] font-semibold text-on-surface">Neocortical Graph</span>
                  <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                    {state.nsmNodeCount.toLocaleString()} nodes · {(state.nsmEdgeCount / 1000).toFixed(1)}k
                  </span>
                  <div className="flex items-center gap-1 pt-1">
                    {[1, 1, 0, 1, 0, 1].map((b, i) => (
                      <span
                        key={i}
                        className={`w-1.5 h-2.5 rounded-[2px] ${b ? 'bg-verified' : 'bg-surface-container-high'}`}
                      />
                    ))}
                  </div>
                </button>
              </div>
            </div>
          </div>

          {/* Node Inspector Bar */}
          <footer className="bg-surface border border-outline-variant rounded-[8px] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 min-w-0">
              <span className="font-mono text-[11px] text-primary shrink-0">SELECTED</span>
              <span className="text-[14px] font-semibold text-on-surface truncate">{inspector.name}</span>
            </div>
            <div className="flex flex-wrap items-center gap-4 shrink-0">
              <div className="flex items-center gap-1.5">
                <span className="text-[12px] text-on-surface-variant">Sparsity:</span>
                <span className="font-mono text-[11px] text-on-surface tabular-nums">{inspector.sparsity}</span>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="text-[12px] text-on-surface-variant">Rate:</span>
                <span className="font-mono text-[11px] text-primary tabular-nums">{inspector.rate}</span>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="text-[12px] text-on-surface-variant">Latency:</span>
                <span className="font-mono text-[11px] text-verified tabular-nums">{inspector.latency}</span>
              </div>
            </div>
          </footer>
        </article>

        {/* Right Column */}
        <div className="xl:col-span-5 flex flex-col gap-5">
          {/* Neuromodulatory State */}
          <article className="bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col gap-4">
            <header className="flex items-center justify-between gap-2">
              <h2 className="text-[14px] font-semibold leading-5 tracking-[-0.01em] text-on-surface">
                Neuromodulatory State
              </h2>
              <span className="font-mono text-[11px] text-on-surface-variant">LIVE GAIN</span>
            </header>

            <div className="flex flex-col gap-3">
              <div className="flex flex-col gap-1">
                <div className="flex items-center justify-between">
                  <span className="text-[13px] font-medium text-on-surface">Dopamine</span>
                  <span className="font-mono text-[11px] text-verified tabular-nums">
                    Reward RPE: {state.dopamineRpe >= 0 ? '+' : ''}
                    {state.dopamineRpe.toFixed(2)}
                  </span>
                </div>
                <div className="w-full h-2 rounded-full bg-surface-container-high overflow-hidden">
                  <div className="h-full bg-verified rounded-full" style={{ width: `${daWidth}%` }} />
                </div>
              </div>

              <div className="flex flex-col gap-1">
                <div className="flex items-center justify-between">
                  <span className="text-[13px] font-medium text-on-surface">Noradrenaline</span>
                  <span className="font-mono text-[11px] text-probable tabular-nums">
                    Surprise/Salience: {state.noradrenalineSurprise.toFixed(2)}
                  </span>
                </div>
                <div className="w-full h-2 rounded-full bg-surface-container-high overflow-hidden">
                  <div className="h-full bg-probable rounded-full" style={{ width: `${naWidth}%` }} />
                </div>
              </div>

              <div className="flex flex-col gap-1">
                <div className="flex items-center justify-between">
                  <span className="text-[13px] font-medium text-on-surface">Acetylcholine</span>
                  <span className="font-mono text-[11px] text-primary tabular-nums">
                    Attention Gate: {state.acetylcholineGate.toFixed(2)}
                  </span>
                </div>
                <div className="w-full h-2 rounded-full bg-surface-container-high overflow-hidden">
                  <div className="h-full bg-primary rounded-full" style={{ width: `${achWidth}%` }} />
                </div>
              </div>
            </div>

            {/* Sparkline */}
            <div className="pt-3 border-t border-outline-variant flex flex-col gap-1">
              <div className="flex items-center justify-between">
                <span className="text-[12px] text-on-surface-variant">Prediction Error (30m)</span>
                <span className="font-mono text-[11px] text-primary tabular-nums">{rmse.toFixed(3)} RMSE</span>
              </div>
              <svg viewBox="0 0 360 54" className="w-full h-14 overflow-visible" role="img" aria-label="Prediction Error sparkline">
                <defs>
                  <linearGradient id="spark-fill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#06B6D4" stopOpacity="0.25" />
                    <stop offset="100%" stopColor="#06B6D4" stopOpacity="0" />
                  </linearGradient>
                </defs>
                <path d={areaPath} fill="url(#spark-fill)" />
                <polyline
                  points={polylinePts}
                  fill="none"
                  stroke="#06B6D4"
                  strokeWidth="1.75"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
                <circle cx={lastPt[0]} cy={lastPt[1]} r="3" fill="#06B6D4" />
              </svg>
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">-30m</span>
                <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">-15m</span>
                <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">Now</span>
              </div>
            </div>
          </article>

          {/* Recent Episodic Encodings */}
          <article className="flex-1 bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col gap-3">
            <header className="flex items-center justify-between gap-2">
              <h2 className="text-[14px] font-semibold leading-5 tracking-[-0.01em] text-on-surface">
                Recent Episodic Encodings
              </h2>
              <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                STREAM · {state.episodes.length}
              </span>
            </header>

            {state.episodes.length === 0 ? (
              <p className="py-6 text-center text-[12px] text-on-surface-variant">
                No episodic traces currently stored. Encode a trace in Trace Simulator.
              </p>
            ) : (
              <ul className="flex flex-col divide-y divide-outline-variant">
                {state.episodes.slice(0, 6).map((ep) => {
                  const isVerified = ep.verificationStatus === 'VERIFIED';
                  const isQuarantined = ep.verificationStatus === 'QUARANTINED' || ep.verificationStatus === 'CONFLICTING';
                  const badgeCls = isQuarantined
                    ? 'bg-quarantined-container border-quarantined text-on-quarantined-container'
                    : isVerified
                      ? 'bg-verified-container border-verified text-on-verified-container'
                      : 'bg-probable-container border-probable text-on-probable-container';
                  return (
                    <li key={ep.traceId} className="py-2 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="font-mono text-[11px] text-on-surface-variant tabular-nums shrink-0">
                          {ep.timestamp}
                        </span>
                        <span className="font-mono text-[11px] text-on-surface px-2 py-0.5 rounded-[4px] bg-surface border border-outline-variant truncate">
                          {ep.sourceOrigin}
                        </span>
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <span className={`inline-flex items-center px-2 py-0.5 rounded-full border font-mono text-[11px] ${badgeCls}`}>
                          {ep.verificationStatus}
                        </span>
                        <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
                          {ep.sourceTrustTier.toFixed(2)}
                        </span>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </article>
        </div>
      </section>
    </div>
  );
}
