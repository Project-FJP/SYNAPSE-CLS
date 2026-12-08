import { useMemo, useState } from 'react';
import { Download, RefreshCw } from 'lucide-react';
import type { TimeSeriesPoint } from '../../core/types';
import type { SynapseObservatoryState, VerificationStatus } from '../../engine/synapseEngine';

interface DashboardWindowProps {
  state: SynapseObservatoryState;
  timeSeries: TimeSeriesPoint[];
  autoRefreshEnabled: boolean;
  refreshIntervalMs: number;
  lastUpdatedIso: string;
  onToggleAutoRefresh: () => void;
  onManualRefresh: () => void;
  onExportMetrics: (format: 'csv' | 'json', rows: Record<string, unknown>[]) => void;
}

type TrustFilter = 'ALL' | VerificationStatus;
type SubsystemFilter = 'all' | 'episodic' | 'consolidated' | 'conflicts';

export function DashboardWindow({
  state,
  timeSeries,
  autoRefreshEnabled,
  refreshIntervalMs,
  lastUpdatedIso,
  onToggleAutoRefresh,
  onManualRefresh,
  onExportMetrics,
}: DashboardWindowProps) {
  const [trustFilter, setTrustFilter] = useState<TrustFilter>('ALL');
  const [subsystemFilter, setSubsystemFilter] = useState<SubsystemFilter>('all');
  const [windowSize, setWindowSize] = useState<10 | 20 | 30>(20);
  const [searchTerm, setSearchTerm] = useState('');

  const filteredEpisodes = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    return state.episodes.filter((ep) => {
      if (trustFilter !== 'ALL' && ep.verificationStatus !== trustFilter) return false;
      if (subsystemFilter === 'consolidated' && !ep.consolidated) return false;
      if (subsystemFilter === 'episodic' && ep.consolidated) return false;
      if (subsystemFilter === 'conflicts' && !ep.conflictWith && ep.verificationStatus !== 'CONFLICTING') {
        return false;
      }
      if (q) {
        const hay = `${ep.traceId} ${ep.sourceOrigin} ${ep.summary} ${ep.tags.join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [state.episodes, trustFilter, subsystemFilter, searchTerm]);

  const seriesSlice = timeSeries.slice(-windowSize);
  const width = 460;
  const height = 110;
  const maxLatency = Math.max(20, ...seriesSlice.map((p) => p.retrievalLatencyMs));
  const maxErr = Math.max(0.25, ...seriesSlice.map((p) => p.predictionError));

  const latencyPath = seriesSlice
    .map((pt, idx) => {
      const x = seriesSlice.length > 1 ? Math.round((idx / (seriesSlice.length - 1)) * width) : 0;
      const y = Math.round(height - 12 - (pt.retrievalLatencyMs / maxLatency) * (height - 24));
      return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`;
    })
    .join(' ');

  const errorPath = seriesSlice
    .map((pt, idx) => {
      const x = seriesSlice.length > 1 ? Math.round((idx / (seriesSlice.length - 1)) * width) : 0;
      const y = Math.round(height - 12 - (pt.predictionError / maxErr) * (height - 24));
      return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`;
    })
    .join(' ');

  const avgLatency =
    seriesSlice.length > 0
      ? (seriesSlice.reduce((acc, p) => acc + p.retrievalLatencyMs, 0) / seriesSlice.length).toFixed(1)
      : '0.0';
  const latestThroughput = seriesSlice[seriesSlice.length - 1]?.throughputOps ?? 0;

  function handleExport(fmt: 'csv' | 'json') {
    const rows = filteredEpisodes.map((ep) => ({
      traceId: ep.traceId,
      timestamp: ep.timestamp,
      sourceOrigin: ep.sourceOrigin,
      verificationStatus: ep.verificationStatus,
      trustTier: ep.sourceTrustTier,
      consolidated: ep.consolidated,
      salience: ep.salience,
      summary: ep.summary,
    }));
    onExportMetrics(fmt, rows);
  }

  return (
    <div className="flex flex-col gap-4">
      {/* Toolbar: Refresh & Export */}
      <div className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onManualRefresh}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[6px] bg-primary text-on-primary text-[12px] font-medium hover:bg-on-primary-container cursor-pointer whitespace-nowrap"
          >
            <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Aktualisieren</span>
          </button>

          <button
            type="button"
            onClick={onToggleAutoRefresh}
            aria-pressed={autoRefreshEnabled}
            className={`px-2.5 py-1.5 rounded-[6px] border text-[12px] font-mono cursor-pointer whitespace-nowrap ${
              autoRefreshEnabled
                ? 'bg-verified-container border-verified text-on-verified-container'
                : 'bg-surface border-outline-variant text-on-surface-variant'
            }`}
          >
            Auto-Refresh: {autoRefreshEnabled ? `AN (${Math.round(refreshIntervalMs / 1000)}s)` : 'AUS'}
          </button>

          <span className="font-mono text-[11px] text-on-surface-variant tabular-nums">
            Stand: {lastUpdatedIso.slice(11, 19)}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => handleExport('csv')}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] font-mono text-on-surface hover:border-primary cursor-pointer"
          >
            <Download className="w-3 h-3 text-primary" aria-hidden="true" />
            <span>CSV Export</span>
          </button>
          <button
            type="button"
            onClick={() => handleExport('json')}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-[5px] bg-surface border border-outline-variant text-[11px] font-mono text-on-surface hover:border-primary cursor-pointer"
          >
            <Download className="w-3 h-3 text-primary" aria-hidden="true" />
            <span>JSON Export</span>
          </button>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3">
          <div className="text-[11px] text-on-surface-variant">Gefilterte Traces</div>
          <div className="font-mono text-[18px] font-semibold text-on-surface tabular-nums">
            {filteredEpisodes.length} / {state.episodes.length}
          </div>
        </div>
        <div className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3">
          <div className="text-[11px] text-on-surface-variant">Ø Recall-Latenz</div>
          <div className="font-mono text-[18px] font-semibold text-primary tabular-nums">{avgLatency} ms</div>
        </div>
        <div className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3">
          <div className="text-[11px] text-on-surface-variant">Durchsatz</div>
          <div className="font-mono text-[18px] font-semibold text-verified tabular-nums">
            {latestThroughput} ops/s
          </div>
        </div>
        <div className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3">
          <div className="text-[11px] text-on-surface-variant">Konflikte</div>
          <div className="font-mono text-[18px] font-semibold text-probable tabular-nums">
            {state.conflictCount}
          </div>
        </div>
      </div>

      {/* Time-Series Chart */}
      <section className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-[13px] font-semibold text-on-surface">
              Zeitreihe: Recall-Latenz (ms) &amp; Prädiktionsfehler
            </h3>
            <p className="text-[11px] text-on-surface-variant">
              Cyan = Latenz (ms) · Amber = Prädiktionsfehler (RPE)
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 rounded-[6px] bg-surface border border-outline-variant">
            {([10, 20, 30] as const).map((sz) => (
              <button
                key={sz}
                type="button"
                onClick={() => setWindowSize(sz)}
                className={`px-2 py-0.5 rounded-[4px] font-mono text-[11px] cursor-pointer ${
                  windowSize === sz ? 'bg-primary text-on-primary' : 'text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {sz}T
              </button>
            ))}
          </div>
        </div>

        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label="Live-Zeitreihe für Recall-Latenz und Prädiktionsfehler"
          className="w-full h-32 bg-surface border border-outline-variant rounded-[6px] p-2"
        >
          <line x1="0" y1="28" x2={width} y2="28" stroke="#1E293B" strokeWidth="1" />
          <line x1="0" y1="56" x2={width} y2="56" stroke="#1E293B" strokeWidth="1" />
          <line x1="0" y1="84" x2={width} y2="84" stroke="#1E293B" strokeWidth="1" />
          {latencyPath && <path d={latencyPath} fill="none" stroke="#06B6D4" strokeWidth="2" />}
          {errorPath && <path d={errorPath} fill="none" stroke="#F59E0B" strokeWidth="1.75" strokeDasharray="4 3" />}
        </svg>
      </section>

      {/* Filters + Live Trace Table */}
      <section className="bg-surface-container-low border border-outline-variant rounded-[8px] p-3 flex flex-col gap-3">
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
          <input
            type="search"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            aria-label="Traces durchsuchen"
            placeholder="Suche nach Trace-ID, Quelle, Tag..."
            className="bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1.5 text-[12px] text-on-surface focus:border-primary focus:outline-none"
          />

          <select
            aria-label="Subsystem-Filter"
            value={subsystemFilter}
            onChange={(e) => setSubsystemFilter(e.target.value as SubsystemFilter)}
            className="bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1.5 text-[12px] text-on-surface focus:border-primary focus:outline-none"
          >
            <option value="all">Subsystem: Alle</option>
            <option value="episodic">Nur Episodisch (CA3)</option>
            <option value="consolidated">Nur Konsolidiert (Neokortex)</option>
            <option value="conflicts">Nur Konflikte</option>
          </select>

          <select
            aria-label="Vertrauensstatus-Filter"
            value={trustFilter}
            onChange={(e) => setTrustFilter(e.target.value as TrustFilter)}
            className="bg-surface border border-outline-variant rounded-[5px] px-2.5 py-1.5 text-[12px] text-on-surface focus:border-primary focus:outline-none"
          >
            <option value="ALL">Status: Alle</option>
            <option value="VERIFIED">VERIFIED</option>
            <option value="UNVERIFIED">UNVERIFIED</option>
            <option value="CONFLICTING">CONFLICTING</option>
            <option value="QUARANTINED">QUARANTINED</option>
          </select>
        </div>

        <div className="overflow-x-auto max-h-56 overflow-y-auto border border-outline-variant rounded-[6px]">
          <table className="w-full text-left border-collapse">
            <thead className="bg-surface text-[11px] font-mono text-on-surface-variant border-b border-outline-variant sticky top-0">
              <tr>
                <th className="py-2 px-2.5">Trace-ID</th>
                <th className="py-2 px-2.5">Status</th>
                <th className="py-2 px-2.5">Trust</th>
                <th className="py-2 px-2.5">Quelle</th>
                <th className="py-2 px-2.5">Inhalt</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-outline-variant text-[12px]">
              {filteredEpisodes.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-4 px-3 text-center text-on-surface-variant">
                    Keine passenden Einträge für die aktuellen Filter gefunden.
                  </td>
                </tr>
              ) : (
                filteredEpisodes.map((ep) => (
                  <tr key={ep.traceId} className="hover:bg-surface-container">
                    <td className="py-1.5 px-2.5 font-mono text-[11px] text-primary whitespace-nowrap">
                      {ep.traceId}
                    </td>
                    <td className="py-1.5 px-2.5 font-mono text-[11px] whitespace-nowrap">
                      <span
                        className={
                          ep.verificationStatus === 'VERIFIED'
                            ? 'text-verified'
                            : ep.verificationStatus === 'QUARANTINED'
                              ? 'text-quarantined'
                              : 'text-probable'
                        }
                      >
                        {ep.verificationStatus}
                      </span>
                    </td>
                    <td className="py-1.5 px-2.5 font-mono text-[11px] tabular-nums">
                      {ep.sourceTrustTier.toFixed(2)}
                    </td>
                    <td className="py-1.5 px-2.5 font-mono text-[11px] text-on-surface-variant whitespace-nowrap">
                      {ep.sourceOrigin}
                    </td>
                    <td className="py-1.5 px-2.5 text-on-surface max-w-[260px] truncate" title={ep.summary}>
                      {ep.summary}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
