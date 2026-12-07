import { useState } from 'react';
import { Play } from 'lucide-react';
import {
  selectMatchingPolicy,
  SIMULATION_SCENARIOS,
  type ProceduralPolicy,
  type ScenarioKey,
  type SynapseObservatoryState,
} from '../engine/synapseEngine';

interface TraceSimulatorProps {
  state: SynapseObservatoryState;
  onEncodeFreeText: (params: {
    text: string;
    sourceOrigin: string;
    sourceTrustTier: number;
    trustedInternal: boolean;
  }) => { traceId: string | null; tripleCount: number };
  onQueryPolicy?: (tokens: string[]) => Promise<ProceduralPolicy | null>;
  onNotify: (msg: string) => void;
}

export function TraceSimulator({ state, onEncodeFreeText, onQueryPolicy, onNotify }: TraceSimulatorProps) {
  const [scenarioKey, setScenarioKey] = useState<ScenarioKey>('parking');
  const scenario = SIMULATION_SCENARIOS[scenarioKey];

  const [modalityTokens, setModalityTokens] = useState(JSON.stringify(scenario.modalityTokens));
  const [placeAnchorId, setPlaceAnchorId] = useState(scenario.placeAnchorId);
  const [sourceOrigin, setSourceOrigin] = useState(scenario.sourceOrigin);
  const [verificationStatus, setVerificationStatus] = useState<string>(scenario.verificationStatus);
  const [rewardOutcome, setRewardOutcome] = useState(
    scenario.rewardOutcome >= 0 ? `+${scenario.rewardOutcome.toFixed(2)}` : scenario.rewardOutcome.toFixed(2)
  );

  // Quick Free-Text Encode
  const [freeText, setFreeText] = useState('Server rack B2 runs on port 9443 with TLS enabled.');
  const [ftSource, setFtSource] = useState('cli_operator');
  const [ftTrust, setFtTrust] = useState('0.72');
  const [ftTrustedInternal, setFtTrustedInternal] = useState(false);
  const [ftResult, setFtResult] = useState<{ text: string; ok: boolean | null }>({
    text: 'Ready · Extracted triples & trace_id will appear here',
    ok: null,
  });

  // Policy Match
  const [matchedPolicy, setMatchedPolicy] = useState<ProceduralPolicy>(state.policies[0]);

  function handleSelectScenario(key: ScenarioKey) {
    setScenarioKey(key);
    const s = SIMULATION_SCENARIOS[key];
    setModalityTokens(JSON.stringify(s.modalityTokens));
    setPlaceAnchorId(s.placeAnchorId);
    setSourceOrigin(s.sourceOrigin);
    setVerificationStatus(s.verificationStatus);
    setRewardOutcome(s.rewardOutcome >= 0 ? `+${s.rewardOutcome.toFixed(2)}` : s.rewardOutcome.toFixed(2));
    setMatchedPolicy(selectMatchingPolicy(state, s.modalityTokens));
  }

  function handleRunSimulation() {
    let tokens = scenario.modalityTokens;
    try {
      const parsed = JSON.parse(modalityTokens);
      if (Array.isArray(parsed)) tokens = parsed.map(String);
    } catch {
      // keep existing tokens
    }
    setMatchedPolicy(selectMatchingPolicy(state, tokens));
    onNotify('Trace simulation executed');
  }

  function handleExtractAndEncode() {
    if (!freeText.trim()) return;
    const res = onEncodeFreeText({
      text: freeText.trim(),
      sourceOrigin: ftSource.trim() || 'cli_operator',
      sourceTrustTier: parseFloat(ftTrust) || 0.72,
      trustedInternal: ftTrustedInternal,
    });
    if (res.traceId) {
      setFtResult({
        text: `Encoded trace ${res.traceId} · ${res.tripleCount} triple(s) extracted`,
        ok: true,
      });
    } else {
      setFtResult({
        text: 'No valid triples extracted from input text',
        ok: false,
      });
    }
  }

  async function handleQueryPolicy() {
    let tokens = scenario.modalityTokens;
    try {
      const parsed = JSON.parse(modalityTokens);
      if (Array.isArray(parsed)) tokens = parsed.map(String);
    } catch {
      // fallback
    }
    if (onQueryPolicy) {
      const livePol = await onQueryPolicy(tokens);
      if (livePol) {
        setMatchedPolicy(livePol);
        onNotify(`Live policy ${livePol.policyId} selected`);
        return;
      }
    }
    const selected = selectMatchingPolicy(state, tokens);
    setMatchedPolicy(selected);
    onNotify(`Policy ${selected.policyId} selected`);
  }

  const passBadgeCls =
    'inline-flex items-center px-2 py-0.5 rounded-full bg-verified-container border border-verified text-on-verified-container font-mono text-[11px] shrink-0';
  const failBadgeCls =
    'inline-flex items-center px-2 py-0.5 rounded-full bg-quarantined-container border border-quarantined text-on-quarantined-container font-mono text-[11px] shrink-0';

  const serializedPreview = JSON.stringify(
    {
      place_anchor_id: placeAnchorId,
      source_origin: sourceOrigin.split(' ')[0],
      verification_status: verificationStatus,
      reward_outcome: Number(rewardOutcome) || 0,
    },
    null,
    2
  );

  return (
    <div className="flex flex-col gap-5 flex-1">
      {/* Top Scenario Selector Bar */}
      <section
        aria-label="Simulation Scenarios"
        className="bg-surface-container-low border border-outline-variant rounded-[8px] p-4 flex flex-wrap items-center justify-between gap-3"
      >
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          {(Object.keys(SIMULATION_SCENARIOS) as ScenarioKey[]).map((key) => {
            const s = SIMULATION_SCENARIOS[key];
            const isActive = scenarioKey === key;
            return (
              <button
                key={key}
                type="button"
                onClick={() => handleSelectScenario(key)}
                className={`px-3 py-1 rounded-full border font-mono text-[11px] whitespace-nowrap transition-colors duration-120 cursor-pointer ${
                  isActive
                    ? 'bg-primary-container border-primary text-on-primary-container'
                    : 'bg-surface border-outline-variant text-on-surface-variant hover:text-on-surface hover:border-outline'
                }`}
              >
                {s.label}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={handleRunSimulation}
          className="shrink-0 inline-flex items-center justify-center gap-2 px-4 py-2 rounded-[6px] bg-primary text-on-primary text-[13px] font-medium whitespace-nowrap transition-colors duration-120 hover:bg-on-primary-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary cursor-pointer"
        >
          <Play className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>Run Trace Simulation</span>
        </button>
      </section>

      {/* Split Workspace (5/11 Left, 6/11 Right) */}
      <section aria-label="Sensory Frame Builder and Pipeline Log" className="grid grid-cols-1 xl:grid-cols-11 gap-5 flex-1 items-stretch">
        {/* Left Panel: Input Sensory Frame Builder */}
        <article className="xl:col-span-5 bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col justify-between gap-4">
          <div className="flex flex-col gap-4">
            <header className="flex items-center justify-between gap-2">
              <h2 className="text-[14px] font-semibold text-on-surface">Input Sensory Frame Builder</h2>
              <span className="font-mono text-[11px] text-primary">JSON SCHEMA v2</span>
            </header>

            <div className="flex flex-col gap-3">
              <div className="flex flex-col gap-1">
                <label htmlFor="input-modality" className="font-mono text-[11px] text-on-surface-variant">
                  modality_tokens
                </label>
                <input
                  id="input-modality"
                  type="text"
                  value={modalityTokens}
                  onChange={(e) => setModalityTokens(e.target.value)}
                  className="w-full bg-surface border border-outline-variant rounded-[6px] px-3 py-2 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
                />
              </div>

              <div className="flex flex-col gap-1">
                <label htmlFor="input-place" className="font-mono text-[11px] text-on-surface-variant">
                  place_anchor_id
                </label>
                <input
                  id="input-place"
                  type="text"
                  value={placeAnchorId}
                  onChange={(e) => setPlaceAnchorId(e.target.value)}
                  className="w-full bg-surface border border-outline-variant rounded-[6px] px-3 py-2 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
                />
              </div>

              <div className="flex flex-col gap-1">
                <label htmlFor="input-source" className="font-mono text-[11px] text-on-surface-variant">
                  source_origin
                </label>
                <input
                  id="input-source"
                  type="text"
                  value={sourceOrigin}
                  onChange={(e) => setSourceOrigin(e.target.value)}
                  className="w-full bg-surface border border-outline-variant rounded-[6px] px-3 py-2 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="flex flex-col gap-1">
                  <label htmlFor="input-verification" className="font-mono text-[11px] text-on-surface-variant">
                    verification_status
                  </label>
                  <input
                    id="input-verification"
                    type="text"
                    value={verificationStatus}
                    onChange={(e) => setVerificationStatus(e.target.value)}
                    className="w-full bg-surface border border-outline-variant rounded-[6px] px-3 py-2 font-mono text-[11px] text-verified focus:border-primary focus:outline-none"
                  />
                </div>
                <div className="flex flex-col gap-1">
                  <label htmlFor="input-reward" className="font-mono text-[11px] text-on-surface-variant">
                    reward_outcome
                  </label>
                  <input
                    id="input-reward"
                    type="text"
                    value={rewardOutcome}
                    onChange={(e) => setRewardOutcome(e.target.value)}
                    className="w-full bg-surface border border-outline-variant rounded-[6px] px-3 py-2 font-mono text-[11px] text-on-surface tabular-nums focus:border-primary focus:outline-none"
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="bg-surface border border-outline-variant rounded-[8px] p-3 flex flex-col gap-1">
            <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
              Serialized Frame
            </span>
            <pre className="font-mono text-[11px] text-on-surface-variant overflow-x-auto leading-relaxed">
              {serializedPreview}
            </pre>
          </div>

          {/* Quick Free-Text Encode */}
          <section
            aria-label="Quick Free-Text Encode"
            className="bg-surface border border-outline-variant rounded-[8px] p-3 flex flex-col gap-2"
          >
            <header className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                Quick Free-Text Encode
              </span>
              <span className="font-mono text-[11px] text-primary">POST /api/remember_text</span>
            </header>
            <input
              type="text"
              value={freeText}
              onChange={(e) => setFreeText(e.target.value)}
              aria-label="Free-text fact input"
              className="w-full bg-surface-container-low border border-outline-variant rounded-[4px] px-2.5 py-1.5 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
            />
            <div className="grid grid-cols-2 gap-1.5">
              <input
                type="text"
                value={ftSource}
                onChange={(e) => setFtSource(e.target.value)}
                aria-label="source_origin"
                className="bg-surface-container-low border border-outline-variant rounded-[4px] px-2.5 py-1 font-mono text-[11px] text-on-surface focus:border-primary focus:outline-none"
              />
              <input
                type="text"
                value={ftTrust}
                onChange={(e) => setFtTrust(e.target.value)}
                aria-label="source_trust_tier"
                className="bg-surface-container-low border border-outline-variant rounded-[4px] px-2.5 py-1 font-mono text-[11px] text-on-surface tabular-nums focus:border-primary focus:outline-none"
              />
            </div>
            <div className="flex items-center justify-between gap-2">
              <label className="inline-flex items-center gap-1.5 font-mono text-[11px] text-on-surface-variant cursor-pointer">
                <input
                  type="checkbox"
                  checked={ftTrustedInternal}
                  onChange={(e) => setFtTrustedInternal(e.target.checked)}
                  className="rounded bg-surface-container-low border-outline-variant accent-primary"
                />
                <span>trusted_internal</span>
              </label>
              <button
                type="button"
                onClick={handleExtractAndEncode}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-[6px] bg-primary text-on-primary font-mono text-[11px] font-medium hover:bg-on-primary-container transition-colors cursor-pointer"
              >
                <span>Extract &amp; Encode</span>
              </button>
            </div>
            <p
              className={`font-mono text-[11px] tabular-nums ${
                ftResult.ok === true
                  ? 'text-verified'
                  : ftResult.ok === false
                    ? 'text-quarantined'
                    : 'text-on-surface-variant'
              }`}
            >
              {ftResult.text}
            </p>
          </section>
        </article>

        {/* Right Panel: Step-by-Step Pipeline Execution Log */}
        <article className="xl:col-span-6 bg-surface-container-low border border-outline-variant rounded-[8px] p-5 flex flex-col justify-between gap-4">
          <div className="flex flex-col gap-4">
            <header className="flex items-center justify-between gap-2">
              <div className="flex flex-col gap-0.5">
                <h2 className="text-[14px] font-semibold text-on-surface">
                  Step-by-Step Pipeline Execution Log
                </h2>
                <p className="text-[12px] text-on-surface-variant">{scenario.subtitle}</p>
              </div>
              <span className={scenario.overall === 'PASS' ? passBadgeCls : failBadgeCls}>
                {scenario.overall}
              </span>
            </header>

            <ol className="flex flex-col gap-2.5">
              {scenario.steps.map((st, idx) => (
                <li
                  key={st.title}
                  className="bg-surface border border-outline-variant rounded-[8px] p-3 flex items-start justify-between gap-3"
                >
                  <div className="flex items-start gap-3 min-w-0">
                    <span className="w-6 h-6 rounded-full bg-primary-container border border-primary text-on-primary-container font-mono text-[11px] flex items-center justify-center shrink-0">
                      {idx + 1}
                    </span>
                    <div className="flex flex-col gap-0.5 min-w-0">
                      <h3 className="text-[14px] font-semibold text-on-surface">{st.title}</h3>
                      <p className="font-mono text-[11px] text-on-surface-variant tabular-nums">{st.detail}</p>
                    </div>
                  </div>
                  <span className={st.status === 'PASS' ? passBadgeCls : failBadgeCls}>{st.status}</span>
                </li>
              ))}
            </ol>
          </div>

          <section
            aria-label="Matched Procedural Policy"
            className="bg-surface border border-outline-variant rounded-[8px] p-3 flex flex-col gap-2"
          >
            <header className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-medium uppercase tracking-[0.02em] text-on-surface-variant">
                Matched Procedural Policy
              </span>
              <button
                type="button"
                onClick={handleQueryPolicy}
                className="font-mono text-[11px] text-primary hover:text-on-primary-container transition-colors cursor-pointer"
              >
                Query /api/policy/select
              </button>
            </header>
            <div className="grid grid-cols-3 gap-3">
              <div className="flex flex-col gap-0.5">
                <span className="text-[12px] text-on-surface-variant">policy_id</span>
                <span className="font-mono text-[11px] text-on-surface truncate">
                  {matchedPolicy.policyId}
                </span>
              </div>
              <div className="flex flex-col gap-0.5">
                <span className="text-[12px] text-on-surface-variant">q_value_estimate</span>
                <span className="font-mono text-[11px] text-verified tabular-nums">
                  {matchedPolicy.qValueEstimate.toFixed(2)}
                </span>
              </div>
              <div className="flex flex-col gap-0.5">
                <span className="text-[12px] text-on-surface-variant">action_sequence</span>
                <span className="font-mono text-[11px] text-primary truncate">
                  [{matchedPolicy.actionSequence.join(', ')}]
                </span>
              </div>
            </div>
          </section>
        </article>
      </section>
    </div>
  );
}
