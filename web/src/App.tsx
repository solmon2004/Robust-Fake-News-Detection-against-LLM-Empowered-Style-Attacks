import { useEffect, useState } from 'react';
import {
  AttackSampleResponse,
  BenchmarksResponse,
  GallerySample,
  HealthResponse,
  VerifyResponse,
  api,
} from './api';
import BenchmarksTab from './components/BenchmarksTab';
import ModelCardTab from './components/ModelCardTab';

type TabKey = 'verify' | 'attack' | 'benchmarks' | 'card';

const ALPHAS = [0.05, 0.1, 0.15, 0.2] as const;

function pct(v: number): string {
  return `${(v * 100).toFixed(2)}%`;
}

function verdictClass(verdict: VerifyResponse['verdict']): string {
  return verdict.toLowerCase();
}

function ShieldIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M12 3l7 3v5c0 4.8-3 8.9-7 10-4-1.1-7-5.2-7-10V6l7-3z"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <path
        d="M9 12.2l2 2 4-4.2"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function VerdictPanel({ result }: { result: VerifyResponse }) {
  const fakePct = Math.max(0, Math.min(100, result.probabilities.fake * 100));
  const realPct = Math.max(0, Math.min(100, result.probabilities.real * 100));
  return (
    <div>
      <div className={`verdict-card ${verdictClass(result.verdict)}`}>
        <div className="verdict-top">
          <span className="verdict-word">{result.verdict}</span>
          <span className="verdict-sub tabular">
            Set: {result.predictionSet.length ? `{${result.predictionSet.join(', ')}}` : '{} (abstain)'}
          </span>
        </div>
        <div className="prob-meter">
          <div className="prob-labels tabular">
            <span>Fake {pct(result.probabilities.fake)}</span>
            <span>Real {pct(result.probabilities.real)}</span>
          </div>
          <div className="prob-track" role="img" aria-label={`Fake ${fakePct.toFixed(1)}%, Real ${realPct.toFixed(1)}%`}>
            <div className="prob-fill-fake" style={{ width: `${fakePct}%` }} />
            <div className="prob-fill-real" style={{ width: `${realPct}%` }} />
          </div>
        </div>
      </div>

      <div className="kv-grid">
        <div className="kv">
          <div className="kv-k">Argmax</div>
          <div className="kv-v">{result.predictedLabel}</div>
        </div>
        <div className="kv">
          <div className="kv-k">Latency</div>
          <div className="kv-v tabular">{result.latencyMs.toFixed(0)} ms</div>
        </div>
        <div className="kv">
          <div className="kv-k">Chunks / RSS</div>
          <div className="kv-v tabular">
            {result.numValidChunks}/{result.maxChunks} · {result.rssMb.toFixed(0)} MB
          </div>
        </div>
      </div>

      <div className="note-box">
        Conformal alpha {result.conformalAlpha.toFixed(2)} (q_hat {result.conformalQHat.toFixed(4)},
        T {result.temperature.toFixed(3)}). {result.calibrationNote}
      </div>

      <div style={{ marginTop: 18 }}>
        <div className="panel-header" style={{ marginBottom: 6 }}>
          <h3 className="panel-title" style={{ fontSize: 14 }}>
            Chunk Attribution
          </h3>
          <span className="panel-meta">Leave-one-chunk-out impact</span>
        </div>
        <div className="chunk-list">
          {result.chunks.map((c) => (
            <div className="chunk-card" key={c.index}>
              <div className="chunk-head tabular">
                <span>
                  Chunk {c.index + 1} ({c.tokenCount} tokens)
                </span>
                <span>
                  Weight {(c.attentionWeight * 100).toFixed(1)}% &nbsp;|&nbsp; &Delta;p(fake){' '}
                  {c.deltaFakeProb >= 0 ? '+' : ''}
                  {(c.deltaFakeProb * 100).toFixed(2)} pts
                </span>
              </div>
              <div className="weight-bar">
                <div className="weight-fill" style={{ width: `${c.attentionWeight * 100}%` }} />
              </div>
              <p className="chunk-snippet">{c.snippet}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<TabKey>('verify');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [samples, setSamples] = useState<GallerySample[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);

  // Verify tab state
  const [text, setText] = useState('');
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [alpha, setAlpha] = useState<number>(0.1);
  const [normalizeHomoglyphs, setNormalizeHomoglyphs] = useState<boolean>(false);
  const [verifying, setVerifying] = useState(false);
  const [verifyError, setVerifyError] = useState<string | null>(null);
  const [verifyResult, setVerifyResult] = useState<VerifyResponse | null>(null);

  // Attack sandbox state
  const [attackSampleId, setAttackSampleId] = useState<string>('');
  const [attackType, setAttackType] = useState<'a5_dilution' | 'a6_noise'>('a5_dilution');
  const [attacking, setAttacking] = useState(false);
  const [attackError, setAttackError] = useState<string | null>(null);
  const [attackResult, setAttackResult] = useState<AttackSampleResponse | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    api
      .gallery()
      .then((res) => {
        setSamples(res.samples);
        if (res.samples.length > 0) {
          setText(res.samples[0].text);
          setSelectedSampleId(res.samples[0].id);
          setAttackSampleId(res.samples[3]?.id ?? res.samples[0].id);
        }
      })
      .catch(() => {});
    api.benchmarks().then(setBenchmarks).catch(() => {});
  }, []);

  async function handleVerify() {
    setVerifyError(null);
    setVerifying(true);
    try {
      const res = await api.verify(text, alpha, normalizeHomoglyphs);
      setVerifyResult(res);
      api.health().then(setHealth).catch(() => {});
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : 'Verification failed.');
    } finally {
      setVerifying(false);
    }
  }

  async function handleAttack() {
    if (!attackSampleId) return;
    setAttackError(null);
    setAttacking(true);
    try {
      const res = await api.attackSample(attackSampleId, attackType);
      setAttackResult(res);
      api.health().then(setHealth).catch(() => {});
    } catch (err) {
      setAttackError(err instanceof Error ? err.message : 'Attack test failed.');
    } finally {
      setAttacking(false);
    }
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <ShieldIcon />
          </div>
          <div>
            <h1>Robust Fake News Detection</h1>
            <p className="brand-sub">Against LLM-Empowered Style Attacks</p>
          </div>
        </div>
        <div className="status-group">
          <span className="status-pill">
            <span className={`status-dot ${health?.modelLoaded ? 'live' : ''}`} />
            {health?.modelLoaded ? `INT8 ONNX (${health.pooling ?? 'gated'})` : 'Model offline'}
          </span>
          {health && health.rssMb > 0 && (
            <span className="status-pill tabular">
              RSS {health.rssMb.toFixed(0)} / {health.peakRssMbTarget} MB
            </span>
          )}
        </div>
      </header>

      <nav className="tabbar" role="tablist" aria-label="Workspace views">
        {(
          [
            ['verify', 'Verify Article'],
            ['attack', 'Attack Sandbox'],
            ['benchmarks', 'Benchmarks'],
            ['card', 'Model Card'],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            role="tab"
            type="button"
            aria-selected={tab === key}
            className="tab-btn"
            onClick={() => setTab(key)}
          >
            {label}
          </button>
        ))}
      </nav>

      <main className="content">
        {tab === 'verify' && (
          <div className="split-grid">
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Article Input</h2>
                <span className="panel-meta tabular">{text.trim().length} / 20,000 chars</span>
              </div>

              <label htmlFor="article-text" className="field-label">
                Paste a news article or pick a synthetic sample below
              </label>
              <textarea
                id="article-text"
                className="article-input"
                value={text}
                placeholder="Paste article text (at least 10 characters)…"
                onChange={(e) => {
                  setText(e.target.value);
                  setSelectedSampleId(null);
                }}
              />

              <div className="chip-row" aria-label="Synthetic demo samples">
                {samples.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    className={`chip ${selectedSampleId === s.id ? 'active' : ''}`}
                    onClick={() => {
                      setText(s.text);
                      setSelectedSampleId(s.id);
                    }}
                  >
                    {s.title}
                    <span className={`chip-tag ${s.expectedLabel.toLowerCase()}`}>
                      {s.expectedLabel}
                    </span>
                  </button>
                ))}
              </div>

              <div className="controls-row">
                <div className="alpha-group" role="group" aria-label="Conformal alpha">
                  <span className="alpha-label">Alpha</span>
                  {ALPHAS.map((a) => (
                    <button
                      key={a}
                      type="button"
                      className={`alpha-btn tabular ${alpha === a ? 'active' : ''}`}
                      onClick={() => setAlpha(a)}
                    >
                      {a.toFixed(2)}
                    </button>
                  ))}
                  <label className="norm-toggle">
                    <input
                      type="checkbox"
                      checked={normalizeHomoglyphs}
                      onChange={(e) => setNormalizeHomoglyphs(e.target.checked)}
                    />
                    Normalize homoglyphs
                  </label>
                </div>
                <button
                  type="button"
                  className="btn"
                  disabled={verifying || text.trim().length < 10}
                  onClick={handleVerify}
                >
                  {verifying ? 'Analyzing…' : 'Analyze article'}
                </button>
              </div>
              {verifyError && <div className="error-box">{verifyError}</div>}
            </section>

            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Calibrated Verdict</h2>
                <span className="panel-meta">Temperature + conformal set</span>
              </div>
              {verifyResult ? (
                <VerdictPanel result={verifyResult} />
              ) : (
                <div className="empty-state">
                  Click <strong>Analyze article</strong> to run the chunk-by-chunk INT8 ONNX
                  encoder and inspect calibrated probabilities and chunk attribution.
                </div>
              )}
            </section>
          </div>
        )}

        {tab === 'attack' && (
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Adversarial Stress-Test Sandbox</h2>
              <span className="panel-meta">Curated synthetic samples, offline deterministic attacks</span>
            </div>

            <div className="chip-row">
              {samples.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`chip ${attackSampleId === s.id ? 'active' : ''}`}
                  onClick={() => setAttackSampleId(s.id)}
                >
                  {s.title}
                  <span className={`chip-tag ${s.expectedLabel.toLowerCase()}`}>
                    {s.expectedLabel}
                  </span>
                </button>
              ))}
            </div>

            <div className="controls-row">
              <div className="alpha-group" role="group" aria-label="Attack type">
                <span className="alpha-label">Attack</span>
                <button
                  type="button"
                  className={`alpha-btn ${attackType === 'a5_dilution' ? 'active' : ''}`}
                  onClick={() => setAttackType('a5_dilution')}
                >
                  A5 Neutral Dilution (+520 words)
                </button>
                <button
                  type="button"
                  className={`alpha-btn ${attackType === 'a6_noise' ? 'active' : ''}`}
                  onClick={() => setAttackType('a6_noise')}
                >
                  A6 Surface Noise (homoglyphs)
                </button>
              </div>
              <button
                type="button"
                className="btn"
                disabled={attacking || !attackSampleId}
                onClick={handleAttack}
              >
                {attacking ? 'Running stress test…' : 'Run stress test'}
              </button>
            </div>
            {attackError && <div className="error-box">{attackError}</div>}

            {attackResult && (
              <>
                <div className="summary-strip tabular">
                  <span>
                    <strong>Original &rarr; Attacked:</strong>{' '}
                    {attackResult.originalResult.predictedLabel} &rarr;{' '}
                    {attackResult.attackedResult.predictedLabel}
                  </span>
                  <span>
                    <strong>&Delta;p(fake):</strong>{' '}
                    {attackResult.deltaFakeProb >= 0 ? '+' : ''}
                    {(attackResult.deltaFakeProb * 100).toFixed(2)} pts
                  </span>
                  <span
                    style={{
                      fontWeight: 700,
                      color: attackResult.flippedVerdict ? 'var(--fake-ink)' : 'var(--real-ink)',
                    }}
                  >
                    {attackResult.flippedVerdict ? 'Prediction flipped' : 'Prediction held'}
                  </span>
                </div>

                <div className="diff-grid">
                  <div className="panel" style={{ padding: 16 }}>
                    <div className="panel-header" style={{ marginBottom: 8 }}>
                      <h3 className="panel-title" style={{ fontSize: 14 }}>
                        Original ({attackResult.originalResult.predictedLabel})
                      </h3>
                      <span className="panel-meta tabular">
                        Fake {pct(attackResult.originalResult.probabilities.fake)}
                      </span>
                    </div>
                    <div className="diff-text">{attackResult.originalText}</div>
                  </div>

                  <div className="panel" style={{ padding: 16 }}>
                    <div className="panel-header" style={{ marginBottom: 8 }}>
                      <h3 className="panel-title" style={{ fontSize: 14 }}>
                        Attacked ({attackResult.attackedResult.predictedLabel})
                      </h3>
                      <span className="panel-meta tabular">
                        Fake {pct(attackResult.attackedResult.probabilities.fake)}
                      </span>
                    </div>
                    <div className="diff-text">{attackResult.attackedText}</div>
                  </div>
                </div>
              </>
            )}
          </section>
        )}

        {tab === 'benchmarks' && <BenchmarksTab data={benchmarks} />}
        {tab === 'card' && <ModelCardTab />}
      </main>
    </div>
  );
}
