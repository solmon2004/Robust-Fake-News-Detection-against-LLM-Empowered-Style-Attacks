import { BenchmarksResponse } from '../api';

function pct(v: number | undefined | null): string {
  if (typeof v !== 'number' || Number.isNaN(v)) return '—';
  return `${(v * 100).toFixed(2)}%`;
}

export default function BenchmarksTab({ data }: { data: BenchmarksResponse | null }) {
  if (!data) {
    return (
      <div className="panel">
        <div className="empty-state">Loading benchmark records…</div>
      </div>
    );
  }

  const meta = data.servingMeta;
  const int8Size = typeof meta.int8_size_mb === 'number' ? `${meta.int8_size_mb.toFixed(1)} MB` : '—';
  const peakRss =
    typeof meta.subprocess_rss_peak_mb === 'number'
      ? `${meta.subprocess_rss_peak_mb.toFixed(1)} MB`
      : '—';
  const eceAfter = typeof meta.ece_after === 'number' ? pct(meta.ece_after) : '—';
  const eceBefore = typeof meta.ece_before === 'number' ? pct(meta.ece_before) : '—';
  const drift =
    typeof meta.int8_max_prob_drift === 'number'
      ? `${(meta.int8_max_prob_drift * 100).toFixed(2)}%`
      : '—';

  return (
    <div className="stack">
      <div className="metric-strip">
        <div className="metric-tile">
          <div className="metric-label">Unified Val Macro-F1</div>
          <div className="metric-value tabular">{pct(data.unifiedVal.bestValF1)}</div>
          <div className="metric-sub">
            Unweighted mean (LUN {pct(data.unifiedVal.perDataset.lun?.macroF1)}, PolitiFact{' '}
            {pct(data.unifiedVal.perDataset.politifact?.macroF1)})
          </div>
        </div>
        <div className="metric-tile">
          <div className="metric-label">INT8 Encoder Size</div>
          <div className="metric-value tabular">{int8Size}</div>
          <div className="metric-sub">Max prob drift {drift} vs FP32</div>
        </div>
        <div className="metric-tile">
          <div className="metric-label">Clean Serving Peak RSS</div>
          <div className="metric-value tabular">{peakRss}</div>
          <div className="metric-sub">Torch-free [1, 384] chunk loop</div>
        </div>
        <div className="metric-tile">
          <div className="metric-label">Calibration Error (ECE)</div>
          <div className="metric-value tabular">{eceAfter}</div>
          <div className="metric-sub">Down from {eceBefore} after T scaling</div>
        </div>
      </div>

      {data.evalReport ? (
        Object.entries(data.evalReport.datasets).map(([ds, payload]) => (
          <div className="panel" key={ds}>
            <div className="panel-header">
              <h2 className="panel-title">
                Deployed INT8 ONNX vs. B0 TF-IDF on {ds}
              </h2>
              <span className="panel-meta tabular">
                n_test={payload.n_test_deduped} · A1 max drop {(payload.a1_max_drop * 100).toFixed(2)} pts · A1 UASR{' '}
                {pct(payload.a1_uasr)}
              </span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>View</th>
                    <th className="num">ONNX F1</th>
                    <th className="num">B0 F1</th>
                    <th className="num">Delta (95% CI)</th>
                    <th className="num">ASR</th>
                    <th className="num">ECE</th>
                    <th className="num">Coverage</th>
                    <th className="num">Abstain</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(payload.onnx_views).map(([view, m]) => {
                    const b0 = payload.b0_views[view];
                    const ci = payload.paired_bootstrap_vs_b0[view];
                    return (
                      <tr key={view}>
                        <td>{view === 'a5_dilution' ? 'A5 Dilution' : view === 'a6_noise' ? 'A6 Noise' : view}</td>
                        <td className="num">{pct(m.macro_f1)}</td>
                        <td className="num">{pct(b0?.macro_f1)}</td>
                        <td className="num">
                          {ci
                            ? `${ci.delta >= 0 ? '+' : ''}${(ci.delta * 100).toFixed(2)} [${(ci.ci_low * 100).toFixed(2)}, ${(ci.ci_high * 100).toFixed(2)}]`
                            : '—'}
                        </td>
                        <td className="num">{pct(m.asr)}</td>
                        <td className="num">{pct(m.ece)}</td>
                        <td className="num">{pct(m.coverage)}</td>
                        <td className="num">{pct(m.abstention_rate)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="panel-meta" style={{ marginTop: 10 }}>
              Clean real FPR: {pct(payload.onnx_views.clean?.clean_real_fpr)} · A5 dilution fake recall:{' '}
              {pct(payload.onnx_views.a5_dilution?.fake_recall)}
              {payload.raw_upstream_clean_eval
                ? ` · Raw upstream clean F1 (n=${payload.raw_upstream_clean_eval.n_test_raw}): ${pct(payload.raw_upstream_clean_eval.macro_f1)}`
                : ''}
            </div>
          </div>
        ))
      ) : (
        <div className="panel">
          <div className="panel-header">
            <h2 className="panel-title">INT8 ONNX Attack Evaluation</h2>
            <span className="panel-meta">Pending local eval_report.json</span>
          </div>
          <p style={{ margin: 0, fontSize: 13.5, color: 'var(--ink-secondary)' }}>
            Run <code>scripts/eval_detector.py</code> locally to populate deduplicated test scores
            across clean, A1 (adv_A to adv_D), A5 dilution, and A6 surface noise against the B0
            TF-IDF baseline. This panel loads <code>eval_out/eval_report.json</code> automatically.
          </p>
        </div>
      )}

      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Data Hygiene Audit and B0 Vulnerability</h2>
          <span className="panel-meta">Verified Phase 0 splits (zero overlap incl. rewrites)</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Dataset</th>
                <th className="num">Train / Val / Test</th>
                <th className="num">Test Drops</th>
                <th>Overlap</th>
                <th className="num">Style Probe</th>
                <th className="num">B0 Clean</th>
                <th className="num">B0 Worst A1</th>
              </tr>
            </thead>
            <tbody>
              {data.dataAudit.map((row) => (
                <tr key={row.dataset}>
                  <td>{row.dataset}</td>
                  <td className="num">
                    {row.train.toLocaleString()} / {row.val.toLocaleString()} /{' '}
                    {row.test.toLocaleString()}
                  </td>
                  <td className="num">{row.testOverlapsDropped}</td>
                  <td>{row.postDedupOverlap}</td>
                  <td className="num">{pct(row.shortcutProbeCleanedF1)}</td>
                  <td className="num">{pct(row.b0CleanF1)}</td>
                  <td className="num">{pct(row.b0WorstA1F1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{ marginTop: 14 }}>
          {data.dataAudit.map((row) => (
            <div key={row.dataset} style={{ marginTop: 10 }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--ink-secondary)' }}>
                {row.dataset}: B0 clean vs. worst A1 style attack
              </div>
              <div className="bar-row">
                <span>Clean</span>
                <div className="bar-bg">
                  <div className="bar-fg-primary" style={{ width: `${row.b0CleanF1 * 100}%` }} />
                </div>
                <span className="num">{pct(row.b0CleanF1)}</span>
              </div>
              <div className="bar-row">
                <span>Worst A1</span>
                <div className="bar-bg">
                  <div className="bar-fg-muted" style={{ width: `${row.b0WorstA1F1 * 100}%` }} />
                </div>
                <span className="num">{pct(row.b0WorstA1F1)}</span>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">LUN Ablation Matrix (Clean Validation, n=896)</h2>
          <span className="panel-meta">Colab T4 FP16 AMP, 3 epochs each</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Pooling</th>
                <th>Objective</th>
                <th className="num">Val F1</th>
                <th className="num">Clean FPR</th>
                <th className="num">Train Loss</th>
                <th className="num">Epoch Sec</th>
              </tr>
            </thead>
            <tbody>
              {data.lunAblation.map((row) => (
                <tr key={row.run}>
                  <td>{row.run}</td>
                  <td>{row.pooling}</td>
                  <td>{row.objective}</td>
                  <td className="num">{pct(row.bestValF1)}</td>
                  <td className="num">{pct(row.cleanFpr)}</td>
                  <td className="num">{row.finalTrainLoss.toFixed(4)}</td>
                  <td className="num">{row.epochSeconds.toFixed(1)}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
