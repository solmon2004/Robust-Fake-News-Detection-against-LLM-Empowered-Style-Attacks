export default function ModelCardTab() {
  return (
    <div className="stack">
      <div className="panel prose-col">
        <h3>Architecture and Serving Pipeline</h3>
        <p>
          Training uses a shared <code>roberta-base</code> chunk encoder with mask-safe gated
          chunk pooling, worst-view cross-entropy, symmetric Jensen-Shannon consistency across
          paired mainstream and tabloid rewrites, gradient reversal against a 3-way style
          adversary, and balanced A5 neutral-padding augmentation. Inference strips all training
          heads and runs torch-free inside a 512 MB memory budget.
        </p>
        <div className="flow-row">
          <span className="flow-node">Rust tokenizers</span>
          <span className="flow-sep">&rarr;</span>
          <span className="flow-node">Up to 3 chunks (384 / stride 256)</span>
          <span className="flow-sep">&rarr;</span>
          <span className="flow-node">INT8 ONNX encoder [1, 384]</span>
          <span className="flow-sep">&rarr;</span>
          <span className="flow-node">NumPy gated pooling + head</span>
          <span className="flow-sep">&rarr;</span>
          <span className="flow-node">Temperature + split conformal</span>
        </div>
        <p style={{ marginTop: 12 }}>
          Running valid chunks one at a time with ONNX Runtime memory arena and pattern planning
          disabled cuts peak serving RSS from 480.3 MB (batched [1, 6, 256]) to 277.1 MB, and makes
          leave-one-chunk-out attribution take under a millisecond with zero extra transformer
          passes.
        </p>
      </div>

      <div className="panel prose-col">
        <h3>Calibration Caveat and Known Limitations</h3>
        <ul>
          <li>
            <strong>Clean-only conformal calibration:</strong> The current manifest sets{' '}
            <code>val_cal_a2_n = 0</code> because no Gemini A2 validation rewrites were used in
            conformal calibration yet. After temperature sharpening (<code>T = 0.5896</code>), clean
            validation accuracy is near ceiling, so <code>q_hat</code> at <code>alpha = 0.10</code>{' '}
            drops to <code>0.0024</code>. That guarantees low selective error on in-distribution
            text but produces empty abstention sets on moderately high-confidence articles near
            0.99.
          </li>
          <li>
            <strong>Short-window coverage:</strong> Articles longer than 896 tokens are truncated
            beyond 3 overlapping chunks (size 384, stride 256).
          </li>
          <li>
            <strong>Stylistic vs. factual verification:</strong> This classifier evaluates linguistic
            and framing signals only; it does not check external knowledge bases or live news
            wires. Do not use it as a sole source of truth for high-stakes decisions.
          </li>
          <li>
            <strong>Synthetic demo gallery:</strong> Public sample articles in this app are original
            synthetic examples. Upstream benchmark texts from SheepDog carry no redistribution
            license and are never bundled in this repository or container image.
          </li>
        </ul>
      </div>

      <div className="panel prose-col">
        <h3>Reproducibility and Reference</h3>
        <pre className="code-block">
{`python scripts/prepare_data.py --download --datasets politifact gossipcop lun
python scripts/train_detector.py --datasets lun,politifact --pooling gated --amp --epochs 3
python scripts/export_onnx.py --checkpoint best.pt --output-dir models/unified_lun_pf
python scripts/calibrate_onnx.py --export-dir models/unified_lun_pf --datasets lun,politifact
python scripts/eval_detector.py --export-dir models/unified_lun_pf --output-dir models/unified_lun_pf/eval_out`}
        </pre>
        <p style={{ marginTop: 12 }}>
          Upstream benchmark dataset: Jiaying Wu, Jiafeng Guo, and Bryan Hooi, &ldquo;Fake News in
          Sheep&rsquo;s Clothing: Robust Fake News Detection Against LLM-Empowered Style
          Attacks,&rdquo; KDD 2024 (<code>doi:10.1145/3637528.3671977</code>).
        </p>
      </div>
    </div>
  );
}
