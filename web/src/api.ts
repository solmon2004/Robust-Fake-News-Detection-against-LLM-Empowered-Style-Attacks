export interface HealthResponse {
  status: string;
  modelLoaded: boolean;
  servingMode: string | null;
  backbone: string | null;
  pooling: string | null;
  temperature: number | null;
  conformalAlpha: number | null;
  conformalQHat: number | null;
  rssMb: number;
  peakRssMbTarget: number;
  hasBenchmarks: boolean;
}

export interface ChunkAttribution {
  index: number;
  tokenCount: number;
  attentionWeight: number;
  deltaFakeProb: number;
  snippet: string;
}

export interface VerifyResponse {
  verdict: 'REAL' | 'FAKE' | 'ABSTAIN' | 'AMBIGUOUS';
  predictedLabel: 'REAL' | 'FAKE';
  predictionSet: string[];
  probabilities: {
    real: number;
    fake: number;
  };
  rawLogits: [number, number];
  temperature: number;
  conformalAlpha: number;
  conformalQHat: number;
  calibrationNote: string;
  latencyMs: number;
  numValidChunks: number;
  maxChunks: number;
  rssMb: number;
  chunks: ChunkAttribution[];
}

export interface GallerySample {
  id: string;
  title: string;
  category: string;
  expectedLabel: 'REAL' | 'FAKE';
  synthetic: boolean;
  text: string;
}

export interface AttackSampleResponse {
  sampleId: string;
  title: string;
  expectedLabel: 'REAL' | 'FAKE';
  attack: 'a5_dilution' | 'a6_noise';
  originalText: string;
  attackedText: string;
  originalResult: VerifyResponse;
  attackedResult: VerifyResponse;
  deltaFakeProb: number;
  flippedVerdict: boolean;
}

export interface DataAuditRow {
  dataset: string;
  rawTrain: number;
  rawTest: number;
  train: number;
  val: number;
  test: number;
  testOverlapsDropped: number;
  postDedupOverlap: string;
  b0CleanF1: number;
  b0WorstA1F1: number;
  shortcutProbeRawF1: number;
  shortcutProbeCleanedF1: number;
}

export interface LunAblationRow {
  run: string;
  pooling: string;
  objective: string;
  bestValF1: number;
  cleanFpr: number;
  finalTrainLoss: number;
  epochSeconds: number;
}

export interface EvalViewMetrics {
  accuracy: number;
  macro_f1: number;
  auroc: number;
  asr: number;
  ece: number;
  clean_real_fpr: number;
  fake_recall: number;
  coverage: number;
  empty_rate: number;
  ambiguous_rate: number;
  abstention_rate: number;
  selective_error_rate: number;
}

export interface EvalDatasetPayload {
  n_train: number;
  n_test_deduped: number;
  onnx_views: Record<string, EvalViewMetrics>;
  b0_views: Record<string, { accuracy: number; macro_f1: number; auroc: number; asr: number }>;
  paired_bootstrap_vs_b0: Record<
    string,
    { delta: number; ci_low: number; ci_high: number; p_value: number }
  >;
  a1_max_drop: number;
  a1_uasr: number;
  all_attacks_uasr: number;
  raw_upstream_clean_eval?: EvalViewMetrics & { n_test_raw: number };
}

export interface BenchmarksResponse {
  dataAudit: DataAuditRow[];
  lunAblation: LunAblationRow[];
  unifiedVal: {
    checkpoint: string;
    datasets: string[];
    pooling: string;
    bestValF1: number;
    pooledValF1: number;
    cleanFpr: number;
    perDataset: Record<string, { macroF1: number; cleanFpr: number }>;
  };
  servingMeta: Record<string, unknown>;
  evalReport: {
    int8_onnx: string;
    temperature: number;
    conformal_alpha: number;
    conformal_q_hat: number;
    datasets: Record<string, EvalDatasetPayload>;
  } | null;
  evalPending: boolean;
}

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  const payload = await res.json();
  if (!res.ok) {
    const msg =
      payload && typeof payload === 'object' && payload.error && typeof payload.error.message === 'string'
        ? payload.error.message
        : `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return payload as T;
}

export const api = {
  health: () => fetch('/v1/health').then((r) => parseJsonOrThrow<HealthResponse>(r)),
  gallery: () =>
    fetch('/v1/gallery').then((r) => parseJsonOrThrow<{ samples: GallerySample[] }>(r)),
  verify: (text: string, alpha: number, normalizeHomoglyphs = false) =>
    fetch('/v1/verify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, alpha, normalizeHomoglyphs }),
    }).then((r) => parseJsonOrThrow<VerifyResponse>(r)),
  attackSample: (sampleId: string, attack: 'a5_dilution' | 'a6_noise') =>
    fetch('/v1/attack-sample', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sampleId, attack }),
    }).then((r) => parseJsonOrThrow<AttackSampleResponse>(r)),
  benchmarks: () => fetch('/v1/benchmarks').then((r) => parseJsonOrThrow<BenchmarksResponse>(r)),
};
