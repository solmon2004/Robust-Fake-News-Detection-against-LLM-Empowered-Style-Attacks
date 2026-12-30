# Model Card — Robust Fake News Detection against LLM-Empowered Style Attacks

## Summary

- **Architecture:** Shared `roberta-base` chunk encoder (`max_chunks=3`, `chunk_size=384`, `stride=256`) + mask-safe gated chunk attention pooling + binary veracity classifier (`0 = real`, `1 = fake`).
- **Training Objective:** Worst-view cross-entropy across original, mainstream-rewrite, and tabloid-rewrite views + symmetric Jensen-Shannon divergence consistency + gradient reversal layer (`style_weight=0.1`) against a 3-way style adversary + balanced `A5` neutral-padding augmentation (`a5_pad_ratio=0.2`). Attribution auxiliary loss was disabled (`attr_weight=0.0`) after verifying `real_attr_nonzero = 0` across all 3 benchmark datasets and confirming `b3_attr_off` matched `b3_attr_on` on clean validation.
- **Serving Artifact:** Torch-free, transformers-free chunk-by-chunk dynamic INT8 ONNX encoder (`encoder_int8.onnx`, `119.03 MB`) + compact NumPy aggregator/classifier archive (`head_weights.npz`, `2.26 MB`) + Rust `tokenizers` JSON (`tokenizer.json`, `3.56 MB`).

## Training Data & Hygiene

Trained on deduplicated `LUN` (`5,082` train / `896` val) and `PolitiFact` (`296` train / `53` val) splits derived once from upstream benchmark archives (`jiayingwu19/SheepDog`, KDD 2024). Validation was carved strictly from deduplicated training data via `np.random.default_rng(42)`. Post-deduplication overlap across `train`, `val`, and `test` (including paired `mainstream`/`tabloid` rewrites) is strictly `0 / 0 / 0`. `GossipCop` (`1,461` deduped test rows, `68` overlaps dropped from upstream test) is held out as an out-of-distribution test set.

No raw benchmark text is redistributed in this repository, GitHub Release, or container image.

## Export, Memory & Calibration Metrics (Verified)

| Metric | Value |
| :--- | :---: |
| Unified checkpoint (`lun,politifact`, gated, seed 42) | Unweighted val F1 `0.9611` (`pooled=0.9937`, `clean_fpr=0.0042`) |
| FP32 ONNX → INT8 ONNX size | `473.52 MB → 119.03 MB` (`+2.26 MB` NumPy head) |
| FP32 PyTorch vs ONNX + NumPy parity | `6.2e-7` max abs diff |
| INT8 class agreement / max prob drift | `1.0` / `0.003399` |
| Clean subprocess RSS (load / peak, `[1, 3, 384]`, ORT arena off) | `202.5 MB / 277.1 MB` |
| FastAPI + INT8 ONNX live process RSS (1–3 chunks) | `228.5–230.7 MB` |
| Temperature `T` (`val_temp=473`, `val_cal=476`, disjoint) | `0.589618` |
| ECE before → after temperature scaling | `0.024586 → 0.003663` |
| Conformal (`alpha=0.10`, clean val only) | `q_hat=0.002418`, `coverage=0.9034`, `empty_rate=0.0966`, `sel_err=0.0` |

## Verified INT8 ONNX Evaluation — `PolitiFact` (`n_test = 88`, deduplicated)

Evaluated with `scripts/eval_detector.py` using the deployed `encoder_int8.onnx` + `head_weights.npz` + `tokenizer.json` (`batch_size=1`, `T=0.589618`, `alpha=0.10`, `q_hat=0.002418`, 1,000 paired bootstrap resamples vs. `B0` TF-IDF 1–2g + LogReg fit on the matching deduplicated train split):

| View | INT8 ONNX F1 | `B0` TF-IDF F1 | Δ F1 (95% CI) | ASR | ECE | Cov | Abstain | Sel. Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | `0.8749` | `0.8858` | `-0.0110 [-0.0913, +0.0689]` | `0.0000` | `0.0968` | `0.2386` | `0.7614` | `0.0000` |
| `adv_A` | `0.7359` | `0.7157` | `+0.0202 [-0.0875, +0.1276]` | `0.1688` | `0.1853` | `0.0341` | `0.9659` | `0.0000` |
| `adv_B` | `0.7250` | `0.6951` | `+0.0299 [-0.0836, +0.1388]` | `0.1818` | `0.2284` | `0.0568` | `0.9432` | `0.0000` |
| `adv_C` | `0.7598` | `0.7843` | `-0.0245 [-0.1214, +0.0709]` | `0.1429` | `0.1792` | `0.0682` | `0.9318` | `0.0000` |
| `adv_D` | `0.7488` | `0.7628` | `-0.0140 [-0.1087, +0.0851]` | `0.1558` | `0.1842` | `0.0909` | `0.9091` | `0.0000` |
| `A5 Dilution` | `0.6885` | `0.8507` | `-0.1623 [-0.2827, -0.0398]` | `0.2078` | `0.1304` | `0.0000` | `1.0000` | `0.0000` |
| `A6 Noise` | `0.6613` | `0.8619` | `-0.2006 [-0.3117, -0.0957]` | `0.2987` | `0.2726` | `0.4091` | `0.5455` | `0.1000` |

- `A1` max drop: **`0.1499`** (vs. `0.1907` for `B0`) · `A1 UASR`: **`0.2208`** · All-attack `UASR`: **`0.5844`**
- Clean real FPR: **`0.0698`** · `A5` dilution fake recall: **`0.4667`**
- `A6` Unicode confusable defense (`normalize_confusables`): `0.8749 → 0.8749` clean (zero regression), `0.6613 → 0.6951` (`+3.38 pts` recovery; remaining gap driven by character-swap typos).
- **Zero-shot `LIAR2` OOD (`chengxuphd/liar2`, Apache-2.0, `n=200` balanced):** Macro-F1 `0.5818`, AUROC `0.6499`, abstention `97.5%`, selective error **`0.0000`**.
- **Gemini `A2` / `B5` / `B6` (`gemini-3.5-flash-lite`, `PolitiFact` `n=40` balanced):** INT8 ONNX `0.9000` clean / **`0.7980`** `A2` (vs. `B5` zero-shot Gemini `0.6703` clean / `0.4643` `A2`); `B6` neutralize + ONNX **`0.8249`** (`ASR = 0.1111`). Recalibrating on `PolitiFact` `val_clean (27) + val_a2 (6)` shifted `q_hat: 0.0024 → 0.9221`, eliminating empty sets (`87.5% → 0.0%`) with `92.5%` `A2` coverage and `10.7%` selective error.

## Full GPU Benchmark (`LUN`, `GossipCop`, Ablation, `A3` & `A4`)

- **`LUN` (`n=1,498`, Kaggle T4 FP16):** `unified (gated)` **`0.9272` clean / `0.8369` `adv_A` / `0.8336` `adv_B` / `0.8912` `A5`** (`+21.99 pts` vs `B0` on `adv_B`, `p=0.0`; **`+29.89 pts`** vs `b1_vanilla` on `adv_A`, cutting `A1` UASR **`49.17% → 15.62%`**).
- **`final_max` pooling (`LUN`, `n=1,498`):** **`0.8544` `adv_A` / `0.8584` `adv_B` / `0.8763` `adv_D` / `0.8714` `A6` raw / `0.9041` `A6` normalized** (`+6.19 pts` vs `B0`!), `A1` UASR **`13.35%`**, clean real FPR `0.0187` — top candidate to replace `gated` in `v1.2`.
- **Zero-shot `GossipCop` (`n=1,461`, out-of-domain):** `0.4727` clean (vs. in-domain `B0` `0.7492`), confirming domain adaptation is required for celebrity gossip.
- **Unseen `Qwen/Qwen2.5-3B-Instruct`:** `A3` (`n=100` balanced `LUN`): `0.9700` clean → **`0.8188`** `a3_all` (`0.9150` on `n=13` gate-passed, `0.0000` sel. err); adaptive `A4` (`n=40`): `ASR@1 = 17.5%`, **`ASR@3 = ASR@5 = 20.0%`** (`mean_queries_to_flip = 1.12`).
- See [docs/error_analysis.md](docs/error_analysis.md) for full tables, `fact_gate` rejection counts, and the `PolitiFact` `A5` FP16-vs-INT8 parity note.

## Limitations & Responsible Use

1. **Clean-only conformal calibration (`val_cal_a2_n = 0`) & 17:1 `LUN`:`PolitiFact` domain imbalance:** Because clean `LUN` validation accuracy is near ceiling (`0.9978`), pooled temperature scaling (`T=0.5896`) and conformal calibration (`q_hat=0.0024` at `alpha=0.10`) produce over-conservative abstention on harder `PolitiFact` articles (`76.1%` clean abstain, `90.9–100%` attacked abstain), even though selective error remained `0.0000` on `clean`, `adv_A..D`, and `A5`. Add per-dataset calibration and `val_a2` reframing rows before relying on conformal sets under shift.
2. **Real `A5` and `A6` vulnerabilities:** On `PolitiFact`, `gated` pooling suffered `0.4667` fake recall under `+520`-word neutral dilution (`A5`), and BPE tokenization dropped `-20.06 pts` vs. `B0` under homoglyph noise (`A6`). Unicode confusable normalization and evaluating `final_max` pooling are top priorities for `v1.1`.
3. **Linguistic signals only:** This system does not retrieve facts or verify claims against primary sources. Never deploy it as an automated sole arbiter of truthfulness or moderation.
4. **Context window cap:** Articles beyond 3 overlapping chunks (`896` tokens) are truncated.
5. **Domain shift:** Trained primarily on `LUN` (which outnumbers `PolitiFact` 17:1 during training) and evaluated zero-shot on `GossipCop`; generalization to non-English text, breaking news, or novel LLM attack families is not guaranteed.
