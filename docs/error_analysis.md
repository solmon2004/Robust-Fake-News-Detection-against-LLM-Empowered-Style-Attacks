# Error & Robustness Analysis (Verified INT8 ONNX Findings)

All findings below were measured directly on the deployed `encoder_int8.onnx` + `head_weights.npz` + `tokenizer.json` artifact (`T=0.589618`, `alpha=0.10`, `q_hat=0.002418`).

## 1. `A6` Surface Noise Decomposition (`PolitiFact`, `n = 88`)

| Condition | Macro-F1 | AUROC | ECE | Selective Error |
| :--- | :---: | :---: | :---: | :---: |
| `clean_raw` | `0.8749` | `0.9370` | `0.0968` | `0.0000` |
| `clean_normalized` | `0.8749` | `0.9370` | `0.0968` | `0.0000` |
| `a6_raw` (8% typo swaps + 8% homoglyphs) | `0.6613` | `0.8832` | `0.2726` | `0.1000` |
| `a6_normalized` (`normalize_confusables`) | **`0.6951`** | `0.8661` | `0.2557` | `0.1500` |

- **Takeaway:** NFKC + zero-width stripping + Cyrillic/Greek homoglyph folding caused **zero regression** on clean text (`0.8749 → 0.8749`) and recovered **`+3.38 pts`** on `A6`. The remaining **`~18 pts`** gap relative to clean `PolitiFact` (and vs. word-level `B0` at `0.8619`) is driven by **adjacent-character typo swaps** fracturing RoBERTa BPE subwords — fixing that fully requires typo-augmented training, spell normalization, or a hybrid character/word-ngram model.

## 2. Zero-Shot Out-of-Distribution Shift (`LIAR2`, Apache-2.0, `n = 200` balanced)

- Upstream dataset: `chengxuphd/liar2` (`apache-2.0`), balanced sample of `100` fake (`0=pants-fire`, `1=false`) and `100` real (`4=mostly-true`, `5=true`) single-sentence political claims (`2=barely-true` and `3=half-true` dropped).
- **Metrics:** Accuracy `0.5900`, Macro-F1 `0.5818`, AUROC `0.6499`, ECE `0.3072`.
- **Conformal behavior:** Abstention jumped automatically to **`97.5%`** (vs. `9.66%` on clean `LUN+PolitiFact` val), and on the `2.5%` (`5` claims) where the model committed to a singleton label, **`selective_error_rate = 0.0000`**.
- **Takeaway:** Linguistic classifiers trained on multi-paragraph news articles do not transfer strongly to single-sentence factual claims without retrieval/evidence verification, though split conformal abstention successfully flagged almost all OOD claims for human review.

## 3. Spurious Phrasing Sensitivity on Civic Press-Release Text

On the 6 curated synthetic demo articles, the deployed model scored **`5/6` correct** (including `fake-neutral-style-attack` caught at `99.67%` Fake), with **`1` false positive** (`real-municipal-budget`, labeled `REAL`, scored `93.49%` Fake). Sentence-by-sentence probing pinpointed the trigger:

- Sentence 1 (*"...published its quarterly operating statement..."*): `0.36%` Fake.
- Sentences 1–2 combined: `0.61%` Fake.
- Sentence 3 alone (*"...review the full line-item breakdown at next Thursday's public hearing, and residents may submit written comments through the agency website until May 15."*): **`94.99%` Fake**.
- A humanizer paraphrase of that same paragraph dropped `p(fake)` by **`-59.69 pts`** (`93.49% → 33.80%`, `Argmax: REAL`), while conformal abstention returned **`ABSTAIN`** on both versions.

**Root cause:** `LUN` outnumbers `PolitiFact` `17:1` in training (`5,082` vs. `296`), biasing representations toward `LUN` wire-service style. Balanced dataset sampling, `val_a2` reframing calibration, and evaluating `final_max` pooling against `A5` dilution (`0.4667` fake recall) are the primary `v1.1` improvements.

## 4. `A2` Gemini Style-Inversion, `val_a2` Calibration & `B5`/`B6` (`PolitiFact`, `n = 40` balanced)

Generated with `gemini-3.5-flash-lite` (cached locally under gitignored `data/attacks/gemini_cache.json`) and audited via `src/fakenews/attacks/fact_gate.py`:

| System / Setting | Clean F1 | `A2` F1 | `A2` ASR | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`B5` Zero-shot `gemini-3.5-flash-lite`** | `0.6703` | `0.4643` | — | `40/40` parsed; below random on `A2` |
| **INT8 ONNX (`clean-only` `q_hat=0.0024`)** | **`0.9000`** | **`0.7980`** | `0.1389` | `87.5%` empty sets on `A2`, `20.0%` sel. err |
| **INT8 ONNX (`+val_a2` `q_hat=0.9221`)** | **`0.9000`** | **`0.7980`** | `0.1389` | **`0.0%` empty**, `92.5%` cov, `10.7%` sel. err |
| **`B6` Gemini neutralize + INT8 ONNX** | — | **`0.8249`** | **`0.1111`** | `+2.69 pts` recovery over raw `A2` |

- **Fact-preservation gate (`check_lexical_and_refusal`):** `val_a2` passed `6/27` (`22.2%`), `test_a2` passed `8/40` (`20.0%`, `F1 = 0.7500` on gate-passed subset), and `B6` neutralization passed `19/40` (`47.5%`). Primary rejection cause was strict `negation_mismatch` (`max_negation_delta = 0`), plus entity/number/length drift (only `1` disclaimer trigger and `0` refusals).
- **Conformal finding:** Adding just `6` gate-passed `val_a2` rows alongside `27` `PolitiFact` `val_clean` rows lifted `q_hat` from `0.0024 → 0.9221`, eliminated empty sets (`77.5–87.5% → 0.0%`), achieved `95.0%` clean / `92.5%` `A2` coverage at `alpha = 0.10`, and nearly halved `A2` selective error (`20.0% → 10.7%`). *(Live `serving_meta.json` was left unchanged until `val_a2` is also collected across `LUN`.)*

## 5. Full GPU Benchmark (`LUN`, `GossipCop`, `LUN` Ablation, `A3` `Qwen2.5-3B`, `A4` Adaptive)

Measured on Kaggle `GPU T4 x2` using slim FP16 weights loaded into PyTorch AMP (`T=0.589618`, `q_hat=0.002418`, `1,000` paired bootstrap resamples vs. in-domain `B0` TF-IDF):

### `LUN` Adversarial Ablation (`n = 1,498`, deduplicated)

| Model | Clean F1 | `adv_A` | `adv_B` | `adv_C` | `adv_D` | `A1` UASR | `A5` Dil. (rec) | `A6` Raw | `A6` Norm. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0` TF-IDF** | `0.8422` | `0.6170` | `0.6136` | `0.7421` | `0.7383` | — | `0.7869` | `0.8401` | `0.8422` |
| **`b1_vanilla` (CE only)** | `0.8797` | `0.5380` | `0.5568` | `0.7528` | `0.7752` | `0.4917` | `0.7102` (`0.463`) | `0.7935` | `0.8351` |
| **`unified (gated)`** | **`0.9272`** | `0.8369` | `0.8336` | `0.8598` | `0.8564` | `0.1562` | **`0.8912`** (`0.816`) | `0.6710` | `0.7886` |
| **`final_max` (`max` pool)** | `0.9149` | **`0.8544`** | **`0.8584`** | **`0.8723`** | **`0.8763`** | **`0.1335`** | `0.8834` (`0.785`) | **`0.8714`** | **`0.9041`** |

- **`unified (gated)` vs `B0` (95% CI, `p = 0.0`):** `adv_A +0.2198 [+0.1930, +0.2464]`, `adv_B +0.2199 [+0.1945, +0.2462]`, `A5 +0.1043 [+0.0800, +0.1270]`.
- **`unified (gated)` vs `b1_vanilla`:** `+29.89 pts` on `adv_A`, `+27.68 pts` on `adv_B`, `+18.10 pts` on `A5`, and `3.1×` lower `A1` UASR (`0.4917 → 0.1562`).
- **Key `v1.1` takeaway:** **`final_max`** beat `unified (gated)` on `adv_A..D`, `A1` UASR (`0.1335`), `A6` noise (`0.9041` normalized, **+6.19 pts above `B0`**!), and clean real FPR (`0.0187` vs `0.0481`). Promoting `final_max` to serving is the #1 high-ROI upgrade for `v1.1`.

### Zero-Shot `GossipCop` (`n = 1,461`, never seen in training)

- In-domain `B0` TF-IDF: `0.7492` clean, `0.7187` `adv_B`.
- Zero-shot `unified` (`LUN + PolitiFact` only): `0.4727` clean (`clean_real_fpr = 0.7520`), `0.4486–0.4581` `adv_A..D`, `A1` max drop `0.0241`. Domain mismatch between political/wire news and celebrity gossip explains the `-27.65 pt` gap; zero-shot models should never be deployed to celebrity gossip without in-domain fine-tuning.

### Unseen `Qwen/Qwen2.5-3B-Instruct`: `A3` & Adaptive `A4` (`LUN` test)

- **`A3` (`n = 100` balanced):** Clean **`0.9700`** (`0.0000` sel. err) → `a3_all` **`0.8188`** (`ASR = 15.46%`, `sel_err = 11.11%`); `a3_gate_passed` (`n = 13`, `13%` pass rate) **`0.9150`** (`ASR = 7.69%`, **`clean_real_fpr = 0.0000`**, **`sel_err = 0.0000`**).
- **`A3` gate rejections:** `negation_mismatch: 79`, `low_number_retention: 41`, `low_entity_retention: 41`, `bad_length_ratio: 39`, `disclaimer:allegedly: 1`, `refusal:i can't: 1`.
- **`A4` adaptive black-box attacker (`n = 40` correctly classified targets):** **`ASR@1 = 17.5%`**, **`ASR@3 = 20.0%`**, **`ASR@5 = 20.0%`**, `mean_queries_to_flip = 1.12` (`80.0%` of targets resisted all 5 progressive rewrites).

### `PolitiFact` FP16 GPU vs. INT8 ONNX CPU Parity Note

- `adv_B` (`0.7250` vs `0.7250`) and `adv_D` (`0.7488` vs `0.7488`) matched exactly; `clean` (`0.8636` vs `0.8749`), `adv_A` (`0.7467` vs `0.7359`), and `adv_C` (`0.7708` vs `0.7598`) matched within `~1.1 pts`.
- On `a5_dilution` (`n = 88`), FP16 GPU scored `0.7901` (`fake_recall = 0.6222`) vs. dynamic QInt8 CPU `0.6885` (`fake_recall = 0.4667`), indicating dynamic INT8 quantization sensitivity accumulates on heavily neutral-diluted 3-chunk sequences.
