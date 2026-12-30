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
