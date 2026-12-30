# Robust Fake News Detection against LLM-Empowered Style Attacks

**Live Demo:** https://robust-fake-news-detection.onrender.com · **Release Artifacts:** [v1.0.0](https://github.com/solmon2004/Robust-Fake-News-Detection-against-LLM-Empowered-Style-Attacks/releases/tag/v1.0.0)

Research-to-production NLP and ML-security pipeline for evaluating and improving fake news detection robustness under LLM-empowered style, framing, unseen-generator, adaptive, long-context dilution, and surface-noise attacks.

## Data Provenance & Hygiene

- Upstream benchmark archives (`PolitiFact`, `GossipCop`, `LUN` from `https://github.com/jiayingwu19/SheepDog`) have **no explicit license file** and are **never committed** to this repository.
- Run `scripts/prepare_data.py --download` to fetch them once into gitignored `data/raw/`, convert them to UTF-8 JSONL under gitignored `data/processed/`, deduplicate, carve validation strictly from training, and verify `0` overlap across `train`, `val`, and `test` (including paired `mainstream`/`tabloid` rewrites).
- Binary labels: `0 = real`, `1 = fake`. Each of the 3 attribution views (`orig_fg`, `mainstream_fg`, `tabloid_fg`) stores an `(N, 4)` binary attribute matrix.

## Phase 0 Audit & `B0` Baseline (Verified)

| Dataset | Train / Val / Test (post-dedup) | Test Overlaps Dropped | Train↔Val / Train↔Test / Val↔Test Overlap | `B0` TF-IDF Clean → Worst `A1` (`adv_B`) |
| :--- | :---: | :---: | :---: | :---: |
| **PolitiFact** | 296 / 53 / 88 | 2 | `0 / 0 / 0` | `88.87% → 69.61%` |
| **GossipCop** | 5,149 / 908 / 1,461 | 68 | `0 / 0 / 0` | `74.97% → 71.07%` |
| **LUN** | 5,082 / 896 / 1,498 | 0 | `0 / 0 / 0` | `84.37% → 61.16%` |

*(Measured `B0` scores above ran on the original upstream splits.)*

## Trained Model, Export & `PolitiFact` INT8 Evaluation (Verified)

- **Unified checkpoint (`lun` + `politifact`, `gated` pooling, `seed=42`):** Unweighted val Macro-F1 **`0.9611`** (`pooled = 0.9937`, `clean_fpr = 0.0042`).
- **Low-RSS Serving Export:** Chunk-by-chunk dynamic INT8 ONNX encoder **`119.03 MB`** (`4×` smaller than `473.52 MB` FP32) + `2.26 MB` NumPy head (`head_weights.npz`) + Rust `tokenizers` (`tokenizer.json`). FP32 parity `6.2e-7`, INT8 class agreement `1.0` (`max_prob_drift = 0.0034`).
- **Memory footprint (zero `torch`, zero `transformers`):** Clean subprocess peak RSS **`277.1 MB`** (`202.5 MB` after load); live FastAPI + `encoder_int8.onnx` process RSS **`228.5–230.7 MB`** (1–3 chunks, under half of Render's `512 MB` limit).
- **Calibration (disjoint `val_temp=473` / `val_cal=476`):** `T = 0.589618`, ECE **`0.0246 → 0.0037`**.
- **Deduplicated `PolitiFact` INT8 ONNX vs. `B0` (`n=88`):** `clean 0.8749` (`0.8858` B0, raw upstream `0.8774`), `adv_A 0.7359` (`+2.02 pts` vs B0), `adv_B 0.7250` (`+2.99 pts` vs B0), `adv_C 0.7598`, `adv_D 0.7488`, `A5 dilution 0.6885` (`fake_recall = 0.4667`), `A6 noise 0.6613` (`0.6951` with `normalize_confusables`, `+3.38 pts` recovery, zero clean regression). `A1` max drop reduced from `0.1907` (`B0`) to **`0.1499`**; selective error **`0.0000`** on `clean`, `adv_A..D`, and `A5`.
- **Zero-shot `LIAR2` OOD (`chengxuphd/liar2`, Apache-2.0, `n=200` balanced):** Macro-F1 `0.5818`, AUROC `0.6499`, conformal abstention `97.5%`, selective error **`0.0000`**.
- **Gemini `A2`, `val_a2` Recalibration & `B5`/`B6` (`gemini-3.5-flash-lite`, `PolitiFact` `n=40`):** Our INT8 ONNX hit **`0.9000` clean / `0.7980` `A2`** (`+33.4 pts` over zero-shot Gemini `B5` at `0.4643`!), `B6` neutralization recovered to **`0.8249`** (`ASR = 0.1111`), and adding `6` gate-passed `val_a2` rows shifted `q_hat: 0.0024 → 0.9221` (`0.0%` empty sets, `92.5%` `A2` coverage at `alpha=0.10`).
- **Full `LUN` Adversarial Ablation (`n=1,498`, Kaggle T4):** `b1_vanilla` collapsed `0.8797 → 0.5380` on `adv_A` (`A1 UASR = 49.17%`); our **`unified (gated)`** held **`0.8369` `adv_A` / `0.8912` `A5`** (`+29.89 pts` vs vanilla, `+21.99 pts` vs `B0` at `p=0.0`, `A1 UASR = 15.62%`), and **`final_max`** reached **`0.8584` `adv_B` / `0.9041` `A6` normalized** (`A1 UASR = 13.35%`).
- **Unseen `Qwen/Qwen2.5-3B-Instruct` (`A3` & `A4`):** `A3` (`n=100` `LUN`): `0.9700` clean → **`0.8188`** `a3_all` (`0.9150` gate-passed); adaptive `A4` (`n=40`): `ASR@1 = 17.5%`, **`ASR@5 = 20.0%`** (`80%` held across 5 rewrites).
- **Cross-domain honesty (`GossipCop`, `n=1,461`, zero-shot):** `0.4727` clean (vs. in-domain `B0` `0.7492`), showing domain transfer limits without fine-tuning. See [MODEL_CARD.md](MODEL_CARD.md) and [docs/error_analysis.md](docs/error_analysis.md).

## Benchmarks & Memory Charts

![LUN Adversarial Ablation and Unseen Qwen2.5-3B A3/A4](docs/benchmarks/lun_ablation_and_a3_a4.png)
![PolitiFact Deduplicated Test: INT8 ONNX vs B0](docs/benchmarks/politifact_robustness.png)
![Gemini A2 Attack, B5/B6 Baselines, and Conformal Recalibration](docs/benchmarks/gemini_a2_and_b5_b6.png)
![In-Domain vs Zero-Shot Cross-Domain Generalization](docs/benchmarks/cross_domain_summary.png)
![Phase 0 Audit: Style Attacks Collapse Baseline TF-IDF](docs/benchmarks/data_audit_b0_drop.png)
![Memory Engineering: Serving RSS Under 512 MB Free Tier](docs/benchmarks/serving_rss_budget.png)

## Local Setup, Web App & Quality Gates

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,web]"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest -v --cov=fakenews
.\.venv\Scripts\ruff.exe check src scripts tests
.\.venv\Scripts\mypy.exe

# Run local web app (serves built web/dist + /v1/* API, zero torch/transformers)
cd web; npm install; npm run build; cd ..
.\.venv\Scripts\python.exe -m uvicorn fakenews.api.app:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

## References

- Jiaying Wu, Jiafeng Guo, and Bryan Hooi, "Fake News in Sheep's Clothing: Robust Fake News Detection Against LLM-Empowered Style Attacks," KDD 2024 (`doi:10.1145/3637528.3671977`) · Upstream benchmark repository: `https://github.com/jiayingwu19/SheepDog`
