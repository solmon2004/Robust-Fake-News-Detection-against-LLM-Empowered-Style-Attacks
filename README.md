# Robust Fake News Detection against LLM-Empowered Style Attacks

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

*(Measured `B0` scores above ran on the original upstream splits; Phase 2/3 evaluates both raw and deduplicated splits.)*

## Local Setup & Quality Gates

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest -v --cov=fakenews
.\.venv\Scripts\ruff.exe check src scripts tests
.\.venv\Scripts\mypy.exe
```

## References

- Jiaying Wu, Jiafeng Guo, and Bryan Hooi, "Fake News in Sheep's Clothing: Robust Fake News Detection Against LLM-Empowered Style Attacks," KDD 2024 (`doi:10.1145/3637528.3671977`) · Upstream benchmark repository: `https://github.com/jiayingwu19/SheepDog`
