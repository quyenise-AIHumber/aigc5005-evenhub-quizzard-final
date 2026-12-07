# Tam: model comparison and documented evaluation (runbook)

This stage extends Quyen's verified Q1-Q4 foundation. It adds Random Forest,
a PyTorch MLP and two sanity baselines, compares everything on the **same**
validation rows, and documents the evaluation. It never reads held-out TEST
labels. `registry/v0001` stays untouched.

## What was added

| File | Purpose |
|---|---|
| `configs/compare.toml` | Model seeds, Random Forest / MLP settings, alert budget, privacy thresholds, **predeclared selection rule** |
| `src/quizzard/tam_models.py` | Validated settings, `AlertAll` baseline, Random Forest pipeline, `TorchMLPClassifier` |
| `src/quizzard/tam_compare.py` | Validation-only comparison, Q3 reproduction gate, seed dispersion, selection, segment analysis |
| `src/quizzard/tam_report.py` | Renders the aggregate JSON as Markdown tables (no hand-copied numbers) |
| `tests/test_tam_compare.py`, `tests/test_tam_report.py` | Synthetic-data tests (parametrized; PyTorch tests skip if torch is absent) |
| `TAM_MODEL_COMPARISON.md` | Method, evaluation and findings (fill in after the real run) |

## 1. Environment

```powershell
conda activate evenhub-quizzard
git pull
python -m pip install -e ".[torch]"
python -c "import torch; print(torch.__version__)"
python -m pytest -q
python -m ruff check .
```

The PyTorch tests are skipped when `torch` is missing, so install it before
claiming that the MLP is tested. After installing, pin the version you actually
have in `requirements.txt` (for example `torch==<output of the command above>`).

## 2. Put the corrected CSV in place

Use the same file as Quyen and Teresa: `data/raw/skill_builder_data_corrected_collapsed.csv`
(`python scripts/fetch_assistments.py`). It is Git-ignored. Do not commit it.

## 3. Run the comparison

```powershell
python -m quizzard.tam_compare
python -m quizzard.tam_report > reports/tam_tables.md
```

`tam_compare` stops with `Q3 not reproduced` unless the majority baseline and
Logistic Regression reproduce `reports/q3_validation.json` on the exact Q2 split
and seed. If that gate fails, fix the environment first; do not widen the
tolerance to make it pass without writing down why.

Outputs (aggregate only, safe to commit):

- `reports/tam_comparison.json`: per-seed rows, mean/std/min/max, selection
- `reports/tam_results.csv`: append-only per-seed log (Quyen's `results.csv` is untouched)
- `reports/tam_segments.json`: segment errors with small groups suppressed
- `reports/tam_tables.md`: tables for `TAM_MODEL_COMPARISON.md`

A full run trains the Random Forest and MLP once per seed (5 seeds), so allow
several minutes. `--skip-mlp` runs everything except the PyTorch model.

## 4. Write the findings yourself

Open `reports/tam_segments.json` and `reports/tam_tables.md`, then complete the
"Failure patterns" section of `TAM_MODEL_COMPARISON.md` with two patterns you can
point to in the numbers. The script lists segments; it does not interpret them.

## 5. Do not

- Do not read, score or tune on TEST. The held-out test is touched once, by Quyen, after selection.
- Do not change `configs/compare.toml`'s selection rule after seeing results.
- Do not commit learner-level rows, raw/processed CSVs, `.env` or tokens.
- Do not describe the result as mastery, learning or intervention-need prediction.

## AI acknowledgement

AI assistance was used to draft this code and its tests. Tam must read, run and
be able to explain every line before submitting it.
