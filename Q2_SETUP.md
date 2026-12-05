# Quyen Q2 — Leakage-Safe Features & Student-Grouped Split

**Scope:** Continue after Q1 data readiness is confirmed. No training or test evaluation in Q2.

## New files
- `configs/base.toml`
- `src/quizzard/data_pipeline.py`
- `tests/test_data_pipeline.py`
- `Q2_TERESA_REVIEW.md`

**Do not replace** the Q1 `src/quizzard/data_readiness.py` or the official corrected CSV.

## Dependency update
In `pyproject.toml` add `"scikit-learn>=1.4"` to `[project].dependencies` alongside your Q1 pandas and gdown entries.

From VS Code PowerShell (project root, Q1 Conda env active):

```powershell
python -m pip install -e .
python -c "from importlib.metadata import version; from pathlib import Path; p=Path('requirements.txt'); old=p.read_text(encoding='utf-8').splitlines(); clean=[s for s in old if not s.lower().startswith('scikit-learn==')]; clean.append('scikit-learn=='+version('scikit-learn')); p.write_text('\n'.join(clean)+'\n',encoding='utf-8')"
```

Also pin development tools in `requirements-dev.txt` (the Q1 starter only referenced the runtime requirements and local package):

```powershell
python -c "from importlib.metadata import version; from pathlib import Path; Path('requirements-dev.txt').write_text('-r requirements.txt\n-e .\npytest=='+version('pytest')+'\nruff=='+version('ruff')+'\n',encoding='utf-8')"
```

For a fresh clone to install dependencies directly from Conda, update `environment.yml` to:

```yaml
name: evenhub-quizzard
channels:
  - conda-forge
dependencies:
  - python=3.12
  - pip
  - pip:
      - -r requirements-dev.txt
```

Do not overwrite your Q1 settings without confirming the current contents.

## Execute

```powershell
python -m pytest tests/test_data_pipeline.py -v
python -m quizzard.data_pipeline
python -m quizzard.data_pipeline  # should generate identical fingerprint
python -m ruff check --fix src/quizzard/data_pipeline.py tests/test_data_pipeline.py
python -m ruff format src/quizzard/data_pipeline.py tests/test_data_pipeline.py
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Outputs: `reports/split_summary.json`, aggregate stats and a training fingerprint. The raw / processed learner files stay ignored by Git. Q2 does not fit a model, disclose test-label prevalence, or score the held-out test.

## Key decisions
- Only the pre-response fields `skill`, `answer_type`, `tutor_mode` are available to model inputs.
- `user_id` is used to group splits and never passed as a model feature.
- Non-main problems, missing-skill records and `open_response` grading are excluded from this initial task.
- Student-grouped train/validation/test partitions target 60/20/20 **of learners**; row shares can differ due to varying interaction counts.
- `order_id` is used for stable sorting and hashing only; do not assume it is chronological.
- One-hot preprocessing is deliberately **unfitted**; fit it on training data only in Q3.
- `test` label statistics are deliberately withheld in Q2. No final test scores are produced.

## Git
Continue on `feat/quyen-foundation` (or your agreed Quyen branch). Do not merge without Teresa's independent review:

```powershell
git branch --show-current
git add configs/base.toml src/quizzard/data_pipeline.py tests/test_data_pipeline.py Q2_TERESA_REVIEW.md
git add pyproject.toml environment.yml requirements.txt requirements-dev.txt
git add reports/split_summary.json
git commit -m "Add leakage-safe pre-response feature contract"
git push origin feat/quyen-foundation
```

If your branch is named differently, substitute its actual name. Confirm no `data/raw/` or `data/processed/` files are staged.
