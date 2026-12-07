# Quyen Q3 — Majority Baseline, Logistic Regression and Pilot Registry

**Goal:** Extend the existing Q1/Q2 project with *train-only preprocessing*, *validation-only model comparison*, *aggregate experiment tracking*, and an *immutable pilot v0001*. Q3 **does not select the capstone's final model and never evaluates held-out test labels**.

## Before starting: Q2 contract review

In the existing Windows VS Code project:

```powershell
conda activate evenhub-quizzard
python -m quizzard.data_pipeline
python -m pytest -q
```

Do not proceed if the Q2 source checksum, train fingerprint, or test isolation gate fails. Read `reports/split_summary.json`; make a note of its `train_fingerprint` value. It must match the Q3 output.

## Install this package

Download `EvenHub_Quyen_Q3_Baseline_Tracking_Pilot.zip` to Downloads, then from **the project root**:

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\EvenHub_Quyen_Q3_Baseline_Tracking_Pilot.zip" -DestinationPath "." -Force
```

Adds only these files:
- `configs/model.toml`
- `src/quizzard/q3_model.py`
- `src/quizzard/q3_tracking.py`
- `src/quizzard/q3_registry.py`
- `src/quizzard/q3.py`
- `tests/test_q3.py`
- `Q3_SETUP.md`, `Q3_TAM_HANDOFF.md`, `Q3_80_20_EXPLANATION.md`

Keep Q1/Q2 files unchanged. In `pyproject.toml`, ensure the runtime dependencies include `scikit-learn`, `numpy`, and `joblib` as well as Q1's `pandas` and `gdown`. For example:

```toml
[project]
# Keep existing name/version/requires-python unchanged.
# Replace only the existing `dependencies` array with the below list.
dependencies = [
  "pandas>=2.2",
  "gdown>=5.2",
  "scikit-learn>=1.4",
  "numpy>=1.26",
  "joblib>=1.3",
]
```

Do **not** paste a second `[project]` section into an existing `pyproject.toml`. `requirements.txt` should pin your actual installed versions and `requirements-dev.txt` should pin pytest/ruff. `environment.yml` should install `requirements-dev.txt` so a teammate can recreate the whole environment. If Q2 already implemented this, just add the explicit NumPy/joblib requirements and leave the rest.

```powershell
python -m pip install -e .
python -c "import sklearn, numpy, joblib; print('ML dependencies: PASS')"
```

To update required pinned package versions without overwriting your other pinned packages:

```powershell
@'
from importlib.metadata import version
from pathlib import Path
p = Path("requirements.txt")
existing = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
names = ["pandas", "gdown", "scikit-learn", "numpy", "joblib"]
existing = [line for line in existing if line.split("==")[0].strip().lower() not in {x.lower() for x in names}]
existing += [f"{name}=={version(name)}" for name in names]
p.write_text("\n".join(existing) + "\n", encoding="utf-8")
'@ | python -
```

## Review model settings

Open `configs/model.toml`:

```toml
c = 1.0
max_iter = 500
solver = "liblinear"
class_weight = "balanced"
risk_threshold = 0.50
```

The threshold predicts **class 0** (incorrect on first attempt / help requested). The model uses three categorical features from Q2, and the OneHotEncoder is fitted **inside a Pipeline** during `fit(X_train, y_train)`.

## Run all tests before training

```powershell
python -m pytest tests/test_q3.py -v
python -m pytest -q
python -m ruff check --fix src/quizzard/q3*.py tests/test_q3.py
python -m ruff format src/quizzard/q3*.py tests/test_q3.py
python -m ruff check .
python -m ruff format --check .
```

In a separate *synthetic* validation environment, all **47** existing and new tests passed. This is NOT a claim about your actual corrected dataset or your local Ruff run; verify both locally. Correct any Ruff issues before committing.

## Commit reviewed source code BEFORE training (important for traceability)

The pilot records the current Git SHA. Commit the exact source used for training **before** running the training command so that SHA identifies real code, not an outdated prior commit.

```powershell
git branch --show-current
git add configs/model.toml src/quizzard/q3.py src/quizzard/q3_model.py src/quizzard/q3_tracking.py src/quizzard/q3_registry.py tests/test_q3.py
git add Q3_SETUP.md Q3_TAM_HANDOFF.md Q3_80_20_EXPLANATION.md
git add pyproject.toml requirements.txt requirements-dev.txt environment.yml
git diff --cached --stat
git commit -m "Implement train-only baselines and validation tracking"
git push origin HEAD
```

Do not train against uncommitted Python changes. If you change source after this commit, commit again before retraining in `--validation-only` mode.

## First training run: only once for v0001

```powershell
python -m quizzard.q3
```

This checks exact Q1/Q2 source SHA-256, the approved feature list, unchanged split settings, training fingerprint, and row counts. It trains a `DummyClassifier` majority baseline and `LogisticRegression` only on TRAIN rows, scores VALIDATION rows, and saves the logistic candidate as the **pilot**, regardless of which candidate scores higher. It does NOT evaluate TEST labels.

Output files:

```text
configs/model.toml
reports/results.csv                # appended aggregate validation runs
reports/runs.jsonl                 # settings, hashes, metrics, Git SHA
reports/q3_validation.json         # Q3 summary; no test scores
registry/v0001/model.joblib        # fitted pipeline; trusted only
registry/v0001/metadata.json       # model hash, lineage, validation metrics
registry/v0001/MODEL_CARD.md       # auto-generated model card
```

**Do not repeat this first run with v0001. A version is immutable.** For rerunning only experiments:

```powershell
python -m quizzard.q3 --validation-only
```

This appends a new run to results and JSONL but does not replace `registry/v0001`.

Verify without deserializing the model:

```powershell
python -m quizzard.q3 --verify v0001
```

Check the aggregate summary:

```powershell
python -c "import json; d=json.load(open('reports/q3_validation.json')); print('Pilot:',d['pilot_version']); print('Rows:',d['train_rows'],d['validation_rows']); print('Test evaluated:',d['test_evaluated']); print('Fingerprint:',d['train_fingerprint']); print('Scores:',d['results'])"
```

To inspect immutable pilot metadata (instead of the latest rerun report):

```powershell
python -c "import json; d=json.load(open('registry/v0001/metadata.json')); print(d['version'], d['status'], d['model_sha256'], d['validation_metrics'])"
```

## Troubleshooting

- `FileExistsError: v0001 exists`: the pilot is protected. Run `--validation-only`; do not delete or overwrite v0001.
- `Input SHA-256 does not match Q1 and Q2`: stop; verify the corrected source, not the duplicated historical CSV.
- `Training fingerprint changed after Q2`: stop; inspect Q2 feature filtering and split settings; do not modify reported metrics to match.
- `Existing results.csv has an incompatible column layout`: stop; inspect which process created the file and agree a format before migrating. Do not overwrite existing work silently.
- `ModuleNotFoundError: quizzard`: activate the correct environment, run `python -m pip install -e .` in the project root.
- Unexpected scores: inspect validation class balance, category distribution and errors; never inspect TEST scores to pick a model.
- `ConvergenceWarning`: review iteration count and sparsity, but do not change model settings mid-run without logging a new experiment.

## Commit Q3 validation evidence after the first training

Run only after training, verification, and privacy checks pass:

```powershell
git add reports/results.csv reports/runs.jsonl reports/q3_validation.json
git add registry/v0001/model.joblib registry/v0001/metadata.json registry/v0001/MODEL_CARD.md
git diff --cached --stat
git diff --cached --name-only
git commit -m "Record Q3 validation evidence and immutable pilot v0001"
git push origin HEAD
```

Confirm no raw learner data, source CSV, answers, `data/processed`, secrets, or test labels are staged. If `registry/` or `reports/` are ignored, review `.gitignore` carefully and restore tracking for aggregate evidence only. The first commit captures the code; this second commit captures its generated evidence.

**Review gate:** Quyen opens a PR; Teresa reviews source lineage/privacy, Tam reviews the metric definitions, Imah reviews readiness for future app loading. Instructors require member-owned work and reviewed PRs before merge.
