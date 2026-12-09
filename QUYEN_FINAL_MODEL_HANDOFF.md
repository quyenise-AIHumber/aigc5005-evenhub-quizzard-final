# Quyen | Execute the frozen PyTorch MLP candidate

**Goal:** Build one trusted, reproducible **validation-only candidate** from Tam's selected PyTorch MLP. This is *not* the final `v0002` release and **never evaluates the held-out test**.

## What this package changes

Adds exactly these files to the existing repository:

- `src/quizzard/quyen_finalize.py` — candidate training, validation reproduction, SHA-256 and safe save/reload checks.
- `tests/test_quyen_finalize.py` — tests for frozen selection, seed policy, serialization and integrity.
- `configs/quyen_candidate.toml` — `model_seed = 11`, `training_partition = "train_only"`.
- `QUYEN_MODEL_EXECUTION_TRANSFER.md` — ownership and authorship record.
- `QUYEN_FINAL_MODEL_HANDOFF.md` — this guide.

**Never replace:** `tam_models.py`, `tam_compare.py`, `reports/tam_comparison.json`, Q1/Q2 code, `registry/v0001`, or `SCOPE.md`.

## Step 1 — In your Windows VS Code PowerShell

Open the repository and keep your separate SCOPE PR unchanged. For the candidate work, create a *new* branch based on the updated main. If already on `feat/quyen-finalize`, check that all changes are committed first:

```powershell
cd "D:\Humber AI LAB\AIGC5005\evenhub-quizzard-final"
git status --short
git switch main
git pull origin main
git fetch origin
git switch -c feat/quyen-mlp-candidate
conda activate evenhub-quizzard
python -m pip install -e ".[torch]"
python -c "import torch; from quizzard.tam_models import TorchMLPClassifier; print('Imports PASS', torch.__version__)"
```

If `feat/quyen-mlp-candidate` already exists, use `git switch feat/quyen-mlp-candidate` instead of creating it again. If `git status --short` shows changes, do not discard them; save/commit first.

## Step 2 — Extract the ZIP

Save `EvenHub_Quyen_PyTorch_Candidate_Execution.zip` into Downloads:

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\EvenHub_Quyen_PyTorch_Candidate_Execution.zip" -DestinationPath "." -Force
Test-Path src\quizzard\quyen_finalize.py
Test-Path tests\test_quyen_finalize.py
Test-Path configs\quyen_candidate.toml
```

All three checks should be `True`. The ZIP contains no trained model, no real learner records and no `.pyc` files.

## Step 3 — Verify that data and model provenance are present

```powershell
Test-Path reports\data_readiness.json
Test-Path reports\split_summary.json
Test-Path reports\tam_comparison.json
Test-Path data\raw\skill_builder_data_corrected_collapsed.csv
```

All four must be `True`. If the data file is missing, follow the *existing approved* Q1 downloader instructions; do not substitute the duplicate-containing original file. Ensure `.gitignore` excludes `/data/raw/`, `/data/processed/`, `/artifacts/`, and `.env`.

## Step 4 — Run checks (DO NOT run final held-out evaluation)

```powershell
python -m pytest tests/test_quyen_finalize.py -v
python -m ruff format src/quizzard/quyen_finalize.py tests/test_quyen_finalize.py
python -m ruff format --check .
python -m ruff check .
python -m pytest -q -rs
```

Check all three global quality checks. Any unrelated formatter changes should be reviewed before committing.

## Step 5 — Commit source **before** fitting the model

```powershell
git add src/quizzard/quyen_finalize.py tests/test_quyen_finalize.py configs/quyen_candidate.toml
git add QUYEN_MODEL_EXECUTION_TRANSFER.md QUYEN_FINAL_MODEL_HANDOFF.md
git diff --cached --name-only
git commit -m "Add Quyen execution of Tam-selected MLP candidate"
```

This lets candidate metadata capture the code Git SHA. No `data/` or `artifacts/` files should appear in the staged list.

## Step 6 — Train once against the approved corrected ASSISTments data

```powershell
python -m quizzard.quyen_finalize
```

Expected **format**, not preclaimed performance:

```text
QUYEN MLP CANDIDATE: PASS
Saved: artifacts/quyen_mlp_candidate_seed11
Validation PR-AUC: <actual value>
Model SHA-256: <actual value>
Held-out test NOT evaluated.
```

If the program stops with a lineage, seed or validation drift error: do not override the check. Find the correct dependency versions or data/configuration discrepancy and discuss with Tam/Teresa. The candidate directory is intentionally immutable—reruns must use `--verify-only`, not overwrite it.

## Step 7 — Verify candidate safely

```powershell
python -m quizzard.quyen_finalize --verify-only
```

Expected **format**:

```text
CANDIDATE VERIFY: PASS <sha256>
TEST EVALUATED: False
```

Locally generated (ignored from Git):

```text
artifacts/
    quyen_mlp_candidate_seed11/
        model.joblib
        metadata.json
        MODEL_CARD.md
    quyen_candidate_validation.json
```

Only load trusted `joblib` artifacts. SHA-256 detects changes but is not enough to prove an unknown file is safe. Verify real data-use rights before publishing model weights.

## Step 8 — Share a clear contract with Imah

The saved object is a **fitted scikit-learn `Pipeline` with a `TorchMLPClassifier` and its train-fitted preprocessing**. Supported columns (order matters): `skill`, `answer_type`, `tutor_mode`. `predict_proba` returns `[P(correct=0), P(correct=1)]`, so at-risk probability is index 0. The 20% teacher-review alert budget is **not** the same as a 0.20 probability threshold.

A local smoke prediction using a **trusted** candidate:

```python
import pandas as pd
from quizzard.quyen_finalize import verify_saved_candidate

model, meta = verify_saved_candidate("artifacts/quyen_mlp_candidate_seed11")
rows = pd.DataFrame([{
    "skill": "fractions", "answer_type": "numeric", "tutor_mode": "tutor"
}], columns=meta["approved_features"])
risk = float(model.predict_proba(rows)[0, 0])
print("Risk probability:", risk)
```

The values are illustrative; production inputs must match approved categories. Imah must **not** change the old `v0001` Logistic Regression pilot checks to make this model load.

## Step 9 — Push branch and request independent review

```powershell
git status --short
git push -u origin feat/quyen-mlp-candidate
```

Open a Pull Request into `main` asking Teresa to review data/lineage and Tam to confirm model settings when possible. Document the real validation PR-AUC, SHA-256, environment, test output, and that the held-out test was untouched. Quyen can be the execution owner but **should not self-approve the model release**.

### Pass criteria

- Tests and Ruff pass; real corrected data and fingerprints match Q1/Q2/Tam reports.
- Model selected before test; frozen seed 11, train-only preprocessing, validation-only comparison.
- Repeated load produces the same probabilities and SHA-256 verifies.
- Candidate metadata reports `test_evaluated=false`; no final `v0002` or `reports/final.json` created.
- Imah can integrate the final loader after independent review; original architecture credited to Tam.
