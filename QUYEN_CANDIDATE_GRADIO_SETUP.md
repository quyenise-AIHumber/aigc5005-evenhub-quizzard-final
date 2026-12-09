# EvenHub Quizzard: Quyen's PyTorch candidate Gradio integration

## Purpose and stage

This package adds **validation-only candidate inference** without changing Q4's
existing `v0001` Logistic Regression pilot. It does not train a model, publish
`v0002`, use held-out test labels or claim clinical/educational diagnosis.

The source of the candidate is Tam's PyTorch MLP architecture and Quyen's
frozen-seed training script `quyen_finalize.py`. The target risk event is
`correct = 0`. The three accepted inputs are `skill`, `answer_type`, `tutor_mode`.

## 1. Preconditions (VS Code, Windows PowerShell)

```powershell
cd "D:\Humber AI LAB\AIGC5005\evenhub-quizzard-final"
conda activate evenhub-quizzard
git status --short
git switch main
git pull origin main
python -m pip install -e ".[torch]"
```

Verify your own saved artifact, stored outside Git:

```powershell
Test-Path artifacts\quyen_mlp_candidate_seed11\model.joblib
python -m quizzard.quyen_finalize --verify-only
```

If model files are absent, train **once** from the approved training partition
using `python -m quizzard.quyen_finalize`, then verify. Do not rerun the final
held-out evaluation (not part of this package).

## 2. Create a separate integration branch

```powershell
git switch -c feat/quyen-mlp-gradio
```

Extract this ZIP into the project root, keeping its `src/`, `tests/`, and `.md`
paths. It adds four files; it must **not overwrite** `app.py`, `q4_serving.py`,
`q4_app.py`, or the saved `registry/v0001` pilot.

## 3. Run tests and smoke check

```powershell
python -m pytest tests/test_quyen_candidate_app.py -v
python -m ruff format src/quizzard/quyen_candidate_*.py tests/test_quyen_candidate_app.py
python -m ruff check .
python -m ruff format --check .
python -m pytest -q -rs
python -m quizzard.quyen_candidate_smoke
```

The smoke output uses synthetic app input choices from the trained categorical
encoder. It reads neither learner IDs nor test labels.

## 4. Run the new app (leave original pilot intact)

```powershell
$env:QUIZZARD_CANDIDATE_PATH = "artifacts/quyen_mlp_candidate_seed11"
$env:QUIZZARD_HOST = "127.0.0.1"
$env:QUIZZARD_PORT = "7861"
python -m quizzard.quyen_candidate_app
```

Open http://127.0.0.1:7861. Confirm a valid prediction and an empty-skill
error. Stop with Ctrl+C. For missing-model startup validation:

```powershell
$env:QUIZZARD_CANDIDATE_PATH = "artifacts/missing_candidate"
python -m quizzard.quyen_candidate_app
```

Expect a readable `STARTUP ERROR`. Restore the candidate path after checking.
The original `python app.py` continues to serve `registry/v0001` on port 7860.

## 5. Capture evidence without revealing student records

Write `reports/candidate_app_check.txt` with:
- Actual startup line and local URL.
- One valid prediction and the three **non-personal** selected input categories.
- Missing/invalid input error.
- Missing candidate error.
- Test evaluated: False; no test-data reading or training during inference.

Do not invent scores or copy synthetic fixture metrics into the final report.

## 6. Commit for Teresa to review

```powershell
git add src/quizzard/quyen_candidate_serving.py
git add src/quizzard/quyen_candidate_app.py
git add src/quizzard/quyen_candidate_smoke.py
git add tests/test_quyen_candidate_app.py
git add QUYEN_CANDIDATE_GRADIO_SETUP.md
git add reports/candidate_app_check.txt
git diff --cached --name-only
git commit -m "Add read-only PyTorch candidate Gradio demo and tests"
git push -u origin feat/quyen-mlp-gradio
```

Create a Pull Request into `main`, request Teresa's independent review, and
merge only after approval. **Do not commit** learner-level data, `.env` secrets,
or local `artifacts/` model files without documented authorization.

## 7. After Teresa approves

Agree on the final immutable registry format and review one-time test evaluation
procedure. Then, and only then, Quyen authorizes final `v0002` and the held-out
test. The final release is a **different later milestone**.
