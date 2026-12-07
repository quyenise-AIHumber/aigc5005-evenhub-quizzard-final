# Quyen Q4 — Gradio skeleton, trusted local loading and sequential team handoff

**Project:** AIGC 5005 Final Project / EvenHub Quizzard / ASSISTments first-attempt correctness.

**Scope:** Complete Quyen's initial ~50% contribution. Q4 is a **local academic pilot** using immutable Q3 `registry/v0001` only. It does not train models, select a final model, evaluate held-out TEST, upload student data, or deploy a production application.

## 0. Before you install Q4

In VS Code PowerShell, from your existing project root:

```powershell
cd "D:\Humber AI LAB\AIGC5005\evenhub-quizzard-final"
conda activate evenhub-quizzard

git branch --show-current
python -m quizzard.q3 --verify v0001
python -m pytest -q
```

The version check must say `v0001` is valid and `test_evaluated: False`. Do **not** rerun `python -m quizzard.q3` and do **not** delete or regenerate the immutable pilot. Q4 loads that exact existing artifact.

## 1. Extract the Q4 ZIP into the existing project

Place `EvenHub_Quyen_Q4_Gradio_Skeleton_Handoff.zip` in Windows Downloads and run from the project root:

```powershell
Expand-Archive `
  -Path "$env:USERPROFILE\Downloads\EvenHub_Quyen_Q4_Gradio_Skeleton_Handoff.zip" `
  -DestinationPath "." -Force
```

This ZIP **adds** the root `app.py`, three modules (`q4_serving.py`, `q4_app.py`, `q4_smoke.py`), new tests, and guides. It does **not** contain or replace your Q1/Q2/Q3 modules, existing registry versions or reports.

Check the files:

```powershell
Test-Path app.py
Test-Path src\quizzard\q4_serving.py
Test-Path src\quizzard\q4_app.py
Test-Path src\quizzard\q4_smoke.py
Test-Path tests\test_q4.py
```

All should print `True`.

## 2. Install Gradio and record its exact version

Open `pyproject.toml` and add **one entry** to the existing `[project].dependencies` list. Do not add another `[project]` section:

```toml
"gradio>=6.0,<7.0",
```

Install in your activated environment:

```powershell
python -m pip install -e .
python -c "import gradio, quizzard; print('Gradio:', gradio.__version__); print('Import PASS')"
```

The Q4 implementation was checked using Gradio **6.5.1**. Use a Gradio 6.x version and pin the exact installed version in `requirements.txt` after installation:

```powershell
@'
from importlib.metadata import version
from pathlib import Path
p = Path("requirements.txt")
lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
lines = [line for line in lines if not line.strip().lower().startswith("gradio==")]
lines.append("gradio==" + version("gradio"))
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Pinned:", lines[-1])
'@ | python -
```

Confirm `environment.yml` installs your pinned `requirements-dev.txt` and that the dev requirements install pytest and Ruff. Avoid changing already pinned package versions without reason. The final **fresh clone**, not an existing environment, will prove dependencies are sufficient.

Add the Q4 example settings to the **existing** `.env.example` (do not overwrite Q1 settings):

```text
# Q4 local academic pilot
QUIZZARD_MODEL_ROOT=registry
QUIZZARD_MODEL_VERSION=v0001
QUIZZARD_HOST=127.0.0.1
QUIZZARD_PORT=7860
```

Append a short `## Q4: Local Gradio pilot` section to the existing `README.md`, pointing to `Q4_SETUP.md` and showing `python app.py` with `QUIZZARD_MODEL_VERSION=v0001`. This makes the intended entrypoint visible to Teresa and to the instructor.

## 3. Run the tests and formatting checks

```powershell
python -m pytest tests/test_q4.py -v
python -m pytest -q
python -m ruff check --fix app.py src/quizzard/q4_serving.py src/quizzard/q4_app.py src/quizzard/q4_smoke.py tests/test_q4.py
python -m ruff format app.py src/quizzard/q4_serving.py src/quizzard/q4_app.py src/quizzard/q4_smoke.py tests/test_q4.py
python -m ruff check .
python -m ruff format --check .
```

Reference results from an independent **synthetic-only** test project: **37 Q4 cases** and **84 total** pytest cases passed (Q1–Q4). This is not a claim about real ASSISTments model metrics. Ruff was not installed in the validation container; the **local Ruff checks must pass before the commit**. If Ruff modifies a Q4 source file, run pytest again.

## 4. Pilot integrity and command-line smoke test

```powershell
python -m quizzard.q3 --verify v0001
python -m quizzard.q4_smoke
```

Expected overall message:

```text
Q4 SMOKE: PASS (core inference, input checks, missing version)
Model: v0001
...
Input error: skill is required
STARTUP ERROR: Model version v9999 not found. Available: v0001
Held-out TEST data were NOT evaluated.
Next: verify the live Gradio interface manually.
```

The probability and skill examples will vary with **your own** verified Q3 pilot. The smoke script writes `reports/q4_smoke.json`, which stores only one combination of model-known category names, a probability, summary flags and messages; it never exports student IDs, answers or raw student-level records.

## 5. Start the real Gradio app (Windows PowerShell)

```powershell
$env:QUIZZARD_MODEL_ROOT = "registry"
$env:QUIZZARD_MODEL_VERSION = "v0001"
$env:QUIZZARD_HOST = "127.0.0.1"
$env:QUIZZARD_PORT = "7860"

python app.py
```

Expected preflight output:

```text
STARTUP CHECKS PASSED | version=v0001 | root=registry | requested_url=http://127.0.0.1:7860
```

**Also confirm the actual Gradio terminal line** `Running on local URL: http://127.0.0.1:7860`. That line, not the preflight line alone, proves the web server started.

Open `http://127.0.0.1:7860` in your **local** browser. The app offers three drop-downs: math skill, answer format, and session mode. The options are derived from the fitted TRAIN-only encoder, not from uploaded student records. Select one value in each and click **Estimate first-attempt support risk**. Record the displayed result.

If the default port is already in use, stop the other process, or use:

```powershell
$env:QUIZZARD_PORT = "7862"
python app.py
```

This app is intentionally local (`share=False`); publishing requires separate privacy/licence review and is Imah's later work.

## 6. Demonstrate validation errors and a missing version

**Invalid input in the UI:** Clear the Mathematics skill drop-down and click the prediction button. Expected decision textbox:

```text
Input error: skill is required
```

This is a controlled user input error, not a Python traceback. A category absent from the model's training encoder is also refused.

**Invalid model version:** Stop the app with `Ctrl + C`, then:

```powershell
$env:QUIZZARD_MODEL_VERSION = "v9999"
python app.py
```

Expected (actual available versions may include more than v0001):

```text
STARTUP ERROR: Model version v9999 not found. Available: v0001
```

Finally restore:

```powershell
$env:QUIZZARD_MODEL_VERSION = "v0001"
```

## 7. Record real application evidence

Create `reports/app_check.txt` by copying `Q4_APP_CHECK_TEMPLATE.txt` and replacing **all** placeholders with **actual** observed outputs:

```powershell
Copy-Item Q4_APP_CHECK_TEMPLATE.txt reports\app_check.txt
code reports\app_check.txt
```

Include all four evidence items: actual running server line, one valid input/prediction, invalid-input message, and missing-version startup message. Do **not** copy numbers from another person's run or call the smoke test a live UI test. No student identifiers or raw records in this file.

## 8. Commit Q4 source, then evidence

**Stay on Quyen's existing feature branch until peer review.** If your previous branch is called `feat/quyen-foundation`, remain there. Do not merge your own unreviewed code into main.

```powershell
git branch --show-current
git status --short

git add app.py src/quizzard/q4_serving.py src/quizzard/q4_app.py
git add src/quizzard/q4_smoke.py tests/test_q4.py
git add Q4_SETUP.md Q4_TEAM_HANDOFF.md Q4_80_20_EXPLANATION.md Q4_APP_CHECK_TEMPLATE.txt
git add pyproject.toml requirements.txt requirements-dev.txt environment.yml
git add .env.example README.md

git diff --cached --stat
git diff --cached --name-only
git commit -m "Add Gradio pilot with verified loading and safe inputs"
git push origin HEAD
```

After verifying real evidence:

```powershell
git add reports/q4_smoke.json reports/app_check.txt
git diff --cached --name-only
git commit -m "Record Q4 model serving and application checks"
git push origin HEAD
```

Check `git status --short`; no `data/raw`, `data/processed`, `.env`, personal records, or sponsor-owned material should be staged. `registry/v0001` remains unchanged and immutably tracked.

## 9. Final handoff to Teresa

Quyen opens a PR from `feat/quyen-foundation` to `main` and sends Teresa `Q4_TEAM_HANDOFF.md`, the PR URL, `reports/q4_smoke.json`, and `reports/app_check.txt`. Teresa reviews the code and data privacy; another team member can review Teresa's changes later. No self-approval.

After Teresa's PR review and the reviewed merge, the sequential plan continues:

1. **Teresa** — independent data and privacy validation, additional test code and `DATA.md` (at least 5 meaningful personal commits).
2. **Tam** — new Random Forest + **PyTorch/Keras** model, multi-seed comparisons, error analysis on validation, final model choice without looking at TEST scores (at least 5 meaningful personal commits).
3. **Imah** — extend the app for the selected released version, complete deployment, negative tests and video coordination (at least 5 meaningful personal commits).
4. **Quyen** — final integration, report consistency, one-time held-out TEST evaluation **after** final model selection, fresh-clone audit, and team handoff.

**The professor also requires a checkpoint with commits from at least three members; Quyen alone cannot satisfy it.** Plan Teresa and Tam's first independent contributions before the actual Blackboard checkpoint.

## Important limitations

- This local prototype is **not** the commercial EvenHub application and has no commercial-use authorization for ASSISTments data.
- Q3 `v0001` is a predetermined validation-only teaching pilot. It is **not** the winner of the required 3+ model comparison.
- Risk refers specifically to **`correct=0`** (incorrect first attempt or help requested), **not** learning disability, mastery, or validated educational intervention need.
- A SHA-256 match checks consistency with local metadata, not whether unknown joblib/pickle bytes are safe. Never load an untrusted registry.
- Don't train/evaluate on the hidden test set during Q4.
