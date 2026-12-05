# Quyen → Teresa → Tam → Imah: sequential handoff contract

## Handoff status

**Quyen's initial 50% foundation is ready for review only after:** Q1/Q2/Q3/Q4 test suites and Ruff pass on Quyen's Windows environment; `v0001` verifies; CLI smoke passes; the live Gradio UI works; the four true app-check observations are recorded; and a PR is open.

## What Quyen supplies

| Component | Artefact | Handoff rule |
|---|---|---|
| Source lineage | `reports/data_readiness.json`, `reports/split_summary.json` | SHA-256 and train fingerprint must match Q1/Q2/Q3 |
| Predictors | `skill`, `answer_type`, `tutor_mode` | No extra student fields, no answer-derived signals |
| Grouped split | `src/quizzard/data_pipeline.py` | No learner crosses train / validation / test |
| Baseline evidence | `reports/results.csv`, `reports/q3_validation.json` | Validation only; do not use held-out TEST |
| Immutable pilot | `registry/v0001` | Don't overwrite the model, metadata or card |
| Initial app | `app.py`, `src/quizzard/q4_app.py` | Pilot only, local Gradio, no paid APIs |
| Safe model loader | `src/quizzard/q4_serving.py` | Regex version check, hash before trusted joblib load |
| Automated checks | `tests/test_q4.py` | Missing inputs, unknown categories, tampering, version error, Gradio UI |
| Real-life evidence | `reports/app_check.txt` | Actual startup, valid prediction, bad input and missing version |

## Teresa — next, independent technical ownership

1. Clone the reviewed branch and reproduce Q1–Q4 tests and CLI smoke on her machine.
2. Re-download the official corrected CSV and compare SHA-256 to `reports/data_readiness.json`.
3. Inspect data licence; document any academic and commercial-use restrictions in `DATA.md`.
4. Audit duplications, missing values and split overlap; independently implement at least one new data-integrity test.
5. Verify features truly exist before a response and that user IDs/answers never reach the model.
6. Review Quyen's PR, request fixes where necessary, then merge only after independent approval.
7. Create her own branch and commit her independently written quality tests/documentation under her own GitHub identity (5+ meaningful commits over the project).

**Handoff to Tam:** a verified source hash, documented data card, fixed student-grouped split, stable feature interface, approved PR.

## Tam — following Teresa

1. Reproduce the existing validation-only majority and Logistic Regression metrics without scoring held-out TEST.
2. Add a Random Forest and a **PyTorch or Keras** model in Tam-owned modules/commits.
3. Compare at least three approaches on the *same* validation groups; record multi-seed spread and operationally meaningful metrics.
4. Examine 10+ difficult validation errors (or worst segments), report two distinct findings without disclosing learner-level records.
5. Agree a defensible model selection with Quyen without examining TEST labels; select and version a new model.
6. Open Tam's PR for peer review; use 5+ meaningful Git commits from Tam's account.

**Handoff to Imah:** a model-version contract and approved inference API, selected release metadata, reproducible aggregate results.

## Imah — following Tam

1. Own the production-style Gradio refinement, layout, validation and error handling using the selected version.
2. Add independent serving/negative tests and clear failure messages.
3. Check hosting against sponsor privacy and ASSISTments licence; use local app with `reports/app_check.txt` if public hosting isn't appropriate.
4. Complete deployment instructions, real app demonstration and README video link.
5. Commit Imah-owned changes in her own branch (5+ meaningful commits) and request a reviewer.

## Final Quyen acceptance review

- Frozen source/data lineage, truthful model-card, documented errors/limitations.
- Held-out test touched only once **after** Tam's validation-based selection.
- At least 15 tests, 3 parametrized; three quality checks pass from a fresh clone.
- Four-to-six-page `REPORT.md` and approximately 10-minute video (maximum 12) involving all four members.
- At least five meaningful commits from **each** individual account, peer-reviewed PRs before merging.
- No raw learner-level ASSISTments data, `.env`, tokens or sponsor information in public repository or history.

**Review-only is not enough:** Teresa, Tam and Imah must each produce their own identifiable technical work. This sequential arrangement does not waive the professor's checkpoint or individual grading requirements.
