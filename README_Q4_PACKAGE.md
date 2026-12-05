# EvenHub Quyen Q4: Gradio pilot and team handoff

This is an **additive Q4 package**. Extract into your existing Q1–Q3 repository; do **not** extract it into an empty folder and expect training to work without the previous modules and `registry/v0001`.

Start with [Q4_SETUP.md](Q4_SETUP.md). The package adds:

- `app.py` — root Gradio entrypoint for local execution.
- `src/quizzard/q4_serving.py` — pilot metadata checks, SHA-256 verified loading from a trusted local registry, strict three-input schema, probability for class `correct=0`, safe error messages.
- `src/quizzard/q4_app.py` — dropdown UI and local-only launch (no public sharing).
- `src/quizzard/q4_smoke.py` — privacy-safe CLI tests and aggregate evidence.
- `tests/test_q4.py` — Q4 automated tests using synthetic learner fixtures.
- `Q4_APP_CHECK_TEMPLATE.txt` — manual record for the actual Gradio launch and UI tests.
- `Q4_TEAM_HANDOFF.md` — next tasks for Teresa, Tam and Imah, followed by Quyen final audit.
- `Q4_80_20_EXPLANATION.md` — learning guide explaining the most important deployment concepts.

**Environment:** Python >=3.12, scikit-learn and joblib from Q3, plus Gradio 6.x. Do not commit learner-level data. `v0001` is a validation-only pilot, not the selected final model.
