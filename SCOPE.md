# Scope: EvenHub Quizzard — First-Attempt Correctness Prediction

## Team
**Quyen** — Technical Lead (`quyenise-AIHumber`); **Teresa** — Data Quality and Hosting (`whois-tc`); **Tam** — Model Evaluation (`Jade0801`); **Imah** — Application and QA (`Imah3837`).

**Capstone connection:** EvenHub Phase III — Quizzard.

## Problem and user
Teachers need better evidence about which mathematics exercises students may find difficult. EvenHub Quizzard may eventually support targeted practice recommendations. This project evaluates whether exercise characteristics can predict first-attempt correctness before a student responds.

## Decision it supports
Prioritize potentially difficult exercises for teacher review or additional practice. Missed risks may overlook learning difficulties, while false alarms consume limited review capacity. Predictions support human decisions, not automatic student assessments.

## Task and target
**Binary classification** using ASSISTments exercise data.

- `correct=1`: Correct first attempt.
- `correct=0`: Incorrect first attempt or help requested.
- **Risk event:** Class 0, reported as `P(correct=0)`.

## Data
**Source:** Official corrected ASSISTments 2009–2010 Skill Builder dataset, retrieved using `scripts/fetch_assistments.py`.

- Corrected source: **346,860 rows, 31 columns**.
- Eligible modeling dataset: **259,391 rows**.
- Inputs: `skill`, `answer_type`, `tutor_mode`.
- Student-grouped split: **157,262 training / 49,386 validation / 52,743 test**.
- Data quality, exclusions and fingerprints: `DATA.md` and `reports/data_readiness.json`.

Learner IDs are used for splitting only. Post-response features are excluded to prevent data leakage. Raw learner-level data remains outside Git. Public model redistribution rights require confirmation.

## Success
Compare majority and alert-all baselines, Logistic Regression, Random Forest and PyTorch MLP using risk PR-AUC.

**Final evidence:**
- Validation baseline PR-AUC: **0.3503**.
- Selected MLP mean validation PR-AUC: **0.4584**.
- Final held-out test PR-AUC: **0.4526**.
- Precision at 20% review budget: **48.23%**.
- Final test evaluated once: **52,743 observations**.

**Verdict: Feasible with conditions.** The model demonstrates modest prioritization value but requires stronger validation before educational interventions.

## Deployment
**Released model:** PyTorch MLP `v0002`, seed 11.

**Public application:** https://huggingface.co/spaces/whois-tc/EvenHub-Quizzard

Gradio accepts three exercise-context inputs and returns an estimated response-risk probability. The interface does not collect names, student IDs or answer histories.

## Risks
- **Data leakage:** Enforce the three-feature pre-response contract.
- **Generalization:** Use student-grouped evaluation and validate newer cohorts.
- **False alarms:** Assess calibration and review-budget trade-offs.
- **Privacy and licensing:** Exclude learner data and confirm publication rights.
- **Reproducibility:** Verify model fingerprints, pinned dependencies and fresh-clone execution.

## Out of scope
Workbook OCR, RAG, question generation, student mastery diagnosis and automated educational intervention.

## Capstone link
Tests an adaptive-practice capability adjacent to EvenHub Phase III Quizzard. It does not establish OCR/RAG feasibility or prove improved student learning outcomes.