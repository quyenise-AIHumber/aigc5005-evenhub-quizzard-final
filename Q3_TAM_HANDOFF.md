# Q3 pilot handoff: Quyen → Teresa → Tam → Imah

## Quyen owns now

- Approval of Q1 and Q2 SHA-256 + training fingerprint matching
- Majority baseline and fixed Logistic Regression candidate
- `Pipeline`-based training-only OneHotEncoder
- Validation only: accuracy, balanced accuracy, precision/recall/F2 for **risk class 0**
- Append-only experiment tracking, immutably saved `registry/v0001`
- Model-card and checksum verification; no held-out test evaluation

## Teresa's independent review (after Quyen's Q4 skeleton)

1. Download the official corrected file on her machine; independently verify exact file SHA-256.
2. Review Q1/Q2 group splitting: no student in multiple partitions.
3. Confirm all model inputs exist **before** the response and that `user_id`, `attempt_count`, `hint_count`, `answer_text`, and response times are absent from X.
4. Check `reports/` and `registry/` contain no student IDs or individual records.
5. Record any licence or privacy concern in `DATA.md` and add a committed test as an independently identifiable contribution.
6. Open/respond to PR review comments using her own GitHub account.

## Tam's later extension (independent technical contribution)

1. Reproduce both Q3 validation metrics on the exact Q2 split and seed.
2. Add Random Forest and a small **PyTorch or Keras** network (required Module 07–09 framework).
3. Compare at least three approaches on identical validation rows, record seeds/dispersion.
4. Analyze at least ten difficult validation predictions or important segments; report two failure patterns.
5. Make a defensible selection without consulting TEST scores. `registry/v0001` is a PILOT, not automatically final.
6. Commit independent training/evaluation code under Tam's own branch, open PR, receive peer review.

## Imah's later app and QA (independent technical contribution)

1. Complete Gradio input checks and validation/error messages.
2. Load a **trusted** saved pipeline only after checksum verification and in a supported environment.
3. Create a non-identifying, synthetic example form (skill, answer_type, tutor_mode).
4. Record startup, valid prediction, invalid input, and missing model-version behavior in `reports/app_check.txt`.
5. Verify deployment runs on free hardware; contribute tests and user-facing documentation.
6. Coordinate a video where each person explains the work they authored.

## Never do this

- Never commit raw or processed learner-level ASSISTments rows.
- Never replace `v0001` after it is saved.
- Never use held-out TEST rows to tune the model, its features or its threshold.
- Never claim correctness prediction equals learning mastery, teacher intervention need or OCR/RAG capability.
- Never treat a code review as a substitute for five meaningful individual GitHub commits.
