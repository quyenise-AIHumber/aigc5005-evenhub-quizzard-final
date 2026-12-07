# Quyen → Teresa | Q2 independent review checklist

This check is for the independent data owner. It is not an instruction to commit source learner rows.

- [ ] Q1 raw-file SHA-256 matches Q2 `source_sha256`.
- [ ] Corrected collapsed dataset is used; duplicate `order_id` values are rejected.
- [ ] Input features are limited to `skill`, `answer_type`, and `tutor_mode`.
- [ ] Teacher/school/student IDs, answer text, hints, attempts and response time are excluded from `features_and_label()`.
- [ ] Filter counts reconcile with corrected file; open-response and skill exclusions are documented.
- [ ] The `train`, `validation`, and `test` student groups do not overlap.
- [ ] Test labels have not been inspected for model choice; test prevalence is absent from the report.
- [ ] A rerun with the same source SHA and seed returns the same training fingerprint.
- [ ] Run `python -m pytest -q` and all Ruff checks; verify Git ignores raw and processed CSV.
- [ ] Open a GitHub PR review with comments and approve or request concrete fixes.

**Data gate to Q3:** Teresa approves Q1+Q2; Quyen implements the baseline and logging. Tam later owns extended model comparisons; Imah owns app hardening and submission evidence.
