# EvenHub Quizzard — controlled release and Hugging Face staging (Quyen)

## Review status
These code files are a **proposed patch**. The validation-only candidate was already implemented by Quyen based on Tam's model comparison. The final held-out test has **not been executed** by this patch. The operator must validate the exact merged branch and obtain real peer approvals before running `finalize`.

## Phase A — Prepare safely (no test labels)
1. Start clean from updated `main`, create `feat/quyen-release-ready`.
2. Add patch files, install `python -m pip install -e ".[torch]"`.
3. `python -m pytest tests/test_final_release.py -v` and entire project tests; Ruff.
4. Verify `python -m quizzard.quyen_finalize --verify-only`.
5. Review `reports/tam_comparison.json` (selected PyTorch), `artifacts/quyen_mlp_candidate_seed11/metadata.json` (SHA, source fingerprint, seed), and `SCOPE.md`.
6. Obtain distinct written review evidence from Teresa (data), Tam (model design; asynchronous written review is acceptable), Imah (serving); Quyen signs off. `release_approval.json` needs four `true` fields, four `*_evidence` text fields with real PR links, and `candidate_sha256` matching candidate metadata. **No fabricated approvals.**
7. `python -m quizzard.final_release preflight`. Check it prints PASS and does not access held-out labels.

Example approval structure — *fill only after real approvals*:
```json
{
  "candidate_sha256": "REPLACE_WITH_ACTUAL_SHA256",
  "quyen_release_signoff": false,
  "quyen_release_signoff_evidence": "",
  "teresa_data_review": false,
  "teresa_data_review_evidence": "",
  "tam_selection_review": false,
  "tam_selection_review_evidence": "",
  "imah_serving_review": false,
  "imah_serving_review_evidence": "",
  "model_publication_approved": false
}
```

## Phase B — One-time release (destructive decision gate)
**Only after all reviewers agree, the candidate/inference tests pass, and the team formally freezes the decision:**
```powershell
python -m quizzard.final_release finalize
```
This command locks the held-out evaluation BEFORE reading held-out labels, scores `v0002` exactly once, writes immutable `registry/v0002/` and `reports/final.json`. A crash leaves the lock in place; do not delete the lock and rerun. Escalate any failure for integrity review.

Verify safely without rescoring:
```powershell
python -m quizzard.final_release verify
```

The script deliberately will not overwrite the release, final report, or test lock. Record the actual metrics; never invent outcomes.

## Phase C — Finish evidence and review
- `REPORT.md` (4–6 pages): business question, data/rights, grouped split, models, seed spread, final test metrics and two error-analysis findings, deployment, risks and citations/AI-assistance disclosure.
- `README.md`: real install commands, run validation/smoke checks, which model is released, privacy controls, team and contribution credits, demo/video link.
- `reports/app_check.txt`: final-app startup, actual example prediction, invalid input, missing version.
- Fresh clone: `python -m ruff format --check .`, `python -m ruff check .`, `python -m pytest`, checked data download; no private learner records.
- All team members must have meaningful contributions and independently reviewed PRs. Video includes all four voices and demonstration.

## Phase D — Hugging Face later, not now
Public hosting requires rights to redistribute the **trained model artifact**, not merely rights to use the academic dataset. After verifying this and marking `model_publication_approved=true` with written evidence, run:
```powershell
python scripts/prepare_hf_space.py --allow-model-redistribution
```
The prepared `hf_space_ready/` contains only executable Python, approved model files, `app.py`, Space YAML, and dependencies. No raw dataset is copied. **Do not upload until you verify HF runtime PyTorch compatibility and final hosted smoke tests.**

Official docs: https://huggingface.co/docs/hub/spaces-sdks-gradio and https://huggingface.co/docs/hub/spaces-dependencies
