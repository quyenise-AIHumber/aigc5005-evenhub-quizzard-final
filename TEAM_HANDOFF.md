# Quyen -> Teresa: Data-readiness handoff

**Status:** NOT READY TO MERGE until independent peer review.

## Objective
Confirm that the official ASSISTments corrected collapsed dataset can be
retrieved, used under the applicable terms, and used without leaking student data.

## Quyen evidence
- [ ] Official corrected file downloaded into ignored `data/raw/`
- [ ] `python -m quizzard.data_readiness` returns PASS
- [ ] Aggregate `reports/data_readiness.json` generated
- [ ] `python -m pytest -v` and Ruff checks pass
- [ ] Original raw CSV is excluded from Git; `git status` checked

## Teresa independent review
- [ ] Confirm corrected file source and licensing terms
- [ ] Confirm actual rows, columns, binary label and uniqueness of `order_id`
- [ ] Review candidate features for leakage at prediction time
- [ ] Verify no learner-level rows or secrets are published
- [ ] Approve or request changes on Quyen's Pull Request

## Handoff next
After approval, Quyen implements grouped train/validation/test split, baseline,
tracking and skeleton Gradio app on separate reviewed branches.
