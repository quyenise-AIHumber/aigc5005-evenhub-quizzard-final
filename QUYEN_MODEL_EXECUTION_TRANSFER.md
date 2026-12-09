# Model execution assignment — Quyen

## Ownership

- **Tam:** authored the original PyTorch MLP architecture and the comparison methodology/results in `src/quizzard/tam_models.py`, `src/quizzard/tam_compare.py` and `reports/tam_comparison.json`.
- **Quyen:** executes the previously selected candidate, records lineage, verifies serialization, requests independent review, and subsequently coordinates the controlled release.
- **Teresa:** independently checks dataset provenance, privacy, group separation and data fingerprints; does not need to run the candidate.
- **Imah:** implements serving of the reviewed selected model and tests inference/error handling.

This change is a reassignment of **execution work**, not an attribution of Tam's prior model design to Quyen. No retroactive authorship claims. No one may use the held-out test set during candidate preparation.

## Frozen decision

- Selected candidate: `pytorch_mlp` using the previously recorded **validation PR-AUC** selection rule.
- Risk event: `correct = 0`; model features: `skill`, `answer_type`, `tutor_mode`.
- Group split seed: 42; frozen network seed: 11 (first predeclared comparison seed).
- Fit on **train only**, reproduce performance on validation only.
- Do not edit the historical comparison results, overwrite `registry/v0001`, publish `registry/v0002`, or create final test results at this stage.
- A validation difference above 0.005 from the saved seed-11 result triggers investigation, not silent acceptance.

## Required evidence before final release

Quyen must produce a locally saved candidate with a matching SHA-256, frozen metadata, a real validation reproduction result and save/load prediction equality. Teresa or Tam should review the PR independently. Imah should receive a trusted copy only after appropriate privacy/licensing review. Quyen must not run the held-out test before the review gates are complete.

This file documents a **planned execution**, not a claim that the actual ASSISTments candidate was successfully trained on Quyen's PC.
