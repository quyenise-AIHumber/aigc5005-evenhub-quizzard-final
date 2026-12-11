# EvenHub Quizzard v0002 — PyTorch MLP

## Intended use
Academic feasibility prototype: estimate P(correct=0), a response incorrect on first attempt or requesting help. Three question-context inputs only; not an assessment of an individual learner's ability.

## Provenance
Tam developed and compared the models; Quyen trained, froze, and released the seed-11 candidate. Source SHA-256: `162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da`. Training fingerprint: `d34ce13e1ec32a4eb390b6c8442ab2fa192ee3bad6201db1ec944c7be5a39d59`.

## Validation vs test
Model selected by validation PR-AUC only. Held-out test PR-AUC: 0.4526; risk recall: 0.6166; risk F2: 0.5625; missed risks: 6957; false alarms: 15685. One-time evaluation only.

## Limitations and safety
Historical academic dataset; evaluate source terms before publishing trained weights. Pre-response context only, no personal history, no causal educational benefit proven. Fitted Python joblib/PyTorch pipeline; deserialize trusted files only.
