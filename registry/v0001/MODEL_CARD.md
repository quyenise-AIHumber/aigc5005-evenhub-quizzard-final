# Quizzard pilot model: v0001

## Intended use

Academic feasibility prototype: predict first-attempt correctness using pre-response math skill, answer type, and tutor mode. Label 0 is a wrong first attempt or help request, not a validated measure of student mastery or intervention need.

## Model

Logistic Regression with training-only OneHotEncoder. Risk alert threshold (P(correct=0)): 0.50. This is a **validation-only pilot**, not the selected final model.

## Data

ASSISTments 2009-2010 corrected collapsed data; original main problems with known skills; no response-derived features or student IDs used for prediction. Split by student; no learner appears in more than one set.

## Results

Validation F2 (at-risk class 0): 0.5773; recall: 0.6388; precision: 0.4169. Held-out test set **NOT evaluated** in Q3.

## Limits

Historical data, potential differences from current EvenHub learners, academic-use/licence review, and no verified intervention or commercial use authorization. A model should support teacher review, not automatic student labelling. Only load the joblib artifact from a trusted source.
