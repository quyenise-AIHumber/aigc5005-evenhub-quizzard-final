# Scope: EvenHub Quizzard — First-Attempt Correctness Prediction

## Team
Quyen (technical lead), Teresa (data quality), Tam (ML evaluation), Imah (application). GitHub usernames to be confirmed. Capstone connection: EvenHub Phase III.

## Problem and user
Teachers need better evidence about which mathematics exercises students may find difficult. EvenHub Quizzard could eventually support practice recommendations. This feasibility prototype tests whether exercise characteristics predict first-attempt correctness.

## Decision it supports
Prioritize exercises for teacher review or additional practice. Missed risks may overlook difficulties; false alarms may create unnecessary review work.

## Task and target
Binary classification using ASSISTments. `correct=1`: correct first attempt; `correct=0`: incorrect first attempt or help requested. Risk event = class 0.

## Data
Official corrected, collapsed ASSISTments 2009–2010 dataset, retrieved using `scripts/fetch_assistments.py`. Record the verified row count and sanitized first-row evidence from the Q1 audit. Inputs: `skill`, `answer_type`, `tutor_mode`. Learner IDs are used for grouped splitting, not prediction. Raw student-level data remains outside Git. Academic-use conditions require review.

## Success
Compare majority, alert-all, Logistic Regression, Random Forest and PyTorch MLP. Primary selection metric: validation risk PR-AUC; also report Precision@20% alert budget. Compare against the alert-all PR-AUC baseline. Final feasibility depends on the once-only held-out test, operational usefulness and reproducibility.

## Deployment
Gradio demonstration with synthetic user inputs. Use a public Space only if data and licensing restrictions permit; otherwise provide local application evidence.

## Risks
- Data leakage — enforce a three-feature pre-response contract.
- Generalization — hold out entire students and report limitations.
- Privacy/licence — publish no learner-level data; verify permitted use.
- Reproducibility — pin dependencies and check from a fresh clone.

## Out of scope
Workbook OCR, RAG, question generation, student mastery diagnosis and automated educational intervention.

## Capstone link
Tests a possible adaptive-practice capability adjacent to EvenHub Phase III Quizzard. It does not validate OCR or RAG feasibility.