# EvenHub Quizzard: Technical Report

**Course:** AIGC 5005 — Final Project: Capstone Feasibility Prototype  
**Team:** Quyen, Teresa, Tam and Imah  
**Selected release:** PyTorch MLP, `v0002` (model seed 11)  
**Scope:** First-attempt mathematics response risk, using historical ASSISTments data

## Summary

**Verdict: feasible with conditions.** The team built a reproducible feasibility prototype that predicts the probability of an incorrect first response or help request from three features available before a student answers. On 52,743 student-held-out test responses, the selected PyTorch MLP achieved **risk PR-AUC 0.4526** versus a test risk prevalence of **0.3441**; at a 20% review budget, precision was **48.23%** and recall was **28.04%**. The running Gradio application demonstrates technical deployment, but modest discrimination, false alarms, historical-data limitations and unresolved public model-distribution terms prevent a claim of production-ready educational effectiveness.

## Problem and capstone link

The intended users are teachers or learning-support staff considering which mathematics exercises warrant further review or additional practice. Today, a teacher may rely on aggregate exercise results or manual judgment. The prototype tests whether exercise context can help **rank** potentially difficult responses before an attempt occurs. A missed risk may mean an opportunity for support is overlooked; a false alert may consume limited teacher-review time. The model must therefore be evaluated as a prioritization tool, not simply by accuracy.

This is a narrow technical investigation adjacent to **EvenHub Phase III / Quizzard**, which also envisages AI-supported exam practice. It does **not** test workbook OCR, retrieval-augmented generation (RAG), automated question creation, individual mastery diagnosis or whether interventions improve learning outcomes. A model score is not a judgment about a named student.

## Data availability and quality

**Source.** ASSISTments 2009–2010 Skill Builder, **official corrected/collapsed** release: https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010. The older version had repeated interactions linked to multiple skill annotations. `python scripts/fetch_assistments.py` retrieves the corrected data. The source audit records **346,860 rows, 31 columns and 4,217 learner identifiers**.

The dataset's recorded SHA-256 is:

`162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da`

**Preparation.** The project retained only main-problem records and removed records without a usable skill and excluded open-response items with a different grading pattern. The audit records **71,402 non-main**, **16,059 missing-skill after that filter**, and **8 open-response** exclusions, leaving **259,391 eligible rows**. Categories were stripped and normalized; a missing skill name could fall back to `skill_id`, while absent `answer_type` or `tutor_mode` became `unknown`. These are sequential filter counts, not a full missing-value inventory.

**Label.** `correct=1` means correct on the first response; `correct=0` means an incorrect first response **or help request**, according to the source's scoring convention. The positive *risk event* for evaluation is therefore class 0. Combining incorrect responses and help-seeking limits interpretation: it is neither a clinical diagnosis nor a confirmed need for intervention.

**Privacy and access.** Raw learner-level CSVs are downloaded into Git-ignored folders; aggregate reports, code and fingerprints may be committed. The dataset includes pseudonymous learner identifiers, which are used for grouping but not as predictive inputs. The official source provides public academic access and a citation request, but `DATA.md` does not establish a named licence or explicit redistribution permission for trained public model weights. This outstanding permission question must be resolved and documented for public hosting and any future commercial use.

## Approach and why

**Feature contract.** Exactly three pre-response categorical predictors are allowed: `skill` (normalized `skill_name`, falling back to `skill_id`), `answer_type` (question format) and `tutor_mode` (session mode). `user_id` is used **only to split by learner**. Answer text, attempts, hints, response time, correctness and post-response signals are excluded to prevent data leakage. Encoders are fitted only on the training partition.

**Split.** A fixed **student-grouped split (seed 42)** keeps each learner in only one partition.

| Partition | Rows | Unique learners |
|---|---:|---:|
| Training | 157,262 | 2,497 |
| Validation | 49,386 | 833 |
| Test | 52,743 | 833 |
| **Total** | **259,391** | **4,163** |

Shares are approximately 60/20/20 by learner; the number of response rows differs slightly. The saved training fingerprint is:

`d34ce13e1ec32a4eb390b6c8442ab2fa192ee3bad6201db1ec944c7be5a39d59`

Grouped evaluation guards against the same learner appearing on both sides of the split, although it does not prove generalization to future school years or different schools.

**Methods and selection.** The team compared a majority-class baseline, an alert-all reference, Logistic Regression, Random Forest and a small **PyTorch multilayer perceptron (MLP)** with one 32-unit hidden layer.

Tam compared candidates on the **same validation rows**, across seeds **11, 22, 33, 44 and 55** for stochastic models. The selection rule was declared before final testing: prioritize mean validation **risk PR-AUC** and prefer a simpler eligible model if its score is within **0.002** of the best.

The MLP was selected on validation only, then Quyen trained and verified the frozen seed-11 candidate. The held-out test was reserved for the controlled `v0002` evaluation and must not be reused to adjust thresholds or select another model.

## Baseline and final results

### Validation comparison

The following results use 49,386 validation rows. Higher PR-AUC means better ranking of risky responses.

| Approach | Risk PR-AUC (mean ± SD) | Precision at 20% budget |
|---|---:|---:|
| Majority-class baseline | 0.3503 ± 0.0000 | 0.3503 |
| Alert-all reference | 0.3503 ± 0.0000 | 0.3503 |
| Logistic Regression | 0.4559 ± 0.0000 | 0.4804 |
| Random Forest | 0.4438 ± 0.0015 | 0.4720 |
| **PyTorch MLP — selected** | **0.4584 ± 0.0006** | **0.4842** |

The MLP's validation advantage over Logistic Regression is only about **0.0025 PR-AUC**. This clears the predeclared 0.002 tie margin but is not evidence of a large practical improvement. The models were selected **without consulting test labels**.

### Final held-out test — `v0002`

The released model was evaluated once against **52,743 held-out responses**.

| Metric | Final result |
|---|---:|
| Test risk prevalence | 34.41% |
| **Risk PR-AUC** | **0.4526** |
| Risk ROC-AUC | 0.6191 |
| Accuracy at stored threshold | 57.07% |
| Precision at stored threshold | 41.64% |
| Recall at stored threshold | 61.66% |
| F2 at stored threshold | 0.5625 |
| Correctly flagged risky responses | 11,190 |
| Missed risky responses | 6,957 |
| False alarms | 15,685 |
| Correctly unflagged non-risk responses | 18,911 |
| Top-20% review budget | 10,549 alerts |
| **Precision at 20% budget** | **48.23%** |
| **Recall at 20% budget** | **28.04%** |

The final risk PR-AUC of **0.4526** is near the five-seed validation mean of **0.4584** (difference about 0.0058).

At a 20% review budget, **5,088** of 10,549 selected responses are truly risky; 48.23% precision is about **1.40 times** the 34.41% overall risk prevalence.

However, that constrained policy identifies only 28.04% of all risky responses. The saved-threshold policy finds more risks but generates 15,685 false alarms.

**Accuracy of 57.07% is lower than the approximately 65.59% accuracy of always predicting non-risk**, so we do not justify this prototype by accuracy.

### Error analysis — two findings

The validation segment review applied minimum group sizes of **200 rows and 30 learners** and suppressed smaller segments.

**Finding 1 — Over-alerting for certain skills.** For `skill=least common multiple` (580 responses), observed risk was **31.0%**, compared with **50.7% mean predicted risk**, resulting in **400 false alarms** at the recorded threshold. This suggests imperfect calibration and excessive alerts for some exercise categories.

**Finding 2 — Missed risks in other exercise categories.** For `skill=addition and subtraction fractions` (2,181 responses), observed risk was **33.2%** and mean predicted risk was **45.8%**, with **725 missed risks** and no false alarms under the fixed threshold. Similar context combinations can remain below the cutoff despite genuine difficult responses.

These findings come from Tam's validation segment analysis. They are not claims about individual learners or causal educational effects.

## Deployment

The repository retains a historical **`v0001` Logistic Regression pilot** and records the selected **`v0002` PyTorch MLP** final release.

Local release checks include the candidate checksum, version metadata, SHA-256 lineage and a persistent **one-time test-evaluation lock**.

The supplied final result has `test_evaluated_once: true`, model seed **11**, candidate checksum:

`aeafe0a7096db338a7b4014bfbf75cef3222babcff79ec83f9f8da375331c38d`

It also confirms that **no row-level learner predictions were exported**.

The release must be verified read-only using:

`python -m quizzard.final_release verify`

Do not rerun `finalize`.

**Public application.** Teresa deployed the Gradio user interface on Hugging Face Spaces:

https://huggingface.co/spaces/whois-tc/EvenHub-Quizzard

The application accepts `skill`, `answer_type` and `tutor_mode`, returns an estimated **P(correct=0)** and a review note, and displays the saved model version.

The observed Space screenshot showed **`v0002` returning 37.7% risk** for an example context and no review flag at its saved threshold. The application does not require names, learner IDs or response histories from its users.

The team must still test a valid input, a rejected input and a missing-version case, then preserve the results in `reports/app_check.txt`.

**Reproduction requirement.** A stranger must be able to follow the final README from a clean clone to retrieve the permitted source, create the pinned environment, rebuild validation evidence and launch the intended model.

The older root `app.py` in the previously audited GitHub ZIP launched the `v0001` pilot. The final repository must document or update the release-aligned entry point and ensure PyTorch is installed.

The verified hosted Space does not by itself demonstrate fresh-clone reproducibility.

## Technical risks that remain

The likelihood and impact ratings below are **team planning judgments**, not measured probabilities.

| Risk | Evidence | Assessment | Mitigation |
|---|---|---|---|
| Weak discrimination and excessive alerts | Test PR-AUC 0.4526; 15,685 false alarms | High likelihood / High impact | Validate teacher-review usefulness and assess calibration on new validation data |
| Missing student context and historical distribution shift | Three exercise-context inputs; 2009–2010 data | High / High | Explore permitted pre-response learning history and newer cohorts |
| Group and subgroup bias | Skill and mode segments show different failure patterns | Medium / High | Review suitable non-identifying cohorts and monitor performance differences |
| Data and model redistribution rights | Source card does not establish explicit model-weight redistribution terms | Medium / High | Confirm conditions with the data custodian and document publication permission |
| Packaging and reproducibility | Hosted `v0002` and earlier root repository entry point differed | Medium / High | Conduct a fresh-clone audit, pin CPU-compatible dependencies and verify model hashes |

These risks should be resolved before relying on predictions for educational intervention.

## Plan for the capstone

**Week 1 — Define the real use case and permissions.** Meet educators and the EvenHub sponsor to confirm whether the prediction will support exercise review, practice recommendations or another human decision. Confirm lawful data access, hosting rights and privacy controls. Define the cost of missed risks versus unnecessary alerts and agree on measurable success criteria before conducting another evaluation.

**Week 2 — Strengthen data and validation.** Explore permitted learner-history features available before each predicted response. Continue enforcing leakage-safe feature rules. Evaluate newer cohorts, assess missingness, review calibration and compare a simple model with the MLP. Use time-aware or institution-held-out evaluation where appropriate.

**Week 3 — Pilot the workflow.** Prototype an educator-facing review list with a fixed capacity, such as the highest-risk 20% of responses. Collect teacher feedback on false alarms, assess operational usefulness and measure prediction latency on normal CPU hardware.

Continue toward broader deployment only if the system materially outperforms an agreed baseline, meets privacy and publication requirements, works reliably for new users, and supports a decision that teachers find valuable. A controlled pilot would still be required to determine whether recommendations improve learning outcomes.

**Recommendation:** Continue a limited feasibility investigation, not automatic student intervention or a general student-ability score. This prototype is technically runnable and provides modest ranking lift; its educational and operational value remains unproven.

## Team and sources

### Team contributions

| Team member | Responsibility |
|---|---|
| **Quyen — Technical Lead** | Data/pipeline foundation, leakage-safe split, baseline and Logistic Regression pilot, experiment tracking, candidate execution, release coordination and controlled final evaluation |
| **Teresa — Data and Hosting** | Independent corrected-data audit, grouped-split review, Hugging Face deployment and related checks |
| **Tam — Model Development** | Random Forest and PyTorch MLP comparison, five-seed validation, selection rationale and segment error analysis |
| **Imah — Application and QA** | Gradio integration, input validation, application smoke-test evidence and demonstration responsibilities |

### Source and evidence references

**Project evidence:**

- `DATA.md`
- `reports/data_readiness.json`
- `reports/split_summary.json`
- `reports/teresa_data_readiness.json`
- `reports/tam_comparison.json`
- `TAM_MODEL_COMPARISON.md`
- `reports/tam_segments.json`
- `reports/final.json`
- `registry/v0002/metadata.json`
- `registry/v0002/MODEL_CARD.md`
- `reports/release_approval.json`

**External references:**

ASSISTments Skill Builder Data, 2009–2010 — official corrected source:  
https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010

Feng, M., Heffernan, N. T., & Koedinger, K. R. (2009). *Addressing the assessment challenge in an Intelligent Tutoring System that tutors as it assesses*. User Modeling and User-Adapted Interaction, 19, 243–266.

*AIGC 5005 Final Project: Capstone Feasibility Prototype* — Humber Polytechnic assignment instructions.

**AI assistance disclosure:** AI assistance supported drafting, code scaffolding and review. Team members remain responsible for verifying the facts, executing tests, understanding contributed code, documenting genuine GitHub contributions and explaining their individual work during the demonstration.