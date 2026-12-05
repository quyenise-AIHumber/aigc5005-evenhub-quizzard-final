# ASSISTments data card

## Source and access

Dataset: ASSISTments Skill Builder 2009-2010, corrected collapsed version.

Official source:
https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010

Corrected download:
https://drive.google.com/file/d/1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE/view

Retrieve using:
python scripts/fetch_assistments.py

Local location:
data/raw/skill_builder_data_corrected_collapsed.csv

The official page reports duplicate records in the older release.
The corrected collapsed file represents multiple skill annotations
within a single student-problem record.

## Usage terms and attribution

The official page publicly provides the dataset for research and requests
citation of the exact source URL and the following system paper:

Feng, M., Heffernan, N. T., & Koedinger, K. R. (2009).
Addressing the assessment challenge in an Intelligent Tutoring System
that tutors as it assesses.
User Modeling and User-Adapted Interaction, 19, 243-266.

The source page does not display a named licence or explicitly establish
commercial-use or redistribution permissions. Public download access
alone does not settle those permissions.

This project is an academic feasibility experiment. Raw and processed
learner records are excluded from Git. Commercial integration and public
model hosting require the team to resolve applicable permissions.

## Independently verified source

Source rows: 346,860.
Source columns: 31, as recorded in the source audit.
Unique learner identifiers: 4,217.
Unique response identifiers: 346,860.
Duplicate order_id values: 0.
Source class-1 proportion: 0.645269.

SHA-256:
162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da

Teresa independently downloaded the corrected file and reproduced the
source fingerprint and aggregate counts.

Evidence:
reports/teresa_data_readiness.json

## Task and label

Predict first-attempt correctness for a mathematics-practice response.

Target: correct.
1: correct first response.
0: incorrect first response or help requested.

The official source explains that using hints or breaking a problem
into steps causes it to be marked incorrect. Therefore, class 0 combines
incorrect responses with help-seeking; it is not a diagnosis or a direct
measure of intervention need.

## Input columns and prediction timing

Only three categorical inputs reach the model:

- skill: normalized skill_name, with skill_id as a fallback.
- answer_type: the exercise's answer format.
- tutor_mode: the session mode.

These describe context available before the response.

user_id is used only to keep learners in separate partitions.
order_id is used for traceability, stable sorting and hashing.
Neither identifier is a model input. Sorting order_id is not treated
as proof of chronological ordering.

The current model does not use a learner's response history and does
not provide an individualized mastery estimate.

## Excluded columns

The model uses an explicit three-column allowlist. Every other source
column is excluded.

Student, teacher, school, problem and assignment identifiers are excluded
as predictors to avoid identity-based shortcuts and unnecessary exposure.

Submitted answer text, correctness, attempts, hints and response-related
timing are excluded from inputs because they can reveal information
from or after the response being predicted.

Other metadata is excluded to keep a fixed, auditable pre-response
feature contract for this feasibility experiment.

## Preparation and missing values

Text categories are stripped of surrounding whitespace and lowercased.
Empty strings and markers such as na, nan, none and null become missing.

A missing skill name falls back to its skill identifier.
Records without either usable skill representation are excluded.
Missing answer_type or tutor_mode values become the category unknown.

Only original main problems are retained. Scaffold records are excluded.
Open-response items are excluded because their grading differs from
the selected first-attempt task.

Filtering:
- Source rows: 346,860.
- Excluded non-main records: 71,402.
- Excluded missing-skill records after the main-problem filter: 16,059.
- Excluded open-response records after prior filters: 8.
- Final eligible rows: 259,391.

The Q1 eligible-main count is 259,399 before the eight open-response
records are removed. The difference is expected.

These are filtering counts, not a complete missingness profile of all
31 source columns.

## Split and leakage controls

Learners are separated using GroupShuffleSplit with seed 42.
Target shares are approximately 60% training, 20% validation and 20% test
by learner, rather than by response count.

Training: 157,262 rows; 2,497 learners.
Validation: 49,386 rows; 833 learners.
Test: 52,743 rows; 833 learners.

No learner belongs to multiple partitions. The preparation code checks
for overlap explicitly.

Training fingerprint:
d34ce13e1ec32a4eb390b6c8442ab2fa192ee3bad6201db1ec944c7be5a39d59

Teresa independently reproduced these counts and the fingerprint.
Evidence: reports/teresa_split_summary.json.

The encoder is fitted inside the model pipeline using training data only.
Validation is used for comparison. The held-out test partition is reserved
for final evaluation after the team selects its model.

Teresa's additional synthetic-data tests check that validation-only
categories do not enter the encoder and that training/validation run
without a test partition.

## Privacy and confidentiality

The source includes pseudonymous learner identifiers and learner-level
educational records. Public availability does not make those records
appropriate to republish.

No sponsor data is used. Raw and processed learner files remain local
in Git-ignored folders. Aggregate audit reports contain no learner IDs
or individual responses. App demonstrations use hypothetical category
combinations rather than real student records.

## Limitations

The data comes from historical mathematics practice and does not establish
performance for current EvenHub users.

The three inputs describe exercise context, not an individual learner's
history. Relationships are predictive associations, not evidence that an
intervention improves learning.

Excluding missing-skill, scaffold and open-response records limits which
interactions the findings cover.

The grouped split tests generalization to held-out learners; it does not
establish generalization to unseen schools or future school years.

This experiment does not test workbook OCR, quiz generation or RAG.

## Reproduction

python scripts/fetch_assistments.py
python -m quizzard.data_readiness --report reports/teresa_data_readiness.json
python -m quizzard.data_pipeline --q1-report reports/teresa_data_readiness.json --report reports/teresa_split_summary.json
python -m pytest -q

AI assistance supported drafting and test development. Teresa reviewed
the code and ran the independent checks recorded in this repository.
