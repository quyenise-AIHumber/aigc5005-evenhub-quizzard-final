# Model comparison and documented evaluation (Tam)



## 1. Question and scope

Same task as Q1-Q4: predict whether a student's first response to a math
problem is correct, from three pre-response inputs (`skill`, `answer_type`,
`tutor_mode`). Class 0 (incorrect first attempt or help request) is the "risk"
event. This is a feasibility comparison on historical data. It does not measure
mastery, intervention need, OCR or RAG.

## 2. Fair-comparison design

- **Same rows.** Every candidate is fitted on the Q2 training partition and
  scored on the identical Q2 validation partition (student-grouped, split seed 42).
- **Same inputs.** Only the three allowlisted columns; the one-hot encoder lives
  inside each pipeline and sees training data only.
- **Q3 gate.** The run fails unless the majority baseline and Logistic
  Regression reproduce `reports/q3_validation.json` exactly (tolerance 1e-6).
- **Dispersion.** Five model seeds (`configs/compare.toml`) vary Random Forest
  and MLP initialisation; the student split does not change. Majority,
  alert-all and Logistic Regression are deterministic, so their spread is 0 by
  construction (reported, not hidden).
- **No TEST.** Only `train` and `validation` are read. A unit test passes a
  poisoned test partition and fails if its labels are touched.

## 3. Candidates

| Candidate | Role |
|---|---|
| `majority_class` | Q3 baseline: never alerts |
| `alert_all` | Sanity baseline added here: alerts on every response |
| `logistic_regression` | Q3 pilot (`registry/v0001`), unchanged settings |
| `random_forest` | scikit-learn, 200 trees, `min_samples_leaf=50`, `max_depth=12`, balanced subsample |
| `pytorch_mlp` | PyTorch, one hidden layer (32 units), BCE with positive-class weighting, Adam |

## 4. Metrics, and why F2 alone is not enough

Q3 reports precision, recall and F2 at a fixed 0.50 threshold. F2 rewards
recall, so a model that alerts on every response can look good. Using the
aggregate counts already committed in `reports/q3_validation.json`:

| Quantity (validation, 49,386 rows) | Value |
|---|---|
| Risk rows (class 0) | 17,298 (prevalence 0.3503) |
| Logistic Regression F2 / precision / recall | 0.5773 / 0.4169 / 0.6388 |
| Logistic Regression alert rate | 0.5368 (alerts on 53.7% of responses) |
| `alert_all` F2 (precision = prevalence, recall = 1) | 0.7294 |

So the pilot's F2 is **lower** than the trivial "alert everyone" rule, and its
precision (0.417) is only modestly above the base rate (0.350). F2 at 0.50
therefore cannot select a model. This comparison adds:

- **PR-AUC and ROC-AUC for the risk class**: threshold-free ranking quality.
- **Alert rate and false alarms per true alert**: the review workload.
- **Precision and recall at an alert budget (20%)**: teachers can review only a
  fraction of responses; ties at the cut-off use the expected value, not row order.
- Mean, sample standard deviation, min and max across seeds for every metric.

## 5. Selection rule (declared before the run, validation only)

Stored in `configs/compare.toml` and applied by `select_model`:

1. Baselines (`majority_class`, `alert_all`) are never selectable.
2. A candidate must beat `alert_all` on mean PR-AUC (risk) to be eligible.
3. Highest mean validation PR-AUC (risk) wins.
4. If candidates are within 0.002 of the best, prefer the simpler one:
   `logistic_regression` < `random_forest` < `pytorch_mlp`.

The held-out TEST partition plays no part. `registry/v0001` remains a pilot and
is not replaced by this comparison.

## 6. Results (validation only)

Run `0f85ebad6bc7` | source SHA-256 `162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da` | seeds `[11, 22, 33, 44, 55]` | test evaluated: `False`

| Candidate | Seeds | PR-AUC (risk) | ROC-AUC (risk) | F2 @0.50 | Recall @0.50 | Precision @0.50 | Alert rate @0.50 | Precision @budget | Recall @budget |
|---|---|---|---|---|---|---|---|---|---|
| majority_class | 5 | 0.3503 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.3503 ± 0.0000 | 0.2000 ± 0.0000 |
| alert_all | 5 | 0.3503 ± 0.0000 | 0.5000 ± 0.0000 | 0.7294 ± 0.0000 | 1.0000 ± 0.0000 | 0.3503 ± 0.0000 | 1.0000 ± 0.0000 | 0.3503 ± 0.0000 | 0.2000 ± 0.0000 |
| logistic_regression | 5 | 0.4559 ± 0.0000 | 0.6150 ± 0.0000 | 0.5773 ± 0.0000 | 0.6388 ± 0.0000 | 0.4169 ± 0.0000 | 0.5368 ± 0.0000 | 0.4804 ± 0.0000 | 0.2743 ± 0.0000 |
| random_forest | 5 | 0.4438 ± 0.0015 | 0.6112 ± 0.0009 | 0.6415 ± 0.0044 | 0.7535 ± 0.0093 | 0.4024 ± 0.0020 | 0.6559 ± 0.0114 | 0.4720 ± 0.0026 | 0.2695 ± 0.0015 |
| pytorch_mlp | 5 | 0.4584 ± 0.0006 | 0.6177 ± 0.0006 | 0.5754 ± 0.0065 | 0.6342 ± 0.0107 | 0.4197 ± 0.0020 | 0.5294 ± 0.0112 | 0.4842 ± 0.0021 | 0.2765 ± 0.0012 |

Under the predeclared validation-only selection rule, `pytorch_mlp` is selected with a mean PR-AUC (risk) of `0.4584 ± 0.0006`, ahead of `logistic_regression` (`0.4559 ± 0.0000`) by `+0.0025` and `random_forest` (`0.4438 ± 0.0015`) by `+0.0146` (with `alert_all` at `0.3503 ± 0.0000`). Although `+0.0025` clears the `0.002` tie-break margin and is about four times the MLP's `0.0006` seed standard deviation, the practical gain is very small, and all three models show modest discrimination overall (ROC-AUC around `0.61–0.62`, and Precision@20% budget around `0.48` versus the `0.35` base rate). Choosing `pytorch_mlp` also introduces extra serialization and runtime considerations for Imah's Q4 app, which expects scikit-learn `joblib` artifacts rather than PyTorch models; we keep the predeclared rule unchanged here and flag whether to adopt `pytorch_mlp` or stay with `logistic_regression` for review with Quyen.

## 7. Failure patterns

Across the 61 displayed validation segments (`min_rows >= 200`, `min_learners >= 30`; 58 smaller segments covering 4,435 rows are suppressed for privacy), `pytorch_mlp` exhibits two clear patterns:

1. **Upward probability drift driving high false-alarm counts on several skills.**
   - **Segments:** On `skill=least common multiple` (580 rows, 68 learners), observed risk is `0.310` against a mean predicted risk of `0.507` (calibration gap `+0.197`), leading to `0` missed risks and `400` false alarms (`recall_at_risk = 1.000`, `precision_at_risk = 0.310`). Similarly, `skill=circle graph` (1,033 rows, 113 learners) has an observed risk of `0.446` versus `0.636` predicted (gap `+0.190`), resulting in `572` false alarms and `0` missed risks.
   - **Cautious explanation:** Positive-class weighting (`pos_weight`) raises predicted risk scores, and because inputs are limited to three coarse context fields (`skill`, `answer_type`, `tutor_mode`) without learner history, attempts in these skills can cross the `0.50` threshold even when many first attempts succeed.

2. **Missed risks when segment scores fall below `0.50` or accumulate across large high-volume slices.**
   - **Segments:** On `skill=addition and subtraction fractions` (2,181 rows, 278 learners), observed risk is `0.332` and mean predicted risk is `0.458` (gap `+0.126`), producing `725` missed risks and `0` false alarms (`recall_at_risk = 0.000`). In the high-volume `tutor_mode=tutor` slice (49,331 rows, 832 learners; observed risk `0.350`, predicted `0.480`), the model records `6,607` missed risks alongside `14,566` false alarms.
   - **Cautious explanation:** Identical context combinations receive the same predicted probability, so any group whose probability stays just under `0.50` gets zero alerts under a fixed `0.50` cut-off, while lowering the threshold globally would add even more false alarms in large slices like `tutor_mode=tutor`.

## 8. Limitations

- Three coarse context inputs; no learner history, so individual mastery cannot
  be estimated.
- Class 0 mixes wrong answers with help requests.
- Grouped split tests generalisation to new learners from the same period, not to
  new schools or years.
- Historical data; licence and privacy limits in `DATA.md` still apply. A model
  here supports teacher review and must not label students automatically.
- Segment scores come from the first model seed only.

## 9. Reproduction

```powershell
python -m quizzard.tam_compare
python -m quizzard.tam_report > reports/tam_tables.md
python -m pytest -q
```

AI assistance was used to draft the code, tests and this template. Tam ran the
experiment, wrote the findings and is responsible for explaining them.
