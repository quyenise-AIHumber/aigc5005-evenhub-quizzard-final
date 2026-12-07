# Tam comparison tables (validation only)

Run `0f85ebad6bc7` | source SHA-256 `162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da` | seeds [11, 22, 33, 44, 55] | test evaluated: False

| Candidate | Seeds | PR-AUC (risk) | ROC-AUC (risk) | F2 @0.50 | Recall @0.50 | Precision @0.50 | Alert rate @0.50 | Precision @budget | Recall @budget |
|---|---|---|---|---|---|---|---|---|---|
| majority_class | 5 | 0.3503 ▒ 0.0000 | 0.5000 ▒ 0.0000 | 0.0000 ▒ 0.0000 | 0.0000 ▒ 0.0000 | 0.0000 ▒ 0.0000 | 0.0000 ▒ 0.0000 | 0.3503 ▒ 0.0000 | 0.2000 ▒ 0.0000 |
| alert_all | 5 | 0.3503 ▒ 0.0000 | 0.5000 ▒ 0.0000 | 0.7294 ▒ 0.0000 | 1.0000 ▒ 0.0000 | 0.3503 ▒ 0.0000 | 1.0000 ▒ 0.0000 | 0.3503 ▒ 0.0000 | 0.2000 ▒ 0.0000 |
| logistic_regression | 5 | 0.4559 ▒ 0.0000 | 0.6150 ▒ 0.0000 | 0.5773 ▒ 0.0000 | 0.6388 ▒ 0.0000 | 0.4169 ▒ 0.0000 | 0.5368 ▒ 0.0000 | 0.4804 ▒ 0.0000 | 0.2743 ▒ 0.0000 |
| random_forest | 5 | 0.4438 ▒ 0.0015 | 0.6112 ▒ 0.0009 | 0.6415 ▒ 0.0044 | 0.7535 ▒ 0.0093 | 0.4024 ▒ 0.0020 | 0.6559 ▒ 0.0114 | 0.4720 ▒ 0.0026 | 0.2695 ▒ 0.0015 |
| pytorch_mlp | 5 | 0.4584 ▒ 0.0006 | 0.6177 ▒ 0.0006 | 0.5754 ▒ 0.0065 | 0.6342 ▒ 0.0107 | 0.4197 ▒ 0.0020 | 0.5294 ▒ 0.0112 | 0.4842 ▒ 0.0021 | 0.2765 ▒ 0.0012 |

Selection: `pytorch_mlp` (highest mean pr_auc_risk).

**logistic_regression: Largest calibration gaps**

| Segment | Rows | Learners | Observed risk | Mean predicted | Gap | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| skill=least common multiple | 580 | 68 | 0.310 | 0.528 | +0.218 | 0 | 400 |
| skill=circle graph | 1033 | 113 | 0.446 | 0.655 | +0.209 | 0 | 572 |
| skill=surface area rectangular prism | 223 | 43 | 0.413 | 0.605 | +0.192 | 0 | 131 |
| skill=probability of two distinct events | 677 | 69 | 0.422 | 0.613 | +0.191 | 17 | 380 |
| skill=counting methods | 837 | 83 | 0.470 | 0.659 | +0.189 | 0 | 444 |
| skill=order of operations +,-,/,* () positive reals | 499 | 131 | 0.337 | 0.525 | +0.188 | 0 | 331 |
| skill=finding percents | 1092 | 125 | 0.410 | 0.593 | +0.183 | 0 | 644 |
| skill=divisibility rules | 682 | 58 | 0.353 | 0.535 | +0.182 | 0 | 441 |
| skill=median | 274 | 84 | 0.474 | 0.646 | +0.171 | 0 | 144 |
| skill=multiplication and division positive decimals | 317 | 58 | 0.208 | 0.377 | +0.169 | 66 | 0 |
| skill=unit rate | 554 | 115 | 0.525 | 0.690 | +0.165 | 0 | 263 |
| skill=histogram as table or graph | 281 | 35 | 0.278 | 0.440 | +0.163 | 78 | 0 |

**logistic_regression: Most missed risks**

| Segment | Rows | Learners | Observed risk | Mean predicted | Gap | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| tutor_mode=tutor | 49331 | 832 | 0.350 | 0.489 | +0.139 | 6229 | 15453 |
| answer_type=algebra | 41646 | 823 | 0.352 | 0.492 | +0.140 | 5251 | 13304 |
| answer_type__tutor_mode=algebra | tutor | 41591 | 822 | 0.352 | 0.492 | +0.140 | 5232 | 13299 |
| skill=addition and subtraction fractions | 2181 | 278 | 0.332 | 0.472 | +0.139 | 725 | 0 |
| answer_type=choose_1 | 3781 | 274 | 0.294 | 0.429 | +0.135 | 645 | 848 |
| answer_type__tutor_mode=choose_1 | tutor | 3781 | 274 | 0.294 | 0.429 | +0.135 | 645 | 848 |
| skill=multiplication fractions | 1039 | 149 | 0.374 | 0.491 | +0.117 | 389 | 0 |
| answer_type=fill_in_1 | 3919 | 273 | 0.388 | 0.524 | +0.136 | 337 | 1306 |
| answer_type__tutor_mode=fill_in_1 | tutor | 3919 | 273 | 0.388 | 0.524 | +0.136 | 337 | 1306 |
| skill=ordering positive decimals | 1301 | 180 | 0.248 | 0.382 | +0.134 | 323 | 0 |
| skill=table | 1245 | 124 | 0.259 | 0.404 | +0.144 | 323 | 0 |
| skill=subtraction whole numbers | 1030 | 179 | 0.311 | 0.435 | +0.124 | 320 | 0 |

**random_forest: Largest calibration gaps**

| Segment | Rows | Learners | Observed risk | Mean predicted | Gap | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| skill=multiplication and division positive decimals | 317 | 58 | 0.208 | 0.491 | +0.283 | 66 | 0 |
| skill=addition whole numbers | 690 | 172 | 0.210 | 0.454 | +0.244 | 145 | 0 |
| skill=exponents | 623 | 113 | 0.263 | 0.494 | +0.231 | 164 | 0 |
| skill=probability of a single event | 1097 | 156 | 0.236 | 0.464 | +0.228 | 259 | 0 |
| skill=histogram as table or graph | 281 | 35 | 0.278 | 0.505 | +0.227 | 0 | 203 |
| skill=estimation | 346 | 43 | 0.240 | 0.463 | +0.223 | 83 | 0 |
| skill=ordering integers | 703 | 93 | 0.220 | 0.438 | +0.218 | 155 | 0 |
| skill=table | 1245 | 124 | 0.259 | 0.473 | +0.213 | 272 | 81 |
| skill=venn diagram | 1034 | 106 | 0.289 | 0.501 | +0.212 | 0 | 735 |
| skill=box and whisker | 820 | 97 | 0.261 | 0.469 | +0.208 | 214 | 0 |
| skill=rounding | 200 | 44 | 0.295 | 0.502 | +0.207 | 0 | 141 |
| skill=calculations with similar figures | 785 | 75 | 0.289 | 0.492 | +0.203 | 226 | 2 |

**random_forest: Most missed risks**

| Segment | Rows | Learners | Observed risk | Mean predicted | Gap | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| tutor_mode=tutor | 49331 | 832 | 0.350 | 0.495 | +0.145 | 4083 | 19796 |
| answer_type=algebra | 41646 | 823 | 0.352 | 0.496 | +0.144 | 2778 | 18139 |
| answer_type__tutor_mode=algebra | tutor | 41591 | 822 | 0.352 | 0.496 | +0.144 | 2776 | 18123 |
| answer_type=choose_1 | 3781 | 274 | 0.294 | 0.459 | +0.165 | 1108 | 2 |
| answer_type__tutor_mode=choose_1 | tutor | 3781 | 274 | 0.294 | 0.459 | +0.165 | 1108 | 2 |
| skill=proportion | 1431 | 120 | 0.368 | 0.493 | +0.125 | 361 | 243 |
| skill=ordering positive decimals | 1301 | 180 | 0.248 | 0.448 | +0.200 | 323 | 0 |
| skill=subtraction whole numbers | 1030 | 179 | 0.311 | 0.499 | +0.188 | 320 | 0 |
| skill=multiplication and division integers | 1379 | 183 | 0.215 | 0.411 | +0.196 | 297 | 0 |
| skill=table | 1245 | 124 | 0.259 | 0.473 | +0.213 | 272 | 81 |
| skill=probability of a single event | 1097 | 156 | 0.236 | 0.464 | +0.228 | 259 | 0 |
| skill=ordering fractions | 1152 | 153 | 0.200 | 0.380 | +0.180 | 230 | 0 |

**pytorch_mlp: Largest calibration gaps**

| Segment | Rows | Learners | Observed risk | Mean predicted | Gap | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| skill=least common multiple | 580 | 68 | 0.310 | 0.507 | +0.197 | 0 | 400 |
| skill=circle graph | 1033 | 113 | 0.446 | 0.636 | +0.190 | 0 | 572 |
| skill=probability of two distinct events | 677 | 69 | 0.422 | 0.609 | +0.187 | 27 | 291 |
| skill=order of operations +,-,/,* () positive reals | 499 | 131 | 0.337 | 0.520 | +0.183 | 0 | 331 |
| skill=surface area rectangular prism | 223 | 43 | 0.413 | 0.590 | +0.177 | 0 | 131 |
| skill=divisibility rules | 682 | 58 | 0.353 | 0.527 | +0.174 | 0 | 441 |
| skill=counting methods | 837 | 83 | 0.470 | 0.641 | +0.172 | 0 | 439 |
| skill=histogram as table or graph | 281 | 35 | 0.278 | 0.448 | +0.170 | 78 | 0 |
| skill=multiplication and division positive decimals | 317 | 58 | 0.208 | 0.372 | +0.164 | 66 | 0 |
| skill=finding percents | 1092 | 125 | 0.410 | 0.571 | +0.161 | 0 | 644 |
| skill=probability of a single event | 1097 | 156 | 0.236 | 0.390 | +0.154 | 259 | 0 |
| skill=unit rate | 554 | 115 | 0.525 | 0.679 | +0.153 | 0 | 263 |

**pytorch_mlp: Most missed risks**

| Segment | Rows | Learners | Observed risk | Mean predicted | Gap | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| tutor_mode=tutor | 49331 | 832 | 0.350 | 0.480 | +0.130 | 6607 | 14566 |
| answer_type=algebra | 41646 | 823 | 0.352 | 0.481 | +0.130 | 5390 | 12940 |
| answer_type__tutor_mode=algebra | tutor | 41591 | 822 | 0.352 | 0.481 | +0.130 | 5388 | 12929 |
| answer_type=choose_1 | 3781 | 274 | 0.294 | 0.425 | +0.132 | 840 | 431 |
| answer_type__tutor_mode=choose_1 | tutor | 3781 | 274 | 0.294 | 0.425 | +0.132 | 840 | 431 |
| skill=addition and subtraction fractions | 2181 | 278 | 0.332 | 0.458 | +0.126 | 725 | 0 |
| skill=multiplication fractions | 1039 | 149 | 0.374 | 0.484 | +0.110 | 389 | 0 |
| answer_type=fill_in_1 | 3919 | 273 | 0.388 | 0.526 | +0.138 | 364 | 1206 |
| answer_type__tutor_mode=fill_in_1 | tutor | 3919 | 273 | 0.388 | 0.526 | +0.138 | 364 | 1206 |
| skill=proportion | 1431 | 120 | 0.368 | 0.504 | +0.137 | 361 | 243 |
| skill=ordering positive decimals | 1301 | 180 | 0.248 | 0.385 | +0.137 | 323 | 0 |
| skill=table | 1245 | 124 | 0.259 | 0.399 | +0.139 | 323 | 0 |

