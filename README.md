# EvenHub Quizzard — First-Attempt Response Risk

**AIGC 5005 Final Project · Capstone Feasibility Prototype**  
**Team:** Quyen · Teresa · Tam · Imah  
**Release:** `v0002` — PyTorch MLP (seed 11)  
**Assessment:** **Feasible with conditions**, not a production educational intervention.

**Live demonstration:** [EvenHub Quizzard on Hugging Face Spaces (hosted by Teresa)](https://huggingface.co/spaces/whois-tc/EvenHub-Quizzard)  
**Recorded team demonstration:** [Watch the four-member presentation video (Google Drive)](https://drive.google.com/file/d/1NDOeQf6S_LVj5VyTIRi8D1oNfEiQ8A9M/view?usp=sharing)  
**Detailed evidence:** [REPORT.md](REPORT.md) · [DATA.md](DATA.md) · [SCOPE.md](SCOPE.md)

## What this project does

The prototype estimates the probability that an upcoming mathematics exercise response will be **incorrect on its first attempt or involve a help request**, using only context known **before** the response. The model output is `P(correct=0)` (response risk), not an assessment of a named student's ability.

The project evaluates the feasibility of one narrow capability adjacent to the EvenHub Phase III Quizzard capstone: prioritizing potentially difficult practice exercises. It **does not** implement or validate workbook OCR, retrieval-augmented generation, question generation, mastery diagnosis, or proven learning improvements.

## Data and label

- **Source:** [Official corrected ASSISTments 2009–2010 Skill Builder dataset](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010).
- **Corrected source:** 346,860 records; **eligible modeling population:** 259,391 records.
- **Label:** `correct=1` denotes a correct first attempt; `correct=0` denotes an incorrect response or help request according to the source convention.
- **Permitted pre-response features:** `skill`, `answer_type`, `tutor_mode`. Learner IDs are used **only** to keep the split grouped and are **never** input features.
- **Excluded leakage fields:** responses, correctness, hints, attempt counts, response times, and other information obtained during or after answering.
- **Student-grouped split (fixed seed 42):** train **157,262**, validation **49,386**, held-out test **52,743** records. One learner cannot be in multiple partitions.
- **Privacy:** no raw student-level data or per-learner predictions are committed; raw downloads are excluded by `.gitignore`.

See [DATA.md](DATA.md) for source lineage, filters, missingness, source fingerprint and publication/redistribution considerations.

## Models and model selection

The team evaluated a majority-class baseline, an alert-all reference, Logistic Regression, Random Forest, and a PyTorch multilayer perceptron (MLP). The selected framework is a small neural network. The main selection measure was **validation risk PR-AUC**, comparing candidates on the same validation partition. Tam recorded comparisons across five seeds for stochastic models.

| Approach | Mean validation risk PR-AUC |
|---|---:|
| Majority / alert-all reference | 0.3503 |
| Logistic Regression | 0.4559 |
| Random Forest | 0.4438 |
| **PyTorch MLP — selected** | **0.4584** |

The MLP narrowly outranked Logistic Regression under the predeclared selection rule. This **small difference is not evidence of a dramatic improvement** over the simpler model. Full spread, selection reasoning and failure-segment analysis are in [TAM_MODEL_COMPARISON.md](TAM_MODEL_COMPARISON.md) and `reports/tam_comparison.json`.

## Final held-out test — `v0002`

The frozen PyTorch candidate was evaluated **once** on 52,743 student-held-out observations. Actual results are preserved in [`reports/final.json`](reports/final.json), with release verification metadata in [`registry/v0002/metadata.json`](registry/v0002/metadata.json) and a persistent [`test_evaluation.lock`](reports/test_evaluation.lock).

| Metric | Actual test result |
|---|---:|
| **Risk PR-AUC** | **0.4526** |
| Risk ROC-AUC | 0.6191 |
| Risk prevalence | 34.41% |
| Accuracy at stored threshold | 57.07% |
| Risk precision at stored threshold | 41.64% |
| Risk recall at stored threshold | 61.66% |
| Risk F2 at stored threshold | 0.5625 |
| True risks flagged / missed | 11,190 / 6,957 |
| False alarms / true non-risks unflagged | 15,685 / 18,911 |
| **Top-20% review precision** | **48.23%** |
| Top-20% review recall | 28.04% |

At the top-20% review capacity, selected responses contain about **1.40×** the dataset's average risk prevalence. The model has **modest ranking value**, but misses many risky responses; its 57.07% threshold accuracy is below the approximately 65.59% accuracy of always predicting the majority non-risk class. Claims of educational benefit would require further testing.

**Frozen candidate SHA-256:** `aeafe0a7096db338a7b4014bfbf75cef3222babcff79ec83f9f8da375331c38d`.

## Application and deployment

**Public Gradio application:** [whois-tc/EvenHub-Quizzard](https://huggingface.co/spaces/whois-tc/EvenHub-Quizzard) — maintained on Teresa's Hugging Face account. The observed hosted interface displays release `v0002` and accepts `skill`, `answer_type`, and `tutor_mode`. It returns a risk probability and a review note, without requesting a student name or learner ID.

The historical root `app.py` in this repository launches the **older `v0001` local pilot**; it is **not** the production-equivalent `v0002` Space entrypoint. The public `v0002` Space has a separate hosting package. Do not describe `python app.py` as starting the final MLP without first aligning the local entrypoint and obtaining its approved model artifact.

**Model weights and public distribution:** The public GitHub repository preserves aggregate evidence, metadata and model card for `v0002`; the final `model.joblib` binary has **not** been committed here. The release approval record currently marks model publication authorization as **false**. Confirm data-use/model-redistribution permissions and document the authorized artifact-retrieval or reproduction path. A hosted Space screenshot alone does not substitute for that evidence.

## Install and inspect from a fresh clone

Requires Conda and Python 3.12. Run these commands in PowerShell from a fresh clone:

```powershell
git clone https://github.com/quyenise-AIHumber/aigc5005-evenhub-quizzard-final.git
cd aigc5005-evenhub-quizzard-final
conda env create -f environment.yml
conda activate evenhub-quizzard
python -m pip install -e ".[torch]"

python scripts/fetch_assistments.py
python -m quizzard.data_readiness
python -m quizzard.data_pipeline

python -m ruff format --check .
python -m ruff check .
python -m pytest -q -rs
```

The data-fetch script retrieves the official corrected file; verify its saved SHA-256 with `DATA.md`. The environment and pinned dependency installation must be independently tested on a clean computer before submission.

### Safe reproduction without rescoring the held-out test

To create a **new validation-only pilot version** without overwriting `registry/v0001`, use a separate version root and output filenames:

```powershell
python -m quizzard.q3 `
  --registry-root registry_reproduction `
  --pilot-version v0900 `
  --results reports/repro_results.csv `
  --runs reports/repro_runs.jsonl `
  --report reports/repro_q3_validation.json

python -m quizzard.tam_compare `
  --q3-report reports/repro_q3_validation.json `
  --report reports/repro_tam_comparison.json `
  --segments reports/repro_tam_segments.json `
  --results reports/repro_tam_results.csv
```

This regenerates the Q3 pilot and model-comparison **validation** evidence. The existing release script guards against rerunning the already evaluated final test. **Never delete the test lock or run `python -m quizzard.final_release finalize` again.** The professor's stronger requirement for a single fresh-clone end-to-end retraining command (including a new full version) still needs to be separately demonstrated.

**Read-only release integrity check** (requires the authorized `v0002/model.joblib` bytes alongside the tracked metadata and test lock):

```powershell
python -m quizzard.final_release verify
```

If the public clone does not have approved model bytes, this verification cannot pass locally; report that limitation instead of modifying the immutable release or fabricating an artifact.

## Repository evidence guide

| Path | What the professor can inspect |
|---|---|
| `SCOPE.md` | Feasibility question, user, decision and success criteria |
| `DATA.md` | Official source, label definition, data quality, privacy |
| `REPORT.md` | Business verdict, baseline, held-out results, risks and capstone plan |
| `reports/tam_comparison.json` | Five-seed validation, selection and model comparison |
| `reports/tam_segments.json` | Segment-level error analysis |
| `reports/final.json` | One-time held-out test evaluation |
| `registry/v0001/` | Earlier Logistic Regression validation pilot |
| `registry/v0002/` | Final metadata, model card; binary managed separately |
| `reports/test_evaluation.lock` | Persistent lock protecting the one-time test |
| `tests/` | Parametrized automated tests and release safeguards |

## Team contributions and attribution

| Member | Primary contribution |
|---|---|
| **Quyen** | Technical foundation, data pipeline, Q3 pilot, selected-candidate execution, release integration, final results and reporting |
| **Teresa** | Independent data audit and leakage checks, split validation, Hugging Face hosting and deployment verification |
| **Tam** | Model comparison (Logistic Regression / Random Forest / PyTorch MLP), multi-seed validation, selection and error analysis |
| **Imah** | Gradio integration, input/error handling and application demo/QA |

Each member must meet the course's own-account commit and peer-review requirements. See Git history and Pull Requests for actual evidence; do not infer ownership solely from this table.

**AI-use disclosure:** AI assistance supported code scaffolding, debugging and document drafting; team members are responsible for understanding, verifying and attributing submitted work. The dataset source and academic materials are cited in `DATA.md` and `REPORT.md`.

## Before Blackboard submission

- [x] Add the final `REPORT.md` with test metrics; reconfirm the rendered page count and consistency with `reports/final.json` before submission.
- [x] Add the recorded team-demonstration URL above. **Still verify public link access, duration (about 10 minutes, no more than 12), and contributions by all four presenters.**
- [ ] Confirm `SCOPE.md` team fields, verified counts and data-license discussion are complete.
- [ ] Confirm each member's five meaningful Git commits and independent review evidence.
- [ ] Verify an actual clean-clone data download, environment install, reproducibility command and all three checks.
- [ ] Verify the public Space accepts a valid input and displays a friendly error for an invalid input.
- [ ] Resolve public artifact publication rights and documented local final-model loading.
- [ ] Open the GitHub, Space and video links in a private/incognito browser window.

Submit **three links** to Blackboard for Quyen, Teresa, Tam and Imah: this GitHub repository, the public Hugging Face Space, and the recorded demonstration video.
