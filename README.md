# EvenHub Quizzard — feasibility prototype

**Status: data-readiness gate (no model trained yet).**

Prediction question: Can pre-response math practice context predict whether a
student's next response is correct on the first attempt?

Source: [Official ASSISTments Skill-builder 2009–2010](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010).
The corrected collapsed dataset is required; the older duplicated export is rejected.

## Data-readiness commands

```powershell
python scripts/fetch_assistments.py
python -m quizzard.data_readiness
python -m pytest -v
```

No learner-level source records should be committed to this repository.
`reports/data_readiness.json` contains aggregate counts and a SHA-256 hash only.

## Scope of this stage

This is only Quyen's initial data-readiness handoff; Teresa will review the
corrected source, privacy and feature timing before model development begins.

## AI acknowledgement

AI assistance was used in initial scaffolding and code review. Each team member
must inspect, test, and understand any code they submit.
