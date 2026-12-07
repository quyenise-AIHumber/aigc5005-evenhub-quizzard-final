# Q4: The 20% of MLOps you must master to understand 80% of deployment

## 1. A model is not the application

- **Q2 data pipeline:** constructs exactly three pre-response features and a grouped split.
- **Q3 training pipeline:** fits the encoder and Logistic Regression on TRAIN only, evaluates VALIDATION only, saves `v0001` immutably.
- **Q4 serving pipeline:** loads the saved Q3 artifact, accepts a single hypothetical question setup, and calls `predict_proba`. It **does not fit, split or score test data**.

This separation matters because a real user should not need your entire historical student dataset to request one prediction.

## 2. The critical code path

```text
app.py
  -> quizzard.q4_app.main()
     -> load_pilot('registry', 'v0001')
        -> validate version string and files
        -> q3_registry.verify_version() (SHA-256; no unpickle yet)
        -> inspect pilot metadata (label 0 / exact features / threshold)
        -> joblib.load() from developer-controlled local registry ONLY
        -> read fitted training encoder categories
     -> Gradio Blocks (3 dropdowns, no IDs or answer text)
     -> PilotService.safe_predict(skill, answer_type, tutor_mode)
        -> validate allowed values and feature order
        -> model.predict_proba()
        -> select probability for class `correct=0`
        -> compare against pilot threshold (metadata)
        -> display neutral teacher-review message or input error
```

## 3. What the output means

`P(correct=0)` is the model's estimated probability that this **first attempt will be incorrect or request help**. It is **not** the probability a student has low ability, lacks mastery, or requires special intervention.

For example, if the model estimates 60% and the pilot threshold is 50%, the app can show **"Optional teacher review/practice may be worth considering"**. It must not label the learner or make an automatic intervention decision.

## 4. Three rules for safe inference

1. **Predict only with allowed inputs:** `skill`, `answer_type`, `tutor_mode`. No student IDs, histories, current-answer hints, attempt counts, or response times.
2. **Only load trusted artifacts:** an integrity checksum detects accidental alteration. It cannot establish authenticity when attackers can replace both the model and checksum; joblib/pickle itself can execute arbitrary code.
3. **Fail clearly:** invalid dropdown = `Input error: ...`; missing version = `STARTUP ERROR: ...`; no stack traces exposed in the UI.

## 5. Why Q4 is only a skeleton

Tam still has to compare Random Forest and PyTorch/Keras (the final project requires a deep-learning framework comparison), and choose a model using validation results without test leakage. Imah then extends the app for the approved final version. `v0001` remains a teaching pilot.

## 6. Connection to EvenHub

The prototype verifies that an existing saved model can be loaded reproducibly on a laptop and can return one prediction within the professor's CPU-response limit. It does **not** verify Quizzard OCR, RAG, multilingual retrieval or that educational interventions improve student outcomes.
