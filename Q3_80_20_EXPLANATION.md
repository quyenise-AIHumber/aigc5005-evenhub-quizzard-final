# Q3: 80/20 technical explanation for a non-specialist

## Business problem and the label

Question: Can we estimate whether an upcoming math practice response will be correct on the first attempt using **only information known before that response**? ASSISTments `correct=1` means first-attempt success; `correct=0` means incorrect or help requested. Class 0 is labelled a possible learning risk for evaluation **only**; it does not prove a student requires intervention.

## Why majority baseline matters

A `DummyClassifier(strategy="most_frequent")` predicts the most common TRAIN class for every validation example. It is a basic reality check. A sophisticated model that does not outperform the majority rule may not justify production complexity. Its alert behavior depends on which label is majority.

## Why Logistic Regression matters

Our Logistic Regression estimates a probability from a **one-hot encoding** of `skill`, `answer_type`, and `tutor_mode`. Although the model is simple, it provides a useful transparent benchmark. We initially use `C=1.0`, `class_weight="balanced"` and `P(correct=0)>=0.5` as an alert. These are trial settings, not proven optimal.

A `Pipeline` performs `OneHotEncoder.fit_transform` only while `fit()` is called on TRAIN. It then uses its fitted transformation on VALIDATION and later on new questions. Unknown categories are ignored safely.

## Why we care about class 0

In a learning-support product, **missed risk** means true `correct=0` but predicted `correct=1`. A **false alarm** means true `correct=1` but predicted `correct=0`. For this prototype, `F2_at_risk` emphasizes recall of class 0, while precision, false alarms and balanced accuracy provide the trade-off. An F2 improvement is not automatically better for students unless school operations can act appropriately on alerts.

Metric definitions (label 0 is the positive event for reporting):

- **Precision_at_risk:** true risk alerts / all risk alerts
- **Recall_at_risk:** true risk alerts / all actual risk events
- **F2_at_risk:** 5 × precision × recall / (4 × precision + recall)
- **Missed risks:** actual label 0 and predicted label 1
- **False alarms:** actual label 1 and predicted label 0

## Track, verify, never re-score TEST early

Q3 logs source SHA-256, training fingerprint, fixed seed, Git SHA, run settings and validation metrics. The first fitted Logistic Regression pipeline is stored as immutable **pilot v0001**, with `MODEL_CARD.md` and a SHA-256 integrity check. No held-out test labels are read or scored in Q3.

## How this helps EvenHub

This experiment is an **adjacent Quizzard personalization proof-of-concept**, not proof of the sponsor's workbook OCR, quiz generation or RAG improvements. The historical data's rights and representativeness must be assessed before any production or commercial deployment.
