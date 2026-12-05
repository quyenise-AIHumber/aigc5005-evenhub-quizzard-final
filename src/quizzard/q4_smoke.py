"""Privacy-safe Q4 terminal checks; not a substitute for the live UI check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quizzard.data_pipeline import FEATURES
from quizzard.q4_serving import ModelStartupError, load_pilot


def generate_report(root, version):
    service = load_pilot(root, version)
    example = {name: service.categories[name][0] for name in FEATURES}
    prediction = service.predict(**example)
    _, invalid_message = service.safe_predict(
        None, example["answer_type"], example["tutor_mode"]
    )
    if not invalid_message.startswith("Input error:"):
        raise AssertionError("Invalid-input check did not return a friendly error")
    try:
        load_pilot(root, "v9999")
    except ModelStartupError as exc:
        missing_version_message = f"STARTUP ERROR: {exc}"
    else:
        raise AssertionError("Unavailable-version check did not fail")
    return {
        "stage": "Q4 pilot smoke checks - no UI server launched",
        "model_version": service.version,
        "features": list(FEATURES),
        "example_inputs": example,
        "probability_at_risk": round(prediction.probability_at_risk, 8),
        "threshold": service.threshold,
        "decision": prediction.decision,
        "invalid_input_message": invalid_message,
        "missing_version_message": missing_version_message,
        "held_out_test_evaluated": False,
        "live_gradio_start_verified": False,
        "student_rows_saved": False,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Q4 pilot-only smoke checks")
    parser.add_argument("--model-root", default="registry")
    parser.add_argument("--version", default="v0001")
    parser.add_argument("--report", type=Path, default=Path("reports/q4_smoke.json"))
    args = parser.parse_args()
    report = generate_report(args.model_root, args.version)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Q4 SMOKE: PASS (core inference, input checks, missing version)")
    print("Model:", report["model_version"])
    print("Example:", report["example_inputs"])
    print("Probability of incorrect/help:", f"{report['probability_at_risk']:.1%}")
    print(report["invalid_input_message"])
    print(report["missing_version_message"])
    print("Held-out TEST data were NOT evaluated.")
    print("Next: verify the live Gradio interface manually.")


if __name__ == "__main__":
    main()
