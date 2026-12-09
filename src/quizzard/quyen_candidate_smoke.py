"""Safe, aggregate smoke check; never reads student rows or test labels."""

from __future__ import annotations

import argparse

from quizzard.data_pipeline import FEATURES
from quizzard.quyen_candidate_serving import load_candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="artifacts/quyen_mlp_candidate_seed11")
    args = parser.parse_args()
    service = load_candidate(args.path)
    example = {name: service.categories[name][0] for name in FEATURES}
    probability, message = service.safe_predict(**example)
    assert probability.endswith("%")
    assert "not a student diagnosis" in message
    bad_probability, bad_message = service.safe_predict(
        None, example["answer_type"], example["tutor_mode"]
    )
    assert bad_probability == ""
    assert bad_message == "Input error: skill is required"
    print("CANDIDATE APP SMOKE: PASS")
    print("Model:", service.candidate)
    print("Inputs:", example)
    print("Risk probability:", probability)
    print("Invalid input:", bad_message)
    print("Held-out TEST was NOT accessed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
