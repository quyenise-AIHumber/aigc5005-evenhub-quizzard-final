"""Build a separate HF Space staging folder; never upload automatically."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from importlib.metadata import version
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="registry/v0002")
    ap.add_argument("--approval", default="reports/release_approval.json")
    ap.add_argument("--out", default="hf_space_ready")
    ap.add_argument("--allow-model-redistribution", action="store_true")
    args = ap.parse_args()
    release, out = Path(args.release), Path(args.out)
    meta = json.loads((release / "metadata.json").read_text(encoding="utf-8"))
    approval = json.loads(Path(args.approval).read_text(encoding="utf-8"))
    if (
        not args.allow_model_redistribution
        or approval.get("model_publication_approved") is not True
    ):
        raise ValueError(
            "Explicit model publication approval required; check ASSISTments data-use terms"
        )
    if meta.get("status") != "released" or meta.get("test_evaluated") is not True:
        raise ValueError("Only approved final v0002 release can be staged")
    f = release / "model.joblib"
    if hashlib.sha256(f.read_bytes()).hexdigest() != meta.get("model_sha256"):
        raise ValueError("Saved model checksum mismatch")
    if (
        not Path("reports/final.json").is_file()
        or not Path("reports/test_evaluation.lock").is_file()
    ):
        raise ValueError("Final-test evidence missing")
    if out.exists():
        raise FileExistsError(f"Output exists: {out}; no overwrite")
    # Whitelist ONLY necessary executable source; never copy raw records, reports, or .env.
    src = Path("src/quizzard")
    out.mkdir(parents=True)
    (out / "quizzard").mkdir()
    for entry in src.glob("*.py"):
        shutil.copyfile(entry, out / "quizzard" / entry.name)
    (out / "registry/v0002").mkdir(parents=True)
    for name in ("model.joblib", "metadata.json", "MODEL_CARD.md"):
        shutil.copyfile(release / name, out / "registry/v0002" / name)
    shutil.copyfile(Path(__file__).parent / "hf_app.py", out / "app.py")
    gradio_version = version("gradio")
    (out / "README.md").write_text(
        f"---\ntitle: EvenHub Quizzard Academic Demo\nemoji: \U0001f393\n"
        f"colorFrom: blue\ncolorTo: indigo\nsdk: gradio\nsdk_version: {gradio_version}\n"
        "python_version: 3.12\napp_file: app.py\n---\n\n"
        "# EvenHub Quizzard academic feasibility demo\n\n"
        "Input: mathematics skill, answer format, session mode. "
        "Output: model-estimated P(incorrect first attempt/help request). "
        "Not student mastery, diagnosis, or an automatic intervention. "
        "No raw training data or learner identities are bundled.\n",
        encoding="utf-8",
    )
    # Depend on platform-managed Gradio and PyTorch; match other libraries to saved training env.
    env = meta["environment"]
    (out / "requirements.txt").write_text(
        f"numpy=={env['numpy']}\npandas=={env['pandas']}\n"
        f"scikit-learn=={env['sklearn']}\njoblib=={env['joblib']}\n",
        encoding="utf-8",
    )
    (out / "HF_RUNTIME_CHECK.md").write_text(
        "# Deployment gate\n\n"
        "This folder is staged, not deployed. Review public dataset/model licence. "
        "Check that Hugging Face's provided PyTorch version is compatible "
        f"with training torch version `{env['torch']}`. "
        "Run the Space app with an actual valid sample, test invalid input, "
        "and record hosted startup and app evidence. Public Spaces expose code and model files.\n",
        encoding="utf-8",
    )
    print("HF STAGING: PASS | files prepared, not uploaded |", out)


if __name__ == "__main__":
    main()
