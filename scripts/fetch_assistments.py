"""Fetch only the official corrected ASSISTments data file."""

from pathlib import Path

import gdown

FILE_ID = "1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE"
TARGET = Path("data/raw/skill_builder_data_corrected_collapsed.csv")


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        print(f"Already present: {TARGET}")
        print("Run the audit; do not overwrite without reviewing source integrity.")
        return
    output = gdown.download(id=FILE_ID, output=str(TARGET), quiet=False)
    if not output or not TARGET.exists() or TARGET.stat().st_size == 0:
        TARGET.unlink(missing_ok=True)
        raise RuntimeError(
            "Google Drive download failed. Open the official dataset page and "
            "download manually to the specified data/raw location."
        )
    print(f"Downloaded: {TARGET}")
    print("Next run: python -m quizzard.data_readiness")


if __name__ == "__main__":
    main()
