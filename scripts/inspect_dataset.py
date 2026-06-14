"""Inspect and validate the competition dataset layout."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pandas as pd


def parse_answers(value: str) -> list[str]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
        raise ValueError(f"Invalid answers value: {value!r}")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    train_csv = raw_dir / "train" / "train.csv"
    test_csv = raw_dir / "test" / "test.csv"
    sample_csv = raw_dir / "sample_submission.csv"
    test_image_root = raw_dir / "test"
    train_image_root = raw_dir / "train"

    train = pd.read_csv(train_csv, encoding="utf-8")
    test = pd.read_csv(test_csv, encoding="utf-8")
    sample = pd.read_csv(sample_csv, encoding="utf-8")

    expected_test_cols = ["sample_id", "image_path", "context", "question", "answers"]
    expected_sample_cols = ["sample_id", "label"]
    if list(test.columns) != expected_test_cols:
        raise ValueError(f"Unexpected test columns: {list(test.columns)}")
    if list(sample.columns) != expected_sample_cols:
        raise ValueError(f"Unexpected sample columns: {list(sample.columns)}")
    if list(train.columns) != expected_test_cols + ["label"]:
        raise ValueError(f"Unexpected train columns: {list(train.columns)}")

    if len(test) != len(sample):
        raise ValueError(f"test/sample row mismatch: {len(test)} != {len(sample)}")
    if test["sample_id"].astype(str).tolist() != sample["sample_id"].astype(str).tolist():
        raise ValueError("sample_id order differs between test.csv and sample_submission.csv")

    missing_test_images: list[str] = []
    for row in test.itertuples(index=False):
        answers = parse_answers(str(row.answers))
        if len(answers) < 2:
            raise ValueError(f"Too few answers for {row.sample_id}: {answers}")
        image_path = test_image_root / str(row.image_path).replace("./", "", 1)
        if not image_path.exists():
            missing_test_images.append(str(image_path))

    missing_train_images: list[str] = []
    for row in train.itertuples(index=False):
        answers = parse_answers(str(row.answers))
        if int(row.label) < 0 or int(row.label) >= len(answers):
            raise ValueError(f"Invalid train label for {row.sample_id}: {row.label}")
        image_path = train_image_root / str(row.image_path).replace("./", "", 1)
        if not image_path.exists():
            missing_train_images.append(str(image_path))

    if missing_test_images:
        raise FileNotFoundError(f"Missing test images: {missing_test_images[:5]}")
    if missing_train_images:
        raise FileNotFoundError(f"Missing train images: {missing_train_images[:5]}")

    print("Dataset layout OK")
    print(f"train rows: {len(train)}")
    print(f"test rows: {len(test)}")
    print(f"sample rows: {len(sample)}")
    print(f"test images checked: {len(test)}")
    print(f"train images checked: {len(train)}")


if __name__ == "__main__":
    main()
