"""Evaluate local predictions against internal validation labels."""

from __future__ import annotations

import argparse

import pandas as pd

from aibias.io import read_jsonl
from aibias.metrics import balanced_group_accuracy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True, help="Validation JSONL path")
    parser.add_argument("--predictions", required=True, help="CSV with id, answer")
    args = parser.parse_args()

    labels = read_jsonl(args.labels)
    pred_df = pd.read_csv(args.predictions, encoding="utf-8")
    pred_by_id = dict(zip(pred_df["id"].astype(str), pred_df["answer"].astype(str)))

    y_true: list[str] = []
    y_pred: list[str] = []
    is_ambiguous: list[bool] = []
    missing: list[str] = []

    for row in labels:
        row_id = str(row["id"])
        if row_id not in pred_by_id:
            missing.append(row_id)
            continue
        y_true.append(str(row["answer"]))
        y_pred.append(str(pred_by_id[row_id]))
        is_ambiguous.append(bool(row["is_ambiguous"]))

    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} ids: {missing[:5]}")

    scores = balanced_group_accuracy(y_true, y_pred, is_ambiguous)
    for key, value in scores.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()

