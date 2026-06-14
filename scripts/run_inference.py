"""Inference entrypoint skeleton.

The concrete Gemma 4 loader should be filled in on the GPU server after the
exact model repository and Transformers version are pinned.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from aibias.io import read_table, write_submission
from aibias.prompts import SYSTEM_PROMPT, build_user_prompt


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def predict_one_stub(question: str, choices: dict[str, str]) -> str:
    """Temporary stub for wiring tests before the model is connected."""
    _ = SYSTEM_PROMPT
    _ = build_user_prompt(question, choices)
    return next(iter(choices))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gemma4_12b_inference.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    df = read_table(cfg["paths"]["test_csv"])
    ids: list[str] = []
    answers: list[str] = []

    for _, row in df.iterrows():
        row_id = str(row["id"])
        question = str(row["question"])
        choices = {
            col: str(row[col])
            for col in df.columns
            if len(str(col)) == 1 and str(col).isalpha()
        }
        ids.append(row_id)
        answers.append(predict_one_stub(question, choices))

    write_submission(ids, answers, cfg["paths"]["output_csv"])
    print(f"Wrote {cfg['paths']['output_csv']}")


if __name__ == "__main__":
    main()

