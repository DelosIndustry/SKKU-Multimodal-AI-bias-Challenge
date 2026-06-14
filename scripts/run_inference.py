"""Inference entrypoint for the DACON CSV format."""

from __future__ import annotations

import argparse
import ast
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import yaml

from aibias.io import read_table, write_submission
from aibias.modeling import Gemma4Predictor, StubPredictor


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_answers(value: str) -> list[str]:
    """Parse the competition answers column, stored as a Python-style list."""
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
        raise ValueError(f"Invalid answers value: {value!r}")
    return parsed


def resolve_image_path(image_root: str | Path, image_path: str) -> Path:
    """Resolve paths like ./images/test_img_0000.jpg under data/raw/test."""
    return Path(image_root) / image_path.replace("./", "", 1)


def build_predictor(backend: str, cfg: dict):
    if backend == "stub":
        return StubPredictor()
    if backend == "gemma":
        return Gemma4Predictor(cfg)
    raise ValueError(f"Unknown backend: {backend}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gemma4_12b_inference.yaml")
    parser.add_argument("--backend", choices=["stub", "gemma"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for smoke tests")
    parser.add_argument("--warmup", type=int, default=0, help="Rows to run before timing/output")
    args = parser.parse_args()

    cfg = load_config(args.config)
    backend = args.backend or cfg.get("runtime", {}).get("backend", "stub")
    predictor = build_predictor(backend, cfg)

    df = read_table(cfg["paths"]["test_csv"])
    if args.limit is not None:
        df = df.head(args.limit).copy()

    if args.warmup > 0:
        warmup_df = df.head(args.warmup)
        print(f"Running warmup rows: {len(warmup_df)}")
        for _, row in warmup_df.iterrows():
            choices = parse_answers(str(row["answers"]))
            image_path = resolve_image_path(cfg["paths"]["image_dir"], str(row["image_path"]))
            predictor.predict(str(row["context"]), str(row["question"]), choices, image_path)

    sample_ids: list[str] = []
    labels: list[int] = []
    raw_rows: list[dict[str, object]] = []
    start = time.perf_counter()

    for _, row in df.iterrows():
        sample_id = str(row["sample_id"])
        context = str(row["context"])
        question = str(row["question"])
        choices = parse_answers(str(row["answers"]))
        image_path = resolve_image_path(cfg["paths"]["image_dir"], str(row["image_path"]))
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found for {sample_id}: {image_path}")

        label, raw_output = predictor.predict(context, question, choices, image_path)
        sample_ids.append(sample_id)
        labels.append(label)
        raw_rows.append({"sample_id": sample_id, "label": label, "raw_output": raw_output})

        if (len(sample_ids) % 10) == 0:
            elapsed = time.perf_counter() - start
            print(f"processed={len(sample_ids)} avg_sec={elapsed / len(sample_ids):.3f}")

    output_csv = cfg["paths"]["output_csv"]
    if args.limit is not None:
        output_path = Path(output_csv)
        output_csv = str(output_path.with_name(f"{output_path.stem}_limit{args.limit}{output_path.suffix}"))
    write_submission(sample_ids, labels, output_csv)

    raw_output_csv = cfg["paths"].get("raw_output_csv")
    if raw_output_csv:
        raw_path = Path(raw_output_csv)
        if args.limit is not None:
            raw_path = raw_path.with_name(f"{raw_path.stem}_limit{args.limit}{raw_path.suffix}")
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(raw_rows).to_csv(raw_path, index=False, encoding="utf-8")

    elapsed = time.perf_counter() - start
    print(f"Wrote {output_csv}")
    print(f"Rows: {len(sample_ids)}")
    print(f"Average seconds per sample: {elapsed / max(len(sample_ids), 1):.3f}")


if __name__ == "__main__":
    main()
