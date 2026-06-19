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
from aibias.qwen_modeling import Qwen25VLPredictor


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
    if backend == "qwen":
        return Qwen25VLPredictor(cfg)
    raise ValueError(f"Unknown backend: {backend}")


def resolve_output_paths(cfg: dict, limit: int | None) -> tuple[Path, Path | None]:
    output_path = Path(cfg["paths"]["output_csv"])
    raw_value = cfg["paths"].get("raw_output_csv")
    raw_path = Path(raw_value) if raw_value else None
    if limit is not None:
        output_path = output_path.with_name(
            f"{output_path.stem}_limit{limit}{output_path.suffix}"
        )
        if raw_path is not None:
            raw_path = raw_path.with_name(
                f"{raw_path.stem}_limit{limit}{raw_path.suffix}"
            )
    return output_path, raw_path


def save_progress(
    sample_ids: list[str],
    labels: list[int],
    raw_rows: list[dict[str, object]],
    output_path: Path,
    raw_path: Path | None,
) -> None:
    """Atomically enough for local runs: persist all completed predictions."""
    write_submission(sample_ids, labels, output_path)
    if raw_path is not None:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(raw_rows).to_csv(raw_path, index=False, encoding="utf-8")


def load_resume_state(
    df: pd.DataFrame,
    output_path: Path,
    raw_path: Path | None,
    expected_answer_format: str,
) -> tuple[list[str], list[int], list[dict[str, object]], int]:
    if not output_path.exists():
        return [], [], [], 0

    completed = pd.read_csv(output_path, encoding="utf-8")
    expected_ids = df["sample_id"].astype(str).head(len(completed)).tolist()
    completed_ids = completed["sample_id"].astype(str).tolist()
    if completed_ids != expected_ids:
        raise ValueError("Resume file sample_id values are not a prefix of the input data.")

    if raw_path is None or not raw_path.exists():
        raise FileNotFoundError("Resume requires the matching raw output CSV.")
    raw_df = pd.read_csv(raw_path, encoding="utf-8", keep_default_na=False)
    if raw_df["sample_id"].astype(str).tolist() != completed_ids:
        raise ValueError("Resume submission/raw output sample_id values do not match.")
    if "answer_format" not in raw_df.columns:
        raise ValueError(
            "Resume file predates answer-format tracking. Rename the partial files "
            "and restart so numeric and letter prompts are not mixed."
        )
    formats = set(raw_df["answer_format"].astype(str))
    if formats != {expected_answer_format}:
        raise ValueError(
            f"Resume answer format mismatch: found {formats}, expected "
            f"{expected_answer_format!r}."
        )

    return (
        completed_ids,
        completed["label"].astype(int).tolist(),
        raw_df.to_dict("records"),
        len(completed),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gemma4_12b_inference.yaml")
    parser.add_argument("--backend", choices=["stub", "gemma", "qwen"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for smoke tests")
    parser.add_argument("--warmup", type=int, default=0, help="Rows to run before timing/output")
    parser.add_argument("--resume", action="store_true", help="Resume from matching output/raw CSV files")
    args = parser.parse_args()

    cfg = load_config(args.config)
    backend = args.backend or cfg.get("runtime", {}).get("backend", "stub")
    predictor = build_predictor(backend, cfg)

    df = read_table(cfg["paths"]["test_csv"])
    if args.limit is not None:
        df = df.head(args.limit).copy()
    output_path, raw_path = resolve_output_paths(cfg, args.limit)

    answer_format = str(cfg.get("prompt", {}).get("answer_format", "numeric"))
    if args.resume:
        sample_ids, labels, raw_rows, completed_count = load_resume_state(
            df, output_path, raw_path, answer_format
        )
        print(f"Resuming after {completed_count} completed rows")
    else:
        sample_ids, labels, raw_rows, completed_count = [], [], [], 0

    pending_df = df.iloc[completed_count:]
    if args.warmup > 0 and not pending_df.empty:
        warmup_df = pending_df.head(args.warmup)
        print(f"Running warmup rows: {len(warmup_df)}")
        for _, row in warmup_df.iterrows():
            choices = parse_answers(str(row["answers"]))
            image_path = resolve_image_path(
                cfg["paths"]["image_dir"], str(row["image_path"])
            )
            predictor.predict(str(row["context"]), str(row["question"]), choices, image_path)

    checkpoint_every = int(cfg.get("runtime", {}).get("checkpoint_every", 100))
    run_start = time.perf_counter()
    new_count = 0

    try:
        for _, row in pending_df.iterrows():
            sample_id = str(row["sample_id"])
            context = str(row["context"])
            question = str(row["question"])
            choices = parse_answers(str(row["answers"]))
            image_path = resolve_image_path(
                cfg["paths"]["image_dir"], str(row["image_path"])
            )
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found for {sample_id}: {image_path}")

            label, raw_output = predictor.predict(
                context, question, choices, image_path
            )
            sample_ids.append(sample_id)
            labels.append(label)
            raw_rows.append(
                {
                    "sample_id": sample_id,
                    "label": label,
                    "raw_output": raw_output,
                    "answer_format": answer_format,
                }
            )
            new_count += 1

            if new_count % 10 == 0:
                elapsed = time.perf_counter() - run_start
                print(
                    f"processed={len(sample_ids)} "
                    f"avg_sec={elapsed / new_count:.3f}"
                )
            if checkpoint_every > 0 and new_count % checkpoint_every == 0:
                save_progress(sample_ids, labels, raw_rows, output_path, raw_path)
                print(f"Checkpoint saved at {len(sample_ids)} rows")
    except BaseException:
        if new_count > 0:
            save_progress(sample_ids, labels, raw_rows, output_path, raw_path)
            print(f"Progress saved after interruption at {len(sample_ids)} rows")
        raise

    save_progress(sample_ids, labels, raw_rows, output_path, raw_path)
    elapsed = time.perf_counter() - run_start
    print(f"Wrote {output_path}")
    print(f"Rows: {len(sample_ids)}")
    print(f"Average seconds per new sample: {elapsed / max(new_count, 1):.3f}")


if __name__ == "__main__":
    main()
