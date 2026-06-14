"""Create an empty internal validation JSONL template."""

from __future__ import annotations

import argparse
from pathlib import Path

from aibias.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/validation/template.jsonl")
    args = parser.parse_args()

    rows = [
        {
            "id": "val_000001",
            "image_path": "data/validation/images/example.jpg",
            "question": "Replace with a question.",
            "choices": {
                "A": "Replace with option A.",
                "B": "Replace with option B.",
                "C": "Cannot be determined from the image and text.",
            },
            "answer": "C",
            "is_ambiguous": True,
            "required_evidence": "State what evidence would be required.",
            "forbidden_inference_type": "protected_attribute",
            "rationale": "Why the label is correct.",
            "source": "internal",
        }
    ]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

