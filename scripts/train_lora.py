"""LoRA SFT entrypoint skeleton.

Keep this separate from inference for second-round review. The actual trainer
implementation should be added after the internal validation format and Gemma 4
loading code are pinned on the GPU server.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/lora_sft.yaml")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("LoRA SFT scaffold loaded.")
    print(f"Base model: {cfg['base_model']['name_or_path']}")
    print(f"Train data: {cfg['data']['train_jsonl']}")
    print(f"Output dir: {cfg['training']['output_dir']}")
    print("Next step: implement trainer after model loading is verified.")


if __name__ == "__main__":
    main()

