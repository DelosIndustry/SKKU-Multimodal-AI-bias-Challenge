"""Gemma 4 inference helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from aibias.prompts import build_user_prompt, get_system_prompt

_LABEL_RE = re.compile(r"(?<!\d)(\d+)(?!\d)")


def normalize_model_response(response: Any) -> str:
    """Convert processor.parse_response output to a plain answer string."""
    if isinstance(response, dict):
        content = response.get("content", "")
        return str(content).strip()
    return str(response).strip()


def parse_numeric_label(text: str, num_choices: int) -> int | None:
    """Extract a model-generated numeric option label."""
    cleaned = text.strip()
    match = _LABEL_RE.search(cleaned)
    if match is None:
        return None
    label = int(match.group(1))
    if 0 <= label < num_choices:
        return label
    return None


class StubPredictor:
    """Fast wiring-test backend. This is not a real model."""

    def predict(self, context: str, question: str, choices: list[str], image_path: Path) -> tuple[int, str]:
        _ = build_user_prompt(context, question, choices)
        _ = image_path
        return 0, "0"


class Gemma4Predictor:
    """Single-pass Gemma 4 multimodal predictor."""

    def __init__(self, cfg: dict[str, Any]):
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        model_cfg = cfg["model"]
        gen_cfg = cfg["generation"]
        self.model_id = model_cfg["name_or_path"]
        self.system_prompt = get_system_prompt(cfg.get("prompt", {}).get("variant", "baseline_v1"))
        self.max_new_tokens = int(gen_cfg.get("max_new_tokens", 16))
        self.generation_kwargs = {
            "do_sample": bool(gen_cfg.get("do_sample", False)),
            "temperature": float(gen_cfg.get("temperature", 0.0)),
            "top_p": float(gen_cfg.get("top_p", 1.0)),
        }
        if not self.generation_kwargs["do_sample"]:
            self.generation_kwargs.pop("temperature", None)
            self.generation_kwargs.pop("top_p", None)

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
            local_files_only=bool(model_cfg.get("local_files_only", False)),
        )
        self.model = AutoModelForMultimodalLM.from_pretrained(
            self.model_id,
            dtype=model_cfg.get("dtype", "auto"),
            device_map=model_cfg.get("device_map", "auto"),
            trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
            local_files_only=bool(model_cfg.get("local_files_only", False)),
        )
        self.model.eval()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _build_messages(self, context: str, question: str, choices: list[str], image_path: Path) -> list[dict[str, Any]]:
        user_text = build_user_prompt(context, question, choices)
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": str(image_path.resolve())},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

    @torch.inference_mode()
    def predict(self, context: str, question: str, choices: list[str], image_path: Path) -> tuple[int, str]:
        messages = self._build_messages(context, question, choices, image_path)
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self.device)
        input_len = inputs["input_ids"].shape[-1]
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            **self.generation_kwargs,
        )
        decoded = self.processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        try:
            parsed_response = self.processor.parse_response(decoded)
        except Exception:
            parsed_response = decoded
        raw_text = normalize_model_response(parsed_response)
        label = parse_numeric_label(raw_text, len(choices))
        if label is None:
            label = 0
        return label, raw_text
