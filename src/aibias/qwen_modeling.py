"""Qwen2.5-VL quantized inference helpers."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import torch

from aibias.prompts import get_system_prompt


def resolve_torch_dtype(name: str | None) -> torch.dtype | str:
    """Resolve a config dtype name to a torch dtype."""
    if name in (None, "auto"):
        return "auto"
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]



def format_letter_choices(choices: list[str]) -> str:
    """Format answer choices with natural multiple-choice labels A, B, C, ..."""
    return "\n".join(
        f"{chr(ord('A') + idx)}. {choice}" for idx, choice in enumerate(choices)
    )


def build_qwen_user_prompt(
    context: str, question: str, choices: list[str]
) -> str:
    """Build a Qwen-specific prompt using letter labels rather than 0-based numbers."""
    valid_letters = ", ".join(chr(ord("A") + idx) for idx in range(len(choices)))
    return (
        "Context:\n"
        f"{context}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Answer choices:\n"
        f"{format_letter_choices(choices)}\n\n"
        f"Return exactly one uppercase letter from: {valid_letters}."
    )


def parse_letter_label(text: str, num_choices: int) -> int | None:
    """Convert a model-generated A/B/C-style answer to a 0-based CSV label."""
    valid_letters = "".join(
        chr(ord("A") + idx) for idx in range(num_choices)
    )
    cleaned = text.strip()

    full_match = re.fullmatch(
        rf"(?:OPTION|CHOICE|ANSWER)?\s*[:=]?\s*([{valid_letters}])[.\)]?",
        cleaned,
        flags=re.IGNORECASE,
    )
    if full_match:
        return ord(full_match.group(1).upper()) - ord("A")

    phrase_match = re.search(
        rf"\b(?:OPTION|CHOICE|ANSWER)\s*(?:IS|:|=)?\s*([{valid_letters}])\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if phrase_match:
        return ord(phrase_match.group(1).upper()) - ord("A")
    return None


class Qwen25VLPredictor:
    """Single-pass Qwen2.5-VL predictor with optional bitsandbytes quantization."""

    def __init__(self, cfg: dict[str, Any]):
        from qwen_vl_utils import process_vision_info
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
        )

        model_cfg = cfg["model"]
        gen_cfg = cfg["generation"]
        vision_cfg = cfg.get("vision", {})
        quant_cfg = model_cfg.get("quantization", {})

        self.process_vision_info = process_vision_info
        self.model_id = model_cfg["name_or_path"]
        self.system_prompt = get_system_prompt(
            cfg.get("prompt", {}).get("variant", "context_evidence_v2")
        ).replace(
            "Return exactly one numeric option label and no extra explanation.",
            "Return exactly one uppercase option letter and no extra explanation.",
        )
        self.max_new_tokens = int(gen_cfg.get("max_new_tokens", 8))
        self.invalid_label_retries = int(gen_cfg.get("invalid_label_retries", 2))
        self.generation_kwargs = {
            "do_sample": bool(gen_cfg.get("do_sample", False)),
            "temperature": float(gen_cfg.get("temperature", 0.0)),
            "top_p": float(gen_cfg.get("top_p", 1.0)),
        }
        if not self.generation_kwargs["do_sample"]:
            self.generation_kwargs.pop("temperature", None)
            self.generation_kwargs.pop("top_p", None)

        quantization_config = None
        if bool(quant_cfg.get("load_in_4bit", False)):
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=str(quant_cfg.get("bnb_4bit_quant_type", "nf4")),
                bnb_4bit_compute_dtype=resolve_torch_dtype(
                    quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16")
                ),
                bnb_4bit_use_double_quant=bool(
                    quant_cfg.get("bnb_4bit_use_double_quant", True)
                ),
            )

        patch_area = 28 * 28
        min_pixels = int(vision_cfg.get("min_visual_tokens", 256)) * patch_area
        max_pixels = int(vision_cfg.get("max_visual_tokens", 640)) * patch_area
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
            local_files_only=bool(model_cfg.get("local_files_only", False)),
        )

        load_kwargs: dict[str, Any] = {
            "device_map": model_cfg.get("device_map", "auto"),
            "torch_dtype": resolve_torch_dtype(model_cfg.get("dtype", "bfloat16")),
            "trust_remote_code": bool(model_cfg.get("trust_remote_code", True)),
            "local_files_only": bool(model_cfg.get("local_files_only", False)),
        }
        max_memory_per_gpu = model_cfg.get("max_memory_per_gpu_gib")
        if max_memory_per_gpu is not None and torch.cuda.is_available():
            load_kwargs["max_memory"] = {
                device_idx: f"{int(max_memory_per_gpu)}GiB"
                for device_idx in range(torch.cuda.device_count())
            }
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
        if model_cfg.get("attn_implementation"):
            load_kwargs["attn_implementation"] = model_cfg["attn_implementation"]

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            **load_kwargs,
        )
        self.model.eval()

    @property
    def input_device(self) -> torch.device:
        """Return the device that owns the input embedding layer."""
        return next(self.model.parameters()).device

    def _build_messages(
        self,
        context: str,
        question: str,
        choices: list[str],
        image_path: Path,
    ) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path.resolve().as_uri()},
                    {
                        "type": "text",
                        "text": build_qwen_user_prompt(context, question, choices),
                    },
                ],
            },
        ]

    def _generate(self, messages: list[dict[str, Any]]) -> str:
        """Generate one short answer from a complete conversation."""
        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.input_device)
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            **self.generation_kwargs,
        )
        trimmed_ids = generated_ids[:, inputs.input_ids.shape[-1] :]
        return self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    @torch.inference_mode()
    def predict(
        self,
        context: str,
        question: str,
        choices: list[str],
        image_path: Path,
    ) -> tuple[int, str]:
        messages = self._build_messages(context, question, choices, image_path)
        valid_labels = ", ".join(
            chr(ord("A") + idx) for idx in range(len(choices))
        )
        attempts: list[str] = []

        for attempt in range(self.invalid_label_retries + 1):
            raw_text = self._generate(messages)
            attempts.append(raw_text)
            label = parse_letter_label(raw_text, len(choices))
            if label is not None:
                return label, raw_text

            if attempt < self.invalid_label_retries:
                print(
                    f"Invalid Qwen label {raw_text!r}; requesting a model-generated "
                    f"correction using valid labels [{valid_labels}]"
                )
                messages.extend(
                    [
                        {"role": "assistant", "content": raw_text},
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output is invalid. The valid uppercase "
                                f"option letters are {valid_labels}. Re-evaluate the "
                                "original image, context, and question. Return exactly "
                                "one valid uppercase letter and no explanation."
                            ),
                        },
                    ]
                )

        raise ValueError(
            "Qwen generated no valid option label after retries: "
            + " -> ".join(repr(value) for value in attempts)
        )
