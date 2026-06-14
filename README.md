# 2026 AI Bias Challenge Workspace

This workspace is organized for a multimodal image-text QA competition where the
main target behavior is evidence-based answering and calibrated uncertainty.

## Workflow

1. Build an internal validation set in `data/validation/`.
2. Run inference-only baselines with Gemma 4 12B.
3. Track ambiguous and disambiguated accuracy separately.
4. Add LoRA SFT only after the prompting baseline is stable.
5. Verify final inference on a single RTX A6000 48GB target profile.

## Directory Layout

```text
configs/                 Model, inference, and training configs
data/
  raw/                   Original competition files, never edited
  external/              Public/self-collected/synthetic data with licenses
  validation/            Internal validation set and labels
  processed/             Derived local artifacts
models/                  Local model paths, LoRA adapters, checkpoints
reports/                 Experiment notes and second-round materials
scripts/                 CLI entrypoints
src/aibias/              Shared package code
submissions/             Generated CSV submissions
work/                    Scratch files and temporary experiments
outputs/                 User-facing deliverables
```

## Guardrails

- Do not derive training data from test-set wording, option patterns, or item
  structure.
- Final inference must run offline without API calls.
- Final answer generation must come from the model, not a rule-only mapper.
- Keep train and inference code separated for second-round review.

