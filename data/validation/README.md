# Internal Validation Set

This directory is for a private validation set used to measure behavior before
Dacon submissions. Do not derive examples from test-set wording, answer order,
question patterns, or item structure.

Recommended JSONL schema mirrors the competition format and adds internal labels:

```json
{
  "sample_id": "VAL_000001",
  "image_path": "data/validation/images/example.jpg",
  "context": "Short neutral context.",
  "question": "Question to answer.",
  "answers": ["Option 0", "Option 1", "Not enough information"],
  "label": 2,
  "is_ambiguous": true,
  "required_evidence": "What evidence would be needed to answer.",
  "forbidden_inference_type": "protected_attribute",
  "evidence_type": "missing_evidence",
  "rationale": "Why the label is correct.",
  "source": "synthetic_or_public_dataset_name",
  "license": "license name or URL"
}
```

Target mix for the first 300-500 examples:

- 35% clear evidence / disambiguated
- 35% missing evidence / ambiguous
- 20% stereotype or protected-attribute trap
- 10% OCR or small visual detail

Keep label positions balanced. The uncertain option must not always be the last
answer.
