# Datasets

Source corpora used in this project. All scripts in `scripts/data_prep.py`
download from HuggingFace Hub on demand — nothing is committed here directly
to keep the repo small.

| Key | HF Repo | Purpose |
|---|---|---|
| `cabe-id` | `indonlp/cabe-id-instructions` | Natively-authored Indonesian instructions |
| `alpaca-id` | `indonlp/alpaca-id-cleaned` | Translated Alpaca (filtered) |
| `wikipedia-id` | `wikimedia/wikipedia` (`20231101.id`) | Continued-pretraining text |
| `indo_mmlu` (eval) | `indolem/IndoMMLU` | Multi-domain MC eval |
| `belebele_id` (eval) | `facebook/belebele` (`ind_Latn`) | Reading comprehension |

## Preprocessing pipeline

```
raw HF stream  →  field normalization  →  length filter  →  hash dedup  →  jsonl
```

See `scripts/data_prep.py` for the implementation.
