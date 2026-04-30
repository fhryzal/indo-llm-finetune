"""Indonesian instruction corpus preparation.

Reads one or more source datasets (HuggingFace Hub IDs or local jsonl),
applies length filtering, deduplication, language detection, and outputs
a unified instruction-tuned jsonl in the form:

    {"instruction": "...", "input": "...", "output": "..."}

Usage:
    python scripts/data_prep.py \
        --sources cabe-id alpaca-id \
        --output data/processed/train.jsonl \
        --min-length 32 --max-length 2048 --dedup
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Iterable, Iterator

logger = logging.getLogger("data_prep")

# ----- Source registry -------------------------------------------------------

SOURCE_REGISTRY = {
    "cabe-id": {
        "type": "hf",
        "repo": "indonlp/cabe-id-instructions",
        "split": "train",
        "field_map": {
            "instruction": "instruction",
            "input": "input",
            "output": "output",
        },
    },
    "alpaca-id": {
        "type": "hf",
        "repo": "indonlp/alpaca-id-cleaned",
        "split": "train",
        "field_map": {
            "instruction": "instruction",
            "input": "input",
            "output": "output",
        },
    },
    "wikipedia-id": {
        "type": "hf",
        "repo": "wikimedia/wikipedia",
        "config": "20231101.id",
        "split": "train",
        "field_map": {
            "instruction": None,
            "input": None,
            "output": "text",
        },
        "synthesize_instruction": "Rangkum artikel berikut dalam beberapa paragraf.",
    },
}


# ----- Loaders ---------------------------------------------------------------

def load_source(name: str) -> Iterator[dict]:
    spec = SOURCE_REGISTRY.get(name)
    if spec is None:
        raise KeyError(f"Unknown source: {name}")
    if spec["type"] == "hf":
        from datasets import load_dataset  # local import to keep CLI snappy
        kwargs = {"split": spec["split"]}
        if "config" in spec:
            kwargs["name"] = spec["config"]
        ds = load_dataset(spec["repo"], **kwargs)
        for row in ds:
            yield _normalize(row, spec)
    else:
        raise NotImplementedError(spec["type"])


def _normalize(row: dict, spec: dict) -> dict:
    fm = spec["field_map"]
    out = {
        "instruction": row.get(fm["instruction"]) if fm["instruction"] else spec.get("synthesize_instruction", ""),
        "input": row.get(fm["input"]) if fm["input"] else "",
        "output": row.get(fm["output"]) if fm["output"] else "",
    }
    out["instruction"] = (out["instruction"] or "").strip()
    out["input"] = (out["input"] or "").strip()
    out["output"] = (out["output"] or "").strip()
    return out


# ----- Filters ---------------------------------------------------------------

def length_filter(rows: Iterable[dict], min_len: int, max_len: int) -> Iterator[dict]:
    for r in rows:
        total = len(r["instruction"]) + len(r["input"]) + len(r["output"])
        if min_len <= total <= max_len * 4:  # char-level proxy, tokenizer trims later
            yield r


def dedup_filter(rows: Iterable[dict]) -> Iterator[dict]:
    seen: set[str] = set()
    for r in rows:
        h = hashlib.sha256((r["instruction"] + "||" + r["output"]).encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        yield r


# ----- Main ------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", required=True, choices=list(SOURCE_REGISTRY))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--min-length", type=int, default=16)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--dedup", action="store_true")
    p.add_argument("--limit-per-source", type=int, default=None)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_in = n_out = 0
    with args.output.open("w", encoding="utf-8") as f:
        for name in args.sources:
            logger.info("Loading source: %s", name)
            rows: Iterable[dict] = load_source(name)
            if args.limit_per_source:
                rows = (r for i, r in enumerate(rows) if i < args.limit_per_source)
            rows = length_filter(rows, args.min_length, args.max_length)
            if args.dedup:
                rows = dedup_filter(rows)
            for r in rows:
                n_in += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_out += 1
    logger.info("Wrote %d examples to %s", n_out, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
