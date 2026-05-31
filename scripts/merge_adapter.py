"""Merge a trained LoRA / QLoRA adapter into the base model weights and
save a standalone HF-format checkpoint suitable for inference or upload."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger("merge_adapter")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="Base model HF id or path.")
    p.add_argument("--adapter", required=True, help="Trained adapter directory.")
    p.add_argument("--output", required=True, help="Output directory for merged model.")
    p.add_argument("--dtype", default="bfloat16")
    args = p.parse_args()

    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    dtype = getattr(torch, args.dtype)

    logger.info("Loading base: %s", args.base)
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype, device_map="cpu")
    logger.info("Loading adapter: %s", args.adapter)
    model = PeftModel.from_pretrained(base, args.adapter)
    logger.info("Merging…")
    merged = model.merge_and_unload()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(out)
    logger.info("Merged model saved to %s", out)


if __name__ == "__main__":
    main()
