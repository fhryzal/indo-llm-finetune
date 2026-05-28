"""Indonesian evaluation harness wrapper.

Runs a small panel of Indonesian-language evaluations against a trained
adapter (LoRA / QLoRA) merged on top of a base model:

  - IndoMMLU  (knowledge / reasoning, multi-domain)
  - Belebele-id  (reading comprehension, multiple-choice)
  - Indo-QA   (open-ended QA, F1 / EM)

Output: JSON report + console summary.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger("eval_indo")


def load_merged(base: str, adapter: str | None, dtype=torch.bfloat16):
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, device_map="auto")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    tok = AutoTokenizer.from_pretrained(adapter or base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def run_multiple_choice(model, tok, examples, choices_key="choices", answer_key="answer"):
    correct = 0
    total = 0
    for ex in examples:
        prompt = ex["question"] + "\n" + "\n".join(
            f"{chr(65 + i)}. {c}" for i, c in enumerate(ex[choices_key])
        ) + "\nJawaban:"
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=2, do_sample=False, pad_token_id=tok.pad_token_id)
        pred = tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()[:1]
        if pred and pred.upper() == chr(65 + ex[answer_key]):
            correct += 1
        total += 1
    return {"accuracy": correct / max(total, 1), "n": total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--adapter", default=None)
    p.add_argument("--tasks", nargs="+", default=["indo_mmlu", "belebele_id"])
    p.add_argument("--report", default="eval_report.json")
    p.add_argument("--limit", type=int, default=None, help="Limit examples per task (debug).")
    args = p.parse_args()

    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    model, tok = load_merged(args.base, args.adapter)
    model.eval()

    from datasets import load_dataset
    results = {}

    if "indo_mmlu" in args.tasks:
        ds = load_dataset("indolem/IndoMMLU", split="test")
        if args.limit:
            ds = ds.select(range(min(args.limit, len(ds))))
        results["indo_mmlu"] = run_multiple_choice(model, tok, ds)

    if "belebele_id" in args.tasks:
        ds = load_dataset("facebook/belebele", "ind_Latn", split="test")
        if args.limit:
            ds = ds.select(range(min(args.limit, len(ds))))
        normalized = [{
            "question": f"{r['flores_passage']}\n\n{r['question']}",
            "choices": [r[f"mc_answer{i}"] for i in range(1, 5)],
            "answer": int(r["correct_answer_num"]) - 1,
        } for r in ds]
        results["belebele_id"] = run_multiple_choice(model, tok, normalized)

    Path(args.report).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
