"""LoRA / QLoRA fine-tuning entrypoint.

Reads a YAML config (see configs/) and trains a parameter-efficient adapter
over the specified base model. Designed for ROCm-equipped AMD Instinct GPUs
but transparently works on CUDA.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

logger = logging.getLogger("train_lora")


# ----- Prompt templates ------------------------------------------------------

PROMPT_TEMPLATES = {
    "alpaca-id": (
        "Berikut adalah instruksi yang menjelaskan tugas. "
        "Tulis respons yang menyelesaikan permintaan dengan tepat.\n\n"
        "### Instruksi:\n{instruction}\n\n"
        "{input_block}"
        "### Respons:\n{output}"
    ),
    "mistral-instruct": (
        "<s>[INST] {instruction}\n{input}\n[/INST] {output}</s>"
    ),
}


def render_example(ex: dict, template: str) -> str:
    if template == "alpaca-id":
        input_block = f"### Input:\n{ex['input']}\n\n" if ex.get("input") else ""
        return PROMPT_TEMPLATES[template].format(
            instruction=ex["instruction"],
            input_block=input_block,
            output=ex["output"],
        )
    return PROMPT_TEMPLATES[template].format(**ex)


# ----- Model loaders ---------------------------------------------------------

def build_model_and_tokenizer(cfg: dict):
    mcfg = cfg["model"]
    qcfg = cfg.get("quantization")
    kwargs = {
        "torch_dtype": getattr(torch, mcfg["torch_dtype"]),
        "trust_remote_code": mcfg.get("trust_remote_code", False),
        "attn_implementation": mcfg.get("attn_implementation"),
    }
    if qcfg:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=qcfg.get("load_in_4bit", False),
            bnb_4bit_quant_type=qcfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=getattr(torch, qcfg.get("bnb_4bit_compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=qcfg.get("bnb_4bit_use_double_quant", True),
        )
    model = AutoModelForCausalLM.from_pretrained(mcfg["name_or_path"], **{k: v for k, v in kwargs.items() if v is not None})
    tokenizer = AutoTokenizer.from_pretrained(mcfg["name_or_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if qcfg:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model, tokenizer


def attach_lora(model, lcfg: dict):
    peft_cfg = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["alpha"],
        lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"],
        bias=lcfg.get("bias", "none"),
        task_type=lcfg.get("task_type", "CAUSAL_LM"),
    )
    return get_peft_model(model, peft_cfg)


# ----- Data ------------------------------------------------------------------

def build_dataset(cfg: dict, tokenizer):
    dcfg = cfg["data"]
    raw = load_dataset("json", data_files={"train": dcfg["train_file"]})
    if Path(dcfg.get("eval_file", "")).exists():
        raw["eval"] = load_dataset("json", data_files={"eval": dcfg["eval_file"]})["eval"]
    template = dcfg["prompt_template"]
    max_len = dcfg["max_seq_length"]

    def tokenize(ex):
        text = render_example(ex, template)
        out = tokenizer(text, truncation=True, max_length=max_len)
        out["labels"] = out["input_ids"].copy()
        return out

    return raw.map(tokenize, remove_columns=raw["train"].column_names)


# ----- Main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["training"].get("seed", 42))

    model, tokenizer = build_model_and_tokenizer(cfg)
    model = attach_lora(model, cfg["lora"])
    model.print_trainable_parameters()

    datasets = build_dataset(cfg, tokenizer)

    tcfg = cfg["training"].copy()
    if args.output_dir:
        tcfg["output_dir"] = args.output_dir
    training_args = TrainingArguments(**tcfg)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets.get("eval"),
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(tcfg["output_dir"])
    logger.info("Training complete. Adapter saved to %s", tcfg["output_dir"])


if __name__ == "__main__":
    main()
