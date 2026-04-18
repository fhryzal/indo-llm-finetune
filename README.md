# indo-llm-finetune

Parameter-efficient fine-tuning of open-source Large Language Models for **Bahasa Indonesia** understanding tasks (instruction-following, question answering, summarization) optimized for **AMD Instinct GPUs** via ROCm.

> **Status:** Research preview · LoRA / QLoRA pipelines targeting Llama-3-8B and Mistral-7B base models with Indonesian-language instruction datasets.

---

## Motivation

Indonesian is the 10th most-spoken language in the world (~270M speakers), yet open-source LLMs remain heavily English-centric. Public benchmarks (IndoNLG, IndoMMLU) show a consistent 15–25 point gap between English and Indonesian performance on equivalent base models. This project investigates **parameter-efficient adaptation** as a cost-effective path to closing that gap without full pretraining.

We focus on:

1. **Instruction tuning** with Indonesian-translated and natively-authored instruction datasets.
2. **Mixed-language curriculum** to retain English capability while improving Indonesian fluency.
3. **Efficient ROCm-based training** leveraging AMD Instinct accelerators (MI210 / MI250 / MI300) for cost-efficient iteration.

---

## Why AMD ROCm

This project is specifically targeted at the AMD ROCm software stack for the following reasons:

- **HIP-portable kernels**: `bitsandbytes-rocm`, `flash-attention` ROCm port, and `xformers` ROCm builds now provide near-parity with CUDA for transformer training workloads.
- **Memory bandwidth**: MI250 / MI300 HBM bandwidth is well-suited to attention-heavy fine-tuning workloads where activation memory dominates.
- **Open ecosystem alignment**: ROCm's open-source philosophy matches the project's commitment to releasing all training scripts, adapter weights, and evaluation artifacts publicly.
- **Cost-efficiency**: Per-GPU-hour economics on AMD-backed clouds make multi-seed ablation studies practical for independent researchers.

We benchmark identical training configs on ROCm vs CUDA where possible and publish throughput comparisons.

---

## Pipeline Overview

```
data/             # raw + processed Indonesian instruction corpora
  raw/            # source datasets (cabe-id, indo-puisi, alpaca-id, etc.)
  processed/      # tokenized + filtered jsonl
scripts/
  data_prep.py    # corpus cleaning, dedup, length filtering
  train_lora.py   # LoRA / QLoRA training entrypoint
  eval_indo.py    # IndoMMLU + custom Indonesian QA eval
  merge_adapter.py
configs/
  llama3_8b_lora.yaml
  mistral7b_qlora.yaml
notebooks/
  01_corpus_eda.ipynb
  02_eval_analysis.ipynb
requirements.txt
ROCm-INSTALL.md
```

---

## Quickstart (ROCm)

### 1. Environment

```bash
# Tested on ROCm 6.0+ with PyTorch 2.3+
pip install -r requirements.txt
# For ROCm-specific wheels:
pip install torch --index-url https://download.pytorch.org/whl/rocm6.0
pip install bitsandbytes  # use bitsandbytes-rocm fork if needed
```

See [ROCm-INSTALL.md](ROCm-INSTALL.md) for full ROCm stack setup.

### 2. Data Preparation

```bash
python scripts/data_prep.py \
    --sources cabe-id alpaca-id wikipedia-id \
    --output data/processed/train.jsonl \
    --min-length 32 --max-length 2048 \
    --dedup
```

### 3. Train (LoRA on Llama-3-8B)

```bash
python scripts/train_lora.py \
    --config configs/llama3_8b_lora.yaml \
    --output-dir checkpoints/llama3-8b-indo-lora
```

### 4. Evaluate

```bash
python scripts/eval_indo.py \
    --adapter checkpoints/llama3-8b-indo-lora \
    --tasks indo_mmlu indo_qa belebele-id
```

---

## Datasets

| Dataset | Source | Size | License |
|---|---|---|---|
| Cabe-ID Instructions | Community | ~52k | CC-BY-SA |
| Alpaca-ID | Translated | ~52k | CC-BY-NC |
| IndoMMLU (eval) | IndoNLP | ~14k | MIT |
| Wikipedia-ID (continued pretrain) | Wikimedia | ~600MB | CC-BY-SA |

All preprocessing scripts are reproducible from `scripts/data_prep.py`.

---

## Roadmap

- [x] Baseline LoRA on Llama-3-8B, single-GPU
- [x] QLoRA recipe for Mistral-7B
- [ ] Multi-GPU training via `accelerate` + ROCm
- [ ] Indonesian DPO with preference pairs
- [ ] Quantization-aware adapter merging
- [ ] Release v0.1 adapter weights on HuggingFace Hub

---

## Citation

If you use this work, please cite:

```bibtex
@misc{rizal2025indollm,
  title  = {indo-llm-finetune: Parameter-Efficient Indonesian LLM Adaptation on AMD ROCm},
  author = {Rizal, Fah},
  year   = {2025},
  url    = {https://github.com/fhryzal/indo-llm-finetune}
}
```

---

## License

Code: MIT. Model adapters: subject to base-model license (Llama 3 Community License, Apache-2.0 for Mistral).

---

## Acknowledgments

Thanks to the IndoNLP community, HuggingFace, and the ROCm open-source contributors. This project is an independent research effort.
