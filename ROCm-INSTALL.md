# ROCm Installation Notes

This project targets **ROCm 6.0+** on AMD Instinct accelerators (MI210, MI250, MI300A/X). The following instructions document the environment used during development.

## 1. Driver & ROCm Stack

```bash
# Ubuntu 22.04 LTS
sudo apt update
wget https://repo.radeon.com/amdgpu-install/6.0.2/ubuntu/jammy/amdgpu-install_6.0.60002-1_all.deb
sudo apt install ./amdgpu-install_6.0.60002-1_all.deb
sudo amdgpu-install --usecase=rocm,hiplibsdk --no-dkms
```

Verify:

```bash
rocminfo | grep "Agent\|Marketing Name"
rocm-smi
```

## 2. PyTorch (ROCm build)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.0
python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"
```

> On ROCm, `torch.cuda.*` APIs remain the user-facing entry points (HIP backend translates internally).

## 3. Flash Attention (ROCm fork)

```bash
git clone https://github.com/ROCm/flash-attention.git
cd flash-attention
GPU_ARCHS="gfx90a;gfx942" python setup.py install
```

`gfx90a` = MI210/MI250, `gfx942` = MI300.

## 4. bitsandbytes-rocm (for QLoRA)

```bash
pip install bitsandbytes  # mainline now ships ROCm support
# or fallback:
# git clone https://github.com/ROCm/bitsandbytes
```

## 5. Sanity Test

```bash
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
m = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3-8B",
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
)
print("Model on:", next(m.parameters()).device)
print("Free VRAM (GiB):", torch.cuda.mem_get_info()[0] / 1024**3)
PY
```

## Known Issues

- `bitsandbytes` 4-bit Linear sometimes mis-detects HIP arch — set `BNB_CUDA_VERSION=120` as a workaround on older ROCm.
- Flash-attention v2 ROCm port lags v2 CUDA by ~1 minor version; benchmark before relying on it for production.
- `torch.compile` works on ROCm 6.0+ but may fall back to eager for certain SDPA fused kernels.
