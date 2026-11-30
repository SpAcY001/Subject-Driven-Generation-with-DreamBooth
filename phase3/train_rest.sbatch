#!/usr/bin/env bash
# Dog LoRA is already trained. This trains the other seven, then makes all 800 images.
# From the repo root: sbatch phase3/train_rest.sbatch
#SBATCH --job-name=lora-rest
#SBATCH --account=coe
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cs001,cs002
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
export CUDA_HOME=/opt/ohpc/pub/apps/nvidia/nvhpc/24.11/Linux_x86_64/24.11/cuda/12.6
export PATH="${CUDA_HOME}/bin:${PATH}"

python - <<'PY'
import os
import torch
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
assert torch.cuda.is_available(), "CUDA is not available"
print("gpu", torch.cuda.get_device_name(0))
torch.zeros(1, device="cuda")
PY

for subject in dog dog2 cat cat2 backpack clock teapot colorful_sneaker; do
  echo "===== ${subject} ====="
  if [[ ! -f "phase3/outputs/${subject}/pytorch_lora_weights.safetensors" ]]; then
    SUBJECT="${subject}" bash phase3/train.sh
  else
    echo "weights already there, skip training"
  fi
  python -u scripts/generate.py --phase3 --subject "${subject}"
done
