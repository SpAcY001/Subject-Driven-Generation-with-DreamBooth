#!/usr/bin/env bash
# One subject.   SUBJECT=dog sbatch phase3/train.sbatch
#SBATCH --job-name=db-lora
#SBATCH --account=coe
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
# cs002 GPU 0 and cs001 GPUs 1-3 refuse CUDA work.
#SBATCH --exclude=cs001,cs002
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

if [[ -z "${SUBJECT:-}" ]]; then
  echo "Pass SUBJECT when you submit, for example SUBJECT=dog sbatch phase3/train.sbatch" >&2
  exit 1
fi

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

echo "training ${SUBJECT}"
bash phase3/train.sh
