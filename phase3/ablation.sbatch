#!/usr/bin/env bash
# LoRA with prior preservation off. Dog and backpack only.
# Weights go in phase3/ablation/, images in phase3/ablation_samples/.
#SBATCH --job-name=lora-ablate
#SBATCH --account=coe
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cs001,cs002
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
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
import torch
assert torch.cuda.is_available(), "CUDA is not available"
print("gpu", torch.cuda.get_device_name(0))
torch.zeros(1, device="cuda")
PY

ROOT="$(pwd)"
MODEL_PATH="$(python3 - <<PY
import sys
sys.path.insert(0, "${ROOT}")
from huggingface_hub import snapshot_download
from configs.subjects import MODEL_ID
print(snapshot_download(MODEL_ID, local_files_only=True))
PY
)"

for subject in dog backpack; do
  echo "===== ${subject} ====="
  class_name="$(python3 - <<PY
import sys
sys.path.insert(0, "${ROOT}")
from configs.subjects import subject_by_name
print(subject_by_name("${subject}")["class_name"])
PY
)"
  out="phase3/ablation/${subject}"
  if [[ ! -f "${out}/pytorch_lora_weights.safetensors" ]]; then
    mkdir -p "${out}"
    python3 -m accelerate.commands.launch --num_processes=1 --mixed_precision=no phase3/train_dreambooth_lora.py \
      --pretrained_model_name_or_path="${MODEL_PATH}" \
      --instance_data_dir="data/references_512/${subject}" \
      --output_dir="${out}" \
      --instance_prompt="a photo of zwx ${class_name}" \
      --resolution=512 \
      --center_crop \
      --train_batch_size=1 \
      --gradient_accumulation_steps=1 \
      --learning_rate=1e-4 \
      --lr_scheduler="constant" \
      --lr_warmup_steps=0 \
      --max_train_steps=800 \
      --checkpointing_steps=100000 \
      --rank=4 \
      --seed=0
  else
    echo "weights already there, skip training"
  fi
  python -u scripts/generate.py --phase3 --subject "${subject}" \
    --lora-root phase3/ablation \
    --samples-root phase3/ablation_samples
done

python -u scripts/score_phase3.py \
  --samples-dir phase3/ablation_samples \
  --out phase3/ablation_metrics.json \
  --subject dog \
  --subject backpack \
  --method dreambooth-lora-no-prior \
  --phase 3
