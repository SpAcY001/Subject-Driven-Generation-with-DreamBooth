#!/usr/bin/env bash
# Train one subject with DreamBooth-LoRA. Prior preservation on.
#   SUBJECT=dog bash phase3/train.sh
# phase3/train_dreambooth_lora.py is the Diffusers v0.39.0 example, unchanged.

set -euo pipefail

if [[ -z "${SUBJECT:-}" ]]; then
  echo "Set SUBJECT to one of: dog dog2 cat cat2 backpack clock teapot colorful_sneaker" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# GPU nodes have no internet. DeepSpeed, which accelerate imports, wants nvcc.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
export CUDA_HOME=/opt/ohpc/pub/apps/nvidia/nvhpc/24.11/Linux_x86_64/24.11/cuda/12.6
export PATH="${CUDA_HOME}/bin:${PATH}"

CLASS_NAME="$(python3 - <<PY
import sys
sys.path.insert(0, "${ROOT}")
from configs.subjects import subject_by_name
print(subject_by_name("${SUBJECT}")["class_name"])
PY
)"

MODEL_PATH="$(python3 - <<PY
import sys
sys.path.insert(0, "${ROOT}")
from huggingface_hub import snapshot_download
from configs.subjects import MODEL_ID
print(snapshot_download(MODEL_ID, local_files_only=True))
PY
)"

# The trainer opens every file in the class folder. metadata.json is not a photo.
CLASS_DIR="phase2/class_images/${CLASS_NAME}"
PNG_DIR="phase2/class_png/${CLASS_NAME}"
COUNT="$(find "${CLASS_DIR}" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l)"
if [[ "${COUNT}" -lt 200 ]]; then
  echo "${CLASS_DIR} has ${COUNT} class images, need 200." >&2
  exit 1
fi
mkdir -p "${PNG_DIR}"
ln -sf "${ROOT}/${CLASS_DIR}"/*.png "${PNG_DIR}/"

mkdir -p "phase3/outputs/${SUBJECT}"

# LoRA rank 4, lr 1e-4. That is the usual LoRA rate. 5e-6 is for the full UNet.
# 800 steps. Phase 2 uses 400. Prior loss 1.0 and 200 class images are the same as Phase 2.
python3 -m accelerate.commands.launch --num_processes=1 --mixed_precision=no phase3/train_dreambooth_lora.py \
  --pretrained_model_name_or_path="${MODEL_PATH}" \
  --instance_data_dir="data/references_512/${SUBJECT}" \
  --class_data_dir="${PNG_DIR}" \
  --output_dir="phase3/outputs/${SUBJECT}" \
  --with_prior_preservation \
  --prior_loss_weight=1.0 \
  --instance_prompt="a photo of zwx ${CLASS_NAME}" \
  --class_prompt="a photo of a ${CLASS_NAME}" \
  --resolution=512 \
  --center_crop \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --num_class_images=200 \
  --max_train_steps=800 \
  --checkpointing_steps=100000 \
  --rank=4 \
  --seed=0
