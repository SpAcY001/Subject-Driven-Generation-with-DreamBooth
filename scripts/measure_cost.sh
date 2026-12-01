#!/usr/bin/env bash
# Time one training run and record its peak GPU memory.
#   SUBJECT=dog bash scripts/measure_cost.sh dreambooth
#   SUBJECT=dog bash scripts/measure_cost.sh lora
# Trains in a temporary copy in cost_runs/, so the models in phase2/outputs and
# phase3/outputs are not touched. Memory comes from nvidia-smi, polled every 0.5 s,
# so nothing else should be using the GPU.

set -euo pipefail

METHOD="${1:-}"
export SUBJECT="${SUBJECT:-dog}"
case "${METHOD}" in
  dreambooth) PHASE=phase2; TRAINER=train_dreambooth.py ;;
  lora) PHASE=phase3; TRAINER=train_dreambooth_lora.py ;;
  *) echo "Use: bash scripts/measure_cost.sh dreambooth|lora" >&2; exit 1 ;;
esac

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT}/extra}"
mkdir -p "${ROOT}/cost_runs" "${OUT_DIR}"
OUT="$(cd "${OUT_DIR}" && pwd)/cost_${METHOD}.json"

COPY="$(mktemp -d "${ROOT}/cost_runs/${METHOD}.XXXXXX")"
LOG="$(mktemp)"
MONITOR=""
cleanup() {
  # Wait for the monitor to stop, so it has no open files when we delete things.
  if [[ -n "${MONITOR}" ]]; then
    kill "${MONITOR}" 2>/dev/null || true
    wait "${MONITOR}" 2>/dev/null || true
  fi
  rm -f "${LOG}"
  rm -rf "${COPY}"
}
trap cleanup EXIT

mkdir -p "${COPY}/phase2" "${COPY}/${PHASE}"
cp -r "${ROOT}/configs" "${COPY}/"
cp "${ROOT}/${PHASE}/train.sh" "${ROOT}/${PHASE}/${TRAINER}" "${COPY}/${PHASE}/"
ln -s "${ROOT}/data" "${COPY}/data"
ln -s "${ROOT}/phase2/class_images" "${COPY}/phase2/class_images"

GPU="${CUDA_VISIBLE_DEVICES:-0}"
GPU="${GPU%%,*}"
nvidia-smi -i "${GPU}" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "${LOG}" &
MONITOR=$!

START="$(date +%s)"
bash "${COPY}/${PHASE}/train.sh"
END="$(date +%s)"

PEAK="$(sort -n "${LOG}" | tail -1)"
NAME="$(nvidia-smi -i "${GPU}" --query-gpu=name --format=csv,noheader)"
echo "{\"wall_seconds\": $((END - START)), \"peak_gpu_mib\": ${PEAK}, \"gpu\": \"${NAME}\"}" | tee "${OUT}"
echo "saved output, in bytes:"
du -sb "${COPY}/${PHASE}/outputs/${SUBJECT}"
