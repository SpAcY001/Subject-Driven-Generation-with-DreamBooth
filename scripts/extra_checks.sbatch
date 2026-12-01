#!/usr/bin/env bash
# Extra checks for the report: real-photo reference, the zwx test, and training cost for one dog.
# From the repo root: sbatch scripts/extra_checks.sbatch
# Runs on one H100. Needs the Phase 1 images and the class images. This replaces the files in extra/.
# To write somewhere else: OUT_DIR=/path sbatch scripts/extra_checks.sbatch
#SBATCH --job-name=db-extra
#SBATCH --account=coe
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

# Weights are already on disk. GPU nodes have no internet.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
export OUT_DIR="${OUT_DIR:-extra}"

python -u scripts/score_extra.py --out "${OUT_DIR}/score_checks.json"
SUBJECT=dog bash scripts/measure_cost.sh lora
SUBJECT=dog bash scripts/measure_cost.sh dreambooth
