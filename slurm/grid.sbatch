#!/usr/bin/env bash
#SBATCH --job-name=gah-grid
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# Main experiment: all configs on all prepared steps, split into 4 shards (one GPU each).
# Resumable: if a job dies or times out, just submit it again; finished predictions are skipped.
#   sbatch slurm/grid.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source setup/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NSHARDS=${NSHARDS:-4}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m gah.run --run-name "${RUN_NAME:-main}" --shard "${SLURM_ARRAY_TASK_ID}" --num-shards "$NSHARDS"
