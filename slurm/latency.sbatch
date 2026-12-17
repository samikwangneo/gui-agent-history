#!/usr/bin/env bash
#SBATCH --job-name=gah-latency
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Clean latency / peak-memory measurement: one fixed GPU type, batch size 1, no result
# sharing between configs, warm-up first, 30 steps per split that have a full history window.
#   sbatch slurm/latency.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source setup/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m gah.run --run-name latency --latency --latency-steps 30
