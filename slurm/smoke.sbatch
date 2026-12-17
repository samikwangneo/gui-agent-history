#!/usr/bin/env bash
#SBATCH --job-name=gah-smoke
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Smoke test (~10-20 min): GPU check, model tests, then 15 real steps x all configs.
#   mkdir -p logs && sbatch slurm/smoke.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source setup/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('cuda available:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

python -m pytest tests/test_logic.py tests/test_model.py -q -s

rm -rf results/smoke
python -m gah.run --run-name smoke --max-steps 15 --min-step 2
python -m gah.analyze --run results/smoke --n-boot 200
python -m gah.viz --preds results/smoke --config full --n 8 --out results/smoke/viz
echo "SMOKE TEST OK"
