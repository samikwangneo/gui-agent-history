#!/usr/bin/env bash
# Download the model (~7.5 GB) and prepare the Mind2Web subset (~1.5 GB download, ~0.1 GB kept).
# Run on the Nexus login node (needs internet; processing takes well under a minute).
#   bash setup/download.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

avail_gb() {  # free space in GB on the filesystem holding the project (quota-aware if possible)
  df -BG --output=avail "$GAH_ROOT" | tail -1 | tr -dc '0-9'
}
echo "== free space reported by df: $(avail_gb) GB (your quota may be lower; check: quota -s) =="

if [ ! -f models/Qwen2.5-VL-3B-Instruct/model-00002-of-00002.safetensors ]; then
  echo "== downloading Qwen/Qwen2.5-VL-3B-Instruct =="
  hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen2.5-VL-3B-Instruct
else
  echo "== model already downloaded =="
fi
rm -rf models/Qwen2.5-VL-3B-Instruct/.cache   # download metadata only

echo "== downloading + processing Multimodal-Mind2Web (one split at a time to keep disk low) =="
for split in test_task test_website test_domain; do
  if [ -f "data/mind2web/$split/steps.jsonl" ]; then
    echo "   $split already prepared"; continue
  fi
  python -m gah.prep_mind2web --download --process --splits "$split"
done
rm -rf data/raw/.cache
cat data/mind2web/manifest.json

echo "== render 6 sample frames with gold boxes to results/viz (open a couple to sanity check) =="
python -m gah.viz --n 6

echo "== disk =="; quota -s 2>/dev/null || true; du -sh models data .venv .cache 2>/dev/null || true
echo "Done. Next: sbatch slurm/smoke.sbatch"
