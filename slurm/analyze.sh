#!/usr/bin/env bash
# Run the analysis on a compute node (CPU only, ~2 min).
#   bash slurm/analyze.sh
cd "$(dirname "$0")/.."
srun --partition=class --account=class --qos=default --cpus-per-task=2 --mem=8G --time=00:30:00 \
  bash -c "source setup/env.sh && \
    python -m gah.analyze --run results/main --latency results/latency && \
    python -m gah.viz --preds results/main --config full --errors-only --n 40 --out results/main/analysis/errors_viz"
