#!/usr/bin/env bash
# Submit the overnight runs: the 4-shard grid, then the latency job.
# Class accounts may use at most 4 GPUs at once, so the latency job waits in the queue
# (reason "QOSMaxGpuPerUserLimit") until a grid shard finishes. That is expected.
#   bash slurm/submit_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
GRID=$(sbatch --parsable slurm/grid.sbatch)
echo "grid array job: $GRID"
LAT=$(sbatch --parsable slurm/latency.sbatch)
echo "latency job:    $LAT"
echo "watch with:     bash slurm/status.sh"
