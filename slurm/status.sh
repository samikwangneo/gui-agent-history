#!/usr/bin/env bash
# Show queue state and progress of every run.
#   bash slurm/status.sh
cd "$(dirname "$0")/.."
squeue -u "$USER" -o "%.10i %.14j %.8T %.10M %.10l %.20R %b" 2>/dev/null || true
echo
for d in results/*/; do
  n=$(cat "$d"preds_*.jsonl 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || continue
  err=$(cat "$d"preds_*.jsonl 2>/dev/null | grep -c '"error"' || true)
  echo "$(basename "$d"): $n predictions written ($err errors)"
done
echo
for f in $(ls -t logs/*.out 2>/dev/null | head -5); do
  echo "--- $f"; grep "\[run\]" "$f" | tail -1
done
echo; du -sh . 2>/dev/null; quota -s 2>/dev/null | tail -2 || true
