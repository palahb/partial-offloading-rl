#!/bin/bash
# Train TD3 (both heads, 3 seeds) on the given scenarios, 6 runs at a time.
# Example: bash scripts/run_td3_queue.sh fluctuating more_devices server_failure
# Other heads: HEADS=dirichlet JOBS=3 bash scripts/run_td3_queue.sh stable
cd "$(dirname "$0")/.."
mkdir -p results/train/logs
for sc in "$@"; do
  for head in ${HEADS:-softmax normalize}; do
    for seed in 0 1 2; do
      echo "$sc $head $seed"
    done
  done
done | xargs -P "${JOBS:-6}" -L 1 bash -c \
  '.venv/bin/python scripts/train.py --config configs/$0.yaml --head $1 --seed $2 --steps 150000 --threads 1 > results/train/logs/$0_$1_seed$2.log 2>&1'
