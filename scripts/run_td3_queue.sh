#!/bin/bash
# Train TD3 (all three heads, 3 seeds) on the given scenarios, 6 runs at a time.
# Example: bash scripts/run_td3_queue.sh stable fluctuating more_devices server_failure
# One head, 3 runs at a time: HEADS=dirichlet JOBS=3 bash scripts/run_td3_queue.sh stable
# Higher cap on the delay penalty (saved apart from the main runs):
#   HEADS=softmax OUT=results/train_cap10 EXTRA="--delay-cap 10" bash scripts/run_td3_queue.sh stable
cd "$(dirname "$0")/.."
export OUT="${OUT:-results/train}" EXTRA="${EXTRA:-}"
mkdir -p "$OUT/logs"
for sc in "$@"; do
  for head in ${HEADS:-softmax normalize dirichlet}; do
    for seed in 0 1 2; do
      echo "$sc $head $seed"
    done
  done
done | xargs -P "${JOBS:-6}" -L 1 bash -c \
  '.venv/bin/python scripts/train.py --config configs/$0.yaml --head $1 --seed $2 --steps 150000 --threads 1 --out $OUT $EXTRA > $OUT/logs/$0_$1_seed$2.log 2>&1'
