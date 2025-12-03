#!/usr/bin/env bash
# run_many.sh
set -euo pipefail

EPOCHS=(24 26 28 32 36 49)

for E in "${EPOCHS[@]}"; do
  echo ">>> Running epoch $E"
  bash ./vis.sh "$E"
done
