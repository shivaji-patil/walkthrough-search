#!/usr/bin/env bash
# Reproduce one run:  ./run.sh v1 fixed   |   ./run.sh v2 adaptive
# SfM + evaluation per sequence, then results/<run>/REPORT.md.
set -euo pipefail
RUN=${1:-v2}; MODE=${2:-adaptive}
cd "$(dirname "$0")/src"
PY=../.venv/bin/python
mkdir -p "../results/$RUN"
for seq in ../data/rgbd_dataset_*; do
  name=$(basename "$seq"); name=${name#rgbd_dataset_}
  echo "== $RUN $name"
  $PY sfm.py "$seq" --out "../results/$RUN" --keyframes "$MODE" > "../results/$RUN/log_$name.txt" 2>&1
  $PY evaluate.py "../results/$RUN/$name"
done
WS_RUN=$RUN $PY report.py > /dev/null
echo "report: results/$RUN/REPORT.md"
