#!/bin/bash
set -e
cd "$(dirname "$0")/.."

echo "============================================================"
echo "ML SURROGATE: FULL PIPELINE (labeling + CV + figure)"
echo "Estimated time: ~65 min"
echo "Log: ml_full_run.log"
echo "============================================================"

echo ""
echo "=== STEP 1: Label 480 instances (sequential, ~40 min) ==="
python3 scripts/label_instances.py

echo ""
echo "=== STEP 2: Cross-validation, learning curve, figure (~25 min) ==="
python3 scripts/ml_surrogate.py

echo ""
echo "=== DONE ==="
