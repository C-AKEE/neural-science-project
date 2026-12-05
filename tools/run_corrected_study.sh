#!/usr/bin/env bash
# From the project root with original CIFAR batches installed; share no output with legacy runs.
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
OUT=results_corrected_20261126
mkdir -p "$OUT/paired"
exec 9>"$OUT/paired/study.lock"
flock -n 9 || { echo 'study already running'; exit 1; }
python -u tools/paired_training.py train
if [[ ! -e "$OUT/paired/final.json" ]]; then python -u tools/paired_training.py final; fi
python -u tools/paired_noise.py "$OUT/paired"
if [[ ! -e "$OUT/cov_corrected/summary.json" ]]; then
    python -u tools/covariance_intervention.py --paired "$OUT/paired" --out "$OUT/cov_corrected"
fi
