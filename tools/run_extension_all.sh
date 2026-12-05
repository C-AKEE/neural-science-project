#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Extension runs (D1-D7), in the order that makes every later step find its
# input.  Each step writes into its own folder; results_final/ is never touched.
#
#   bash tools/run_extension_all.sh cuda      # normal use (GPU box)
#   SEED=1 bash tools/run_extension_all.sh cuda
#   SKIP_DECODING=1 SKIP_D7D=1 bash tools/run_extension_all.sh cuda
#
# A failing step does NOT stop the rest: an OOM in one stage should not throw
# away a night of training.  The summary at the end says what needs a re-run.
#
# Wall clock on one RTX 2080 Ti, seed 0:
#   [1] information   ~ 12 min   (1-2 min of that is the D2e titration)
#   [2] decoding      ~ 15-25 min
#   [3] D6 epochs     ~ 4 min
#   [4] D7d train     ~ 1.0-1.5 h
#   [5] D7d readout   ~ 5 min
#   [6] figures       ~ 10 s
# ---------------------------------------------------------------------------
set -uo pipefail

DEV=${1:-cuda}
SEED=${SEED:-0}
PY=${PY:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

echo "== repo   : $ROOT"
echo "== device : $DEV   seed: $SEED"
echo "== build  : $($PY run_pipeline.py --help | grep -o 'build 2026[0-9a-z.-]*' | head -1)"
$PY run_pipeline.py --help | grep -q -- '--info-titrate' || {
    echo "!! this copy has no --info-titrate: it is older than the docs."; exit 1; }

if [ ! -f "results_final/ckpt/seed0/last.pt" ]; then
    echo "!! results_final/ckpt/seed0/last.pt not found."
    echo "   The extension reads that checkpoint; copy the trained weights here first,"
    echo "   or point every command below at another folder with --info-source."
    exit 1
fi

NAMES=(); STATE=()
run_step() {                       # run_step <label> <cmd...>
    local label="$1"; shift
    echo
    echo "=== $label  $(date +%H:%M:%S)"
    local st=0
    if "$@"; then st=0; else st=$?; fi
    NAMES+=("$label")
    if [ "$st" -eq 0 ]; then
        STATE+=("ok")
    elif [ "$st" -eq 137 ] || [ "$st" -eq 9 ]; then
        STATE+=("KILLED (out of memory? see the step's flag hints)")
        echo "!! $label was killed (exit $st) -- almost always RAM.  Continuing."
    else
        STATE+=("FAILED (exit $st)")
        echo "!! $label failed (exit $st).  Continuing with the next step."
    fi
}

# ---------------------------------------------------------------------------
run_step "[1/6] information: D1 D2 D3 D4 D5 D7a D7b D7c + D2e titration" \
    $PY run_pipeline.py information --device "$DEV" --seeds "$SEED" \
    --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3 \
    --out results_ext

# ---------------------------------------------------------------------------
if [ "${SKIP_DECODING:-0}" != "1" ]; then
    # 300 trials (the paper's Fig.5 protocol) needs ~12 GB of float32 feature
    # arrays and is what gets OOM-killed on a shared box.  100 trials is enough
    # for D2a/D2c/D2d; the paper's own Fig.5 numbers already live in
    # results_final/.  Raise --svm-trials only if the machine has the RAM.
    run_step "[2/6] decoding: D2a confusion-matrix MI, D2c 2AFC d', D2d cross-eval" \
        $PY run_pipeline.py decoding --device "$DEV" --seeds "$SEED" --out results_ext \
        --dropout-mode classic --svm-trials 100 --svm-train-images 8000 \
        --svm-test-images 8000 --svm-max-rows 1000000 --cross-eval \
        --fig6-images 300 --fig6-trials 1 2 5 10 20 50 100
fi

# ---------------------------------------------------------------------------
run_step "[3/6] D6: bounded information along training" \
    $PY run_pipeline.py information --device "$DEV" --seeds "$SEED" \
    --info-epochs 1 2 5 10 20 100 --info-no-decoder --out results_ext_d6

run_step "[3b/6] figures for D6" \
    $PY run_pipeline.py figures --out results_ext_d6 --seeds "$SEED"

# ---------------------------------------------------------------------------
if [ "${SKIP_D7D:-0}" != "1" ]; then
    # v3: offdiag + RMS-normalised statistic.  The old lambda=0.5/target command
    # silently produced a zero penalty (absolute epsilon on a 1e-13 denominator),
    # which is why those earlier runs trained with no regularisation at all.
    run_step "[4/6] D7d v3: offdiag decorrelation, L6 (100 epochs)" \
        $PY run_pipeline.py train --device "$DEV" --seeds "$SEED" --batch-size 32 \
        --dropout-mode classic --decorr-lambda 200 --decorr-mode offdiag \
        --decorr-layer L6 --out results_ext/decorr_v3

    run_step "[5/6] D7d v3 readout: same readouts on the de-correlated net" \
        $PY run_pipeline.py information --device "$DEV" --seeds "$SEED" \
        --info-source results_ext/decorr_v3 --out results_ext_d7d_v3 \
        --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3
fi

# ---------------------------------------------------------------------------
run_step "[6/6] figures: re-render every panel from the CSVs" \
    $PY run_pipeline.py figures --out results_ext --seeds "$SEED"

# ---------------------------------------------------------------------------
echo
echo "================ summary ================"
FAIL=0
for i in "${!NAMES[@]}"; do
    printf '%-72s %s\n' "${NAMES[$i]}" "${STATE[$i]}"
    case "${STATE[$i]}" in ok) ;; *) FAIL=1 ;; esac
done
echo "========================================="
echo "pack for analysis:"
echo "  zip -r results_ext_all.zip results_ext results_ext_d6 results_ext_d7d"
exit "$FAIL"
