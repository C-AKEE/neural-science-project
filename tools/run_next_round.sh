#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Next round: the four follow-ups, strictly serial, one log per stage.
#
#   bash tools/run_next_round.sh cuda
#   SKIP_SEEDS=1 bash tools/run_next_round.sh cuda      # skip the two extra seeds
#   SKIP_SWEEP=1 bash tools/run_next_round.sh cuda      # skip the 2x100-epoch sweep
#   RESUME=1     bash tools/run_next_round.sh cuda      # continue an interrupted train
#
# Order is deliberate: the cheapest / most informative stage runs first, so an
# overnight run that dies at 80% still leaves the answer to "is the early cost
# real" on disk.
#
# Wall clock on one RTX 2080 Ti (rough):
#   [A] D6 x D2e         ~ 20 min   (6 snapshots x 15 titrations)
#   [B] seeds 1,2        ~ 2.0 h    (2 x 100 epochs) + 2 x 20 min readout
#   [C] D7d v2 all-layer ~ 1.5 h    (100 epochs) + 20 min readout
#   [D] dropout sweep    ~ 3.0 h    (3 variants x 100 epochs)
#   ---------------------------------------------------------------------------
set -uo pipefail

DEV=${1:-cuda}
PY=${PY:-python}
SEED0=${SEED0:-0}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p logs

# ---- preflight: interpreter first, then the flags -------------------------
# `--help` failing is almost always the wrong interpreter (no numpy/torch), not
# an old copy; saying "old copy" there sends you chasing the wrong problem.
if ! $PY -c "import numpy, torch" >/dev/null 2>&1; then
    echo "!! $PY cannot import numpy/torch."
    echo "   Point PY at the right interpreter, e.g.  PY=python3 bash $0 $DEV"
    echo "   or activate the env first:  source .venv/bin/activate"
    exit 1
fi

echo "== repo   : $ROOT"
echo "== device : $DEV"
echo "== build  : $($PY run_pipeline.py --help | grep -o 'build 2026[0-9a-z.-]*' | head -1)"

for flag in --info-epoch-titrate --info-titrate --decorr-layer --info-from-npz; do
    $PY run_pipeline.py information --help 2>/dev/null | grep -q -- "$flag" \
        || $PY run_pipeline.py train --help 2>/dev/null | grep -q -- "$flag" \
        || { echo "!! this copy has no $flag: it is older than the docs."; exit 1; }
done
$PY run_pipeline.py train --help 2>/dev/null | grep -q -- "--decorr-layer" \
    || { echo "!! this copy has no --decorr-layer."; exit 1; }

if [ ! -f "results_final/ckpt/seed0/last.pt" ]; then
    echo "!! results_final/ckpt/seed0/last.pt not found."
    echo "   Every stage below reads seed 0 from that folder (or from what B trains)."
    exit 1
fi

NAMES=(); STATE=()
run_step() {                       # run_step <label> <logfile> <cmd...>
    local label="$1" log="$2"; shift 2
    echo
    echo "=== $label   $(date +%H:%M:%S)"
    if [ "${DRY:-0}" = "1" ]; then
        echo "    $*"
        NAMES+=("$label"); STATE+=("dry run")
        return 0
    fi
    local t0=$SECONDS st=0
    "$@" >"$log" 2>&1 || st=$?
    local dt=$((SECONDS - t0))
    NAMES+=("$label")
    if [ "$st" -eq 0 ]; then
        STATE+=("ok  ($((dt / 60))m$((dt % 60))s)")
        echo "    ok   $((dt / 60))m$((dt % 60))s"
    elif [ "$st" -eq 137 ] || [ "$st" -eq 9 ]; then
        STATE+=("KILLED (oom?)")
        echo "    KILLED -- see $log"
    else
        STATE+=("FAILED (exit $st)")
        echo "    FAILED (exit $st) -- see $log"
    fi
}

# ---------------------------------------------------------------------------
# [0] D6b-lite -- mask density only, no training.
#     Runs first on purpose: it is minutes, and if c_eff does not move with p at
#     fixed weights, the 3 x 100-epoch sweep in [D] is aiming at the wrong
#     mechanism and should be redesigned rather than paid for.
# ---------------------------------------------------------------------------
if [ "${SKIP_PSWEEP:-0}" != "1" ]; then
    run_step "[0] mask-density sweep (p=0.5..0.8, no training)" logs/0_psweep.log \
        bash tools/run_psweep.sh "$DEV"
fi

# ---------------------------------------------------------------------------
# [A] D6 x D2e -- does the correlation cost anything at epoch 5?
#     Also refreshes results_ext/ with the corrected estimator.
# ---------------------------------------------------------------------------
if [ "${SKIP_D6:-0}" != "1" ]; then
    run_step "[A] D6 x D2e  (epoch titration)" logs/A_d6_titration.log \
        $PY run_pipeline.py information --device "$DEV" --seeds "$SEED0" \
            --info-source results_final --out results_ext \
            --info-epochs 1 2 5 10 20 100 --info-epoch-titrate 0 1 2 \
            --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3
fi

# ---------------------------------------------------------------------------
# [B] two more seeds: the only thing that can falsify the 0.036 bit effect
# ---------------------------------------------------------------------------
if [ "${SKIP_SEEDS:-0}" != "1" ]; then
    for s in 1 2; do
        if [ "${RESUME:-0}" = "1" ]; then RES="--resume"; else RES=""; fi
        run_step "[B.$s] train seed $s" "logs/B_train_seed$s.log" \
            $PY run_pipeline.py train --device "$DEV" --seeds "$s" \
                --batch-size 32 --dropout-mode classic $RES --out results_final
        run_step "[B.$s] variability seed $s" "logs/B_var_seed$s.log" \
            $PY run_pipeline.py variability --device "$DEV" --seeds "$s" \
                --out results_final --dropout-mode classic
    done
    run_step "[B] readout seeds 1,2" logs/B_info_seeds.log \
        $PY run_pipeline.py information --device "$DEV" --seeds 1 2 \
            --info-source results_final --out results_ext \
            --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3
    run_step "[B] figures (3 seeds)" logs/B_figures.log \
        $PY run_pipeline.py figures --out results_ext --seeds 0 1 2
fi

# ---------------------------------------------------------------------------
# [C] D7d v4 -- offdiag, all layers (v3 penalised only L6 and leaked upstream)
# ---------------------------------------------------------------------------
if [ "${SKIP_D7D:-0}" != "1" ]; then
    run_step "[C] train decorr v4 (offdiag, all layers)" logs/C_train_decorr_v4.log \
        $PY run_pipeline.py train --device "$DEV" --seeds "$SEED0" \
            --batch-size 32 --dropout-mode classic \
            --decorr-lambda 200 --decorr-mode offdiag --decorr-layer all \
            --out results_ext/decorr_v4
    run_step "[C] variability decorr_v4" logs/C_var_decorr_v4.log \
        $PY run_pipeline.py variability --device "$DEV" --seeds "$SEED0" \
            --out results_ext/decorr_v4 --dropout-mode classic
    run_step "[C] readout decorr_v4" logs/C_info_decorr_v4.log \
        $PY run_pipeline.py information --device "$DEV" --seeds "$SEED0" \
            --info-source results_ext/decorr_v4 --out results_ext_d7d_v4 \
            --info-titrate 0 0.5 1 1.5 2 3 --info-titrate-reps 3
fi

# ---------------------------------------------------------------------------
# [D] dropout rate sweep -- the paper's own knob, never scanned
# ---------------------------------------------------------------------------
if [ "${SKIP_SWEEP:-0}" != "1" ]; then
    run_step "[D] dropout sweep (p=0.4 / 0.8; p=0.5 already trained)" logs/D_sweep_dropout.log \
        $PY run_pipeline.py sweep --config configs/sweep_dropout.yaml \
            --device "$DEV" --seeds "$SEED0"
fi

# ---------------------------------------------------------------------------
echo
echo "================ summary ================"
for i in "${!NAMES[@]}"; do printf "%-36s %s\n" "${NAMES[$i]}" "${STATE[$i]}"; done
echo "========================================="
echo "logs:    logs/"
echo "outputs: results_ext/  results_final/  results_ext_d7d_all/  results_ext/sweep_dropout/"
echo
echo "package for analysis:"
echo "  zip -r results_next_round.zip results_ext results_final/metrics \\"
echo "      results_ext_d7d_all configs logs -x '*.pt'"
