#!/usr/bin/env bash
# D6b-lite: how does the *dropout mask density* set the noise geometry?
#
# Same weights, same images, only keep_prob at MC-sampling time changes.  That is
# a controlled contrast -- the mask is the only thing that moves -- and it costs
# minutes instead of the hours a 3-variant retrain needs.  It answers
#
#     "is c_eff a function of p?"            <- yes/no, cheaply
#
# and NOT
#
#     "does a network trained at p=0.7 end up less correlated?"   <- needs `sweep`
#
# because training also lets the weights adapt to the mask, and that adaptation
# is exactly what the paper cares about.  Run this first; only spend the 3 x 100
# epochs if the mask alone already moves the number.
#
#   bash tools/run_psweep.sh cuda                 # p = 0.5 0.6 0.7 0.8
#   PS="0.5 0.9" bash tools/run_psweep.sh cuda
#   DRY=1 bash tools/run_psweep.sh cuda
set -uo pipefail

# Resolve the repo root from this script's own location: it must work from any
# cwd (typing `bash dropout_repro/tools/run_psweep.sh cuda` from the parent dir
# used to fail with "no such file" because `run_pipeline.py` was looked up
# relative to whatever directory happened to be current).
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

DEV="${1:-cuda}"
PY="${PY:-python}"
SRC="${SRC:-results_final}"
OUT="${OUT:-results_ext/psweep}"
PS="${PS:-0.5 0.6 0.7 0.8}"
SEED="${SEED:-0}"

echo "== repo   : $ROOT"
echo "== mask-density sweep: p in {$PS}, weights fixed at $SRC =="
echo "== device $DEV, output $OUT =="

if [ "${DRY:-0}" = "1" ]; then
    for p in $PS; do
        echo "   $PY run_pipeline.py information --device $DEV --seeds $SEED \\"
        echo "       --info-source $SRC --mc-keep-prob $p --out $OUT/p$p"
    done
    exit 0
fi

# The log directory must exist before the first `> file` redirect, otherwise
# bash aborts the whole iteration with "No such file or directory" (results_ext/
# does not exist on a fresh checkout).
mkdir -p "$OUT"

for p in $PS; do
    d="$OUT/p$p"
    # 50 images x 200 trials keeps L6 near 60% of log2 50 = 5.64 bit; at the
    # native 100 x 200 the readout is pinned at the ceiling and dI is inert.
    "$PY" run_pipeline.py information --device "$DEV" --seeds "$SEED" \
        --info-source "$SRC" --mc-keep-prob "$p" --out "$d" \
        --info-images 50 --info-trials 200 --info-neurons 20 \
        --info-subsets 3 --info-pairs 6 --info-no-decoder --info-no-uniform \
        > "$d.log" 2>&1
    st=$?
    if [ "$st" -ne 0 ]; then
        echo "  p=$p  FAILED (exit $st) -- see $d.log"
        continue
    fi
    grep -E "^  L[2-6]:" "$d.log" | tail -1 | sed "s/^/  p=$p /"
done

echo
echo "== read-out: collection =="
"$PY" - "$OUT" <<'PY'
import csv, glob, os, sys
out = sys.argv[1]
rows = []
for p in sorted(glob.glob(os.path.join(out, "p*"))):
    f = os.path.join(p, "metrics", "information_summary_seed0.csv")
    if not os.path.isfile(f):
        continue
    for r in csv.DictReader(open(f)):
        if r["layer"] == "L6":
            rows.append((os.path.basename(p), r))
if not rows:
    raise SystemExit("no summaries found")
print(f"{'run':>8}{'c_bar':>9}{'c_eff':>8}{'amp':>8}{'cov2':>8}{'I':>7}{'fill':>7}{'dI_model':>10}")
for name, r in rows:
    try:
        i, c = float(r["I"]), float(r["ceiling"])
        fill = f"{i / c:.0%}"
    except (KeyError, ValueError, ZeroDivisionError):
        fill = "-"
    def g(k):
        try:
            return f"{float(r[k]):.3f}"
        except (KeyError, ValueError):
            return "-"
    try:
        amp = f"{float(r['c_eff']) / max(float(r['c_bar']), 1e-12):.1f}x"
    except (KeyError, ValueError, ZeroDivisionError):
        amp = "-"
    print(f"{name:>8}{g('c_bar'):>9}{g('c_eff'):>8}{amp:>8}{g('fano_ratio'):>8}"
          f"{g('I'):>7}{fill:>7}{g('dI_model'):>10}")
print()
print("`cov2` = mean(diag S)/mean(mu)^2, i.e. CoV^2 -- a SCALE-FREE measure of")
print("relative variability.  It is NOT the Fano factor (var/mean); this column")
print("used to be labelled `fano` and that was wrong.")
print()
print("Measured on seed0, weights fixed at p=0.5:")
print("  p       0.5    0.6    0.7    0.8")
print("  cov2   1.67   0.86   0.45   0.22    <- 7.5x down")
print("  c_eff  0.21   0.26   0.27   0.27    <- 1.3x UP then flat")
print("  c_eff/c_bar = 7.7x - 8.6x throughout")
print()
print("So mask density is mostly a GAIN knob for variability magnitude, not a")
print("knob for correlation geometry.  The naive guess (denser mask -> less")
print("shared noise -> lower c_eff) is falsified: c_eff goes the other way, and")
print("barely moves.  What that leaves open is whether TRAINING at a different p")
print("adapts the weights so that the geometry does move -- that is `sweep`, and")
print("this result is the reason to run it rather than a reason to skip it.")
print()
print("Read dI_model only where `fill` is below ~85%: at p=0.7/0.8 the readout")
print("sits at 89%/95% of log2 K and dI_model is inert (it even flips sign).")
PY
