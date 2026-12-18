#!/bin/bash
# Downsampling of empirical libraries with known karyotypes, BWA pools (realds; Methods
# sec:realds; Supplement, BWA version of Figs 2 and 5): 15 libraries, N = 10 .. 1e6, 8 reps,
# marthe_evid, KaryoRxRy, Ry, Rx, ChASM (external panel).
#
#   run.sh [THREADS]          (default 3; nice 19; resumable)
#     phase A = reps 0-3 of every case and depth, phase B = reps 4-7 (REPS_LIST="4 8")
#     then make_draws.py (draws_new.tsv, draws_legacy.tsv, competitors.tsv), summarize.py and
#     check_top.py (libraries.tsv; needs the full-depth calls of ${MARTHE_WORK}/runs/xbuild_all)
#   STAGES="bench draws" (default) selects the parts.
#
# Spec: spec.json here (= make_spec.py --reps 8 --chasm --template), rendered into
# ${MARTHE_WORK}/manuscript/realds/spec.json. Needs the pools of ../01_pools_bwa (both job
# lists), the bundle and the BWA leave-one-out baselines. Cost in the paper: about 3 h on 3 threads.
# The published per-draw tables were re-made from the sidecars after the prior fix (../../rerun).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
T=${1:-3}
STAGES=" ${STAGES:-bench draws} "
R=$MS/realds; mkdir -p "$R"
render_spec "$HERE/spec.json" "$R/spec.json" || exit 1
if [[ "$STAGES" == *" bench "* ]]; then
  for reps in ${REPS_LIST:-4 8}; do
    say "== phase reps=$reps"
    ( cd "$BENCH" && $TIMEV $N19 $PY run_bench.py "$R/spec.json" --out "$R/bench" --threads "$T" --reps "$reps" )
    say "== phase reps=$reps exit $?"
  done
fi
if [[ "$STAGES" == *" draws "* ]]; then
  $N19 $PY "$HERE/make_draws.py" "$R/bench" -o "$R" \
    && $N19 $PY "$HERE/summarize.py" "$R" \
    && $N19 $PY "$HERE/check_top.py" --dir "$R"
  say "draws exit $?"
fi
say "ALL DONE" | tee "$R/DONE"
