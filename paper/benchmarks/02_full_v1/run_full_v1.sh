#!/bin/bash
# Simulation and empirical-euploid benchmark full_v1 (Methods, Benchmark; Figs 1, 3, 4 and the
# Supplement): bench/run_bench.py on the rendered spec, datasets in order of importance,
# resumable (finished chunks and ChASM results are kept; rerunning the same command resumes).
#
#   run_full_v1.sh [SPEC] [REPS] [THREADS]
#     SPEC    full_v1 (default: every method) or full_v1_evid (marthe_evid only: the same draws
#             with evidence sidecars for bench/rescore.py; this is the run the paper's marthe
#             numbers come from, after re-scoring in ../../rerun)
#     REPS    default: the spec's (12); a larger value later adds only the missing chunks
#     THREADS run_bench worker processes (default 6; one thread each, nice 19)
#   DATASETS="adna_empirical sim ..." overrides the dataset list (sim_gc is not run by default).
#
# Needs: the pools of ../01_pools_bwa (pools_full_v1.jobs) in ${MARTHE_WORK}/bench/sources, the
# bundle ${MARTHE_WORK}/bundles/hs37d5_E1 and the BWA-trained leave-one-out baselines
# ${MARTHE_WORK}/runs/acen/loo/bl/<library>.baseline.npz; for ChASM the R library and panel of
# ../07_competitors. Cost in the paper: about 13 h on 6 threads for full_v1 (12 reps).
# Output: ${MARTHE_WORK}/bench/results/SPEC/ (bench.tsv, report; *.evid.npz for full_v1_evid).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
SPEC=${1:-full_v1}; REPS=${2:-}; T=${3:-6}
case $SPEC in full_v1|full_v1_evid) ;; *) echo "SPEC must be full_v1 or full_v1_evid" >&2; exit 2;; esac
DATASETS=${DATASETS:-"adna_empirical sim sim_gc_ext modern_empirical"}
OUT=$MARTHE_WORK/bench/results/$SPEC
S=$MARTHE_WORK/bench/specs/$SPEC.yaml               # rendered copy
render_spec "$HERE/$SPEC.yaml" "$S" || exit 1
R=${REPS:+--reps $REPS}
cd "$BENCH" || exit 1
say "start $SPEC reps=${REPS:-spec} threads=$T datasets=$DATASETS"
for ds in $DATASETS; do
  say "== $ds"
  $N19 $PY run_bench.py "$S" --out "$OUT" --threads "$T" $R --datasets "$ds"
  say "== $ds exit $?"
  $N19 $PY report.py "$OUT/bench.tsv" -o "$OUT" > /dev/null 2>&1 || echo "report failed"
done
say "ALL DONE" | tee "$OUT/DONE"
