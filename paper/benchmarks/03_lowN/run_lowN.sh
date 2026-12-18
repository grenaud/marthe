#!/bin/bash
# Low-depth extension of full_v1_evid (Methods, "Low-depth extension"): marthe_evid, Rx and Ry
# at N = 10, 30, 100, 300 on the full_v1 pools, 12 reps (KaryoRxRy is not run: it crashes on
# Rx or R21 > 1 at tiny N and is always Not_Assigned_low_coverage at N <= 300). spec_lowN.json
# has no generator: it was derived by hand from full_v1_evid (same datasets, cases, baselines).
#
#   run_lowN.sh [THREADS]            (default 3; nice 19; resumable)
#
# Output: ${MARTHE_WORK}/manuscript/lowN/bench (bench.tsv, *.evid.npz). Per-draw tables
# (draws_new.tsv / draws_legacy.tsv) are made from the sidecars by ../../rerun (scripts/draws.py).
# Cost in the paper: about 3 h on 3 threads.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
T=${1:-3}
L=$MS/lowN; mkdir -p "$L"
render_spec "$HERE/spec_lowN.json" "$L/spec_lowN.json" || exit 1
cd "$BENCH" || exit 1
say "start"
$N19 $PY run_bench.py "$L/spec_lowN.json" --out "$L/bench" --threads "$T" \
   --datasets sim,sim_gc_ext,adna_empirical,modern_empirical
say "exit $?"
