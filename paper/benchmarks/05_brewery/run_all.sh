#!/bin/bash
# Brewery replication of the manuscript benchmarks (main text). DO NOT run twice at once.
# Prerequisites: the alignments of run_queue.sh (pools) and the bwa specs rendered by
# ../02_full_v1, ../03_lowN and ../04_realds; make_specs.py writes the brewery specs (run_main.sh
# does both). Stages (each resumable; rerunning the same command skips finished work):
#   2 pools  ../01_pools_bwa/build_pools.sh pools.jobs (make_source.py, 4 single-thread jobs)
#   3 realds -> realds/bench, then ../04_realds/make_draws.py + summarize.py and libraries.tsv
#            (../../rerun/scripts/gen/libraries.py; needs the bwa realds libraries.tsv of
#            ../04_realds). The dataset id real_karyotypes is internal: it is displayed as
#            "Empirical, known karyotype".
#   4 lowN   -> lowN/bench, then bench/rescore.py and the per-draw tables (new + legacy policy;
#            ../../rerun/scripts/draws.py)
#   5 full   -> full/bench (datasets in run_full_v1.sh order), then rescore.py, draws, report.py
# Outputs under ${MARTHE_WORK}/manuscript/brewery. run_bench.py --threads $T (default 8), nice 19.
# Env: T (threads), STAGES="3 4" (only these; default "2 3 4 5"), SKIP="2" (stages to skip),
# BL=brewery (use the brewery-trained baselines: */spec_blbrew.json made by make_specs.py
# --baseline-dir baseline/bl, outputs in */bench_blbrew and */blbrew; default: the bwa-trained
# baselines of the bwa specs). Logs: logs/<stage>.log. A stage whose pools are missing is
# skipped with an error line (the others still run); rerun after fixing.
# The published per-draw tables were re-made from the same sidecars after the prior fix
# (../../rerun); stages 3-5 here reproduce the pre-fix tables of the original run.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
BR=$MS/brewery; L=$BR/logs; mkdir -p "$L"
T=${T:-8}
SKIP=" ${SKIP:-} "; STAGES=" ${STAGES:-2 3 4 5} "
D4="sim,sim_gc_ext,adna_empirical,modern_empirical"          # lowN (as ../03_lowN/run_lowN.sh)
FULL_ORDER="adna_empirical sim sim_gc_ext modern_empirical"   # full (as ../02_full_v1/run_full_v1.sh)
POL=SX10_wnoY1,1,0.3,0                                         # CLI default prior (rescore)
RB="$N19 $PY $BENCH/run_bench.py"
DRAWS=$MARTHE_CODE/paper/rerun/scripts/draws.py
LIBS=$MARTHE_CODE/paper/rerun/scripts/gen/libraries.py
if [ "${BL:-bwa}" = brewery ]; then SPECF=spec_blbrew.json; BD=bench_blbrew; RD=blbrew; TAG=_blbrew
else SPECF=spec.json; BD=bench; RD=.; TAG=; fi
want() { [[ "$STAGES" == *" $1 "* && "$SKIP" != *" $1 "* ]]; }

# pools of a spec all present?  (prints the missing ones)
pools_ok() {
  $PY - "$1" <<'PYEOF'
import json, os, sys
s = json.load(open(sys.argv[1]))
miss = [p for p in s["sources"].values() if not os.path.exists(p)]
for p in miss:
    print("missing pool", p)
sys.exit(1 if miss else 0)
PYEOF
}
# truncated-class caches: run_bench would write a missing <bundle>.trunc_R<R>.npz next to the
# bundle: report it instead (create it once with a marthe.py call on that read length)
trunc_ok() {
  $PY - "$1" "$BUNDLE" <<'PYEOF'
import json, os, sys
s = json.load(open(sys.argv[1])); b = sys.argv[2]
bad = set()
for p in s["sources"].values():
    R = json.load(open(p[:-4] + ".json")).get("trunc_R")
    if R and not os.path.exists("%s.trunc_R%d.npz" % (b, R)):
        bad.add(R)
for R in sorted(bad):
    print("no truncated-class cache %s.trunc_R%d.npz (run_bench would create it next to the bundle)" % (b, R))
sys.exit(1 if bad else 0)
PYEOF
}
bench_ready() { pools_ok "$1" && trunc_ok "$1"; }

say "run_all start (threads $T, stages$STAGES, skip$SKIP, baselines ${BL:-bwa})"

# ---- 2: pools
if want 2; then
  say "stage 2: build_pools.sh pools.jobs"
  "$PB/01_pools_bwa/build_pools.sh" "$HERE/pools.jobs" "$BR/sources" 4 >> "$L/2_pools.log" 2>&1
  DRY=1 "$PB/01_pools_bwa/build_pools.sh" "$HERE/pools.jobs" "$BR/sources" 2>&1 | grep -v "^exists" | sed 's/^/  not built: /'
  grep -L "^exit 0" "$BR"/sources/logs/wg_*.log 2>/dev/null | sed 's/^/  pool log without exit 0: /'
fi

# ---- 3: realds
if want 3; then
  S=$BR/realds/$SPECF; O=$BR/realds/$BD; R=$BR/realds/$RD; mkdir -p "$R"
  if bench_ready "$S"; then
    say "stage 3: realds run_bench ($S)"
    ( cd "$BENCH" && $TIMEV $RB "$S" --out "$O" --threads "$T" ) >> "$L/3_realds$TAG.log" 2>&1
    say "stage 3: run_bench exit $?"
    ( $N19 $PY "$PB/04_realds/make_draws.py" "$O" -o "$R" \
        && $N19 $PY "$PB/04_realds/summarize.py" "$R" \
        && $N19 $PY "$LIBS" -o "$R" --spec "$S" --bwa-libs "$MS/realds/libraries.tsv" \
             --queue "$HERE/align_queue.tsv" ) >> "$L/3_realds_draws$TAG.log" 2>&1
    say "stage 3: draws exit $?"
  else
    say "stage 3 SKIPPED: pools / caches missing (above)"
  fi
fi

# ---- 4: lowN
if want 4; then
  S=$BR/lowN/$SPECF; O=$BR/lowN/$BD; R=$BR/lowN/$RD; mkdir -p "$R"
  if bench_ready "$S"; then
    say "stage 4: lowN run_bench ($S)"
    ( cd "$BENCH" && $TIMEV $RB "$S" --out "$O" --threads "$T" --datasets $D4 ) >> "$L/4_lowN$TAG.log" 2>&1
    say "stage 4: run_bench exit $?"
    ( cd "$BENCH" \
      && $N19 $PY rescore.py "$O" -o "$R/rescore" --policies $POL \
           --require-real --compare "$O/bench.tsv" \
      && $N19 $PY "$DRAWS" "$O" --policy $POL -o "$R/draws_new.tsv" \
           --metrics-out "$R/metrics_new.tsv" --compare-metrics "$R/rescore/metrics.tsv" \
      && $N19 $PY "$DRAWS" "$O" --policy S1_weq -o "$R/draws_legacy.tsv" \
           --metrics-out "$R/metrics_legacy.tsv" --compare-bench "$O/bench.tsv" ) \
      >> "$L/4_lowN_draws$TAG.log" 2>&1
    say "stage 4: rescore/draws exit $?"
  else
    say "stage 4 SKIPPED: pools / caches missing (above)"
  fi
fi

# ---- 5: full
if want 5; then
  S=$BR/full/$SPECF; O=$BR/full/$BD; R=$BR/full/$RD; mkdir -p "$R"
  if bench_ready "$S"; then
    for ds in $FULL_ORDER; do
      say "stage 5: full run_bench $ds ($S)"
      ( cd "$BENCH" && $TIMEV $RB "$S" --out "$O" --threads "$T" --datasets "$ds" ) >> "$L/5_full$TAG.log" 2>&1
      say "stage 5: $ds exit $?"
    done
    ( cd "$BENCH" \
      && $N19 $PY rescore.py "$O" -o "$R/rescore" --policies $POL \
           --require-real --compare "$O/bench.tsv" --rows \
      && $N19 $PY "$DRAWS" "$O" --policy $POL -o "$R/draws_new.tsv" \
           --metrics-out "$R/metrics_new.tsv" --compare-metrics "$R/rescore/metrics.tsv" \
      && $N19 $PY "$DRAWS" "$O" --policy S1_weq -o "$R/draws_legacy.tsv" \
           --metrics-out "$R/metrics_legacy.tsv" --compare-bench "$O/bench.tsv" \
      && $N19 $PY report.py "$O/bench.tsv" -o "$R/report" --no-plots ) \
      >> "$L/5_full_rescore$TAG.log" 2>&1
    say "stage 5: rescore/draws/report exit $?"
  else
    say "stage 5 SKIPPED: pools / caches missing (above)"
  fi
fi
say "run_all done" | tee "$L/DONE$TAG"
