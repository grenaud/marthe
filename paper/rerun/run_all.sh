#!/bin/bash
# Remake every per-draw table, analysis table and figure of the manuscript under the corrected
# priors (prior fix of 2026-12-15: M/F conditions at incidence x P0(sex); 1q21.1 deletion 2.9e-4),
# for the two policies of the manuscript, SX10_wnoY1,1,0.3,0 (default, "new") and S1_weq (legacy,
# "legacy").  This is the pass that produced the published numbers; see README.md next to this file.
#
# Nothing is re-inferred except the full-depth calls (stage 6): the benchmark draws are rescored from
# their evidence sidecars (bench/rescore.py, which builds every policy prior with the corrected
# per-sex scaling and takes the incidences from the current data/homo_sapiens.cfg).
# Every output goes under $RERUN_OUT; the benchmark trees are only read (inputs that do not depend
# on the prior -- bench.tsv competitor rows, pools, qc -- are symlinked).
#
#   run_all.sh [STAGE ...]            default: every stage but 6 (heavy) -- i.e. ALL_QUICK
#   STAGES="1 2 3" run_all.sh         same as arguments
#   SKIP="6" run_all.sh all           every stage except 6
#   SMOKE=1 run_all.sh 3              smoke test: tiny inputs, outputs under $RERUN_OUT/smoke
#
# Stages (Q = quick, minutes; H = heavy):
#   0  Q  tab:prior values (paper/analysis/prior_table.py)
#   1  Q  pre-registered policy comparison: bwa full_v1_evid, 42 policies, 4 empirical libraries
#         (rescore.py all)
#   2  Q  bwa: lowN + full_v1_evid draws (new, legacy), full_v1 bench.tsv with rescored 'marthe' rows,
#         realds draws / competitors / summaries
#   3  Q  brewery: lowN, full (rescore, draws, report), full bench_blbrew with rescored marthe_evid,
#         realds blbrew + bwa-baseline sensitivity run
#   4  Q  present-day genomes (GM04616, GM01359, GM03330, NA16595): draws, competitors, ruleout.tsv
#   5  Q  rule-out: ruleout.py on the 7 sidecar sets + brewery power table
#   6  H  full-depth calls remade from saved counts (109 calls x {default, legacy};
#         scripts/recall_full.sh; J6 single-thread jobs)
#   7  Q  libraries.tsv (bwa realds, brewery realds x2) with the full-depth columns of stage 6
#   8  Q  bwa analysis (supplement): analysis.py, headline.py, figures.py -> analysis/
#   9  Q  brewery analysis (main text): prepare_inputs, analysis, headline, figures, concordance,
#         postprocess_summary -> analysis_brewery/
#  10  Q  rule-out analysis: analysis.py for N50 / N*, ruleout_analysis.py -> ruleout_analysis/
#  11  Q  present-day summary.md
#  12  Q  in-text numbers (scripts/gen/sup.py, s6.py) -> gen/*.txt
#  13  Q  compare the tables with the archived results ($MARTHE_RESULTS) -> logs/13_compare.log
#
# Present-day genomes (stages 4 and 11): the published present-day results (tab:modern, the
# present_day_bwa/ part of the results archive) come from paper/benchmarks/06_present_day/run.sh,
# which ran AFTER the prior fix: its full-depth calls are default-prior calls made with the corrected
# priors and are used as they are (they are not re-called in stage 6), and stages 4 and 11 redo only
# its last steps (make_draws.py + ruleout.py; the summary) from its benchmark directory.
#
# Environment (paper/env.example.sh; MARTHE_ENV=FILE is sourced first if set):
#   MARTHE_CODE (default: two levels above this file), MARTHE_WORK (required), MARTHE_RESULTS (stage 13),
#   PY (default python3), RERUN_OUT (default $MARTHE_WORK/manuscript/rerun_priorfix).
# Input trees (defaults: the layout of the published run under $MARTHE_WORK; override any of them):
#   MS            $MARTHE_WORK/manuscript
#   FULL_V1       $MARTHE_WORK/bench/results/full_v1         bwa full_v1 bench.tsv
#   FULL_V1_EVID  $MARTHE_WORK/bench/results/full_v1_evid    bwa full_v1_evid sidecars + bench.tsv
#   LOWN          $MS/lowN                                   bwa lowN bench/ (sidecars + bench.tsv)
#   REALDS        $MS/realds                                 bwa realds bench/ + libraries.tsv
#   BR            $MS/brewery                                brewery {lowN,full}/bench_blbrew,
#                                                            realds/{bench_blbrew,bench,spec*.json}
#   PRESENT_DAY   $MS/modern_wgs                             present-day run: bwa/bench, calls, qc, sources
#   REAL_SAFETY   $MARTHE_WORK/dev/sexprior/scratch/real_safety   {hs37d5,hg38,t2t,ena}.evid.npz (stage 1)
#   BREW_SPEC_BLBREW, BREW_SPEC_BLBWA   brewery realds specs ($BR/realds/spec_blbrew.json, spec.json)
# Scripts (defaults under $MARTHE_CODE/paper):
#   AN = paper/analysis; REALDS_DRAWS, REALDS_SUMMARIZE = paper/benchmarks/04_realds/{make_draws,summarize}.py;
#   PD_DRAWS = REALDS_DRAWS (as 06_present_day/run.sh); PD_SAMPLES = paper/benchmarks/06_present_day/samples.tsv;
#   PD_SUMMARIZE = paper/analysis/present_day_summarize.py
#
# Resources: one thread per process (OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1); at most RO_J (default 4)
# ruleout.py and J6 (default 8) marthe processes at a time.  Every command runs under nice -n 19.
# Logs: $RERUN_OUT/logs/<stage>_*.log; a stage's exit status is in $RERUN_OUT/logs/status.
# Rerunning a stage overwrites only its own outputs.
set -u
[ -n "${MARTHE_ENV:-}" ] && source "$MARTHE_ENV"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${MARTHE_CODE:=$(cd "$HERE/../.." && pwd)}"
: "${MARTHE_WORK:?set MARTHE_WORK (see paper/env.example.sh)}"
: "${PY:=python3}"
export MARTHE_CODE MARTHE_WORK PY
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RF=${RERUN_OUT:-$MARTHE_WORK/manuscript/rerun_priorfix}
MS=${MS:-$MARTHE_WORK/manuscript}
FULL_V1=${FULL_V1:-$MARTHE_WORK/bench/results/full_v1}
FULL_V1_EVID=${FULL_V1_EVID:-$MARTHE_WORK/bench/results/full_v1_evid}
LOWN=${LOWN:-$MS/lowN}
REALDS=${REALDS:-$MS/realds}
BR=${BR:-$MS/brewery}
PRESENT_DAY=${PRESENT_DAY:-$MS/modern_wgs}
REAL=${REAL_SAFETY:-$MARTHE_WORK/dev/sexprior/scratch/real_safety}
BREW_SPEC_BLBREW=${BREW_SPEC_BLBREW:-$BR/realds/spec_blbrew.json}
BREW_SPEC_BLBWA=${BREW_SPEC_BLBWA:-$BR/realds/spec.json}
AN=${AN:-$MARTHE_CODE/paper/analysis}
BM=$MARTHE_CODE/paper/benchmarks
REALDS_DRAWS=${REALDS_DRAWS:-$BM/04_realds/make_draws.py}
REALDS_SUMMARIZE=${REALDS_SUMMARIZE:-$BM/04_realds/summarize.py}
PD_DRAWS=${PD_DRAWS:-$REALDS_DRAWS}     # 06_present_day/run.sh uses the realds script too
PD_SAMPLES=${PD_SAMPLES:-$BM/06_present_day/samples.tsv}
PD_SUMMARIZE=${PD_SUMMARIZE:-$AN/present_day_summarize.py}
SC=$HERE/scripts
BENCH=$MARTHE_CODE/bench
N19="nice -n 19"
RUN="$N19 $PY"
NEW=SX10_wnoY1,1,0.3,0
LEG=S1_weq
J6=${J6:-8}; RO_J=${RO_J:-4}
SMOKE=${SMOKE:-0}
OUT=$RF; [ "$SMOKE" = 1 ] && OUT=$RF/smoke
L=$OUT/logs; mkdir -p $L
# every temporary / cache write inside the output tree
export TMPDIR=$OUT/tmp MPLCONFIGDIR=$OUT/tmp/mpl XDG_CACHE_HOME=$OUT/tmp/cache XDG_CONFIG_HOME=$OUT/tmp/config
mkdir -p $TMPDIR $MPLCONFIGDIR $XDG_CACHE_HOME $XDG_CONFIG_HOME
ALL_QUICK="0 1 2 3 4 5 7 8 9 10 11 12 13"
STAGES=" ${STAGES:-${*:-$ALL_QUICK}} "; [ "$STAGES" = " all " ] && STAGES=" 0 1 2 3 4 5 6 7 8 9 10 11 12 13 "
SKIP=" ${SKIP:-} "
want() { [[ "$STAGES" == *" $1 "* && "$SKIP" != *" $1 "* ]]; }
say() { echo "[$(date '+%F %T')] $*" | tee -a $L/run.log; }
status() { say "stage $1 exit $2"; echo "$1 $2 $(date '+%F_%T')" >> $L/status; }
need() {   # STAGE FILE ...: every file must exist, else the stage is skipped with status 127
  local s=$1 f; shift
  for f in "$@"; do [ -e "$f" ] || { say "stage $s: missing $f"; status $s 127; return 1; }; done
}
# evidence-sidecar sets (smoke test: one small subdirectory each, copied by symlink)
if [ "$SMOKE" = 1 ]; then
  S=$OUT/sidecars; mkdir -p $S
  pick() { mkdir -p $S/$1; [ -e $S/$1/$(basename $2) ] || ln -s $2 $S/$1/; }
  pick bwa_full   $FULL_V1_EVID/sim/N1000
  pick bwa_lowN   $LOWN/bench/sim/N10
  pick brew_full  $BR/full/bench_blbrew/sim/N1000
  pick brew_lowN  $BR/lowN/bench_blbrew/sim/N10
  E_BWA_FULL=$S/bwa_full; E_BWA_LOWN=$S/bwa_lowN; E_BREW_FULL=$S/brew_full; E_BREW_LOWN=$S/brew_lowN
  PARTIAL="--partial"
else
  E_BWA_FULL=$FULL_V1_EVID; E_BWA_LOWN=$LOWN/bench
  E_BREW_FULL=$BR/full/bench_blbrew; E_BREW_LOWN=$BR/lowN/bench_blbrew
  PARTIAL=""
fi
say "run_all.sh: stages${STAGES}(skip${SKIP}) -> $OUT; code $(cd $MARTHE_CODE && git rev-parse --short HEAD 2>/dev/null || echo '?') + working tree"

# ---- 0: tab:prior
if want 0 && need 0 $AN/prior_table.py; then
  $RUN $AN/prior_table.py "$(ls $E_BWA_FULL/sim/N1000/*.evid.npz $E_BWA_FULL/N1000/*.evid.npz 2>/dev/null | head -1)" \
      -o $OUT/prior_table.tsv > $L/0_prior_table.log 2>&1
  status 0 $?
fi

# ---- 1: pre-registered policy comparison (42 policies, bwa full_v1_evid + the 4 empirical libraries)
if want 1; then
  P=$OUT/bwa/full_v1_evid/rescore; mkdir -p $P
  ( cd $BENCH && $RUN rescore.py $E_BWA_FULL -o $P --policies all \
      --real $REAL/hs37d5.evid.npz $REAL/hg38.evid.npz $REAL/t2t.evid.npz $REAL/ena.evid.npz \
      --compare $FULL_V1/bench.tsv ) > $L/1_policies.log 2>&1
  status 1 $?
fi

# ---- 2: bwa rescoring
if want 2; then
  D=$OUT/bwa/lowN; mkdir -p $D $OUT/bwa/full_v1 $OUT/bwa/realds
  [ -e $D/bench ] || ln -s $LOWN/bench $D/bench            # Rx / Ry rows (prior-independent)
  ( cd $BENCH \
    && $RUN rescore.py $E_BWA_FULL $E_BWA_LOWN -o $D/rescore_all --policies $NEW --rows \
         --compare $LOWN/bench/bench.tsv \
    && $RUN $SC/draws.py $E_BWA_FULL $E_BWA_LOWN --policy $NEW -o $D/draws_new.tsv \
         --metrics-out $D/metrics_new.tsv --compare-metrics $D/rescore_all/metrics.tsv \
    && $RUN $SC/draws.py $E_BWA_FULL $E_BWA_LOWN --policy $LEG -o $D/draws_legacy.tsv \
         --metrics-out $D/metrics_legacy.tsv \
         --compare-bench $FULL_V1_EVID/bench.tsv $LOWN/bench/bench.tsv \
    && $RUN $SC/bench_priorfix.py $FULL_V1/bench.tsv $E_BWA_FULL \
         -o $OUT/bwa/full_v1/bench.tsv --policy $LEG --replace marthe $PARTIAL ) > $L/2_bwa.log 2>&1
  e=$?
  if [ $e = 0 ] && [ "$SMOKE" != 1 ]; then
    R=$OUT/bwa/realds; [ -e $R/bench ] || ln -s $REALDS/bench $R/bench
    ( cd $R && $RUN $REALDS_DRAWS $REALDS/bench -o $R && $RUN $REALDS_SUMMARIZE ) >> $L/2_bwa.log 2>&1; e=$?
  fi
  status 2 $e
fi

# ---- 3: brewery rescoring
if want 3; then
  e=0
  for part in lowN full; do
    [ $part = lowN ] && O=$E_BREW_LOWN || O=$E_BREW_FULL
    R=$OUT/brewery/$part/blbrew; mkdir -p $R
    [ $part = full ] && ROWS="--rows" || ROWS=""
    ( cd $BENCH \
      && $RUN rescore.py $O -o $R/rescore --policies $NEW --require-real --compare $BR/$part/bench_blbrew/bench.tsv $ROWS \
      && $RUN $SC/draws.py $O --policy $NEW -o $R/draws_new.tsv \
           --metrics-out $R/metrics_new.tsv --compare-metrics $R/rescore/metrics.tsv \
      && $RUN $SC/draws.py $O --policy $LEG -o $R/draws_legacy.tsv \
           --metrics-out $R/metrics_legacy.tsv --compare-bench $BR/$part/bench_blbrew/bench.tsv ) \
      > $L/3_brewery_$part.log 2>&1 || e=1
  done
  R=$OUT/brewery/full; mkdir -p $R/bench_blbrew
  ( cd $BENCH \
    && $RUN $SC/bench_priorfix.py $BR/full/bench_blbrew/bench.tsv $E_BREW_FULL \
         -o $R/bench_blbrew/bench.tsv --policy $LEG --replace marthe_evid $PARTIAL \
    && $RUN report.py $R/bench_blbrew/bench.tsv -o $R/blbrew/report --no-plots ) > $L/3_brewery_fullbench.log 2>&1 || e=1
  if [ "$SMOKE" != 1 ]; then
    for run in blbrew blbwa; do      # realds: brewery-trained baselines (main) / bwa-trained (sensitivity)
      if [ $run = blbrew ]; then O=$BR/realds/bench_blbrew; R=$OUT/brewery/realds/blbrew
      else O=$BR/realds/bench; R=$OUT/brewery/realds; fi
      mkdir -p $R
      ( cd $R && $RUN $REALDS_DRAWS $O -o $R && $RUN $REALDS_SUMMARIZE ) \
        > $L/3_brewery_realds_$run.log 2>&1 || e=1
    done
  fi
  status 3 $e
fi

# ---- 4: present-day genomes: draws, competitors, rule-out table (the last steps of
#         paper/benchmarks/06_present_day/run.sh stage C, from its benchmark directory)
if want 4 && [ "$SMOKE" != 1 ] && need 4 $PD_DRAWS $PRESENT_DAY/bwa/bench; then
  R=$OUT/present_day/bwa; mkdir -p $R
  ( cd $R && $RUN $PD_DRAWS $PRESENT_DAY/bwa/bench -o $R \
    && $RUN $BENCH/ruleout.py $PRESENT_DAY/bwa/bench -o $R/ruleout.tsv ) > $L/4_present_day.log 2>&1
  status 4 $?
fi

# ---- 5: rule-out tables (7 sidecar sets, SX10) + brewery power
if want 5; then
  R=$OUT/ruleout_analysis/ruleout; mkdir -p $R
  ro() { $RUN $BENCH/ruleout.py $2 -o $R/$1.tsv --policies $NEW > $L/5_ruleout_$1.log 2>&1; echo "$1 $?" >> $L/5_ruleout.status; }
  : > $L/5_ruleout.status
  if [ "$SMOKE" = 1 ]; then SETS="brewery_full:$E_BREW_FULL bwa_full:$E_BWA_FULL"
  else SETS="brewery_full:$BR/full/bench_blbrew brewery_lowN:$BR/lowN/bench_blbrew brewery_realds:$BR/realds/bench_blbrew
             bwa_full:$FULL_V1_EVID bwa_lowN:$LOWN/bench bwa_realds:$REALDS/bench
             brewery_realds_blbwa:$BR/realds/bench"; fi
  for s in $SETS; do
    while [ $(jobs -rp | wc -l) -ge $RO_J ]; do wait -n; done
    ro ${s%%:*} ${s#*:} &
  done
  wait
  e=$(awk '$2 != 0' $L/5_ruleout.status | wc -l)
  [ "$SMOKE" = 1 ] && PW="$E_BREW_LOWN $E_BREW_FULL" || PW="$BR/lowN/bench_blbrew $BR/full/bench_blbrew $BR/realds/bench_blbrew"
  # stored power values (prior-independent); REF_POWER=FILE: must reproduce it byte for byte
  $RUN $AN/extract_power.py -o $R/brewery_power.tsv $PW > $L/5_power.log 2>&1 || e=$((e+1))
  if [ -n "${REF_POWER:-}" ]; then
    cmp -s $R/brewery_power.tsv $REF_POWER \
      && echo "brewery_power.tsv identical to $REF_POWER" >> $L/5_power.log \
      || { echo "WARNING: brewery_power.tsv differs from $REF_POWER" >> $L/5_power.log; e=$((e+1)); }
  fi
  status 5 $e
fi

# ---- 6 (HEAVY): full-depth calls from saved counts
if want 6; then
  if [ "$SMOKE" = 1 ]; then $SC/recall_full.sh $OUT/recalls 2 2 > $L/6_recalls.log 2>&1
  else $SC/recall_full.sh $OUT/recalls $J6 > $L/6_recalls.log 2>&1; fi
  status 6 $(cat $OUT/recalls/failed.txt 2>/dev/null | wc -l)
fi

# ---- 7: libraries.tsv with the new full-depth columns
# The original whole-library bwa calls (runs/xbuild_all, 2026-12-12) were made under the LEGACY prior
# (before the SX10 default; their logs have no "karyotype prior: X aneuploidies" line), so the
# faithful regeneration takes the legacy recalls; FULLDEPTH_PRIOR=default takes the current CLI default.
if want 7 && [ "$SMOKE" != 1 ]; then
  X=$OUT/recalls/${FULLDEPTH_PRIOR:-legacy}/xbuild_all
  mkdir -p $OUT/bwa/realds $OUT/brewery/realds/blbrew
  ( if ls $X/hs37d5_*.summary.tsv > /dev/null 2>&1; then
      $RUN $SC/update_full_depth.py $REALDS/libraries.tsv $X -o $OUT/bwa/realds/libraries.tsv
    else
      echo "WARNING: stage 6 not run: bwa realds libraries.tsv keeps the PRE-FIX full-depth calls"
      cp $REALDS/libraries.tsv $OUT/bwa/realds/libraries.tsv
    fi \
    && $RUN $SC/gen/libraries.py -o $OUT/brewery/realds/blbrew --spec $BREW_SPEC_BLBREW \
         --bwa-libs $OUT/bwa/realds/libraries.tsv \
    && $RUN $SC/gen/libraries.py -o $OUT/brewery/realds --spec $BREW_SPEC_BLBWA \
         --bwa-libs $OUT/bwa/realds/libraries.tsv ) > $L/7_libraries.log 2>&1
  status 7 $?
fi

# ---- 8: bwa analysis (supplement)
if want 8 && [ "$SMOKE" != 1 ]; then
  OPTS="--lowN $OUT/bwa/lowN --realds $OUT/bwa/realds --full $OUT/bwa/full_v1 --out $OUT/analysis --aligner-tag bwa"
  ( $RUN $AN/analysis.py $OPTS && $RUN $AN/headline.py $OPTS && $RUN $AN/figures.py $OPTS ) > $L/8_analysis_bwa.log 2>&1
  status 8 $?
fi

# ---- 9: brewery analysis (main text)
if want 9 && [ "$SMOKE" != 1 ]; then
  O=$OUT/analysis_brewery; I=$O/inputs
  mkdir -p $I/lowN/bench $I/full $I/realds $I/realds_blbwa
  OPTS="--lowN $I/lowN --realds $I/realds --full $I/full --out $O --aligner-tag brewery"
  ( cd $O && $RUN $AN/prepare_inputs.py --brewery $OUT/brewery --out $I --link-bench $BR \
    && $RUN $AN/analysis.py $OPTS && $RUN $AN/headline.py $OPTS && $RUN $AN/figures.py $OPTS \
    && $RUN $AN/concordance.py --out $O --inputs $I --bwa-tables $OUT/analysis/tables \
         --bwa-lowN-draws $OUT/bwa/lowN/draws_new.tsv --bwa-realds-bench $REALDS/bench/bench.tsv \
         --bwa-full-bench $FULL_V1/bench.tsv \
    && $RUN $AN/postprocess_summary.py --out $O ) > $L/9_analysis_brewery.log 2>&1
  status 9 $?
fi

# ---- 10: rule-out analysis
if want 10 && [ "$SMOKE" != 1 ]; then
  O=$OUT/ruleout_analysis; I=$O/brewery_inputs
  mkdir -p $I/lowN $I/full $I/realds
  # the brewery draws (as stage 9), the raw full bench
  ln -sfn $OUT/analysis_brewery/inputs/lowN/draws_new.tsv $I/lowN/draws_new.tsv
  ln -sfn $OUT/analysis_brewery/inputs/lowN/draws_legacy.tsv $I/lowN/draws_legacy.tsv
  ln -sfn $BR/lowN/bench_blbrew $I/lowN/bench
  ln -sfn $OUT/brewery/full/bench_blbrew/bench.tsv $I/full/bench.tsv
  ln -sfn $BR/realds/bench_blbrew $I/realds/bench
  for f in competitors.tsv draws_legacy.tsv draws_new.tsv libraries.tsv; do
    ln -sfn $OUT/brewery/realds/blbrew/$f $I/realds/$f; done
  ( $RUN $AN/analysis.py --lowN $I/lowN --realds $I/realds --full $I/full \
        --out $O/analysis_brewery --aligner-tag brewery \
    && $RUN $AN/ruleout_analysis.py --ruleout $O/ruleout --brewery-tables $O/analysis_brewery/tables \
        --bwa-tables $OUT/analysis/tables --out $O ) > $L/10_ruleout_analysis.log 2>&1
  status 10 $?
fi

# ---- 11: present-day summary (full-depth calls, qc and pools of the present-day run, used as they are;
#          draws / competitors / rule-out of stage 4)
if want 11 && [ "$SMOKE" != 1 ] && need 11 $PD_SUMMARIZE $PD_SAMPLES $OUT/present_day/bwa/draws_new.tsv; then
  R=$OUT/present_day
  for d in qc sources calls; do ln -sfn $PRESENT_DAY/$d $R/$d; done
  $RUN $PD_SUMMARIZE --root $R --samples $PD_SAMPLES -o $R/summary.md > $L/11_present_day.log 2>&1
  status 11 $?
fi

# ---- 12: in-text numbers of the Results (same-draw competitor comparison, wrong-sex counts)
if want 12 && [ "$SMOKE" != 1 ]; then
  mkdir -p $OUT/gen
  ( $RUN $SC/gen/sup.py $OUT/brewery > $OUT/gen/sup.txt && $RUN $SC/gen/s6.py $OUT/brewery > $OUT/gen/s6.txt ) \
    > $L/12_gen.log 2>&1
  status 12 $?
fi

# ---- 13: compare with the archived results (every file of the archive that this pass remakes)
if want 13 && [ "$SMOKE" != 1 ]; then
  if [ -z "${MARTHE_RESULTS:-}" ] || [ ! -d "$MARTHE_RESULTS" ]; then
    say "stage 13: MARTHE_RESULTS not set or not a directory"; status 13 127
  else
    n_same=0; n_diff=0; n_miss=0
    : > $L/13_compare.log
    for pair in main_brewery:analysis_brewery/tables supplement_bwa:analysis/tables \
                ruleout:ruleout_analysis/tables present_day_bwa:present_day/bwa; do
      z=$MARTHE_RESULTS/${pair%%:*}; o=$OUT/${pair#*:}
      for f in $z/*; do
        b=$(basename $f)
        # bench.tsv and spec.json of the present-day run are benchmark inputs, not remade here
        [ ${pair%%:*} = present_day_bwa ] && case $b in bench.tsv|spec.json) continue;; esac
        if [ ! -e $o/$b ]; then echo "MISSING ${pair%%:*}/$b ($o/$b)" >> $L/13_compare.log; n_miss=$((n_miss+1))
        elif cmp -s $f $o/$b; then n_same=$((n_same+1))
        else echo "DIFFERS ${pair%%:*}/$b" >> $L/13_compare.log; n_diff=$((n_diff+1)); fi
      done
    done
    echo "identical $n_same, differing $n_diff, missing $n_miss" | tee -a $L/13_compare.log >> $L/run.log
    status 13 $((n_diff + n_miss))
  fi
fi
say "run_all.sh done: $(tr '\n' ' ' < $L/status)"
