#!/bin/bash
# Main-text (brewery) pipeline after the alignments, end to end:
#  S  brewery specs with the bwa-trained baselines (make_specs.py -> */spec.json)
#  P  pools (run_all.sh stage 2)
#  B  brewery-trained baselines (ALL + leave-one-out) -> baseline/bl, specs */spec_blbrew.json
#     guard: if the brewery ALL baseline disagrees with the bwa one (corr(log b) < 0.8) the main
#     run falls back to the bwa-trained baselines (logged loudly; in the paper corr >= 0.8 and
#     the brewery-trained baselines were used)
#  M  realds, lowN, full with brewery baselines (run_all.sh BL=brewery, stages 3-5)
#  X  sensitivity: realds again with the bwa-trained baselines (BL=bwa, stage 3 only)
# Prerequisites: ../02_full_v1 (full_v1_evid), ../03_lowN, ../04_realds (bwa specs and
# libraries.tsv), run_queue.sh, slurm_align.sh / subsample_baseline_libs.sh (alignments).
# Everything nice -n 19; run_bench --threads ${T:-8}; writes only under
# ${MARTHE_WORK}/manuscript/brewery (and ${MARTHE_WORK}/counts/brewery_hs37d5 for missing counts).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
BR=$MS/brewery; L=$BR/logs; mkdir -p "$L"

say "run_main start"
$N19 $PY "$HERE/make_specs.py" > "$L/S_specs.log" 2>&1 || { say "make_specs.py FAILED (see $L/S_specs.log)"; exit 1; }
STAGES="2" "$HERE/run_all.sh"

say "baselines: learn_brewery_baselines.sh"
$N19 "$HERE/baseline/learn_brewery_baselines.sh" > "$L/B_baseline.log" 2>&1
say "baselines exit $?"
corr=$(grep -o "corr(log b) [0-9.-]*" "$L/B_baseline.log" | tail -1 | awk '{print $3}')
say "ALL brewery vs bwa corr(log b) = ${corr:-NA}"
MAIN_BL=bwa
if [ -n "${corr:-}" ] && awk -v c="$corr" 'BEGIN{exit !(c >= 0.8)}'; then
  $N19 $PY "$HERE/make_specs.py" --baseline-dir "$BR/baseline/bl" > "$L/B_specs.log" 2>&1 \
    && MAIN_BL=brewery || say "make_specs --baseline-dir FAILED; falling back to bwa baselines"
else
  say "WARNING: brewery baseline missing or inconsistent with bwa (corr ${corr:-NA}); main run uses bwa-trained baselines"
fi
echo $MAIN_BL > "$L/MAIN_BASELINE"

say "main run: BL=$MAIN_BL stages 3-5"
BL=$MAIN_BL STAGES="3 4 5" "$HERE/run_all.sh"
say "main run done"

if [ "$MAIN_BL" = brewery ]; then
  say "sensitivity: realds with bwa-trained baselines"
  BL=bwa STAGES="3" "$HERE/run_all.sh"
fi
say "run_main all done"; touch "$L/MAIN_DONE"
