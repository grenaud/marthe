#!/bin/bash
# Rule-out analysis inputs (Methods, rule-out; Fig 6, Figs S4 and S5): the per-draw rule-out
# columns (bench/ruleout.py, default prior SX10_wnoY1,1,0.3,0) of the seven evidence-sidecar sets,
# and the per-draw power columns of the brewery sidecars (paper/analysis/extract_power.py).
#
#   run_ruleout.sh [JOBS]        (default 3 ruleout.py processes at a time; nice 19)
#
# Inputs: the bench directories of ../02_full_v1 (full_v1_evid), ../03_lowN, ../04_realds and
# ../05_brewery (bench_blbrew = brewery-trained baselines; realds/bench = bwa-trained, for the
# baseline sensitivity). Outputs: ${MARTHE_WORK}/manuscript/ruleout_analysis/ruleout/
# {brewery,bwa}_{full,lowN,realds}.tsv, brewery_realds_blbwa.tsv and brewery_power.tsv, the
# inputs of paper/analysis/ruleout_analysis.py. The published tables were made the same way by
# the final rescoring pass (../../rerun).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
J=${1:-3}
P=SX10_wnoY1,1,0.3,0
BR=$MS/brewery
R=$MS/ruleout_analysis/ruleout; L=$MS/ruleout_analysis/logs; mkdir -p "$R" "$L"
: > "$L/status"
ro() { $N19 $PY "$BENCH/ruleout.py" "$2" -o "$R/$1.tsv" --policies $P > "$L/$1.log" 2>&1; echo "$1 exit $?" >> "$L/status"; }
for s in brewery_full:$BR/full/bench_blbrew brewery_lowN:$BR/lowN/bench_blbrew \
         brewery_realds:$BR/realds/bench_blbrew bwa_full:$MARTHE_WORK/bench/results/full_v1_evid \
         bwa_lowN:$MS/lowN/bench bwa_realds:$MS/realds/bench brewery_realds_blbwa:$BR/realds/bench; do
  while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
  ro "${s%%:*}" "${s#*:}" &
done
wait
# stored power values of the brewery sidecars (prior-independent)
$N19 $PY "$MARTHE_CODE/paper/analysis/extract_power.py" -o "$R/brewery_power.tsv" \
  "$BR/lowN/bench_blbrew" "$BR/full/bench_blbrew" "$BR/realds/bench_blbrew" > "$L/power.log" 2>&1
echo "power exit $?" >> "$L/status"
cat "$L/status"
