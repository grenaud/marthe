#!/bin/bash
# hs37d5 brewery realignments of the benchmark read pools (main text): every line of
# align_queue.tsv with align_one.sh, LANES at a time (default 2 lanes x 7 brewery threads +
# 1 sort thread each; nice 19; resumable). Needs the bwa pool BAMs of ../01_pools_bwa
# (${MARTHE_WORK}/bench/sources/wg_*.bam), the ENA BAMs of ../00_data and setup_brewery.sh index.
#
#   run_queue.sh [LANES] [THREADS]
#
# Logs: ${MARTHE_WORK}/brewery/logs_queue/{aln_hs37d5_<LIB>.log, runner.log, failed.txt}.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
LANES=${1:-2}; T=${2:-7}
L=$MARTHE_WORK/brewery/logs_queue; mkdir -p "$L"
export SORT_T=${SORT_T:-1} L T HERE
say "start" >> "$L/runner.log"
one() {   # LIB BAM SS SUBFRAC OUT_DIR
  local lib=$1 bam=$2 ss=$3 sub=$4 dir=$5
  SUBFRAC=$sub ALN_DIR=$dir nice -n 19 "$HERE/align_one.sh" hs37d5 "$lib" "$bam" "$ss" "$T" \
    > "$L/aln_hs37d5_$lib.log" 2>&1 \
    && echo "$(date) ok $lib" >> "$L/runner.log" || echo "$(date) FAILED $lib" >> "$L/failed.txt"
}
export -f one
grep -v '^#' "$HERE/align_queue.tsv" | $PY "$PB/render_spec.py" /dev/stdin \
  | xargs -d '\n' -P "$LANES" -n 1 bash -c 'IFS=$'"'"'\t'"'"' read -r a b c d e <<< "$1"; one "$a" "$b" "$c" "$d" "$e"' _
say "all done" >> "$L/runner.log"; touch "$L/done"
