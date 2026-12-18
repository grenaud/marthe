#!/bin/bash
# JHM06, SS6004475 and sf12 (baseline-training libraries too large to realign whole): a random
# ~30 M-read subsample (read-name hash, mates kept together; samtools view -s 7.<frac>), then
# brewery to hs37d5, hg38 and t2tv2 with align_one.sh (into ${MARTHE_WORK}/brewery/aligned, as
# the whole-library jobs of align_jobs.tsv). These alignments feed the full-depth brewery calls
# and the brewery-trained baselines (baseline/learn_brewery_baselines.sh).
#
#   subsample_baseline_libs.sh [THREADS]          (default 12 brewery threads; nice 19; resumable)
#
# Source BAMs: placeholders of align_jobs.tsv, resolved through $BAM_MAP.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
T=${1:-12}
B=$MARTHE_WORK/brewery; L=$B/logs_subsample; mkdir -p "$L" "$B/subsampled"
export SORT_T=${SORT_T:-2}
declare -A FRAC=([JHM06]=0.029162 [SS6004475]=0.022608 [sf12]=0.010252)
row() { grep -v '^#' "$HERE/align_jobs.tsv" | awk -F'\t' -v l="$1" '$1=="hs37d5" && $2==l'; }
for lib in JHM06 SS6004475 sf12; do
  IFS=$'\t' read -r _ _ bam _ ss < <(row $lib)
  bam=$(resolve_bam "$lib" "$bam") || continue
  out=$B/subsampled/$lib.bam
  if [ ! -f "$out.done" ]; then
    say "subsample $lib frac=${FRAC[$lib]}" >> "$L/subsample.log"
    $N19 $SAMTOOLS view -b -F 0xF00 -s "7${FRAC[$lib]#0}" -o "$out.tmp" "$bam" && mv "$out.tmp" "$out" \
      && say "$lib: $($SAMTOOLS view -c "$out") records" >> "$L/subsample.log" && touch "$out.done"
  fi
  [ -f "$out.done" ] || { echo "subsample of $lib failed" >&2; continue; }
  for ref in hs37d5 hg38 t2tv2; do
    $N19 "$HERE/align_one.sh" "$ref" "$lib" "$out" "$ss" "$T" > "$L/aln_${ref}_$lib.log" 2>&1 \
      || say "FAILED $ref $lib" >> "$L/failed.txt"
  done
done
say "all done" > "$L/done"
