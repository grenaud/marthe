#!/bin/bash
# bwa alignment of the present-day aneuploid genomes (samples.tsv), one sample per call:
#   align.sh SAMPLE THREADS
# Reads: ${MARTHE_DATA}/modern_wgs (../00_data/fetch_present_day.sh); output root
# ${MARTHE_WORK}/manuscript/modern_wgs (MD below).
# bwa mem 0.7.17 (default options; R1 R2 for paired-end; -R read group ID=LB=run accession,
# SM=sample, PL=ILLUMINA) on hs37d5 (BWA index $BWAIDX), unmapped
# reads dropped (samtools view -F 4), coordinate sort, index -> aligned/bwa/SAMPLE.bam.
# Duplicates, as the inputs of the bwa benchmark pools: paired-end libraries get samtools
# fixmate -m + markdup (duplicates FLAGGED, not removed: marthe and make_source exclude flagged
# duplicates; marthe never deduplicates paired-end data by position itself, as for the
# duplicate-marked HGDP/SGDP inputs of the bwa pools); single-end: no flags (marthe's automatic
# 5'-position/strand/length deduplication, as for the single-end aDNA libraries) -- markdup is
# run only to report the duplicate rate and its output BAM is discarded.  Several libraries of
# a sample are aligned separately (own insert-size estimate, own duplicate marking) and merged
# (read groups kept).  Input reads per library = sum of bwa's "Processed N reads" -> .nreads.
# Resumable: a finished BAM (.bai) is skipped.  Env NREADS=n: sanity mode, first n reads
# (pairs) of each library, outputs under sanity/ instead of the main tree.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env_present_day.sh"
sample=$1; T=${2:-12}
if [ -n "${NREADS:-}" ]; then R=$MD/sanity; else R=$MD; fi
ST=${SAMPLES_TSV:-$HERE/samples.tsv}
A=$R/aligned/bwa; mkdir -p $A $R/logs $R/tmp
libs=$(awk -F'\t' -v s=$sample '$1==s{print $2}' $ST)
[ -n "$libs" ] || { echo "unknown sample $sample" >&2; exit 2; }
field() { awk -v l=$1 -v c=$2 -F'\t' '$2==l{print $c}' $ST; }
rgline() { printf '@RG\\tID:%s\\tSM:%s\\tLB:%s\\tPL:ILLUMINA' $1 $sample $1; }
fq() { if [ -n "${NREADS:-}" ]; then { zcat $1 || true; } | head -n $((4*NREADS)); else zcat $1; fi; }

align_lib() {   # LIB OUT
  local lib=$1 out=$2 r1 r2 tmp
  [ -f $out.bai ] && { echo "done already: $out"; return 0; }
  r1=$DATA/$(field $lib 3); r2=$(field $lib 4)
  tmp=$R/tmp/bwa_$lib; rm -rf "${tmp:?}"; mkdir -p $tmp
  echo "$(date) bwa $lib paired=$([ "$r2" = - ] && echo 0 || echo 1) threads=$T"
  if [ "$r2" = "-" ]; then
    nice -n 19 $BWA mem -t $T -R "$(rgline $lib)" $BWAIDX <(fq $r1) 2> $out.bwa.log \
      | nice -n 19 $SAM view -u -F 4 - | nice -n 19 $SAM sort -m 2G -T $tmp/sort -o $out.tmp.bam -
    # duplicate rate only (SE: no flags kept, marthe deduplicates by 5' position itself)
    nice -n 19 $SAM markdup -T $tmp/md -s $out.tmp.bam $tmp/stats_only.bam 2> $out.markdup.txt
  else
    nice -n 19 $BWA mem -t $T -R "$(rgline $lib)" $BWAIDX <(fq $r1) <(fq $DATA/$r2) 2> $out.bwa.log \
      | nice -n 19 $SAM fixmate -m - - | nice -n 19 $SAM view -u -F 4 - \
      | nice -n 19 $SAM sort -m 2G -T $tmp/sort -o $tmp/sorted.bam -
    nice -n 19 $SAM markdup -T $tmp/md -s $tmp/sorted.bam $out.tmp.bam 2> $out.markdup.txt
  fi
  grep -o 'Processed [0-9]* reads' $out.bwa.log | awk '{n+=$2} END{print n+0}' > $out.nreads
  mv $out.tmp.bam $out; nice -n 19 $SAM index $out; rm -rf "${tmp:?}"
  echo "$(date) finished $out ($(cat $out.nreads) input reads)"
}

final=$A/$sample.bam
[ -f $final.bai ] && { echo "done already: $final"; exit 0; }
nl=$(echo $libs | wc -w)
if [ $nl = 1 ]; then
  align_lib $libs $final
else
  mkdir -p $A/libs; parts=()
  for lib in $libs; do align_lib $lib $A/libs/$lib.bam; parts+=($A/libs/$lib.bam); done
  nice -n 19 $SAM merge -f $final.tmp.bam "${parts[@]}"; mv $final.tmp.bam $final
  nice -n 19 $SAM index $final
  echo "$(date) merged $final from $nl libraries"
fi
nice -n 19 $SAM flagstat $final > $final.flagstat.txt
