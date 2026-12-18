#!/bin/bash
# Realign one BAM with brewery (Methods, Benchmark, "Alignment"): input records without
# secondary / QC-fail / duplicate / supplementary flags (-F 0xF00), base qualities BQ dropped,
# mates collated if paired; brewery aln --adna [--ss-library] with a read group per library;
# only aligned reads kept (samtools view -F 4); coordinate sort; index.
#
#   align_one.sh REF LIB BAM SS THREADS
#     REF  hs37d5 | hg38 | t2tv2 (index ${BREWERY_IDX}/REF, made by setup_brewery.sh)
#     SS   1 = single-stranded library (--ss-library)
#   env  SUBFRAC=0.0292  random read-name subsample before alignment (samtools view -s 7.0292;
#                        mates stay together)
#        ALN_DIR         output root (default ${MARTHE_WORK}/brewery/aligned): ALN_DIR/REF/LIB.bam
#        SORT_T          samtools sort threads (default 4)
#        BREWERY_IDX     index directory (default ${MARTHE_WORK}/brewery/idx)
# Resumable: an existing ALN_DIR/REF/LIB.bam.bai is skipped. BAM may be a placeholder "<...>"
# resolved through $BAM_MAP (../common.sh resolve_bam; key: LIB without a _s0.NNN suffix).
# (one script for align_one.sh, align_one_c01.sh, slurm_align.sh and align_gaps.sh of the
#  original run, which differed only in their output directories)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
[ $# -eq 5 ] || { echo "usage: align_one.sh REF LIB BAM SS THREADS" >&2; exit 2; }
ref=$1; lib=$2; bam=$3; ss=$4; T=$5
IDX=${BREWERY_IDX:-$MARTHE_WORK/brewery/idx}
A=${ALN_DIR:-$MARTHE_WORK/brewery/aligned}
SAM=$SAMTOOLS
bam=$(resolve_bam "${lib%_s0.*}" "$bam")
out=$A/$ref/$lib.bam; mkdir -p "$A/$ref"
[ -f "$out.bai" ] && { echo "done already: $out"; exit 0; }
[ -f "$IDX/$ref.done" ] || { echo "brewery index $ref missing: run setup_brewery.sh index first" >&2; exit 1; }
tmp=$A/tmp/${ref}_${lib}; rm -rf "${tmp:?}"; mkdir -p "$tmp"; export TMPDIR=$tmp
SUBOPT=""; [ -n "${SUBFRAC:-}" ] && [ "$SUBFRAC" != "-" ] && SUBOPT="-s 7${SUBFRAC#0}"
opts="--adna"; [ "$ss" = 1 ] && opts="$opts --ss-library"
# paired if any of the first 1000 records is (view -f 1 | head would scan a whole single-end file)
pe=$($SAM view "$bam" 2>/dev/null | head -1000 | awk 'and($2,1)' | wc -l || true)
echo "$(date) ref=$ref lib=$lib ss=$ss subsample=${SUBFRAC:-none} paired=$([ "$pe" -gt 0 ] && echo yes || echo no) threads=$T"
if [ "$pe" -gt 0 ]; then
  in_cmd() { $SAM view -u -F 0xF00 -x BQ $SUBOPT "$bam" | $SAM collate -u -O - "$tmp/col" ; }   # samtools 1.13: temp prefix is positional
else
  in_cmd() { $SAM view -u -F 0xF00 -x BQ $SUBOPT "$bam" ; }
fi
in_cmd \
 | $N19 "$BREWERY" aln $opts -t "$T" -r "@RG\tID:$lib\tSM:$lib\tLB:$lib" --ubam "$IDX/$ref" - \
 | $SAM view -u -F 4 - \
 | $SAM sort -@ "${SORT_T:-4}" -m 2G -T "$tmp/sort" -o "$out.tmp.bam" -
mv "$out.tmp.bam" "$out"
$SAM index "$out"
rm -rf "${tmp:?}"
echo "$(date) finished $out"
