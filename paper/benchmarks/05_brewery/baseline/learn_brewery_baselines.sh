#!/bin/bash
# Brewery-trained baselines (ALL + leave-one-out) for hs37d5_E1 (Methods, baseline correction;
# main text) -> ${MARTHE_WORK}/manuscript/brewery/baseline/bl/.
#   1. counts of the brewery BAMs of the 15 training libraries (marthe.py call --save-counts,
#      1 thread, nice 19; the call itself is a by-product: baseline/calls/); existing counts are
#      kept. Six of them (BC25, sf12, JHM06, Oase, RISE580, SS6004475) were counted in the
#      original run by the full-depth brewery calls into ${MARTHE_WORK}/counts/brewery_hs37d5;
#      they are made there if missing.
#   2. euploid fits + learn (learn_brewery_loo.py).
# Needs: the whole-library alignments (slurm_align.sh / subsample_baseline_libs.sh) and the
# pool alignments (run_queue.sh, incl. ATP2_s0.11 and irk034_s0.06).
# Cost: ~15 counts x 1-3 min + 15 euploid fits x ~0.5 min + 18 learns x seconds, 1 thread.
# Then: python3 ../make_specs.py --baseline-dir ${MARTHE_WORK}/manuscript/brewery/baseline/bl
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../../common.sh"
BR=$MS/brewery; O=$BR/baseline; mkdir -p "$O/counts" "$O/calls"
OLD=$MARTHE_WORK/counts/brewery_hs37d5; mkdir -p "$OLD"
A=$MARTHE_WORK/brewery/aligned/hs37d5; C=$MARTHE_WORK/brewery/aligned_c01/hs37d5; G=$BR/aligned/hs37d5
count() {   # BAM COUNTS_DIR
  local bam=$1 cd=$2 s; s=$(basename "$bam" .bam)
  [ -f "$cd/$s.counts.npz" ] && return 0
  [ -f "$bam.bai" ] || { echo "not available: $bam"; return 0; }
  echo "$(date) counts $s"
  $N19 $PY "$MARTHE_CODE/marthe.py" call -t 1 --bundle "$BUNDLE" --no-baseline --save-counts "$cd" \
     -o "$O/calls/$s" "$bam" > "$O/calls/$s.log" 2>&1 || echo "FAILED counts $s"
}
for bam in "$A/BC25.bam" "$A/sf12.bam" "$A/JHM06.bam" "$A/Oase.bam" "$A/RISE580.bam" "$A/SS6004475.bam"; do
  count "$bam" "$OLD"
done
for bam in "$C/cth842.bam" "$A/HGDP01224.bam" "$C/wg_Ajv58_s0.22.bam" "$C/wg_Labrana_s0.08.bam" \
           "$C/wg_Bichon_s0.04.bam" "$C/wg_HGDP00868_s0.07.bam" "$C/wg_HGDP00545_s0.03.bam" \
           "$G/ATP2_s0.11.bam" "$G/irk034_s0.06.bam"; do
  count "$bam" "$O/counts"
done
$N19 $PY "$HERE/learn_brewery_loo.py" "$O/bl"
echo "$(date) done"
