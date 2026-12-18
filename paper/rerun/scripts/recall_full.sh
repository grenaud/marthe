#!/bin/bash
# Whole-library marthe calls remade from saved counts (marthe.py call --from-counts) with the
# corrected priors: the 109 full-depth calls of the ancient and published libraries
#   xbuild_all:    75 = 25 bwa libraries x hs37d5 / GRCh38 / T2T (the calls of tab:libs and
#                  libraries.tsv full_depth_*)
#   brewery_calls: 34 = brewery libraries x the same three builds
# each under
#   default = the current CLI default prior (SX10_wnoY1,1,0.3,0)
#   legacy  = marthe.LEGACY_PRIOR_ARGS (--x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1)
# with the original options otherwise (bundle; baseline: the leave-one-out baseline of the build for
# the libraries that have one, else the bundle default; --bins for the brewery calls, as the originals).
#
# The present-day genomes are NOT re-called here: their full-depth calls
# (paper/benchmarks/06_present_day/run.sh stage B) were made after the prior fix, under the default
# prior, and are used as they are (run_all.sh stage 11).
#
# Outputs: OUT/<prior>/{xbuild_all/<build>_<lib>, brewery_calls/<build>/<lib>}.{summary,marthe}.tsv
# and .log; resumable (an existing .summary.tsv is skipped); failures listed in OUT/failed.txt.
#
#   recall_full.sh OUT [J] [LIMIT]    J parallel single-thread jobs (default 8); LIMIT: only the first
#                                     LIMIT jobs (smoke test).  DRY=1: write OUT/jobs.txt only.
#
# Inputs (under $MARTHE_WORK; override with the variables in brackets):
#   counts/<bundle>/<lib>[._-]*counts.npz      bwa counts of the 25 libraries   [COUNTS]
#   counts/brewery_<build>/<lib>.counts.npz    brewery counts                    [COUNTS]
#   bundles/{hs37d5_E1,hg38_E1,t2tv2_E1x}      bundles                           [BUNDLES]
#   runs/acen/loo/bl, runs/xbuild_real/bl/{hg38,t2t}/bl   leave-one-out baselines [LOO_HS37D5,
#                                                                               LOO_HG38, LOO_T2T]
# Environment: MARTHE_CODE (default: three levels above this file), MARTHE_WORK, PY (default python3).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${MARTHE_CODE:=$(cd "$HERE/../../.." && pwd)}"
: "${MARTHE_WORK:?set MARTHE_WORK (see paper/env.example.sh)}"
: "${PY:=python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=${1:?usage: recall_full.sh OUT [J] [LIMIT]}; J=${2:-8}; LIMIT=${3:-0}
W=$MARTHE_WORK
COUNTS=${COUNTS:-$W/counts}; BUNDLES=${BUNDLES:-$W/bundles}
M="nice -n 19 $PY $MARTHE_CODE/marthe.py call -t 1"
LEG="--x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1"
# the 25 libraries of the bwa whole-library calls: with a leave-one-out baseline (REAL) or with the
# bundle's default baseline (ENA trisomies)
REAL="22994 Ajv58 ATP2 BC25 Bichon cth842 HGDP00545 HGDP00868 HGDP01224 irk034 JHM06 Labrana Oase prs012WGC RISE580 sf12 SS6004475"
ENA="HKI002 LAZ019 YUN039 CRU001 ERE004 CRU024 CRU013 PN07"
declare -A BUN=([hs37d5]=hs37d5_E1 [hg38]=hg38_E1 [t2t]=t2tv2_E1x [t2tv2]=t2tv2_E1x)
declare -A LOO=([hs37d5]=${LOO_HS37D5:-$W/runs/acen/loo/bl} [hg38]=${LOO_HG38:-$W/runs/xbuild_real/bl/hg38/bl}
                [t2t]=${LOO_T2T:-$W/runs/xbuild_real/bl/t2t/bl} [t2tv2]=${LOO_T2T:-$W/runs/xbuild_real/bl/t2t/bl})
JOBS=$OUT/jobs.txt; mkdir -p "$OUT"; : > "$JOBS"
for pr in default legacy; do
  P=$OUT/$pr; [ $pr = legacy ] && X="$LEG" || X=""
  mkdir -p $P/xbuild_all $P/brewery_calls/{hs37d5,hg38,t2tv2}
  # xbuild_all (bwa): one call per build x library, from its counts cache
  for b in hs37d5 hg38 t2t; do
    for lib in $REAL $ENA; do
      c=$(ls $COUNTS/${BUN[$b]}/${lib}[._-]*counts.npz $COUNTS/${BUN[$b]}/${lib}.counts.npz 2>/dev/null | head -1)
      [ -z "$c" ] && { echo "MISSING counts: $b $lib" >&2; continue; }
      bl=""; case " $REAL " in *" $lib "*) bl="--baseline ${LOO[$b]}/$lib.baseline.npz";; esac
      o=$P/xbuild_all/${b}_$lib
      echo "$o|$M $X --bundle $BUNDLES/${BUN[$b]} $bl --from-counts $c -o $o > $o.log 2>&1" >> "$JOBS"
    done
  done
  # brewery calls: every library with saved brewery counts
  for ref in hs37d5 hg38 t2tv2; do
    for c in $COUNTS/brewery_$ref/*.counts.npz; do
      [ -e "$c" ] || continue
      lib=$(basename $c .counts.npz); o=$P/brewery_calls/$ref/$lib
      bl=${LOO[$ref]}/$lib.baseline.npz; [ -f $bl ] && blopt="--baseline $bl" || blopt=""
      echo "$o|$M $X --bins --bundle $BUNDLES/${BUN[$ref]} $blopt --from-counts $c -o $o > $o.log 2>&1" >> "$JOBS"
    done
  done
done
n=$(wc -l < "$JOBS"); [ "$LIMIT" -gt 0 ] && n=$LIMIT
echo "[$(date '+%F %T')] recall_full: $n jobs, $J at a time -> $OUT"
[ "${DRY:-0}" = 1 ] && { echo "DRY=1: job list only ($JOBS)"; exit 0; }
head -n $n "$JOBS" | {
  while IFS='|' read -r o c; do
    [ -f $o.summary.tsv ] && continue
    while [ $(jobs -rp | wc -l) -ge $J ]; do wait -n; done
    ( eval "$c" || echo "FAILED $o" >> "$OUT/failed.txt" ) &
  done
  wait
}
echo "[$(date '+%F %T')] recall_full done; failed: $(cat "$OUT/failed.txt" 2>/dev/null | wc -l)"
