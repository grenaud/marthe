# Sourced by the scripts of 06_present_day (not executable on its own): the shared environment
# (../common.sh) plus the locations of the present-day genomes (BWA only; every write inside
# ${MARTHE_WORK}/manuscript/modern_wgs).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common.sh"
export MD=$MARTHE_WORK/manuscript/modern_wgs          # output root
export DATA=$MARTHE_DATA/modern_wgs                   # reads of ../00_data/fetch_present_day.sh
export SAM=$SAMTOOLS
need GCREF BWAIDX
# truncated-read class caches (marthe --cache / spec "cache"): the bundle's existing caches are
# linked here, new read lengths are computed and written here (never next to the bundle)
export MCACHE=$MD/cache
mkdir -p "$MCACHE"
for _c in "$BUNDLE".trunc_R*.npz; do
  [ -e "$_c" ] && [ ! -e "$MCACHE/$(basename "$_c")" ] && ln -s "$_c" "$MCACHE/"
done
unset _c
