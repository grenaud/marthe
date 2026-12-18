#!/bin/bash
# Build brewery (https://github.com/grenaud/brewery, version 1.0.2, commit 88d28c8 used in the
# paper) and its indexes of the three references. One thread, nice 19.
#
#   setup_brewery.sh build                  clone into ${MARTHE_PROJECT}/third_party/brewery,
#                                           check out the paper's commit, cmake build, ctest
#   setup_brewery.sh index [REF ...]        brewery index -p ${BREWERY_IDX}/REF of each REF
#                                           (default: hs37d5 hg38 t2tv2; skips finished ones)
#   setup_brewery.sh                        both
#
# References: hs37d5 = $GCREF; hg38 = ${HG38_FA:-${MARTHE_WORK}/refs/hg38_noalt.fa} (GRCh38 without
# ALT contigs); t2tv2 = ${T2T_FA:-${MARTHE_WORK}/refs/T2Tv2.fa} (T2T-CHM13v2.0). Indexes go to
# ${BREWERY_IDX:-${MARTHE_WORK}/brewery/idx}; logs to ${MARTHE_WORK}/brewery/logs. The hs37d5 index
# is the one the benchmarks need; hg38 / t2tv2 serve the full-depth cross-build calls.
# On a Slurm cluster, slurm_index.sh builds the three indexes as an array.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
COMMIT=88d28c8ac1974b8c4aba5fb19c026aa515abe446
SRC=$MARTHE_PROJECT/third_party/brewery
IDX=${BREWERY_IDX:-$MARTHE_WORK/brewery/idx}
LOG=$MARTHE_WORK/brewery/logs; mkdir -p "$LOG" "$IDX"
what=${1:-all}; [ $# -gt 0 ] && shift
fasta_of() {
  case $1 in
    hs37d5) need GCREF; echo "$GCREF" ;;
    hg38)   echo "${HG38_FA:-$MARTHE_WORK/refs/hg38_noalt.fa}" ;;
    t2tv2)  echo "${T2T_FA:-$MARTHE_WORK/refs/T2Tv2.fa}" ;;
    *) echo "unknown reference $1" >&2; return 1 ;;
  esac
}
if [ "$what" = build ] || [ "$what" = all ]; then
  # a system htslib config.h would leak into the vendored htslib build
  unset C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH
  mkdir -p "$(dirname "$SRC")"
  [ -d "$SRC/.git" ] || git clone https://github.com/grenaud/brewery.git "$SRC"
  cd "$SRC"
  git checkout -q "$COMMIT"
  git log -1 --format='%H %cd' > "$LOG/brewery_commit.txt"
  rm -rf "${SRC:?}/build"
  $N19 cmake -S . -B build > "$LOG/cmake.log" 2>&1
  $N19 cmake --build build -j1 > "$LOG/build.log" 2>&1
  (cd build && $N19 ctest > "$LOG/ctest.log" 2>&1) || echo "CTEST FAILED" >> "$LOG/ctest.log"
  ./build/brewery version > "$LOG/version.txt" 2>&1
  echo "built $(cat "$LOG/version.txt" | head -1); set BREWERY=$SRC/build/brewery"
fi
if [ "$what" = index ] || [ "$what" = all ]; then
  refs=${*:-hs37d5 hg38 t2tv2}
  for n in $refs; do
    [ -f "$IDX/$n.done" ] && { echo "$n already indexed"; continue; }
    fa=$(fasta_of "$n")
    $TIMEV $N19 "$BREWERY" index -p "$IDX/$n" "$fa" > "$LOG/index_$n.log" 2>&1 && touch "$IDX/$n.done"
  done
fi
