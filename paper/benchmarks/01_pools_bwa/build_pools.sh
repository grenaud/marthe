#!/bin/bash
# Build every read pool of a job list with mk_pool.sh (PARALLEL single-threaded jobs, nice 19;
# resumable: existing NAME.npz are skipped).
#
#   build_pools.sh JOBS OUT_DIR [PARALLEL]          (PARALLEL default 3)
#
#   full_v1 / lowN pools (simulations and empirical euploids; Methods "Benchmark"):
#     build_pools.sh pools_full_v1.jobs ${MARTHE_WORK}/bench/sources 6
#   realds pools (empirical samples with known karyotypes; Methods sec:realds):
#     build_pools.sh pools_realds.jobs  ${MARTHE_WORK}/manuscript/realds/sources 3
#   brewery pools (main text; after the alignments of ../05_brewery):
#     build_pools.sh ../05_brewery/pools.jobs ${MARTHE_WORK}/manuscript/brewery/sources 4
#   DRY=1 build_pools.sh ...   only prints the status of every pool (exists / ready / waiting)
#
# JOBS: tab-separated NAME LIBRARY BAM OPTIONS, '#' comments. BAM may use ${MARTHE_DATA} /
# ${MARTHE_WORK} (rendered with ../render_spec.py) or be a placeholder "<...>" for a source the
# repository cannot name (the accession, or "available on request" for 22994): give its path as
# LIBRARY<TAB>/path/to.bam in the file $BAM_MAP. Pools whose BAM cannot be resolved are listed
# and skipped. A rebuilt bundle needs every pool rebuilt (delete the NAME.npz/.json first).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
[ $# -ge 2 ] || { echo "usage: build_pools.sh JOBS OUT_DIR [PARALLEL]" >&2; exit 2; }
J=$1; OUT=$2; P=${3:-3}
mkdir -p "$OUT/logs"
L=$OUT/logs/build_pools.$(basename "$J").list
grep -v '^#' "$J" | grep -v '^[[:space:]]*$' | $PY "$PB/render_spec.py" /dev/stdin \
  | while IFS=$'\t' read -r name lib bam opts; do
      if [ -f "$OUT/$name.npz" ]; then echo "exists  $name" >&2; continue; fi
      b=$(resolve_bam "$lib" "$bam") || { echo "SKIPPED $name (no BAM)" >&2; continue; }
      # not ready: BAM missing or still being written (an alignment step has not finished)
      if [ ! -f "$b" ] || [ -e "$b.tmp.bam" ]; then echo "waiting $name ($b)" >&2; continue; fi
      [ -n "${DRY:-}" ] && { echo "ready   $name" >&2; continue; }
      printf '%s\t%s\t%s\n' "$name" "$b" "$opts"
    done > "$L"
export OUT HERE
xargs -d '\n' -P "$P" -n 1 bash -c \
  'IFS=$'"'"'\t'"'"' read -r n b o <<< "$1"; "$HERE/mk_pool.sh" "$OUT" "$n" "$b" $o' _ < "$L"
say "DONE build_pools $J"
ls -la "$OUT"/wg_*.npz 2>/dev/null
