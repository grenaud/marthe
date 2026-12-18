#!/bin/bash
# Build one read pool (bench/make_source.py: per-read table NAME.npz + metadata NAME.json) from a
# BWA alignment, on the bundle $BUNDLE with GC from $GCREF. One single-threaded job, nice 19.
#
#   mk_pool.sh OUT_DIR NAME BAM [make_source options...]
#
# Resumable: an existing OUT_DIR/NAME.npz is skipped. With --subsample, the subsampled BAM
# OUT_DIR/NAME.bam is kept and reused (--reuse-subsample); the brewery realignment
# (05_brewery) starts from it. Log: OUT_DIR/logs/NAME.log.
# (one script for the full_v1 pools and the realds pools of the original run)
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
need GCREF
[ $# -ge 3 ] || { echo "usage: mk_pool.sh OUT_DIR NAME BAM [make_source options...]" >&2; exit 2; }
out=$1; name=$2; bam=$3; shift 3
mkdir -p "$out/logs"
[ -f "$out/$name.npz" ] && { echo "$name exists"; exit 0; }
extra=(); case " $* " in *" --subsample "*) extra=(--reuse-subsample);; esac
cd "$BENCH" || exit 1
$TIMEV $N19 $PY make_source.py "$bam" --bundle "$BUNDLE" --gc-ref "$GCREF" --name "$name" \
  --out-dir "$out" ${extra[@]+"${extra[@]}"} "$@" > "$out/logs/$name.log" 2>&1
rc=$?
echo "exit $rc $name" >> "$out/logs/$name.log"
exit $rc
