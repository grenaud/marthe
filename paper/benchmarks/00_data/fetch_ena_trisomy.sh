#!/bin/bash
# Download the ENA BAMs of the eight trisomic libraries (Methods, "Downsampled empirical samples
# with known karyotypes"; Table tab:libs): runs ERR12448916-ERR12448922 (project PRJEB71003,
# Rohrlach et al. 2024) and ERR4304572 (PN07, project PRJEB36854, Cassidy et al. 2020).
# Every file of ena_manifest.tsv (RUN ALIAS URL MD5 FILE) is downloaded with curl (resumable)
# and checked against its md5; a file already present with the right md5 is skipped.
#
#   fetch_ena_trisomy.sh        -> $MARTHE_DATA/empirical_t21/downloads/<RUN>/<FILE>   (~9.2 GB)
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
D=$MARTHE_DATA/empirical_t21; mkdir -p "$D"; cd "$D" || exit 1
sort -t$'\t' -k1,1 "$HERE/ena_manifest.tsv" | while IFS=$'\t' read -r run alias url md5 f; do
  dir=downloads/$run; mkdir -p "$dir"
  if [ -f "$dir/$f" ] && [ "$(md5sum < "$dir/$f" | cut -d' ' -f1)" = "$md5" ]; then echo "OK (cached) $run $f"; continue; fi
  $N19 curl -sS --retry 5 -C - -o "$dir/$f" "https://$url" || { echo "FAIL download $run $f"; continue; }
  got=$($N19 md5sum < "$dir/$f" | cut -d' ' -f1)
  [ "$got" = "$md5" ] && echo "OK $run $alias $f" || echo "FAIL md5 $run $f"
done
echo ALLDONE
