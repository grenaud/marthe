#!/usr/bin/env bash
# e2e mini-genome: hs37d5 chromosomes 21, 22, X, Y; GenMap index + K35/K50 E1 tracks, 1 thread.
# Inputs of tests/test_e2e.py and bench/tests/test_bench_marthe.py.
#
# Environment:
#   MARTHE_E2E_DIR     output directory (default: ../work/e2e next to the code directory)
#   MARTHE_REF_GRCH37  hs37d5.fa (whole genome, indexed); needed only while the mini-genome
#                      FASTA does not exist yet
#   MARTHE_GENMAP      GenMap 1.3.0 binary (default: genmap on the PATH)
#   SAMTOOLS           samtools binary (default: samtools on the PATH)
#   MARTHE_TMP         scratch directory; GenMap writes ~/.config/seqan, so HOME is set to
#                      $MARTHE_TMP/genmap_home (default: the tmp/ directory next to MARTHE_E2E_DIR)
set -euo pipefail
CODE=$(cd "$(dirname "$0")/.." && pwd)
W=${MARTHE_E2E_DIR:-$(dirname "$CODE")/work/e2e}
G=${MARTHE_GENMAP:-genmap}
S=${SAMTOOLS:-samtools}
export HOME=${MARTHE_TMP:-$(dirname "$W")/tmp}/genmap_home  # SEQAN_HOME_FIX: GenMap writes ~/.config/seqan otherwise
mkdir -p "$HOME" "$W/ref" "$W/genmap"
FA=$W/ref/hs37d5_21_22_X_Y.fa
N="nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
if [ ! -f "$FA.fai" ]; then
  REF=${MARTHE_REF_GRCH37:?set MARTHE_REF_GRCH37 to the hs37d5 FASTA}
  $N "$S" faidx "$REF" 21 22 X Y > "$FA"
  $N "$S" faidx "$FA"
fi
[ -d "$W/genmap/index" ] || $N /usr/bin/time -v -o "$W/genmap/index.time" "$G" index --version-check 0 -F "$FA" -I "$W/genmap/index" > "$W/genmap/index.log" 2>&1
for K in 35 50; do
  O=$W/genmap/K${K}_E1
  [ -f "$O/hs37d5_21_22_X_Y.genmap.freq8" ] && continue
  mkdir -p "$O.tmp"
  $N /usr/bin/time -v -o "$W/genmap/K${K}_E1.time" "$G" map --version-check 0 -I "$W/genmap/index" -O "$O.tmp" -K $K -E 1 -T 1 -r -fs > "$W/genmap/K${K}_E1.log" 2>&1
  mv "$O.tmp" "$O"
done
echo done
