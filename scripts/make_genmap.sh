#!/usr/bin/env bash
export HOME=/net/well/pool/projects2/gabriel/marthe/work/tmp/genmap_home  # SEQAN_HOME_FIX: GenMap writes ~/.config/seqan otherwise
# e2e mini-genome: hs37d5 chromosomes 21, 22, X, Y; GenMap index + K35/K50 E1 tracks, 1 thread.
set -euo pipefail
W=/net/well/pool/projects2/gabriel/marthe/work/e2e
G=/home/ctools/GenMap-v1.3.0/genmap
FA=$W/ref/hs37d5_21_22_X_Y.fa
N="nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
if [ ! -f $FA.fai ]; then
  $N /home/ctools/bin/samtools faidx /home/databases/genomes/Homo_sapiens/hs37d5/hs37d5.fa 21 22 X Y > $FA
  $N /home/ctools/bin/samtools faidx $FA
fi
[ -d $W/genmap/index ] || $N /usr/bin/time -v -o $W/genmap/index.time $G index --version-check 0 -F $FA -I $W/genmap/index > $W/genmap/index.log 2>&1
for K in 35 50; do
  O=$W/genmap/K${K}_E1
  [ -f $O/hs37d5_21_22_X_Y.genmap.freq8 ] && continue
  mkdir -p $O.tmp
  $N /usr/bin/time -v -o $W/genmap/K${K}_E1.time $G map --version-check 0 -I $W/genmap/index -O $O.tmp -K $K -E 1 -T 1 -r -fs > $W/genmap/K${K}_E1.log 2>&1
  mv $O.tmp $O
done
echo done
