#!/bin/bash
# Compare rxry.py with the ORIGINAL scripts (print-statement-only py2->py3 conversion) on small BAMs.
# Single thread, nice 19.  Usage: verify_equiv.sh BAM [BAM...]   (BAMs must be indexed)
# Environment (as bench/common.py): MARTHE_PROJECT = parent of third_party/ and work/ (default:
# the parent of the code directory); PY = Python 3 (default python3), BENCH_SAMTOOLS (default
# samtools), BENCH_RSCRIPT (default Rscript), all from the PATH unless set.  Writes to
# $MARTHE_PROJECT/work/bench_rxry.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${MARTHE_PROJECT:-$(cd "$HERE/../../.." && pwd)}
T=$ROOT/third_party; W=$ROOT/work/bench_rxry; PY=${PY:-python3}; S=${BENCH_SAMTOOLS:-samtools}
R=${BENCH_RSCRIPT:-Rscript}
mkdir -p $W/orig_py3 && cd $W
nice -n 19 $PY -I $HERE/_py2print.py $T/skoglund_ry/ry_compute.py orig_py3/ry_compute.py
nice -n 19 $PY -I $HERE/_py2print.py $T/karyorxry/karyo_RxRy_script.py orig_py3/karyo_RxRy_script.py
for bam in "$@"; do
  b=$(basename $bam .bam); echo "=== $b"
  nice -n 19 $S view -q 30 $bam > $b.q30.sam
  echo "--- ry original:";  nice -n 19 $PY orig_py3/ry_compute.py < $b.q30.sam
  echo "--- ry mine:";      nice -n 19 $PY $HERE/rxry.py ry $bam --minq 30
  for opt in "" "--capture1240k"; do
    echo "--- karyo original $opt:"; nice -n 19 $PY orig_py3/karyo_RxRy_script.py --chr21 $opt < $b.q30.sam
    echo "--- karyo mine $opt:";     nice -n 19 $PY $HERE/rxry.py karyo $bam --minq 30 --chr21 $opt
  done
  # Rx: original R script needs <prefix>.idxstats of the MAPQ>=30 BAM
  nice -n 19 $S view -q 30 -b -o $b.q30.bam $bam && nice -n 19 $S index $b.q30.bam
  nice -n 19 $S idxstats $b.q30.bam > $b.idxstats
  echo "--- rx original:";  nice -n 19 $R $T/mittnik_rx/RX_identifier.R $b 2>&1 | grep -E '^(Rx|95%|\[1\])'
  echo "--- rx mine:";      nice -n 19 $PY $HERE/rxry.py rx $bam --minq 30
done
