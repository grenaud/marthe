#!/bin/bash
# Reads of the four present-day Coriell cell lines (Methods, last paragraph of "Downsampled
# empirical samples with known karyotypes"; table tab:modern), whole-genome sequencing, open
# access from the ENA FASTQ mirror:
#   GM04616 (47,XX,+21)  SRR6676163 (PRJNA433107, Teder et al. 2018), single-end, first 5 M reads
#   GM01359 (47,XY,+18)  SRR6676168 (PRJNA433107, sample "T21-0" = 100 % GM01359), first 5 M reads
#   GM03330 (47,XY,+13)  ERR14800371 (PRJEB87628, De La Vega et al. 2025), PCR-free NovaSeq PE 150,
#                        454,466,600 pairs. The ENA FASTQ is derived from a coordinate-sorted BAM,
#                        so the first reads are NOT a random sample: both files (about 40 GB) are
#                        streamed once and a uniform random 1.1 % of the pairs is kept (gawk
#                        srand(11); about 5.0 M pairs; only the sample is stored, about 1 GB).
#                        Validation: every input pair seen, R1/R2 names match. EBI drops long
#                        transfers, so the files are streamed with rstream.py (resumes with HTTP
#                        Range requests from the last byte written).
#   NA16595 (46,XX,del(5)(p15.2p14.2))  SRR6061308 (Zhou et al. 2018), NextSeq PE, first 5 M pairs
# The file names are those of 06_present_day/samples.tsv; present_day_md5.txt holds the md5 sums
# of the files used in the paper (the GM03330 sample depends on the awk random generator: gawk 5
# was used). Each file is validated (read count) and retried; FETCH_DONE marks success.
#
#   fetch_present_day.sh  >> $MARTHE_DATA/modern_wgs/fetch.log    (resumable)
# (merges the two fetch scripts of the original run, data/modern_aneuploid and data/modern_wgs;
#  the GM10179 files of the first script were not used in the paper and are not fetched)
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
D=$MARTHE_DATA/modern_wgs; mkdir -p "$D"; cd "$D" || exit 1
E=https://ftp.sra.ebi.ac.uk/vol1/fastq
part() { # URL OUT NREADS: first NREADS records of a (single-end or one-mate) FASTQ
  local try
  for try in $(seq 1 20); do
    if [ -s "$2" ] && [ "$(zcat "$2" | wc -l)" -eq $((4*$3)) ]; then echo "$(date) ok $2 ($3 reads)"; return 0; fi
    curl -sS --retry 5 --retry-delay 20 "$1" | zcat 2>/dev/null | head -n $((4*$3)) | gzip -1 > "$2.tmp"; mv "$2.tmp" "$2"
    sleep 120
  done; echo "$(date) FAILED $2"; return 1; }
sample_pairs() { # URL1 URL2 OUT1 OUT2 NPAIRS_TOTAL FRACTION SEED: uniform random pairs of a whole run
  local u1=$1 u2=$2 o1=$3 o2=$4 n=$5 p=$6 seed=$7 try
  for try in $(seq 1 3); do
    if [ -s "$o1" ] && [ -s "$o2" ] && [ -s "$o1.seen" ] && [ "$(cat "$o1.seen")" = "$n 0" ]; then
      echo "$(date) ok $o1 ($(zcat "$o1" | awk 'END{print NR/4}') sampled pairs of $n)"
      echo "$(date) ok $o2 (paired)"; return 0; fi
    rm -f "$o1.tmp" "$o2.tmp" "$o1.seen"
    paste <($PY -I "$HERE/rstream.py" "$u1" | zcat | paste - - - -) \
          <($PY -I "$HERE/rstream.py" "$u2" | zcat | paste - - - -) \
    | awk -F'\t' -v p="$p" -v seed="$seed" -v z1="gzip -1 > $o1.tmp" -v z2="gzip -1 > $o2.tmp" -v seen="$o1.seen" '
        BEGIN { srand(seed) }
        { a=$1; b=$5; sub(/[ \/].*$/, "", a); sub(/[ \/].*$/, "", b); if (a != b) bad++
          if (rand() < p) { print $1 "\n" $2 "\n" $3 "\n" $4 | z1; print $5 "\n" $6 "\n" $7 "\n" $8 | z2 } }
        END { close(z1); close(z2); print NR, bad+0 > seen }'
    if [ "$(cat "$o1.seen" 2>/dev/null)" = "$n 0" ]; then mv "$o1.tmp" "$o1"; mv "$o2.tmp" "$o2"; else
      echo "$(date) retry $o1: seen/bad = $(cat "$o1.seen" 2>/dev/null)"; sleep 300; fi
  done; echo "$(date) FAILED $o1"; return 1; }
ok=1
part $E/SRR667/003/SRR6676163/SRR6676163.fastq.gz GM04616_T21.SRR6676163.5M.fastq.gz 5000000 || ok=0
part $E/SRR667/008/SRR6676168/SRR6676168.fastq.gz GM01359_T18.SRR6676168.5M.fastq.gz 5000000 || ok=0
part $E/SRR606/008/SRR6061308/SRR6061308_1.fastq.gz NA16595_del5p.SRR6061308_1.5M.fastq.gz 5000000 || ok=0
part $E/SRR606/008/SRR6061308/SRR6061308_2.fastq.gz NA16595_del5p.SRR6061308_2.5M.fastq.gz 5000000 || ok=0
sample_pairs $E/ERR148/071/ERR14800371/ERR14800371_1.fastq.gz $E/ERR148/071/ERR14800371/ERR14800371_2.fastq.gz \
  GM03330_T13.ERR14800371_1.sub.fastq.gz GM03330_T13.ERR14800371_2.sub.fastq.gz 454466600 0.011002 11 || ok=0
if [ $ok = 1 ]; then
  md5sum -- *.fastq.gz > md5.txt
  if diff -q <(sort -k2 md5.txt) <(sort -k2 "$HERE/present_day_md5.txt") > /dev/null; then
    echo "$(date) md5 sums equal those of the paper"
  else
    echo "$(date) NOTE: md5 sums differ from present_day_md5.txt (see md5.txt)"
  fi
  echo "$(date) fetch done"; touch FETCH_DONE
else
  echo "$(date) some files FAILED"
fi
