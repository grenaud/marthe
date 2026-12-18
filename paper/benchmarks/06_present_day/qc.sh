#!/bin/bash
# Alignment QC of one sample (bwa) -> <root>/qc/bwa_<SAMPLE>.tsv (one row): input reads (bwa
# "Processed" reads, summed over libraries), primary mapped reads kept (-F 4 output), mapping
# rate, duplicate rate (samtools markdup -s: PE = flagged in the BAM; SE = stats only, not
# flagged), MAPQ >= 30 fraction, proper-pair fraction (PE), fragment length summary (PE: |TLEN|
# of read 1 of proper, MAPQ >= 30, non-duplicate pairs; SE: aligned read length of MAPQ >= 30
# reads, a lower bound when the read is at the maximum length = truncated) and the fraction of
# SE reads at the maximum read length.
#   qc.sh SAMPLE        (env NREADS: sanity tree; SAMPLES_TSV: sample table)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env_present_day.sh"
sample=$1; al=bwa
if [ -n "${NREADS:-}" ]; then R=$MD/sanity; else R=$MD; fi
ST=${SAMPLES_TSV:-$HERE/samples.tsv}
A=$R/aligned/$al; bam=$A/$sample.bam; mkdir -p $R/qc; out=$R/qc/${al}_$sample.tsv
libs=$(awk -F'\t' -v s=$sample '$1==s{print $2}' $ST)
if [ $(echo $libs | wc -w) = 1 ]; then pre=($A/$sample.bam); else pre=(); for l in $libs; do pre+=($A/libs/$l.bam); done; fi
nin=0; dt=0; dd=0
for p in "${pre[@]}"; do
  nin=$((nin + $(cat $p.nreads)))
  # markdup -s: READ - EXCLUDED = reads examined; DUPLICATE TOTAL = duplicates among them
  read t d < <(awk -F: '{gsub(/^ +| +$/,"",$1); gsub(/ /,"",$2); v[$1]=$2}
                  END{print v["READ"]-v["EXCLUDED"], v["DUPLICATE TOTAL"]+0}' $p.markdup.txt)
  dt=$((dt + t)); dd=$((dd + d))
done
nice -n 19 $SAM view -F 0x900 $bam | awk -v OFS='\t' -v s=$sample -v al=$al -v nin=$nin -v dt=$dt -v dd=$dd '
  { n++; f=$2; q=$5; pe=and(f,1); if (and(f,1024)) d++; if (q>=30) q30++; if (pe) { npe++; if (and(f,2)) pp++ }
    if (pe) { if (and(f,2) && and(f,64) && !and(f,1024) && q>=30 && $9!=0) { t=($9<0?-$9:$9); h[t]++; m++ } }
    else { L=length($10); if (L>maxl) maxl=L; rl[L]++; if (q>=30) { h[L]++; m++ } } }
  END { mean=0; c=0; q10=q50=q90=""; for (k=0;k<=100000;k++) if (k in h) { c+=h[k]; mean+=k*h[k];
          if (q10=="" && c>=0.1*m) q10=k; if (q50=="" && c>=0.5*m) q50=k; if (q90=="" && c>=0.9*m) q90=k }
        print "sample","aligner","input_reads","mapped_primary","mapping_rate","dup_rate_markdup","dup_flagged","mapq30","proper_pair",
              "frag_basis","frag_n","frag_q10","frag_median","frag_mean","frag_q90","se_max_readlen","se_frac_at_max"
        print s, al, nin, n, sprintf("%.4f", n/nin), (dt ? sprintf("%.4f", dd/dt) : "NA"), sprintf("%.4f", d/n),
              sprintf("%.4f", q30/n), (npe ? sprintf("%.4f", pp/npe) : "NA"), (npe ? "PE_|TLEN|" : "SE_readlen"), m, q10, q50,
              sprintf("%.1f", mean/(m?m:1)), q90, (npe ? "NA" : maxl), (npe ? "NA" : sprintf("%.4f", rl[maxl]/(n-npe))) }' > $out.tmp
mv $out.tmp $out; cat $out
