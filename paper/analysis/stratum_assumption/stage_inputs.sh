#!/bin/bash
# Copy the inputs of the stratum-assumption checks from the working directory of the published
# run into a self-contained input folder (layout in README.md), named by library short name,
# and write SOURCES.tsv (source path relative to MARTHE_WORK and md5 of every file).
#
#   MARTHE_WORK=/path/to/work bash stage_inputs.sh DEST
#
# DEST must not exist yet or be empty. The bundle itself (hs37d5_E1.npz/.json, 220 MB, on
# Zenodo) is not copied: give it to run.sh with BUNDLE.
set -eu
: "${MARTHE_WORK:?set MARTHE_WORK to the working directory of the published run}"
DEST=${1:?usage: stage_inputs.sh DEST}
if [ -e "$DEST" ] && [ -n "$(ls -A "$DEST")" ]; then
    echo "stage_inputs.sh: $DEST is not empty; give a new folder" >&2
    exit 1
fi
W=$MARTHE_WORK
C_BWA=counts/hs37d5_E1                      # BWA counts of the training libraries
C_BR1=counts/brewery_hs37d5                 # brewery counts (full libraries)
C_BR2=manuscript/brewery/baseline/counts    # brewery counts (subsampled before counting)
LOO_BWA=runs/acen/loo/bl                    # leave-one-out baselines, BWA
LOO_BR=manuscript/brewery/baseline/bl       # leave-one-out baselines, brewery

# short name, BWA counts file stem, brewery counts file stem (relative to MARTHE_WORK)
LIBS="
Oase      $C_BWA/Oase.hg19.flt.sort.rmdup.realign.md            $C_BR1/Oase
RISE580   $C_BWA/RISE580.sort.rmdup.realign.md                  $C_BR1/RISE580
BC25      $C_BWA/BC25.flt.sort.rmdup.realign.L30.md             $C_BR1/BC25
cth842    $C_BWA/cth842_all.merged.hs37d5.fa.cons.90perc        $C_BR2/cth842
HGDP01224 $C_BWA/HGDP01224.flt.sort.rmdup.realign.md            $C_BR2/HGDP01224
Ajv58     $C_BWA/Ajv58.hg19.flt.sort.rmdup.realign.md           $C_BR2/wg_Ajv58_s0.22
Labrana   $C_BWA/Labrana.hg19.flt.sort.rmdup.realign.md         $C_BR2/wg_Labrana_s0.08
ATP2      $C_BWA/ATP2.merged.hs37d5.fa.cons.90perc              $C_BR2/ATP2_s0.11
HGDP00868 $C_BWA/HGDP00868.hg19.flt.sort.rmdup.realign.md       $C_BR2/wg_HGDP00868_s0.07
Bichon    $C_BWA/Bichon.hg19.sort.rmdup.IR.q30.mapDamage.fix    $C_BR2/wg_Bichon_s0.04
irk034    $C_BWA/irk034_merged.hs37d5.fa.cons.90perc            $C_BR2/irk034_s0.06
HGDP00545 $C_BWA/HGDP00545.flt.sort.rmdup.realign.md            $C_BR2/wg_HGDP00545_s0.03
JHM06     $C_BWA/JHM06.hg19.flt.sort.rmdup.realign.md           $C_BR1/JHM06
SS6004475 $C_BWA/SS6004475.flt.sort.dedup.rg                    $C_BR1/SS6004475
sf12      $C_BWA/sf12_90perc_libr_160201.merge.hs37d5.fa        $C_BR1/sf12
"

mkdir -p "$DEST"/counts_bwa "$DEST"/counts_brewery "$DEST"/loo_bwa "$DEST"/loo_brewery \
         "$DEST"/baselines
MAN="$DEST/SOURCES.tsv"
printf 'file\tsource_relative_to_MARTHE_WORK\tmd5\n' > "$MAN"
put() {   # put SOURCE(relative to W) TARGET(relative to DEST)
    cp -p "$W/$1" "$DEST/$2"
    printf '%s\t%s\t%s\n' "$2" "$1" "$(md5sum < "$DEST/$2" | cut -d' ' -f1)" >> "$MAN"
}
echo "$LIBS" | while read -r lib bwa brew; do
    [ -n "$lib" ] || continue
    put "$bwa.counts.npz"           "counts_bwa/$lib.counts.npz"
    put "$brew.counts.npz"          "counts_brewery/$lib.counts.npz"
    put "$LOO_BWA/$lib.baseline.npz" "loo_bwa/$lib.baseline.npz"
    put "$LOO_BR/$lib.baseline.npz"  "loo_brewery/$lib.baseline.npz"
done
# shipped baselines (identical to the files of doi:10.5281/zenodo.25254250)
put zenodo/data/bundles/hs37d5_E1.baseline.npz         baselines/hs37d5_E1.baseline.npz
put zenodo/data/bundles/hs37d5_E1.brewery.baseline.npz baselines/hs37d5_E1.brewery.baseline.npz
# optional: the earlier BWA baseline that still had the centromere bins (gc_link.py lists its
# largest bins and whether they are in the model bin set)
put bundles/hs37d5_E1.baseline.npz.v2_with_acen        baselines/hs37d5_E1.with_acen.baseline.npz
echo "staged $(($(wc -l < "$MAN") - 1)) files in $DEST"
