#!/bin/bash
# The stratum-assumption checks of the manuscript (Table S1, 'The stratum assumption' and the
# baseline statistics of the Baseline section). About 10 seconds on one core.
#
#   MARTHE_STRATA_INPUTS=/path/to/strata_inputs BUNDLE=/path/to/hs37d5_E1 \
#       OUTDIR=stratum_assumption_out bash paper/analysis/stratum_assumption/run.sh
#
# MARTHE_STRATA_INPUTS: the staged input folder (stage_inputs.sh; layout in README.md)
# BUNDLE:               the hs37d5 bundle hs37d5_E1(.npz/.json), path without extension
# OUTDIR:               output folder (default ./stratum_assumption_out)
# PY:                   Python with numpy (default python3); MARTHE_CODE: repository root
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${MARTHE_STRATA_INPUTS:?set MARTHE_STRATA_INPUTS to the staged input folder}"
: "${BUNDLE:?set BUNDLE to the hs37d5 bundle (path without extension)}"
export MARTHE_STRATA_INPUTS BUNDLE
export OUTDIR=${OUTDIR:-stratum_assumption_out}
export MARTHE_CODE=${MARTHE_CODE:-$(cd "$HERE/../../.." && pwd)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python3}
mkdir -p "$OUTDIR"
O=$OUTDIR
$PY "$HERE/baseline_stats.py"          > "$O/baseline_stats.out"
$PY "$HERE/separability.py" bwa        > "$O/sep_bwa.out"     2> "$O/sep_bwa.err"
$PY "$HERE/separability.py" brewery    > "$O/sep_brewery.out" 2> "$O/sep_brewery.err"
$PY "$HERE/gc_link.py"                 > "$O/gc_link.out"
$PY "$HERE/pooled_chrom.py"
$PY "$HERE/pooled_chrom_gc.py"
echo "wrote $O"
