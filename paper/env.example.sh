# Shared environment of every script under paper/ (benchmarks, analysis, figures, rerun).
# Copy this file, edit the paths marked EDIT, then `source` it before running any step:
#
#   cp paper/env.example.sh my_env.sh && $EDITOR my_env.sh && source my_env.sh
#
# Specs that contain paths are written as ${MARTHE_WORK}/... and are rendered with
# paper/benchmarks/render_spec.py, which substitutes these variables and fails on unset ones.

# --- locations -------------------------------------------------------------------------------
# repository root (scripts default it from their own location when it is unset)
export MARTHE_CODE=${MARTHE_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
# EDIT: working directory for read pools, bundles, baselines and benchmark outputs. The scripts
# keep the layout of the original run below it (bench/sources, manuscript/realds, brewery, ...).
export MARTHE_WORK=${MARTHE_WORK:-/path/to/work}
# EDIT: the extracted results archive marthe-2.0.0-results/ (doi:10.5281/zenodo.25254250)
export MARTHE_RESULTS=${MARTHE_RESULTS:-/path/to/marthe-2.0.0-results}
# downloaded public read data (paper/benchmarks/00_data writes here)
export MARTHE_DATA=${MARTHE_DATA:-$MARTHE_WORK/data}
# parent of third_party/ (ChASM R library, ChASM_RAnalyses panel, brewery source); bench/ reads
# third_party from here (bench/common.py). Default: the parent of the repository.
export MARTHE_PROJECT=${MARTHE_PROJECT:-$(dirname "$MARTHE_CODE")}

# --- binaries ----------------------------------------------------------------------------------
# EDIT: Python 3.8 with numpy, scipy, pysam and the versions of paper/requirements.txt
export PY=${PY:-python3}
export SAMTOOLS=${SAMTOOLS:-samtools}          # 1.13 in the paper
export BWA=${BWA:-bwa}                         # 0.7.17 in the paper
export BREWERY=${BREWERY:-$MARTHE_PROJECT/third_party/brewery/build/brewery}   # 1.0.2
# bench/ uses these names for samtools and the R library of RChASM
export BENCH_SAMTOOLS=${BENCH_SAMTOOLS:-$SAMTOOLS}
export BENCH_R_LIBS=${BENCH_R_LIBS:-$MARTHE_PROJECT/third_party/Rlib}

# --- reference and bundle ----------------------------------------------------------------------
# EDIT: hs37d5 FASTA (1000 Genomes phase 2 reference) and its BWA index prefix
export GCREF=${GCREF:-/path/to/hs37d5.fa}
export BWAIDX=${BWAIDX:-$GCREF}
# marthe bundle (doi:10.5281/zenodo.25254250: hs37d5_E1.npz + .json); the benchmark specs
# expect it at ${MARTHE_WORK}/bundles/hs37d5_E1
export BUNDLE=${BUNDLE:-$MARTHE_WORK/bundles/hs37d5_E1}

# --- resources ---------------------------------------------------------------------------------
# one BLAS thread per process (every step sets its own process count); temporary files and the
# matplotlib cache inside the working directory
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${MARTHE_TMP:-$MARTHE_WORK/tmp}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$TMPDIR/mpl}
