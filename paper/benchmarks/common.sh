# Sourced by every shell script under paper/benchmarks (not executable on its own).
# Checks the shared environment of paper/env.example.sh and fills the defaults that can be
# derived; defines a few helpers.
_pb_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MARTHE_CODE=${MARTHE_CODE:-$(cd "$_pb_here/../.." && pwd)}
: "${MARTHE_WORK:?set MARTHE_WORK (edit and source paper/env.example.sh)}"
export MARTHE_DATA=${MARTHE_DATA:-$MARTHE_WORK/data}
export MARTHE_PROJECT=${MARTHE_PROJECT:-$(dirname "$MARTHE_CODE")}
export PY=${PY:-python3} SAMTOOLS=${SAMTOOLS:-samtools} BWA=${BWA:-bwa}
export BREWERY=${BREWERY:-$MARTHE_PROJECT/third_party/brewery/build/brewery}
export BENCH_SAMTOOLS=${BENCH_SAMTOOLS:-$SAMTOOLS}
export BENCH_R_LIBS=${BENCH_R_LIBS:-$MARTHE_PROJECT/third_party/Rlib}
export BUNDLE=${BUNDLE:-$MARTHE_WORK/bundles/hs37d5_E1}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${MARTHE_TMP:-$MARTHE_WORK/tmp}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$TMPDIR/mpl}
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"

PB=$MARTHE_CODE/paper/benchmarks          # this directory
BENCH=$MARTHE_CODE/bench                  # the benchmark harness
MS=$MARTHE_WORK/manuscript                # outputs of the manuscript benchmarks
N19="nice -n 19"
if [ -x /usr/bin/time ]; then TIMEV="/usr/bin/time -v"; else TIMEV=""; fi   # resource log

say() { echo "[$(date '+%F %T')] $*"; }

# render_spec TEMPLATE OUT: substitute ${VAR} from the environment (fails on unset variables)
render_spec() { mkdir -p "$(dirname "$2")" && $PY "$PB/render_spec.py" "$1" -o "$2"; }

# need VAR...: fail unless every named variable is set
need() { local v; for v in "$@"; do [ -n "${!v:-}" ] || { echo "set $v (paper/env.example.sh)" >&2; exit 2; }; done; }

# resolve_bam LIB BAM: print BAM, or, when BAM is a placeholder "<...>" (a source that the
# repository cannot name: private or only available from the original authors), the path given
# for LIB in the two-column file $BAM_MAP (LIB<TAB>path); fail if there is none.
resolve_bam() {
  local lib=$1 bam=$2 p
  if [ "${bam#<}" = "$bam" ]; then echo "$bam"; return 0; fi
  if [ -n "${BAM_MAP:-}" ] && [ -f "$BAM_MAP" ]; then
    p=$(awk -F'\t' -v l="$lib" '$1 == l {print $2; exit}' "$BAM_MAP")
    [ -n "$p" ] && { echo "$p"; return 0; }
  fi
  echo "no BAM for $lib: $bam (add a line '$lib<TAB>/path/to.bam' to \$BAM_MAP)" >&2
  return 1
}
