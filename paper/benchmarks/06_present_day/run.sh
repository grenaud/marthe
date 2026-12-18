#!/bin/bash
# Present-day cell lines (samples.tsv: GM04616 XX+T21, GM01359 XY+T18, GM03330 XY+T13,
# NA16595 XX+del5p; whole-genome sequencing; Methods sec:realds, last paragraph; table
# tab:modern), BWA only: alignment, full-depth marthe calls, read pools and the downsampling
# benchmark (dataset id modern_known = empirical samples with known karyotypes), resumable.
#
#   run.sh                    (nice 19; reads from ../00_data/fetch_present_day.sh)
#
# Stages (STAGES, default "A B C D"; rerunning skips finished work):
#   A per sample with all FASTQ files present: align.sh (bwa mem, ALN_T=12 threads + samtools),
#     then qc.sh
#   B per sample, 2 single-thread jobs in the background: full-depth marthe call (production
#     CLI, default prior, bundle default baseline) -> calls/bwa_<SAMPLE>.*; pool (make_source.py)
#     -> sources/bwa/wg_<SAMPLE>.npz
#   C (all pools present) make_spec.py -> bwa/spec.json (equal to spec.json here once rendered);
#     run_bench.py --threads BENCH_T (8) -> bwa/bench; ../04_realds/make_draws.py ->
#     bwa/draws_new.tsv, draws_legacy.tsv, competitors.tsv; bench/ruleout.py -> bwa/ruleout.tsv
#   D summary.md (paper/analysis/present_day_summarize.py)
# Env: NREADS=n (sanity: first n reads/pairs per library, everything under sanity/), SAMPLES_TSV
# (sample table), DEPTHS / REPS (benchmark overrides), STAGES, ALN_T, BENCH_T.
# Output root: ${MARTHE_WORK}/manuscript/modern_wgs. The CNV survey of the NA16595 paragraph is
# survey_cnv.py (run separately; it also reads the other full-depth call sets).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env_present_day.sh"
ST=${SAMPLES_TSV:-$HERE/samples.tsv}; export SAMPLES_TSV=$ST
if [ -n "${NREADS:-}" ]; then R=$MD/sanity; else R=$MD; fi
L=$R/logs; mkdir -p "$L" "$R/calls/counts" "$R/sources/bwa" "$R/bwa"
ALN_T=${ALN_T:-12}; BENCH_T=${BENCH_T:-8}
STAGES=" ${STAGES:-A B C D} "
DEPTHS=${DEPTHS:-10,30,100,300,1000,3000,10000,30000,100000,300000,1000000}; REPS=${REPS:-8}
want() { [[ "$STAGES" == *" $1 "* ]]; }
SAMPLES=$(awk '!/^#/ && NF {print $1}' "$ST" | awk '!s[$0]++')
truth_of() { awk -F'\t' -v s="$1" '$1==s{print $5; exit}' "$ST"; }

ready() {   # SAMPLE: every FASTQ file present
  local f
  for f in $(awk -F'\t' -v s="$1" '$1==s{print $3; if ($4!="-") print $4}' "$ST"); do
    [ -s "$DATA/$f" ] || return 1
  done
}
call_one() {   # SAMPLE
  local s=$1 out=$R/calls/bwa_$1
  [ -f "$out.summary.tsv" ] && { echo "call exists: $out"; return 0; }
  ( cd "$R/calls" && $TIMEV $N19 $PY "$MARTHE_CODE/marthe.py" call -t 1 --bins --bundle "$BUNDLE" \
      --cache "$MCACHE" --save-counts "$R/calls/counts" -o "$out" "$R/aligned/bwa/$s.bam" )
}
pool_one() {   # SAMPLE
  local s=$1 O=$R/sources/bwa
  [ -f "$O/wg_$s.npz" ] && { echo "pool exists: $O/wg_$s.npz"; return 0; }
  ( cd "$BENCH" && $TIMEV $N19 $PY make_source.py "$R/aligned/bwa/$s.bam" \
      --bundle "$BUNDLE" --gc-ref "$GCREF" --cache "$MCACHE" --name "wg_$s" --truth "$(truth_of "$s")" --out-dir "$O" )
}

say "run.sh start: root $R, samples $(echo $SAMPLES), stages$STAGES${NREADS:+, NREADS=$NREADS}"
BPIDS=()
for s in $SAMPLES; do
  if ! ready "$s"; then say "$s: FASTQ files missing in $DATA, skipped"; continue; fi
  if want A; then
    say "A $s: bwa (threads $ALN_T)"
    "$HERE/align.sh" "$s" "$ALN_T" >> "$L/align_$s.log" 2>&1; e=$?
    say "A $s: bwa exit $e"
    [ -f "$R/aligned/bwa/$s.bam.bai" ] && "$HERE/qc.sh" "$s" >> "$L/qc.log" 2>&1
  fi
  if want B; then
    [ -f "$R/aligned/bwa/$s.bam.bai" ] || { say "B $s: no BAM, skipped"; continue; }
    ( call_one "$s" > "$L/call_$s.log" 2>&1; say "B call $s exit $?" ) & BPIDS+=($!)
    ( pool_one "$s" > "$L/pool_$s.log" 2>&1; say "B pool $s exit $?" ) & BPIDS+=($!)
  fi
done
for p in ${BPIDS[@]+"${BPIDS[@]}"}; do wait "$p"; done

if want C; then
  miss=0; for s in $SAMPLES; do [ -f "$R/sources/bwa/wg_$s.npz" ] || { say "C: missing pool wg_$s"; miss=1; }; done
  if [ $miss = 1 ]; then say "C SKIPPED (pools missing)"; else
    D=$R/bwa
    $PY "$HERE/make_spec.py" --root "$R" --samples "$ST" --reps "$REPS" --depths "$DEPTHS" -o "$D/spec.json" >> "$L/bench.log" 2>&1
    say "C: run_bench ($D/spec.json, threads $BENCH_T)"
    ( cd "$BENCH" && $TIMEV $N19 $PY run_bench.py "$D/spec.json" --out "$D/bench" --threads "$BENCH_T" ) >> "$L/bench.log" 2>&1
    say "C: run_bench exit $?"
    $N19 $PY "$PB/04_realds/make_draws.py" "$D/bench" -o "$D" >> "$L/draws.log" 2>&1
    say "C: make_draws exit $?"
    $N19 $PY "$BENCH/ruleout.py" "$D/bench" -o "$D/ruleout.tsv" > "$L/ruleout.log" 2>&1
    say "C: ruleout exit $?"
  fi
fi
if want D; then
  $N19 $PY "$MARTHE_CODE/paper/analysis/present_day_summarize.py" --root "$R" --samples "$ST" > "$L/summary.log" 2>&1
  say "D summary.md exit $? ($R/summary.md)"
fi
say "run.sh done" | tee "$L/DONE"
