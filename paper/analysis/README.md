# paper/analysis: from benchmark outputs to the analysis tables and figures

These scripts turn the benchmark outputs (per-draw tables of the re-scored draws, `bench.tsv`,
`ruleout.py` tables) into the analysis tables published on Zenodo (`marthe-2.0.2-results`) and the
figures of the manuscript. They are the scripts of the published run with every hard-coded path
replaced by an option; the computations are unchanged (see "Regression check" below).

To redraw the figures from the published Zenodo tables only, use `paper/figures/make_all.py`
(see `paper/figures/README.md`). The scripts here are needed only to recompute the tables from
the benchmark outputs.

| Script | Reads | Writes |
|---|---|---|
| `lib.py` | | shared loaders, labels, path options (imported) |
| `analysis.py` | `--lowN`, `--realds`, `--full` roots | `<out>/tables/*.tsv`, `*.md`, incl. `draws_all_{new,legacy}.tsv`, `methods_draws.tsv` |
| `headline.py` | `<out>/tables` (+ the input roots for the summary) | `<out>/tables/headline_*.tsv`, then `<out>/results_summary.md` (via `summary.py`) |
| `summary.py` | the same | `<out>/results_summary.md` (called by `headline.py`; can be run alone) |
| `figures.py` | `<out>/tables` | `<out>/figures/{F1..F5,FS1..FS3}.{pdf,png}` (plotting only: `render()`) |
| `prepare_inputs.py` | re-scored brewery tree | the brewery input layout (`lowN/`, `full/`, `realds/`, `realds_blbwa/`) |
| `concordance.py` | bwa and brewery tables, brewery inputs, seed tables | `<out>/tables/{concordance,sensitivity_baseline,headline_brewery}_*`, `<out>/figures/FS4_aligner_concordance` |
| `postprocess_summary.py` | `<out>/results_summary.md`, `summary_addendum.md` | the same summary, brewery sections added |
| `extract_power.py` | brewery evidence sidecars | `brewery_power.tsv` (rule-out power columns) |
| `ruleout_analysis.py` | `ruleout.py` tables, `brewery_power.tsv`, both analysis table sets | `<out>/tables/*`, `<out>/figures/R1..R3` |
| `prior_table.py` | one hs37d5 evidence sidecar with the arm scan | the values of `tab:prior` |
| `present_day_summarize.py` | the present-day run directory | `summary.md` (QC, full-depth calls, benchmark per line x N) |
| `stratum_assumption/` | staged counts and baselines of the 15 training libraries, bundle | Table S1 and the baseline statistics of the Baseline section (own `README.md` and `run.sh`) |
| `data/hs37d5.countNs.gz` | | N counts per 1 Mb window of hs37d5 (ungapped chromosome lengths for the idealized per-read rate of `analysis.py`; `--countNs`) |

Every script takes `--help`. The marthe code root (`bench/common.py`, `bench/report.py`,
`bench/rescore.py`, `bench/run_bench.py` are imported) defaults to `$MARTHE_CODE`, else to this
repository; nothing else has a default path.

## Environment

The published tables and figures were made with Python 3.8, numpy 1.22.1, pandas 1.5.3,
matplotlib 3.5.1 (Agg backend, its bundled DejaVu Sans) and scipy 1.7.3 (`concordance.py` needs
`scipy.stats.binomtest`, scipy >= 1.7). Other versions may change the figures slightly. Every
script runs on one thread:

```bash
source paper/env.example.sh          # MARTHE_CODE, MARTHE_WORK, PY, ...
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$MARTHE_WORK/tmp/mpl
A=$MARTHE_CODE/paper/analysis
```

## Commands of the published run

`paper/rerun/run_all.sh` runs these steps (stages 0, 5 and 8 to 11) for you. The commands are
listed here so that each script can be run on its own. The directory names are those of the
published run (`RF` = the output of the prior-fix re-scoring of `paper/rerun`, `MS` = the benchmark
outputs); adjust them to your layout.

```bash
MS=$MARTHE_WORK/manuscript
RF=$MS/rerun_priorfix

# stage 8: bwa alignment (Supplementary material)
OPTS="--lowN $RF/bwa/lowN --realds $RF/bwa/realds --full $RF/bwa/full_v1 --out $RF/analysis --aligner-tag bwa"
$PY $A/analysis.py $OPTS && $PY $A/headline.py $OPTS && $PY $A/figures.py $OPTS

# stage 9: brewery alignment (main text)
O=$RF/analysis_brewery; I=$O/inputs
$PY $A/prepare_inputs.py --brewery $RF/brewery --out $I --link-bench $MS/brewery
OPTS="--lowN $I/lowN --realds $I/realds --full $I/full --out $O --aligner-tag brewery"
$PY $A/analysis.py $OPTS && $PY $A/headline.py $OPTS && $PY $A/figures.py $OPTS
$PY $A/concordance.py --out $O --bwa-tables $RF/analysis/tables \
    --bwa-lowN-draws $RF/bwa/lowN/draws_new.tsv --bwa-realds-bench $MS/realds/bench/bench.tsv \
    --bwa-full-bench $MARTHE_WORK/bench/results/full_v1/bench.tsv
$PY $A/postprocess_summary.py --out $O

# stage 5 (part): power columns of the brewery sidecars
$PY $A/extract_power.py -o $RF/ruleout_analysis/ruleout/brewery_power.tsv \
    $MS/brewery/lowN/bench_blbrew $MS/brewery/full/bench_blbrew $MS/brewery/realds/bench_blbrew

# stage 10: rule-out analysis (its brewery tables keep the marthe_evid label of the full bench)
O=$RF/ruleout_analysis; I=$O/brewery_inputs
mkdir -p $I/lowN $I/full $I/realds
ln -sfn $RF/analysis_brewery/inputs/lowN/draws_new.tsv $I/lowN/draws_new.tsv
ln -sfn $RF/analysis_brewery/inputs/lowN/draws_legacy.tsv $I/lowN/draws_legacy.tsv
ln -sfn $MS/brewery/lowN/bench_blbrew $I/lowN/bench
ln -sfn $RF/brewery/full/bench_blbrew/bench.tsv $I/full/bench.tsv
ln -sfn $MS/brewery/realds/bench_blbrew $I/realds/bench
for f in competitors.tsv draws_legacy.tsv draws_new.tsv libraries.tsv; do
  ln -sfn $RF/brewery/realds/blbrew/$f $I/realds/$f; done
$PY $A/analysis.py --lowN $I/lowN --realds $I/realds --full $I/full --out $O/analysis_brewery --aligner-tag brewery
$PY $A/ruleout_analysis.py --ruleout $O/ruleout --brewery-tables $O/analysis_brewery/tables \
    --bwa-tables $RF/analysis/tables --out $O

# stage 0 (part): tab:prior
$PY $A/prior_table.py "$(ls $MARTHE_WORK/bench/results/full_v1_evid/sim/N1000/*.evid.npz | head -1)" -o $RF/prior_table.tsv

# present-day genomes (summary.md; the run directory of paper/benchmarks)
$PY $A/present_day_summarize.py --root $MS/modern_wgs --samples $MARTHE_CODE/paper/benchmarks/06_present_day/samples.tsv -o $MS/modern_wgs/summary.md
```

The Zenodo directories are subsets of these outputs: `main_brewery/` = `$RF/analysis_brewery/tables`,
`supplement_bwa/` = `$RF/analysis/tables`, `ruleout/` = `$RF/ruleout_analysis/tables`,
`present_day_bwa/` = the `bwa/` tables of the present-day run.

## Regression check

These scripts were run on the inputs of the published run and their outputs compared with the
published ones: every table of stages 8, 9 and 10 (31, 64 and 33 + 27 files), the brewery input
layout of `prepare_inputs.py`, `brewery_power.tsv`, `prior_table.tsv` and the present-day
`summary.md` were byte-identical, and the rasters of all 20 figures were identical to the
manuscript's. `results_summary.md` differs only in the paths it prints and in the name of this
README.

Exception, by design: Fig. S5 and its tables. `n_needed_euploid` and `nn_truth` count retained
fragments (the N of the likelihood, a draw's `n_used`), whereas the benchmark depth N, N*, N50 and
the observed depth at which half of the correct euploid calls are established count sampled reads.
The published run compared the two directly. `ruleout_analysis.py` now converts each draw's
n_needed to reads with its own retention, n_needed × N / n_used, before any comparison (columns
`*_reads`; the ratios of `n_needed_vs_Nstar_N50_by_dataset_truth` and
`established_depth_vs_n_needed_by_dataset_euploid` are reads over reads), adds the rows
`controls = reference` (known-karyotype sets without the soft truths) and `controls = <library>`
(each library of a set that pools several; the figure plots `controls = all`) and fragment-scale check
columns (`nfrag_est50_obs`, `ratio_frag_obs50_to_nn`) to the latter, compares `n_used` (not N)
with n_needed in `n_needed_euploid_calls_by_group_N` (`frac_used_ge_nn_*`), and writes `n_used`
and `soft_truth` to `draws_ruleout.tsv` (its other columns are unchanged). The other 11 rule-out
tables are unchanged byte for byte.

## ChASM confidence threshold (Methods, ChASM paragraph)

`chasm_threshold.py` recounts the confident ChASM and ChASM_ext calls at the default threshold of
0.95 and at 0.99, which ChASM's authors find better for XXY and X0. The MAP calls, and therefore
every comparison of the manuscript, do not depend on the threshold. It reads the benchmark tables,
which hold both maximum posteriors of every ChASM call in the `flags` column (these tables are not
in the Zenodo results archive):

    $PY $A/chasm_threshold.py \
        --bench brewery_full=$MS/brewery/full/bench_blbrew/bench.tsv \
        --bench brewery_realds=$MS/brewery/realds/bench_blbrew/bench.tsv -o chasm_threshold.tsv

On the manuscript's inputs, the confident wrong calls fall from 456 to 343 (ChASM; X0 truths 31 to
9) and from 389 to 349 (ChASM_ext) on the simulations and the empirical samples with in-silico
karyotypes, and from 97 to 80 (ChASM_ext) on the libraries with known karyotypes.

The manuscript's tables hold the two maximum posteriors rounded to 4 significant digits (marthe
up to 2.0.1); each is bounded by the interval its rounding allows, narrowed by the 6-digit
`posterior_of_call`, and one correct ChASM call that these bounds cannot place on either side of
0.99 is counted as not confident (column `undecided_0.99`). Benchmark tables written since keep
the posteriors at full precision, and the script infers the precision of every value from the
digits written, so their counts at 0.99 are exact (only a posterior written with at most 4 digits
within 5e-5 of the threshold, such as exactly 0.99, can remain undecided).
`test_chasm_threshold.py` (pytest) covers both formats.
