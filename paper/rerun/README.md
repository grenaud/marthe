# paper/rerun: the corrected-prior rescoring pass

`run_all.sh` is the final pass that produced the published numbers, tables and figures of the
manuscript. It was run after the prior fix of 2026-12-15 (the male and female karyotype conditions
are weighted by incidence times the prior probability of the sex; the 1q21.1 deletion has
incidence 2.9e-4). It remakes every per-draw table, analysis table and figure under the corrected
priors for the two policies of the manuscript:

| policy               | name in the tables | meaning |
|----------------------|--------------------|---------|
| `SX10_wnoY1,1,0.3,0` | `new`              | the default prior of the marthe CLI |
| `S1_weq`             | `legacy`           | the legacy prior (`marthe (legacy prior)` in the figures) |

Nothing is re-inferred except the whole-library calls (stage 6). The benchmark draws are rescored
from the evidence sidecars (`*.evid.npz`) that the benchmark runs saved: `bench/rescore.py`
rebuilds each policy prior with the corrected per-sex scaling and takes the incidences from the
current `data/homo_sapiens.cfg`. Inputs that do not depend on the prior (competitor rows of
`bench.tsv`, read pools, QC) are read in place or symlinked.

## Running it

    source my_env.sh                      # a copy of paper/env.example.sh, edited
    paper/rerun/run_all.sh                # every quick stage (all but 6)
    paper/rerun/run_all.sh all            # every stage, including the heavy stage 6
    paper/rerun/run_all.sh 8 9 10         # some stages
    SKIP="6" paper/rerun/run_all.sh all   # every stage except 6
    SMOKE=1 paper/rerun/run_all.sh 2 3 5  # smoke test on one small sidecar directory per set

`MARTHE_ENV=my_env.sh` makes `run_all.sh` source the environment file itself. Outputs go to
`$RERUN_OUT` (default `$MARTHE_WORK/manuscript/rerun_priorfix`); logs to `$RERUN_OUT/logs/`, one
file per stage, and the exit status of every stage to `$RERUN_OUT/logs/status`. Every process
runs under `nice -n 19` with one BLAS thread; stage 5 runs at most `RO_J` (default 4) `ruleout.py`
processes at a time and stage 6 at most `J6` (default 8) marthe calls. Rerunning a stage
overwrites only its own outputs.

The quick stages (0-5 and 7-13) take about five minutes in total on one core per process. Stage 6
remakes 218 whole-library calls (109 calls under each of the two priors) from saved counts; each
call is single-threaded and takes well under a minute, about 1.5 CPU-hours in all (12 minutes with
8 jobs in the published run). The job list is `$RERUN_OUT/recalls/jobs.txt`, one `output|command`
line per call, so it can also be sent to a cluster; with `DRY=1`, `scripts/recall_full.sh` writes
the list without running it.

## Inputs

The input trees default to the layout of the published run under `$MARTHE_WORK` (the layout that
`paper/benchmarks/` writes). Each one can be overridden with the variable in the first column:

| variable       | default                                         | what is read |
|----------------|-------------------------------------------------|--------------|
| `FULL_V1`      | `$MARTHE_WORK/bench/results/full_v1`            | `bench.tsv` of the full simulated benchmark (competitor rows) |
| `FULL_V1_EVID` | `$MARTHE_WORK/bench/results/full_v1_evid`       | sidecars and `bench.tsv` of the same benchmark with evidence (bwa) |
| `LOWN`         | `$MARTHE_WORK/manuscript/lowN`                  | `bench/`: sidecars and `bench.tsv` of the low-depth extension (bwa) |
| `REALDS`       | `$MARTHE_WORK/manuscript/realds`                | `bench/` and `libraries.tsv` of the known-karyotype libraries (bwa) |
| `BR`           | `$MARTHE_WORK/manuscript/brewery`               | brewery benchmarks: `{lowN,full}/bench_blbrew`, `realds/{bench_blbrew,bench}`, `realds/spec_blbrew.json`, `realds/spec.json` |
| `PRESENT_DAY`  | `$MARTHE_WORK/manuscript/modern_wgs`            | the present-day run of `paper/benchmarks/06_present_day`: `bwa/bench`, `calls`, `qc`, `sources` |
| `REAL_SAFETY`  | `$MARTHE_WORK/dev/sexprior/scratch/real_safety` | `{hs37d5,hg38,t2t,ena}.evid.npz`, four empirical-library sidecars of the pre-registered policy comparison (stage 1 only) |
| (stage 6)      | `$MARTHE_WORK/{counts,bundles,runs/acen/loo/bl,runs/xbuild_real/bl}` | saved counts, bundles and leave-one-out baselines of the whole-library calls; see `scripts/recall_full.sh` |
| `MARTHE_RESULTS` | (none)                                        | the extracted results archive `marthe-2.0.0-results/` (stage 13 only) |

The scripts it calls are in `paper/analysis/` (`AN`), `paper/benchmarks/04_realds/`
(`make_draws.py`, `summarize.py`; variables `REALDS_DRAWS`, `REALDS_SUMMARIZE`),
`paper/benchmarks/06_present_day/samples.tsv` (`PD_SAMPLES`; the present-day draws use the same
`make_draws.py`, variable `PD_DRAWS`),
`bench/` (`rescore.py`, `ruleout.py`, `report.py`) and `scripts/` here.

## Stages

Q = quick (seconds to a minute), H = heavy.

| stage | | what it does | main outputs under `$RERUN_OUT` |
|------:|-|--------------|-------------------------------|
| 0  | Q | values of the prior table (tab:prior) from one full-benchmark sidecar (`paper/analysis/prior_table.py`) | `prior_table.tsv` |
| 1  | Q | pre-registered policy comparison: 42 policies on the bwa full benchmark and four empirical libraries (`rescore.py --policies all`) | `bwa/full_v1_evid/rescore/` |
| 2  | Q | bwa: per-draw tables of the low-depth and full benchmarks under both policies (`scripts/draws.py`), the full benchmark `bench.tsv` with its `marthe` rows rescored under the legacy policy (`scripts/bench_priorfix.py`), the known-karyotype draws, competitors and summaries | `bwa/lowN/draws_{new,legacy}.tsv`, `bwa/full_v1/bench.tsv`, `bwa/realds/` |
| 3  | Q | brewery: the same for the brewery low-depth and full benchmarks, the full `bench_blbrew` with rescored `marthe_evid` rows and its report, and the known-karyotype libraries with brewery-trained baselines (main text) and bwa-trained baselines (sensitivity) | `brewery/{lowN,full}/blbrew/`, `brewery/full/bench_blbrew/bench.tsv`, `brewery/realds/{blbrew/,}` |
| 4  | Q | present-day genomes: per-draw tables, competitor rows and rule-out table from the present-day benchmark directory | `present_day/bwa/{draws_new,draws_legacy,competitors,ruleout}.tsv` |
| 5  | Q | rule-out tables (`bench/ruleout.py`, default policy) of the seven sidecar sets, and the brewery power table (`paper/analysis/extract_power.py`; `REF_POWER=FILE` checks it byte for byte) | `ruleout_analysis/ruleout/*.tsv` |
| 6  | H | whole-library calls remade from saved counts under both priors: 75 bwa calls (25 libraries x hs37d5, GRCh38, T2T) and 34 brewery calls (`scripts/recall_full.sh`) | `recalls/{default,legacy}/{xbuild_all,brewery_calls}/` |
| 7  | Q | `libraries.tsv` of the bwa known-karyotype run with the full-depth columns of stage 6 (`scripts/update_full_depth.py`; the legacy recalls, since the original calls were made under the legacy prior; `FULLDEPTH_PRIOR=default` takes the default-prior ones; without stage 6 it keeps the pre-fix columns, with a warning), and the two brewery `libraries.tsv` (`scripts/gen/libraries.py`) | `bwa/realds/libraries.tsv`, `brewery/realds/{blbrew/,}libraries.tsv` |
| 8  | Q | bwa analysis (supplement): `analysis.py`, `headline.py`, `figures.py` | `analysis/{tables,figures}/`, `analysis/results_summary.md` |
| 9  | Q | brewery analysis (main text): `prepare_inputs.py`, `analysis.py`, `headline.py`, `figures.py`, `concordance.py` (aligner concordance, baseline sensitivity, Fig. S6, tab:nstar, tab:known), `postprocess_summary.py` | `analysis_brewery/{inputs,tables,figures}/` |
| 10 | Q | rule-out analysis: `analysis.py` on the brewery draws (for N50 and N*), then `ruleout_analysis.py` (Fig. 6, S4, S5) | `ruleout_analysis/{tables,figures}/` |
| 11 | Q | present-day `summary.md` (`paper/analysis/present_day_summarize.py`) from the present-day calls, QC and pools and the tables of stage 4 | `present_day/summary.md` |
| 12 | Q | numbers quoted in the Results text: same-draw comparison with KaryoRxRy and ChASM_ext (`scripts/gen/sup.py`) and wrong-sex counts (`scripts/gen/s6.py`) | `gen/{sup,s6}.txt` |
| 13 | Q | compares every table of the results archive that this pass remakes (`main_brewery/`, `supplement_bwa/`, `ruleout/`, the four tables of `present_day_bwa/`) with the new outputs, byte for byte | `logs/13_compare.log` |

The manuscript figures are these files (renamed): main text `analysis_brewery/figures/F1..F5`,
`FS1..FS3` and `FS4_aligner_concordance` (Fig. S6), `ruleout_analysis/figures/R1..R3`
(Fig. 6, S4, S5); supplement `analysis/figures/F1..F5`, `FS1..FS3`.
`paper/figures/make_all.py` redraws all of them from the results archive alone.

### Present-day genomes

The present-day results of the manuscript (tab:modern and `present_day_bwa/` of the results
archive) come from the four-line set GM04616, GM01359, GM03330 and NA16595 of
`paper/benchmarks/06_present_day/run.sh`. That run was made after the prior fix: its whole-library
calls are default-prior calls under the corrected priors, so stage 6 does not remake them and
stage 11 uses them as they are; stages 4 and 11 redo only the last steps of its stages C and D
from its benchmark directory.

## Scripts

| file | role |
|------|------|
| `run_all.sh` | the driver |
| `scripts/draws.py` | per-draw tables of the sidecars rescored under one policy (call, posterior of the call and of the truth, prior and posterior of the euploid, KL and TV distance between posterior and prior, log Bayes factor truth versus euploid); checks against `rescore.py` metrics and the stored `bench.tsv` rows |
| `scripts/bench_priorfix.py` | a `bench.tsv` whose marthe rows are replaced by the rescored draws (legacy policy), other methods unchanged |
| `scripts/recall_full.sh` | the whole-library calls of stage 6 |
| `scripts/update_full_depth.py` | `libraries.tsv` with the full-depth columns of the remade calls |
| `scripts/gen/libraries.py` | `libraries.tsv` of a brewery known-karyotype run |
| `scripts/gen/sup.py`, `scripts/gen/s6.py` | numbers quoted in the Results text |

The comparison with `--compare-bench` in stages 2 and 3 reports differences between the rescored
legacy-policy rows and the stored `marthe_evid` rows; they are expected, because the sidecars were
inferred under the pre-fix legacy prior.
