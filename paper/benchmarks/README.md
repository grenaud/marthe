# Benchmarks of the marthe manuscript

These scripts set up and run every benchmark of the paper, from the public read data to the
benchmark tables (`bench.tsv`, evidence sidecars `*.evid.npz`, per-draw tables). The benchmark
harness itself is `bench/` at the top of the repository (`run_bench.py`, `make_source.py`,
`rescore.py`, `ruleout.py`, `report.py`, the competitors); the scripts here call it with the
specifications of the paper. The final rescoring of all sidecars under the corrected priors,
which produced the published numbers, is in `../rerun/`; the analysis tables and figures are
made by `../analysis/` and `../figures/` (and can be redrawn from the archived results without
running anything here, see `../README.md`).

## Environment

Copy `../env.example.sh`, set `MARTHE_WORK` (the working directory), `GCREF` (hs37d5 FASTA),
`BWAIDX`, the binaries, and `source` it. Every script sources `common.sh`, which checks the
variables and sets one BLAS thread per process; processes run under `nice -n 19`. Below
`MARTHE_WORK` the scripts keep the directory layout of the original run (`bench/sources`,
`bench/results`, `manuscript/{lowN,realds,brewery,modern_wgs}`, `brewery/`, `runs/acen/loo/bl`),
because the specifications name those paths. Downloaded reads go to `MARTHE_DATA` (default
`$MARTHE_WORK/data`). The marthe bundle `hs37d5_E1` (doi:10.5281/zenodo.25254250) must be at
`$MARTHE_WORK/bundles/hs37d5_E1.{npz,json}`.

Specifications that contain paths are templates with `${MARTHE_WORK}` (and job lists also
`${MARTHE_DATA}`); the run scripts render them with `render_spec.py`, which substitutes the
environment and fails on unset variables:

    python3 render_spec.py 04_realds/spec.json -o $MARTHE_WORK/manuscript/realds/spec.json

Rendered with the paths of the original run, every specification here equals the one the
paper used (the JSON specifications byte for byte; `full_v1.yaml` after `run_bench`
normalization, as the original names its paths relative to the specification file).

## Steps, in the order of the Methods

| step | Methods section | what it does | cost in the paper |
|---|---|---|---|
| `00_data/` | Benchmark design (Sources); Downsampled empirical samples | `fetch_ena_trisomy.sh`: the eight ENA BAMs of the trisomic libraries (md5-checked, ~9 GB). `fetch_present_day.sh`: reads of the four Coriell cell lines (streams ~40 GB of ERR14800371 to keep a 1.1 % sample) | download |
| `01_pools_bwa/` | Benchmark design (Sources) | `build_pools.sh` + `mk_pool.sh`: read pools (`make_source.py`) of the BWA alignments, `pools_full_v1.jobs` (simulations and empirical euploids, uniform subsamples) and `pools_realds.jobs` (whole libraries with known karyotypes) | 5 to 35 min per pool, single-threaded; ~22 GB with the subsampled BAMs |
| `02_full_v1/` | Benchmark design | `run_full_v1.sh full_v1` (all methods) and `run_full_v1.sh full_v1_evid` (marthe with evidence sidecars, the source of the marthe numbers) on `full_v1.yaml` / `full_v1_evid.yaml`: datasets `adna_empirical`, `sim`, `sim_gc_ext`, `modern_empirical`, N = 10^3 .. 10^6, 12 reps | HEAVY: ~13 h on 6 threads for full_v1 |
| `03_lowN/` | Low-depth extension | `run_lowN.sh` on `spec_lowN.json` (marthe, Rx, Ry; N = 10 .. 300) | ~3 h on 3 threads |
| `04_realds/` | Downsampled empirical samples with known karyotypes | `run.sh` on `spec.json` (`make_spec.py --reps 8 --chasm`): 15 libraries, N = 10 .. 10^6, 8 reps; `make_draws.py`, `summarize.py` and `check_top.py` (libraries table; needs the full-depth calls of `$MARTHE_WORK/runs/xbuild_all`) | ~3 h on 3 threads |
| `05_brewery/` | Benchmark design (Alignment); Baseline correction | brewery realignment and the main-text runs: `setup_brewery.sh` (build brewery 1.0.2 and index hs37d5, GRCh38, T2T), `slurm_align.sh` / `submit.sh` (75 whole-library alignments of `align_jobs.tsv`), `subsample_baseline_libs.sh` (JHM06, SS6004475, sf12), `run_queue.sh` (the benchmark pools, `align_queue.tsv`), then `run_main.sh`: brewery specs (`make_specs.py`; published copies in `specs/`), pools (`pools.jobs`), brewery-trained baselines (`baseline/`) and `run_all.sh` (realds, lowN, full; sensitivity run with BWA-trained baselines) | HEAVY: alignments need a cluster (whole libraries of up to 2.9 G reads, 16 threads per job); benchmarks as for BWA |
| `06_present_day/` | Downsampled empirical samples (present-day cell lines) | `run.sh`: BWA-MEM alignment (`align.sh`), QC (`qc.sh`), full-depth calls, pools, the benchmark on `spec.json` (`make_spec.py`; samples in `samples.tsv`), per-draw tables, rule-out columns, `summary.md`; `survey_cnv.py`: the unexplained-CNV survey of the full-depth calls | ~10 min alignment per sample on 8 to 12 threads; benchmark ~45 min on 8 threads |
| `07_competitors/` | Benchmark design (methods) | `install_chasm.R` (RChASM 1.0.1 into `$BENCH_R_LIBS`), `fetch_chasm_panel.sh` (ChASM's external panel); KaryoRxRy, Rx and Ry are re-implemented in `bench/competitors/rxry.py` | minutes |
| `08_ruleout/` | Posterior, Bayes factors and outputs (rule-out flag); Results | `run_ruleout.sh`: `bench/ruleout.py` on the seven sidecar sets and the brewery power table (`../analysis/extract_power.py`), the inputs of `../analysis/ruleout_analysis.py` | ~1 h, 3 processes |

Then `../rerun/` re-scores every sidecar under the corrected priors and remakes the per-draw
tables (`scripts/draws.py`, also called by `05_brewery/run_all.sh` and the lowN/full stages),
and `../analysis/` and `../figures/` make the tables and figures.

Inputs that these steps read but do not make (they come from the development of marthe and are
described in the Methods): the BWA-trained leave-one-out baselines
`$MARTHE_WORK/runs/acen/loo/bl/<library>.baseline.npz` (Baseline correction; learned like
`05_brewery/baseline/learn_brewery_loo.py` from the BWA alignments of the 15 training libraries)
and the full-depth calls of the empirical libraries (`$MARTHE_WORK/runs/xbuild_all`,
`$MARTHE_WORK/runs/brewery_calls`: `marthe.py call` on each whole library), used by
`04_realds/check_top.py` and `06_present_day/survey_cnv.py`.

`pool_sizes.tsv` lists every read pool (library, aligner, subsample, reads available for draws,
reads passing marthe's filters): the Pool column of Table tab:libs and the pool sizes of the
present-day cell lines, taken from the pool metadata of the original run (no read data).

## Data

Public (accessions as in the Software and data availability section of the paper):

* trisomic libraries: ENA runs ERR12448916 to ERR12448922 (project PRJEB71003) and ERR4304572
  (PN07, PRJEB36854), fetched by `00_data/fetch_ena_trisomy.sh`;
* the other empirical libraries, as BWA alignments of their original publications: ENA
  projects PRJEB39316 (cth842), PRJEB9733 (BC25 and HGDP00545, the latter also in PRJEB6463),
  PRJEB6090 (Ajv58), PRJEB11364 (Bichon), PRJEB2067 (HGDP01224), PRJEB9586 (SS6004475),
  PRJEB8987 (Oase) and PRJEB31045 (prs012WGC); SRA studies SRP036155 (HGDP00868) and SRP033596
  (La Braña);
* present-day cell lines: SRA runs SRR6676163, SRR6676168 and SRR6061308 and ENA run
  ERR14800371, fetched by `00_data/fetch_present_day.sh`.

The job lists cannot name local copies of the published alignments. Where a source is not
downloaded by `00_data`, its BAM column holds a placeholder such as
`<SS6004475 BAM: ENA project PRJEB9586>` (or `<source BAM of LIB>` for libraries without an
accession in the paper: the simulated simKaryo sources and the baseline-training libraries
RISE580, ATP2, irk034, JHM06 and sf12). Give the local path of each as a two-column file,
`LIBRARY<TAB>/path/to.bam`, in `$BAM_MAP`; the scripts resolve placeholders through it and skip
(and list) the sources they cannot resolve.

**Library 22994.** Its reads were shared with us by the authors of Roca-Rada et al. (2022) and
cannot be redistributed; requests should be addressed to them. The job lists name it
`<22994 BAM: available on request from the authors of Roca-Rada et al. 2022>`. Its benchmark
results (per-draw calls) are in the archived results. `run_bench.py` loads every source of a
specification before drawing, so without these reads remove the source `kline_22994` / `22994`
and its case from the specifications that list `wg_22994.npz` (full_v1, lowN, realds and their
brewery versions); the draws of the other cases do not change, because every draw is seeded by
(dataset, case, N, replicate).
