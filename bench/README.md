# Benchmark harness: marthe vs ChASM, KaryoRxRy (+ recalibrated), Ry and Rx on identical read draws

Everything here runs with Python 3.8 (`python3` on the PATH; numpy, scipy, pysam; pandas and
matplotlib for the report), `samtools` and, for ChASM, `Rscript` with RChASM in
`third_party/Rlib` (`BENCH_R_LIBS`, `BENCH_RSCRIPT`, `BENCH_SAMTOOLS` override the defaults). On
a shared server prefix every command with
`nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.

Locations come from the environment:

| variable | meaning | default |
|---|---|---|
| `MARTHE_PROJECT` | parent of `third_party/` and `work/` (inputs are read from there) | the parent of the code directory |
| `MARTHE_WORK` | expanded in specs written as `${MARTHE_WORK}/...` (`specs/full_v1_evid.yaml`) | `$MARTHE_PROJECT/work` |
| `MARTHE_E2E_DIR` | mini-genome directory of `code/tests/test_e2e.py`, holding the mini bundle of `tests/test_bench_marthe.py` | `$MARTHE_PROJECT/work/e2e` |
| `MARTHE_SIM_DIR` | simKaryo simulated BAMs (`tests/test_bench_marthe.py`; skipped when unset) | none |
| `MARTHE_REF_GRCH37` | whole-genome hs37d5 FASTA (`--gc-ref`; optional in `tests/test_bench_marthe.py`) | none |

`common.load_spec` substitutes `${NAME}` in a spec (JSON or YAML) with the environment variable
`NAME` before parsing it, with the rules of `paper/benchmarks/render_spec.py`: only the braced
form is substituted, `$${` writes a literal `${`, and an unset variable is an error that names
it (`MARTHE_WORK` has the default above).

| file | role |
|---|---|
| `make_source.py` | BAM (+ optional uniform pre-subsample) -> per-read SOURCE table + truth |
| `transforms.py` | truth transforms (empirical aneuploids by thinning), imposed GC bias, draws |
| `methods.py` | adapters: marthe (CLI code path), KaryoRxRy / Ry / Rx (`competitors/rxry.py`), ChASM counts and result conversion |
| `chasm.py`, `chasm_runner.R` | ChASM cohort runs (`RChASM::runChASM`) |
| `run_bench.py` | runner: spec -> chunked, resumable, parallel results -> `bench.tsv` |
| `report.py` | metrics, calibration, minimal N, PNG figures, `summary.md` |
| `ruleout.py` | `log10_bf_vs_second` and the rule-out of euploid calls (evidence from any sidecar, power from format 2) under any prior policy (section 5c) |
| `common.py` | labels, seeds, source loading, paths |
| `specs/mini_dry.json` | tiny dry run on the mini bundle (hs37d5 21/22/X/Y) |
| `specs/full_example.yaml` | template of the real benchmark (whole-genome bundle) |
| `specs/full_v1.yaml` | the full benchmark v1 (sources: `work/bench/sources/build_sources.sh`; run: `work/bench/run_full_v1.sh`) |
| `tests/` | fast pytest suite (`test_bench_marthe.py` needs the mini bundle) |
| `competitors/` | Python re-implementations of Ry, Rx, KaryoRxRy (verified against the originals) |
| `model_speed.py` | (not part of the harness: timing script of marthelib.model) |

## Design

### 1. Sources (`make_source.py`)

A source is one BAM and its truth. Optionally the BAM is first subsampled uniformly over the
whole genome with `samtools view -s SEED.FRAC -b` (never by genomic tiles: ChASM and Rx need
whole-genome uniform reads) into `work/bench/sources/` and indexed. Then
`marthelib.fragments.dump(bam, ref, bundle, {"all_reads": True, "dedup": False})` at subset
level 0 records **every primary mapped read** (any MAPQ, duplicate-flagged and QC-fail ones
included, every contig):

| column | meaning |
|---|---|
| `canon` | 0..23 = chromosomes 1..22, X, Y (by length via build detection on the header); 24 = other contig |
| `contig`, `pos` | BAM contig index (`meta.bam_contigs`), alignment start |
| `mapq`, `seq_len`, `dup`, `qcfail`, `minus` | from the record (`seq_len` = SEQ length, what CHASM_input.sh tests) |
| `passes` | marthe's verdict with the `call` defaults (MAPQ >= 30, proper pairs, uniqueness, PAR/XTR, N, length, bins), **before** deduplication |
| `chrom`, `bin`, `stratum` | marthe bundle chromosome (255 = not a bundle chromosome), bin, stratum (-1 unless `passes`) |
| `length`, `ref_start`, `ref_len`, `truncated` | marthe's fragment window, and the span used by its position deduplication |
| `gc` | G+C fraction of the ACGT bases of the fragment window on the reference (non-bundle contigs: aligned span read from `--gc-ref`; NaN only if the window is all N or no FASTA holds the contig) |
| `gc_ext` | G+C fraction of the aligned span extended by 150 bp on each side (`--gc-ref`, else the bundle FASTA): the covariate of the `gc_cov: ext` imposed bias. Existing sources: `make_source.py --add-gc-ext SOURCE.npz` |
| `paired` | FLAG 0x1 (sources made before this column = single-end) |
| `name_hash`, `read_reason` | crc32 of the read name; read-level verdict (`READ_REASONS`) |

`dump(all_reads=True)` is a new option of marthelib (also `marthe.py dump --all-reads
[--gc-ref FASTA]`); without it `dump` and `count` behave exactly as before (tested in
`tests/test_fragments.py::test_dump_all_reads`). The metadata JSON records the source BAM, the
subsampling, the bundle path, md5 (npz and json) and fingerprint, the reference, the build,
the truth, the truncated read length R and whether marthe would deduplicate by position
(`dedup=auto`: single-end library without duplicate flags).

`--subsample-method random` (instead of the default `samtools`) keeps a read when a seeded
BLAKE2b hash of its name is below FRAC: uniform for any read names (simKaryo names begin with
the contig and position) and mates stay together; used for the simKaryo `*_1.bam` sources of
`specs/full_v1.yaml`. `--reuse-subsample` reuses an existing `OUT_DIR/NAME.bam` (rebuilding a
source for a new bundle only redoes the table).

Truth: `--truth LABEL`, else from the simKaryo name: criduchat -> `XY+del5p` (5p deletion of
13.38 Mb; any `cri_du_chat_*` call of marthe counts as correct), Down -> `{sex}+T21` (sex from the
Y/X read ratio at MAPQ >= 30), klinefelter -> `XXY`, nonAffectedFemale / Male -> `XX` / `XY`,
Turner -> `X0`, XYY -> `XYY`.

Labels: every truth and every call is written `SEX[+EVENT]`, SEX in XX XY XXY XYY XXX X0 XXYY,
EVENT in T21 T18 T13 del5p (or another marthe condition name). marthe's karyotype names are
mapped (`Down_m` -> `XY+T21`, `klinefelter` -> `XXY`, `Turner` -> `X0`, `Jacobs` -> `XYY`,
`cri_du_chat_*_m` / `arm_5p_loss_m` -> `XY+del5p`, ...).

### 2. Truth transforms (`transforms.py`)

Applied to the source's pool by independent per-read Bernoulli thinning (keep probability):

| transform | keep probability | source -> truth |
|---|---|---|
| `identity` | 1 | as the source (simulations keep their own karyotype) |
| `T21`, `T18`, `T13` | that chromosome 1, everything else (incl. X, Y, MT/decoys) 2/3 | XX/XY -> XX+T21 ... |
| `XXY` | X 1; autosomes, Y, others 1/2 | XY -> XXY |
| `XYY` | Y 1; autosomes, X, others 1/2 | XY -> XYY |
| `X0` | X 1/2 | XX -> X0 |
| `XXX` | X 1; everything else 2/3 | XX -> XXX |
| `del5p` | chr5 before the centromere (build cytobands) 1/2 | no autosomal event -> SEX+del5p |

**Imposed GC bias** (`gc` of a case): `none`, `bump` (w(g) = exp(-(g-mu)^2/2sd^2), mu in
[0.35, 0.55], sd in [0.05, 0.12]), `exp` (w(g) = exp(slope (g-0.4)), |slope| <= 8) or `random`
(bump or exp with probability 1/2). Parameters are drawn **per replicate**; w is normalised to a
maximum of 1 over the 0.1-99.9 % GC range of the pool and multiplies the transform's keep
probability. Reads without GC get the mean weight. This is "imposed GC bias" on top of whatever
the library already has. The covariate g (`gc_cov` of a case):

* `window` (default): GC of the fragment window = exactly the GC marthe's strata condition on
  (complete fragments: span GC; truncated reads: read GC). **Covariate-matched**: it tests
  whether marthe's model assumption holds when it holds, not robustness to GC bias;
* `ext`: GC of the window +-150 bp (`gc_ext`), a covariate marthe does not model exactly
  (real GC bias acts on the whole molecule and its surroundings, including the unseen part of
  a truncated single-end fragment). Report both (`sim_gc` and `sim_gc_ext` in the template).

### 3. Draws

Replicate r of a case at depth N: thinning (transform x GC weight) of the source's pool
(mapped, primary, not duplicate-flagged, not QC-fail, any MAPQ, any contig), then N reads drawn
uniformly without replacement. Seed = `seed_of(dataset, case, N, r)` (sha256), so thinning and
draw are reproducible and **every method gets the identical draw**. If the thinned pool has
fewer than N reads, the draw is recorded as `insufficient_pool` (call NA) and excluded from the
metrics (counted in the report). The thinned pool size is recorded (`n_pool`): replicates are
only independent while N is small relative to it; cells with median N / n_pool > 0.2 are
flagged as **dependent replicates** (`~` in the report; their accuracy and calibration are too
optimistic). Defaults: depths 1e3 2e3 5e3 1e4 2e4 5e4 1e5 3e5 1e6, 50 replicates.

**Pool halves.** A source that is both a ChASM panel source and a test source of a dataset is
split by read-name hash parity (both mates of a pair together): test draws (all methods) come
from half 0, panel draws from half 1 (`panel_reads: disjoint`, the default; flag `pool_half=`),
so ChASM's panel never shares reads with a test draw. `panel_reads: shared` keeps one pool.

**Deduplication** (spec `dedup`, default `auto`): when marthe would deduplicate the library
(`dedup=auto` of the source: single-end, no duplicate flags) the CLI's 5'-position / strand /
span-length rule is applied to the single-end reads of each draw **for every method**: marthe
on its passing reads (exactly as `marthe.py call`), KaryoRxRy / Ry / Rx and the ChASM counts on
all reads of the draw before their own filters (flag `dedup_removed=`). Paired reads are never
deduplicated (as the CLI). `dedup: none` = no deduplication for anyone (sensitivity run).

**Y mismapping** (dataset `y_mismap`, default 0): simulated XX libraries have no Y read at all,
real ones have a few mismapped Y reads. `y_mismap: RATE` adds Poisson(RATE x N) Y reads to each
draw, `y_mismap: empirical` (the template's choice for every simKaryo dataset) Poisson(r x N)
with r resampled per draw from the Y / total fractions of the 282 female shotgun libraries of
ChASM_empirical.tsv (54 % have no Y read, mean 2.8e-5). The same number of reads is added for
**every method** (seeded per draw, flag `y_mismap=k`): to the Y count of KaryoRxRy / Ry / Rx
(MAPQ >= 30) and of ChASM, and to marthe as k fragments with the stratum of a random passing
read of the draw and a chromosome-Y bin drawn in proportion to that stratum's M (a uniformly
random mappable Y position).

### 4. Methods (`methods.py`, `chasm.py`)

* **marthe**: reads of the draw with `passes`; if marthe would deduplicate this library
  (`dedup=auto`) the 5'-position/strand/length rule (`fragments.position_duplicates`, the rule
  of the CLI) is applied inside the draw; counts per (stratum, bin) -> `SampleCounts` ->
  `marthe.infer_counts` (the function `call` itself uses, with `setup_model`, the config,
  priors, arm scan and bundle M of the CLI; the argument defaults come from the CLI parser;
  extra CLI options with `marthe_args` in the spec) -> `output.summary_row`. Recorded: label of
  the MAP karyotype (`raw_call` = karyotype name), posterior of that label (sum over karyotypes
  with the same label), posterior of the truth, and flags (`map`, `p_map`, `log10bf`, `p_male`,
  `callable`, `qc`). Confident: label posterior >= 0.9. The adapter reproduces `marthe.py call`
  on the source BAM exactly when the draw is the whole source (`test_bench_marthe.py`).
* **marthe options per dataset and per source** (spec): `marthe_args` of the spec (every
  draw), `marthe_args` of a dataset (appended), and `baseline` of a dataset: `default` (the
  CLI's choice: the bundle's sidecar `<bundle>.baseline.npz` if it exists; also when the key is
  absent), `none` (`--no-baseline`), a file (`--baseline FILE`, relative to the spec) or a
  mapping `{source: value, '*': fallback}`, so that each test source can get e.g. its
  leave-one-out baseline (learned without that library). Every option set gets its own CLI
  `Setup` (`Marthe.setup_for`, built once before the workers fork); the row's flags name the
  baseline used (`baseline=FILE|none`). The baseline is part of the invariant spec (a changed
  baseline is not resumed into the same OUT without `--force-spec`).
* **marthe_nobl**: marthe with the same options but `--no-baseline` (the baseline's effect);
  where marthe already runs without baseline (e.g. `baseline: none`) the row is copied, not
  recomputed.
* **marthe_noscreen**: marthe with the same options plus `--no-screen` (no aberrant-bin/region
  screen, design §7c; ablation).
* **marthe_evid**: marthe on the same draw under the legacy prior D of `rescore.py`: the call
  options start with `marthe.LEGACY_PRIOR_ARGS` (`--x-aneuploidy-scale 1 --epsY-prior-noY
  1,1,1,1`: the config's incidences, equal εY weights; the `call` default until 2026-12-13),
  then the marthe options; its rows therefore equal the marthe rows of runs made before the
  default change (e.g. full_v1), not those of the current default prior `SX10_wnoY1,1,0.3,0`.
  One inference serves marthe and marthe_evid only when their options are equal. Plus the
  evidence split of the inference
  (`model.infer(..., evidence="epsY+mix")`): per karyotype the marginal log likelihood at every
  εY grid value, `L_epsY[k, y]`, and at every mixture state, `L_mix[k, j]` (each the integral
  over the other nuisances with their default priors; every block evaluated relative to its own
  best grid point, so the split stays exact when the εY weights are changed, even to 0;
  `logsumexp_y(L_epsY[k, y] + log w_y)` = marginal_loglik[k] for the default equal weights).
  Written per chunk to `<chunk>.evid.npz` (see section 5) for `rescore.py`.
* **KaryoRxRy / Ry / Rx**: reads with MAPQ >= 30 counted per contig (the originals read
  `samtools view -q 30` output and count every line, no length filter); `rxry.karyo_rxry_call`
  (shotgun thresholds, plus R21 > 0.02 -> T21 as in the ChASM paper), `rxry.ry_call`,
  `rxry.rx_call` (first 24 header contigs and their lengths, as `RX_identifier.R`).
  `Consistent_with_*` / "consistent with" assignments are kept as calls but are not confident;
  confident = a definitive assignment.
* **KaryoRxRy_cal**: KaryoRxRy with its windows and R21 cut rescaled to the dataset's own
  euploids (`methods.karyo_calibration`): Rx, Ry and R21 of the whole panel pool of the
  dataset's XX and XY panel sources (the panel half when split, i.e. never the test reads);
  XX Rx windows x Rx_XX / 0.055, XY Rx windows x Rx_XY / 0.0285, Ry windows x Ry_XY / 0.00255,
  R21 cut x R21 / 0.0143 (original window centres; euploid R21 of the original cut). Flag
  `cal_scale=`. On the mini simKaryo sources the scales are close to 1 (Rx 0.0585 XX / 0.0288
  XY, Ry 0.00264, R21 0.0136-0.0156: the simulations sit at the centres of the original
  windows; KaryoRxRy's low-N errors there are sampling noise around fixed windows), but the
  variant matters for other protocols / aligners.
* **ChASM**: per-chromosome counts of reads with MAPQ >= 25 and SEQ length >= 35 on contigs
  1..22, X, Y (CHASM_input.sh: `samtools view -q 25`, `length($SEQ) >= 35`; duplicate-flagged
  reads are absent from the pool, position duplicates removed as above). ChASM is
  cohort-based, two designs per (dataset, N):
  * `cohort` (method `ChASM`): a panel of `panel_per_sex` XX + XY euploid draws (default
    50 + 50, same protocol). `panel: {XX: [src1, src2, ...], XY: ...}` lists one or more
    individuals per sex, used in turn. Panel draws have their own seeds (`seed_of(dataset,
    'panel', sex, case, N, r)`: never a test draw) and come from the panel half of a split
    source, so **no test draw is a panel member** and no test read is a panel read. Every test
    draw (euploid or not) is evaluated in a run = panel + one batch. Batches (`make_batches`):
    seeded shuffle, at most `batch` draws (default 5, i.e. <= ~5 % of a run) and at most
    `max_per_type` draws of one aneuploid truth per run (default 1; euploids uncapped), types
    mixed; composition in `chasm_<mode>.batches.tsv`, flag `batch=n(aneuploid=k)`. Flags
    `panel_sources=XX:a,XY:b`, `single_individual_panel` (one individual per sex: no
    between-individual variance, ChASM's Dirichlet concentration overestimated), and
    `panel_individuals_below_30` (ChASM's authors require >= 30 individuals per protocol).
    The Dirichlet estimation filter `min_reads` is ChASM's 6e4 when the median panel total
    reaches it, else half of it (recorded as `chasm_fit_min_reads`). `chasm.panel_depth` draws
    the panel at a fixed depth instead of N (deep panel, shallow tests). Fewer than 30 usable
    panel draws: ChASM is not run (`chasm_error=panel_too_small`).
  * `external` (method `ChASM_ext`): the shotgun rows of `ChASM_empirical.tsv`
    (`external_protocol`, e.g. "dsLibrary UDG half 2015", or all) are the panel, test draws are
    added in the same batches with the panel's protocol label, `min_reads` 6e4 (flag
    `external_panel`: protocol, aligner and lab mismatch by construction). The reference for
    ChASM's false-positive rate and calibration when the cohort panel is single-individual.
  Call = raw MAP of both analyses (`sca_call` + `autosomal_call`); posterior of the call =
  product of the two maxP; posterior of the truth = product of the two class posteriors (0 if
  the truth is not one of ChASM's classes). Confident = both maxP >= 0.95 (summary_calls'
  minPosterior). Flags: `below_chasm_min_reads_6e4` (summary_calls' minTotal), `maxP_below_0.95`,
  `unusual`, `possible_contamination`, `run=`, `chasm_error=` (runChASM failed for that run:
  "method not run", excluded from the metrics). R runs with HOME, XDG and R user directories under `chasm_<mode>_work/rtmp/home` (nothing written into the real home). R's session temporary directory is
  `chasm_<mode>_work/rtmp` (TMPDIR), never /tmp.

### 5. Runner (`run_bench.py`)

    run_bench.py SPEC.json|yaml [--out DIR] [--threads N] [--reps R] [--depths a,b] [--methods m1,m2]
                 [--datasets d1,d2] [--dry]

(`--datasets`: compute only these datasets, e.g. in order of importance; `bench.tsv` still
collects every finished chunk of the spec.)

Spec (JSON or YAML; relative paths are relative to the spec file):

```yaml
name: mini_dry
bundle: path/to/marthe_bundle.GRCh37.<hash>      # the bundle every source was made with
ref: null            # default: the bundle's FASTA
cache: null          # marthe --cache (truncated-read M tables)
marthe_args: []      # extra 'marthe.py call' options, e.g. [--no-arms]
sources: {female: a.npz, male: b.npz, down: c.npz}
depths: [1000, 2000, 5000, 10000, 20000, 50000, 100000, 300000, 1000000]
reps: 50
chunk_reps: 10       # replicates per result file
methods: [marthe, KaryoRxRy, Ry, Rx, ChASM]
dedup: auto          # or none (no deduplication for any method)
chasm: {modes: [cohort, external], panel_per_sex: 50, batch: 5, max_per_type: 1,
        external_protocol: "dsLibrary UDG half 2015", panel_depth: null}
datasets:
  - name: sim
    protocol: simKaryo                 # ChASM protocol label of the dataset
    y_mismap: empirical                # or a rate, 0 = off (section 3)
    panel_reads: disjoint              # or shared (section 3)
    panel: {XX: female, XY: [male, male2]}   # entries: source or {source, transform, gc, gc_cov}
    cases:
      - {source: down}                               # identity, no GC bias
      - {source: male, transform: T21}
      - {source: female, transform: X0, gc: random}
      - {source: female, gc: random, gc_cov: ext}    # bias on GC +-150 bp
```

(`methods` may also hold `KaryoRxRy_cal`, `marthe_nobl`, `marthe_noscreen` and `marthe_evid`; a dataset may set `marthe_args` and `baseline`, see section 4.)

Draws are seeded by `common.seed_of(dataset, case id, N, rep)` only (y-mismapped reads and the
marthe draw from the same seed), so a spec with other methods (e.g. `specs/full_v1_evid.yaml`:
full_v1 with `methods: [marthe_evid]`) reproduces exactly the draws of an earlier run.

Inputs and outputs of a development copy of the code: `common.PROJECT` (sources, bundles,
`third_party`) is the parent of the code directory or `$MARTHE_PROJECT`; default outputs are
always next to the code directory itself (`common.LOCAL_WORK` = `<code>/../work/bench`): the
default `--out` of run_bench.py (`common.RESULTS` = `work/bench/results/<name>`) and the default
`--out-dir` of make_source.py (`work/bench/sources`). A copy run with `MARTHE_PROJECT=<project>`
thus reads the project's inputs but writes into the project only through an explicit `--out` /
`--out-dir` (missing truncated-read tables are still written next to the bundle the spec
names, as in the real tree).

Work is split into chunk files under `OUT` (default `work/bench/results/<name>/`): per
(dataset, N, case, block of `chunk_reps` replicates) a result TSV + the ChASM counts of the same
draws, the ChASM panel counts (`panel_<sex>.N<Np>.p<P>.counts.tsv`), and per (dataset, N, mode)
a ChASM result TSV, its batch composition and an input signature (`.sig`). Rerunning resumes: a
chunk is skipped when it exists and holds every requested method; a chunk lacking a method gets
only that method computed and merged (the draws are deterministic); a ChASM result is redone
when its inputs changed. `reps`, `depths`, `methods`, `chunk_reps`, `chasm` and the case lists
may change between runs into the same `OUT` (e.g. `--reps 100` extends a 50-rep run); any other
difference from `OUT/spec.json` is refused (`--force-spec`). `OUT/spec.json` also records
marthe's CLI default prior (`marthe_default_prior`, e.g.
`x_aneuploidy_scale=10;epsY_prior_noY=1,1,0.3,0`): a run whose `marthe` / `marthe_nobl` / `marthe_noscreen` rows depend on it (some draw without both
`--x-aneuploidy-scale` and `--epsY-prior-noY` in its options) is refused when OUT recorded
another one or none (an OUT of the earlier code, made under the legacy default), so existing
chunks never mix two default priors; give the prior options in `marthe_args`, use another
`--out` or `--force-spec`. `marthe_evid` (pinned to D) and the competitors are not affected.
`--threads` forks worker processes over chunks (each single-threaded; the bundle and sources
are loaded once and shared). The chunks of the current spec (requested methods only) are concatenated to `OUT/bench.tsv`:

    dataset source transform gc case truth N rep method call raw_call correct correct_sex
    confident posterior_of_call posterior_truth n_used n_pool seed flags

(`correct` = label equality; `correct_sex` = right phenotypic sex, i.e. Y present or not;
`n_used` = what the method used: marthe kept fragments, ChASM total, KaryoRxRy Na, Ry nX+nY, Rx
reads on the 24 chromosomes; `n_pool` = thinned pool size of the draw.)

With method `marthe_evid` every chunk also gets `<chunk>.evid.npz` (`run_bench.write_evidence`):
draw identifiers (dataset, source, transform, gc, case, truth, N, rep, seed, n_pool), status
(`ok` / `no_fragments` / `insufficient_pool`), the row's call / posteriors, the karyotypes once
(name, harness label `common.marthe_label`, prior role unaffected / sexchrom / autosomal / arm,
sex, kind, config class, incidence) and per draw the log prior used, `marginal_loglik`, `post`,
`map_index`, `L_epsY` (+ `epsY`, `epsY_lp`) and `L_mix` (+ `mix_c`, `mix_partner`, `mix_lp`).

### 5b. Re-scoring prior policies (`rescore.py`, `evid_cli.py`)

    rescore.py [OUT ...] [-o DIR] [--policies all|grid|gridX|NAME ...] [--real REAL.evid.npz ...]
               [--require-real DATASET ...] [--soft-truth LIB ...] [--compare OUT/bench.tsv]
               [--incidences config|sidecar|CONFIG] [--incidence NAME=Q ...]
    evid_cli.py --bundle BUNDLE -o REAL.evid.npz [--baseline FILE|--no-baseline|--baseline-dir DIR]
                COUNTS ...

`rescore.py` recomputes every draw's posterior under karyotype prior policies (`S<s>`:
sex-chromosome conditions at s × incidence × P0(sex), `equal`: `marthe.py call --sex-prior
equal`; the priors are rebuilt with the CURRENT `config.recompute_priors`, arm conditions
included, from the incidences of `--incidences`: by default those of the karyotype config of the
sidecar's run as it is now, see below) × εY weights (`weq` or `w1,1,1,0.1` ...), exactly as `model.infer` (log prior +
marginal, normalised, MAP), maps the MAP karyotype to the harness label as the marthe rows
(`methods.marthe_label_stats`), and writes `metrics.tsv` (report.py metrics), `criterion.tsv`
and `rescore.md` (ranked pre-registered criterion of every policy against the reference D =
`S1_weq`, then summary.md-style tables). **D is the LEGACY default of `marthe.py call`** (config
incidences, equal εY weights; `--x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1` today). The
re-scoring of full_v1 (`work/bench/results/full_v1_evid/rescore`) chose `SX10_wnoY1,1,0.3,0`,
which is the `call` default since 2026-12-13 (`rescore.CLI_DEFAULT_NAME`, marked "current CLI
default" in rescore.md); D stays the reference of the pre-registered comparison, and sidecars
must still be made under D (marthe_evid and evid_cli.py pin it). Default grid: S ∈ {1, 3, 10, 30, 100}, equal × εY
weights {equal, 1,1,1,0.3, 1,1,1,0.1, 1,1,1,0, 1,1,0.3,0.03}. X-aneuploidy family (`gridX`,
`marthe.py call --x-aneuploidy-scale S --epsY-prior-noY W`): `SX<s>` (only klinefelter, Turner,
XXX at s × incidence × P0(sex), s ∈ {1, 3, 10}) × `wnoY<w>` (εY weights w for the karyotypes without a Y,
equal for those with one; w ∈ {1,1,1,1, 1,1,1,0.1, 1,1,1,0, 1,1,0.3,0}); `SX1_wnoY1,1,1,1` = D.
The per-karyotype re-weighting is exact: logsumexp_y(L[k, y] + log w_{k,y}) for every karyotype
whose weights are not equal, the stored marginal otherwise. "Has a Y" / "X aneuploidy" come
from the karyotypes' X / Y copy numbers (evid_cli.py stores them from the dosage matrix:
`cond_X_lo/hi`, `cond_Y_lo/hi`; run_bench sidecars: rebuilt from the karyotype config); a
`wnoY` (`SX`) policy is an error for a sidecar without chromosome-Y (-X) bins. Sidecars made
with `--epsY-prior-noY` (`epsY_lp` NaN, per-karyotype `epsY_lp_k`) are rejected like every
non-default sidecar.
`--policies all` (default) = `grid` + `gridX`. `--compare` checks that D reproduces rows of a
bench.tsv made under D: its marthe_evid rows if present, else its marthe rows, which are D only
for runs made before the default change (`--compare-method` to choose). `evid_cli.py` writes the
same sidecar for saved counts files of real libraries (`call --save-counts`), through the CLI's
code path (`methods.Marthe.run_counts`: `setup_model` + `infer_counts`) with the legacy prior
options first (as marthe_evid; further call options after `--`); `rescore.py --real` uses them for
SAFETY (b): with `--truth` labels (evid_cli), every library the default calls correctly (MAP
harness label == truth) must be called correctly under the candidate; without a truth, a library
called euploid by default must not get an aneuploid call. Flips of `--soft-truth` libraries
(default Oase, prs012WGC) count but are listed separately. Several `--real` sidecars (one per
build) are allowed; a dataset of `--require-real` (default real_hs37d5 real_hg38 real_t2t
real_ena_hs37d5) missing leaves SAFETY (b) `incomplete`. Besides `criterion.tsv`, `--real` writes
`real_safety.md` / `real_safety.tsv` (every flip of every policy with posteriors) and
`real_calls.tsv`; without EVID arguments only these are written. The bundle's
default baseline was learned on the real libraries themselves; `--baseline-dir DIR` gives every
library its own `DIR/<sample>.baseline.npz` instead (leave-one-out baselines, e.g. symlinks
named by the counts files' sample names), which makes SAFETY (b) a fair check.

Verdicts (`criterion.tsv` column `verdict`, `rescore.md`): `pass` only when every clause was
evaluated and passed; `incomplete` when SAFETY (a), GAIN and the cell losses pass but SAFETY (b)
was not evaluated (no `--real`): not a pass, and no policy may be made the default on it;
`reference` for D itself; `FAIL` otherwise. Sidecars must come from D, the legacy default
policy (stored prior = config prior, equal εY weights): re-scoring a sidecar made with
`--sex-prior`, `--sex-aneuploidy-scale`, `--epsY-prior`, `--x-aneuploidy-scale` ≠ 1 or
`--epsY-prior-noY` ≠ equal call options (spec `marthe_args` or evid_cli options after `--`), or
one made with the current `call` defaults outside marthe_evid / evid_cli, is an error, because
its prior or marginal carries that run's policy.

**Prior fix of 2026-12-15 and incidences.** Since 2026-12-15 an M/F condition's incidence is
read as per birth of its sex, so its prior is incidence × P0(sex) (before: the incidence itself,
twice its share of births); and the 1q21.1 deletion incidence is 2.9e-4 (was 4.6e-8). Re-scoring
picks up both: the policy priors are always rebuilt by the current `config.recompute_priors`
(only the marginal likelihoods come from the sidecar), and `--incidences config` (default) takes
every incidence but the arm events' (which keep the stored `--arm-prior`) from the run's
karyotype config as it is now (`--config` of the sidecar's `marthe_args`, else
`data/homo_sapiens.cfg`; every sidecar karyotype must be in it with the same class and sex).
`--incidences sidecar` uses the stored incidences (those of the run), `--incidences CONFIG` another
config, `--incidence NAME=Q` overrides one condition (autosomal: NAME without `_m`/`_f`).
`rescore.md` / `real_safety.md` state the source, every incidence that differs from the stored
one and how the sidecars' stored priors were built. The check that a sidecar was made under D
(`check_default_sidecar`, `stored_prior_construction`) accepts the stored log prior when it is
the S1 rebuild from the stored incidences under the corrected or the pre-fix construction
(`config.recompute_priors(..., per_sex=False)`). For pre-fix sidecars (all sidecars made before
2026-12-15) or changed incidences, D re-scored no longer reproduces the stored marthe_evid rows,
so `--compare` reports differences; that is expected.

### 5c. Rule-out columns from sidecars (`ruleout.py`)

    ruleout.py EVID [EVID ...] -o OUT.tsv [--policies NAME ...] [--rule-out NAME[,NAME...]|none]

For each draw and policy (default `S1_weq` and the CLI default), the helper recomputes the
summary columns of `marthe.py call` (README *Outputs*): `log10_bf_vs_second` and
`bf_alternative`, and for a euploid call `not_excluded`, `log10_bf_vs_ruleout`,
`ruleout_alternative`, `euploid_not_established` and `n_needed_euploid`. They are always
computed for the call **under the policy being scored**, which may differ from the sidecar's
own call.

**Evidence columns (any sidecar).** Every BF is (m_call − m_k) / ln 10, with m the policy's
marginals (`rescore.policy_marginal`); the karyotype prior cancels, but the call depends on it.
- `bf_alternative` is the karyotype with the highest policy posterior among those not
  equivalent to the call.
- `not_excluded` holds the rule-out karyotypes of the call's sex whose BF is below log10 20,
  plus those equivalent to the call, ordered by BF ascending. The rule-out set is the stored
  `ruleout_set` (format 2), the CLI default list resolved on the sidecar's condition table
  (format 1), or `--rule-out`.
- `log10_bf_vs_ruleout` / `ruleout_alternative` are the smallest of these BFs and its karyotype.
- The flag is set when `not_excluded` is not empty.

These columns are exact under every policy for both formats: they need only the marginals and
the equivalence classes. Format 2 stores the classes as dosage classes (`equiv_class`); format 1
derives them from the evidence (karyotypes whose `L_epsY` rows agree within 1e-9 nats). This
covers, e.g., `work/bench/results/full_v1_evid`, `work/manuscript/lowN/bench` and
`work/manuscript/realds/bench`.

**Power column (format 2 only).** `n_needed_euploid` is NA for format 1 sidecars.
- Sidecar format 2 (`EVID_FORMAT`, sidecars made by this code; `methods.ruleout_evidence`) adds
  per draw:
  - `equiv_class` (K,): the dosage-equivalence classes on the bins the model used;
  - `ruleout_set` (K,): the rule-out karyotypes;
  - `euploid_index` (2,) = [unaffectedfemale, unaffectedmale];
  - `elbf_euploid` (2, K): the approximate expected log BF (nats) of every karyotype against
    each euploid, at the draw's N and that euploid's own MAP nuisance values
    (`model.elbf_vs_euploid`: N_eff·KL of the bin shares, or Gaussian on the region totals);
  - `n_needed_k` (2, K): the N needed per rule-out karyotype of that sex;
  - `n_needed_euploid` (2,): the N needed for all of them.
  - N here is in retained fragments (the fragments marthe keeps after its read filters and
    the bin screen, `n_used`), not in sampled reads (the draw's depth `N` of the benchmark
    tables): compare `n_needed_euploid` with `n_used`.
- Under D these keys reproduce the CLI exactly. Under another policy, n_needed uses D's
  nuisance fit, which is an approximation: the εY weights may move the euploid's MAP εY, and
  the karyotype posterior moves σ_c's posterior mean. `tests/test_ruleout_bench.py` checks it
  against the CLI on draws of real trisomy-21 libraries.
- Format 1 sidecars cannot give n_needed. It needs the draw's bin or region shares at the
  euploid's fitted nuisance values (stratum composition, MAP mixture, ε, εY, τ) and σ_c's
  posterior mean, none of which they store.
- To get format 2 sidecars, rerun marthe_evid on the same spec with this code (draws are
  reproducible from their seeds).

`rescore.py` reads both formats unchanged.

### 6. Report (`report.py`)

    report.py OUT/bench.tsv [-o OUT/report]

Per method x dataset x truth x N: accuracy of the MAP call, sex accuracy, no-call rate,
confident fraction and accuracy of the confident calls (marthe >= 0.9, ChASM >= 0.95,
KaryoRxRy / Ry / Rx definitive assignments), euploid false-positive rate (any / confident
aneuploid call), mean posterior of the truth, whether the method can express the truth at all
(`supported`; Ry/Rx: XX/XY; KaryoRxRy(_cal): sex karyotypes + T21; ChASM: sex karyotypes +
T13/T18/T21), `n_error` (draws where the method could not be run: failed runChASM cohort,
excluded from every metric and shown as `err k`), `pool_frac` / `dependent` (median N / thinned
pool > 0.2, `~`). Calibration of marthe and ChASM (posterior of the call in bins vs empirical
accuracy) only on truths the method can express and without failed runs, per dataset and depth
band (N < 6e4 = below ChASM's validity range, N >= 6e4) and pooled. Minimal N from which
accuracy stays >= 95 %. Files: `metrics.tsv`,
`calibration.tsv`, `min_n.tsv`, `summary.md`, `acc_<dataset>.png`, `conf_<dataset>.png`,
`confacc_<dataset>.png`, `calibration.png`.

## How to run

    B=/path/to/project          # parent of code/ and work/
    N="nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
    cd $B/code/bench
    # sources (one per BAM; --gc-ref = whole-genome FASTA when the bundle is partial)
    $N python3 make_source.py $MARTHE_SIM_DIR/Down_0_01.bam \
        --bundle $B/work/e2e/genmap/marthe_bundle.GRCh37.755d1332f1f1 \
        --gc-ref $MARTHE_REF_GRCH37 \
        --subsample 0.06 --seed 1 --name mini_Down
    # benchmark + report
    $N python3 run_bench.py specs/mini_dry.json --threads 1
    $N python3 report.py $B/work/bench/results/mini_dry/bench.tsv
    # tests (fast; temporary files in code/.pytest_tmp)
    cd $B/code && $N python3 -m pytest -q bench/tests

The mini dry run's sources are the simKaryo `*_0_01.bam` of nonAffectedFemale, nonAffectedMale,
Down and criduchat subsampled to 6 % (~28k reads each, seed 1, names `mini_<karyotype>`).
On the mini bundle marthe only sees chromosomes 21, 22, X and Y (about 6 % of the reads; the
other chromosomes' conditions are untestable and keep their prior), while the competitors see
the whole genome; the dry run only checks that everything runs. For the real benchmark build
the whole-genome bundle once (`marthe.py prepare`), remake the sources with it (the runner
refuses sources made with another bundle) and use `specs/full_example.yaml` as a template.
Source size: the thinned pool must hold N reads, i.e. >= ~N / 0.1 reads for the strongest
GC biases with a 1/2 transform: about 1e7 reads per source for N = 1e6.

## Known limitations

* **ChASM cohort mode on simulations**: simKaryo females have no Y read at MAPQ >= 25, so
  without `y_mismap` the XX cluster of ChASM's sex model has zero variance in Y and `runChASM`
  fails (`solve.default(): system is exactly singular`). The template sets `y_mismap:
  empirical` for every simKaryo dataset (section 3; identical for all methods). At small N most
  XX draws still have no Y read (as real shallow libraries would), so runChASM can still fail
  there; those draws are "not run" (`err` in the report), not wrong calls.
* **ChASM cohort panels are not a real cohort**: every simKaryo file of a karyotype is a
  subsample of ONE simulated individual (`simKaryo/cmdssubsample`), and the empirical datasets
  have 1-3 libraries per sex, far below ChASM's 30 individuals per protocol. The panel reads are
  disjoint from the test reads and the panel draws are never test draws, but the panel
  dispersion has little or no between-individual variance (flags `single_individual_panel`,
  `panel_individuals_below_30`; the report adds a note): ChASM's posteriors in `cohort` mode
  are overconfident by construction; use `ChASM_ext` (real external panel, with its own
  protocol mismatch) for ChASM's false-positive rate and calibration.
* ChASM's `min_reads` (6e4) is also its estimation filter: below it the cohort is fitted on the
  shallow panel itself (`chasm_fit_min_reads` flag), which ChASM's authors do not recommend.
  Calls below 6e4 reads are evaluated raw and flagged, as asked.
* Draws are of reads, not of read pairs: for paired-end sources a draw can hold one mate only
  (marthe counts a pair through its leftmost mate, the competitors count records). For the
  single-end aDNA data this is moot; `samtools view -s` would keep pairs together.
* marthe's library-level decisions are taken once per source: the truncated read length R
  (from the whole source's read-length histogram) and whether position deduplication applies;
  the deduplication itself is done inside each draw.
* The transforms thin reads, so an "empirical trisomy" has the GC/mappability profile of the
  two existing homologues, not of a third real one, and its overdispersion is binomial thinning
  (the same caveat as ChASM's own simulations). Thinning a chromosome to 2/3 also reduces the
  usable pool, so empirical aneuploids at large N need deep sources.
* Imposed GC weights are normalised over the pool's GC range; exp slopes near +-8 keep ~10 % of
  the reads, so deep sources are needed (insufficient draws are reported, not silently
  dropped).
* KaryoRxRy, Rx and Ry thresholds are those of the originals (calibrated on real GRCh37 shotgun
  aDNA). `KaryoRxRy_cal` rescales KaryoRxRy's windows and R21 cut to each dataset's euploid
  panel sources; Ry and Rx (sex only) are not recalibrated.
* ChASM's batches hold up to `batch` test draws next to 100 panel draws (default 5: <= ~5 %
  of a run, at most one draw of each aneuploid truth); a real cohort has ~1 % aneuploids.
  `batch: 1` gives that at ~5x the runChASM cost.
* `correct` is exact label equality: marthe's micro-deletion / arm calls on a trisomy count as
  wrong, and methods that cannot express a truth (Ry/Rx for any aneuploidy, KaryoRxRy for
  T13/T18/del5p, ChASM for del5p and XXYY) are always wrong on it (marked `*` / `n/s` in the
  report).
* On the mini bundle marthe uses ~6 % of each draw, so its accuracy there is not comparable to
  the whole-genome competitors; the whole-genome hs37d5 bundle does not exist yet.

## Robustness sets (`robustness/`)

Generators of the synthetic robustness test beds of the aberrant-bin/region screen (design §7c,
`../work/robust/SPEC.md`), from saved counts (`marthe.py call --save-counts`) of the hs37d5
bundle; the outputs are `*.counts.npz` for `marthe.py call --from-counts` plus `manifest.tsv`:

    python3 robustness/make_tb5.py --bundle B --counts COUNTS_DIR --out tb5            # TB5
    python3 robustness/make_tb5.py --bundle B --counts COUNTS_DIR --out tb5b --set tb5b  # TB5b
    python3 robustness/make_tb6.py --bundle B --counts COUNTS_DIR --out tb6            # TB6

* TB5: 8 sources (4 simKaryo euploids, 4 real libraries thinned to 1e6) × euploid/T21/T18/T13
  (trisomy injected by thinning every other chromosome to 2/3) × 0-4 artefact segments
  (×0.02/0.3/0.7/1.3/2.5; never the tested chromosome or acen-only segments).
* TB5b: trisomy 18 with an artefact on chr18 itself (18p ×0.3/×0.02, 18q ×0.3).
* TB6: artefacts on 1-3 bins inside large segments (×0.02/0.3/2.5/5), optionally plus two
  whole-segment artefacts; simM01 and HGDP00868 at 1e6; euploid, T21, T13.

`tests/test_robustness_sets.py` smoke-tests both generators on synthetic arrays.
