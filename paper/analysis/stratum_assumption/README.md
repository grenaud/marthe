# paper/analysis/stratum_assumption: does the bias of a fragment depend only on its stratum?

marthe models the expected share of the fragments of stratum `s` (fragment length x GC) that
start in bin `b` as proportional to `d(b) beta_b M_sb w(s)`: the bias `w(s)` of a fragment depends
only on its stratum, and every bin effect `beta_b` is shared by all strata. These scripts test
that assumption on the euploid libraries that trained the hs37d5 baseline, and describe the
shipped baselines. They produce:

- Table S1 of the supplement (`tab:supp-strata`) and the numbers of the paragraph "The stratum
  assumption" of the main text (Methods, conditioning on strata);
- the statistics of the shipped baselines quoted in the Baseline section of the main text
  (share of bins with `|log beta_b| < 0.01`, the 1q21.1 bin, the correlation of `log beta_b`
  with the GC content of the bin).

On the autosomal bins used for calling (centromere bins left out) and the strata of complete
fragments, each library's strata are split into thirds of fragment length or of fragment GC
(weighted by the library's fragments). For each third `g` and bin `b`, observed counts `O_gb` are
compared with the counts `E_gb` expected under the euploid model given the stratum totals,
with the library's leave-one-out baseline (the baseline learned from the other 14 libraries).
Under the assumption, `y_gb = log((O_gb + 1/2)/(E_gb + 1/2))` is the same in every third up to
Poisson noise. The scripts report the noise-corrected correlation over bins of `y_gb` between
the first and last third, the standard deviation of the stratum-by-bin interaction beyond
Poisson noise, and the departures of whole autosomes pooled over all strata.

## Scripts

| script | reads | writes (in `--out`) | manuscript |
|---|---|---|---|
| `common.py` | | (imported: library list, input layout, options) | |
| `baseline_stats.py` | `baselines/`, bundle | `baseline_stats.json` | Baseline section: 75% of the 719 bins with `|log beta| < 0.01`, 1q21.1 `log beta = 0.28`, all others `< 0.05` |
| `separability.py bwa`, `separability.py brewery` | `counts_<aligner>/`, `loo_<aligner>/`, bundle | `sep_<aligner>.{libs.tsv,regions.tsv,summary.json,d.npz}` (+ `.out`, `.err` from `run.sh`) | Table S1 (correlation and interaction of the length and GC thirds), "The stratum assumption" |
| `gc_link.py` | `baselines/`, bundle, `sep_bwa.{d.npz,libs.tsv}` | `gc_link.json` | Baseline section: correlation of `log beta` with bin GC (0.65), slope per 10 points of GC |
| `pooled_chrom.py` | `counts_bwa/`, `loo_bwa/`, bundle | `pooled_chrom.tsv` | per-autosome departures pooled over strata, BWA (largest: chromosome 19 of cth842) |
| `pooled_chrom_gc.py` | `pooled_chrom.tsv`, `gc_link.json` | `pooled_chrom_gc.tsv` | correlation of those departures with chromosome GC (median absolute correlation 0.80) |
| `run.sh` | | runs the six steps in order | |
| `stage_inputs.sh` | `$MARTHE_WORK` of the published run | the input folder below, with `SOURCES.tsv` | |

The "Chromosomes" columns of Table S1 are `sd_pooled_chrom_*` and `max_abs_pooled_chrom_*` of
`sep_<aligner>.summary.json` (key `loo_GC3`); the correlations are `r_true_*` and the
interactions `sd_int_*` (keys `loo_LEN3` and `loo_GC3`). Medians and ranges are over the 13
libraries with at least 4 M fragments (all but Oase and RISE580).

## Inputs

A self-contained folder (`$MARTHE_STRATA_INPUTS` or `--inputs`), 32 MB, with every library
under its short name:

    counts_bwa/<lib>.counts.npz          fragment counts (marthe count) of the BWA-aligned library
    counts_brewery/<lib>.counts.npz      the same library aligned with brewery
    loo_bwa/<lib>.baseline.npz           leave-one-out baseline (the other 14 libraries), BWA
    loo_brewery/<lib>.baseline.npz       the same, brewery
    baselines/hs37d5_E1.baseline.npz          shipped BWA-trained baseline
    baselines/hs37d5_E1.brewery.baseline.npz  shipped brewery-trained baseline
    baselines/hs37d5_E1.with_acen.baseline.npz  optional: the earlier BWA baseline that still
                                                had the centromere bins (one list in gc_link.json)
    SOURCES.tsv                          origin (relative to the working directory) and md5

The 15 libraries are Oase, RISE580, BC25, cth842, HGDP01224, Ajv58, Labrana (La Braña), ATP2,
HGDP00868, Bichon, irk034, HGDP00545, JHM06, SS6004475 and sf12. The two shipped baselines are
also in the data record [10.5281/zenodo.25775736](https://doi.org/10.5281/zenodo.25775736),
with the bundle `hs37d5_E1.npz` + `hs37d5_E1.json` (220 MB), which the scripts need as well
(`$BUNDLE` or `--bundle`, path without extension). The counts were made with the bundle and
are rejected with any other.

The input folder is archived in the results record as
`marthe-2.0.2-results/stratum_assumption/inputs/`, next to the outputs of the published run
(`stratum_assumption/outputs/`); point `$MARTHE_STRATA_INPUTS` at it. In the archived copy, the
`meta["bam"]` string of the 30 count files had its server path replaced by a placeholder, so
their md5 differs from `SOURCES.tsv`; the counts are unchanged, and the archive's
`PATHS_SCRUBBED.tsv` lists the md5 before and after. `stage_inputs.sh DEST` builds the input
folder from the working directory of the published run (`$MARTHE_WORK`), copying the exact
files used.

## Running

From the repository root, with the outputs written outside the repository:

    MARTHE_STRATA_INPUTS=/path/to/strata_inputs BUNDLE=/path/to/hs37d5_E1 \
        OUTDIR=/path/to/stratum_assumption_out bash paper/analysis/stratum_assumption/run.sh

`PY` selects the Python (default `python3`; numpy is the only package needed besides marthe,
which is imported from `$MARTHE_CODE`, else from this repository). Each script also runs on
its own with `--inputs`, `--bundle` and `--out` (`--help`); `gc_link.py` needs the outputs of
`separability.py bwa`, and `pooled_chrom_gc.py` those of `gc_link.py` and `pooled_chrom.py`, in
the same `--out`. The whole run takes about 10 seconds on one core.

## Regression check

The scripts are those of the original analysis with the paths replaced by options and the
input files named by library short name; the computations are unchanged. Rerun from the
staged input folder with the Zenodo bundle, every output (`*.json`, `*.tsv`, `sep_*.out` and the
arrays of `sep_*.d.npz`) was identical to that of the original run; the `.err` logs differed
only in the file path and line number printed with numpy's warnings.
