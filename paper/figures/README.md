# paper/figures: every figure and table of the manuscript from the published results

`make_all.py` redraws the 20 figures of the main text and the Supplementary material, and writes
the numbers of the data tables, from the benchmark results archived on Zenodo
(`marthe-2.0.2-results.tar.gz`, doi:10.5281/zenodo.25254249) alone. It needs no read data, no
bundle and no benchmark run.

## How to run

```bash
source paper/env.example.sh       # or set MARTHE_RESULTS yourself
tar xzf marthe-2.0.2-results.tar.gz -C "$(dirname "$MARTHE_RESULTS")"
python3 paper/figures/make_all.py --results "$MARTHE_RESULTS" --out figures_out
```

`--results` is the extracted `marthe-2.0.2-results/` directory (default: `$MARTHE_RESULTS`); it
holds `main_brewery/`, `supplement_bwa/`, `ruleout/` and `present_day_bwa/`, which `make_all.py` reads,
and the other folders described in the archive's `README.md`. Options: `--png`
also writes a PNG of every figure; `--no-figures` writes the tables only; `--stored-tables`
plots Fig. 6, S4, S5 and S6 from their stored summary tables (see "Precision" below); `--code`
is the marthe code root (default: `$MARTHE_CODE`, else this repository; `bench/common.py` is
imported for the karyotype labels). It takes about 30 s on one thread.

Use the package versions of `paper/requirements.txt` (Python 3.8, numpy 1.22.1, pandas 1.5.3,
matplotlib 3.5.1, scipy 1.7.3): other matplotlib versions lay out text and markers slightly
differently. Set `MPLCONFIGDIR` to a writable directory if your home directory is not.

The plotting code is that of `paper/analysis` (`figures.py`, `concordance.py`,
`ruleout_analysis.py`); `make_all.py` only reads the tables and calls it. To recompute the
tables themselves from the benchmark outputs, see `paper/analysis/README.md`.

## Figures

`R` = the results directory. The functions are in `paper/analysis/` unless marked `make_all`.

| Manuscript | Label | File written | Results tables read | Code |
|---|---|---|---|---|
| Fig. 1 | `fig:posterior` | `fig1_simulations.pdf` | `R/main_brewery/draws_all_new.tsv` | `figures.fig_post_comp` (F1) |
| Fig. 2 | `fig:empirical` | `fig2_empirical.pdf` | `R/main_brewery/draws_all_new.tsv` | `figures.fig_post_comp` (F2) |
| Fig. 3 | `fig:logbf` | `fig3_logbf.pdf` | `R/main_brewery/{draws_all_new,t2_logbf_by_N,t2_evidence_rate}.tsv` | `figures.fig_logbf` |
| Fig. 4 | `fig:methods` | `fig4_methods.pdf` | `R/main_brewery/t3_methods_by_group_N.tsv` | `figures.fig_methods` |
| Fig. 5 | `fig:trajectories` | `fig5_known_libraries.pdf` | `R/main_brewery/draws_all_new.tsv` (incl. `soft_truth`) | `figures.fig_known_libraries` |
| Fig. 6 | `fig:ruleout` | `fig6_ruleout_flag.pdf` | `R/ruleout/draws_ruleout.tsv` (stored: `flag_by_group_N.tsv`) | `ruleout_analysis.draws_from_table`, `flag_table`, `plot_ruleout` (R1) |
| Fig. S1 | `fig:supp-kl` | `figS1_kl_sex.pdf` | `R/main_brewery/t2b_kl_sex_by_dataset_N.tsv` | `figures.fig_kl` |
| Fig. S2 | `fig:supp-composition` | `figS2_methods_composition.pdf` | `R/main_brewery/t3_methods_by_group_N.tsv` | `figures.fig_methods_comp` |
| Fig. S3 | `fig:supp-softhard` | `figS3_euploid_hard_soft.pdf` | `R/main_brewery/methods_draws.tsv` | `figures.fig_known_euploid_fpr` |
| Fig. S4 | `fig:supp-established` | `figS4_confident_established.pdf` | `R/ruleout/draws_ruleout.tsv` (stored: `confident_established_by_group_N.tsv`) | `ruleout_analysis.combined_table`, `plot_ruleout` (R2) |
| Fig. S5 | `fig:supp-nneeded` | `figS5_n_needed.pdf` | `R/ruleout/n_needed_vs_Nstar_N50_by_dataset_truth.tsv` (`nn_truth_reads_median`, else `nn_truth_median`), `R/ruleout/draws_ruleout.tsv`, `R/main_brewery/draws_all_new.tsv` (`n_used`, `soft_truth`), `R/main_brewery/t2_evidence_rate.tsv` (stored: `established_depth_vs_n_needed_by_dataset_euploid.tsv`) | `ruleout_analysis.established_vs_n_needed`, `plot_ruleout` (R3); `make_all.ruleout_inputs`, `nn_truth_in_reads` |
| Fig. S6 | `fig:supp-aligner` | `figS6_aligner_concordance.pdf` | `R/{main_brewery,supplement_bwa}/{draws_all_new,draws_all_legacy,methods_draws}.tsv` (stored: `R/main_brewery/concordance_{marthe,methods}_by_section_N.tsv`) | `concordance.figure_tables`, `plot_concordance` (FS4) |
| Fig. S7 | `fig:supp-bwa-sim` | `bwa_F1_simulations.pdf` | `R/supplement_bwa/draws_all_new.tsv` | `figures.fig_post_comp` (F1) |
| Fig. S8 | `fig:supp-bwa-emp` | `bwa_F2_empirical.pdf` | `R/supplement_bwa/draws_all_new.tsv` | `figures.fig_post_comp` (F2) |
| Fig. S9 | `fig:supp-bwa-logbf` | `bwa_F3_logBF_vs_N.pdf` | `R/supplement_bwa/{draws_all_new,t2_logbf_by_N,t2_evidence_rate}.tsv` | `figures.fig_logbf` |
| Fig. S10 | `fig:supp-bwa-methods` | `bwa_F4_methods.pdf` | `R/supplement_bwa/t3_methods_by_group_N.tsv` | `figures.fig_methods` |
| Fig. S11 | `fig:supp-bwa-known` | `bwa_F5_empirical_known.pdf` | `R/supplement_bwa/draws_all_new.tsv` | `figures.fig_known_libraries` |
| Fig. S12 | `fig:supp-bwa-kl` | `bwa_FS1_KL_sex_decomposition.pdf` | `R/supplement_bwa/t2b_kl_sex_by_dataset_N.tsv` | `figures.fig_kl` |
| Fig. S13 | `fig:supp-bwa-composition` | `bwa_FS2_methods_composition_aneuploid.pdf` | `R/supplement_bwa/t3_methods_by_group_N.tsv` | `figures.fig_methods_comp` |
| Fig. S14 | `fig:supp-bwa-softhard` | `bwa_FS3_emp_known_euploid_hard_vs_soft.pdf` | `R/supplement_bwa/methods_draws.tsv` | `figures.fig_known_euploid_fpr` |

The supplementary figure numbers follow the order of `supplement.tex`. In the analysis runs the
same figures are written under their working names (`F1_simulations` ... `FS4_aligner_concordance`,
`R1_flag_rate_vs_N` ... `R3_n_needed_vs_Nstar`); `make_all.py` gives them the manuscript names.

## Tables

All tables are typeset by hand in the LaTeX sources; the files below hold their numbers.
`T` = `<out>/tables` of `make_all.py`.

| Table | Label | Results tables | Written by `make_all.py` | Computed by (full analysis) |
|---|---|---|---|---|
| Notation | `tab:notation` | (no data) | | |
| Default prior | `tab:prior` | `R/{main_brewery,supplement_bwa}/draws_all_{new,legacy}.tsv` (`prior_truth`, `log_prior_odds`; checked equal in every dataset and both alignments) | `T/tab_prior.tsv` (`make_all.tab_prior`) | `analysis/prior_table.py` on an evidence sidecar (same values and rounding) |
| Libraries | `tab:libs` | pool sizes of the known-karyotype libraries: `n_pool` of `R/main_brewery/draws_all_new.tsv` | (not written) | `paper/benchmarks/pool_sizes.tsv` (brewery rows, column `n_pool_M`), from the pool metadata of the read pools; it also covers the panel-only libraries, which are not in the results. The simulated pools are not in the results |
| Present-day cell lines | `tab:modern` | `R/present_day_bwa/draws_new.tsv` (marthe, default prior), `competitors.tsv`, `ruleout.tsv` | `T/tab_modern.tsv` (layout of the table), `T/tab_modern_long.tsv` (every method and depth), `T/tab_modern_text.tsv` (rule-out flag counts of the caption and text, N at 50 % accuracy, depth of all-correct confident calls) (`make_all.tab_modern`) | `analysis/present_day_summarize.py` (`summary.md`, benchmark section) |
| Crossover depth by event | `tab:nstar` | `R/main_brewery/headline_brewery_Nstar_by_event.tsv` | `T/tab_nstar.tsv` | `concordance.headline` |
| Known-karyotype libraries | `tab:known` | `R/main_brewery/headline_brewery_known_library_N50.tsv` | `T/tab_known.tsv` | `concordance.headline` |
| Aligner concordance | `tab:supp-concordance` | `R/main_brewery/concordance_marthe_by_section.tsv` (default-prior rows) | `T/tab_supp_concordance.tsv` | `concordance.main` |
| Known libraries, brewery vs BWA | `tab:supp-known-bwa` | `R/main_brewery/headline_brewery_known_library_N50.tsv` | `T/tab_supp_known_bwa.tsv` | `concordance.headline` |
| Alignment and baseline sensitivity | `tab:supp-baseline` | `R/main_brewery/sensitivity_baseline_pooled.tsv` (default prior; class `all`, and `aneuploid` for the difference in aneuploid accuracy and its p) | `T/tab_supp_baseline.tsv` | `concordance.sensitivity` (also needs the brewery-read draws with BWA-trained baselines: `R/baseline_sensitivity/draws_brewery_reads_bwa_baseline_{new,legacy}.tsv`) |
| Stratum assumption | `tab:supp-strata` | `R/stratum_assumption/outputs/sep_{bwa,brewery}.summary.json` (keys `loo_LEN3` and `loo_GC3`: `r_true`, `sd_int`, `sd_pooled_chrom`, `max_abs_pooled_chrom`, medians and ranges) | (not written) | `analysis/stratum_assumption/separability.py` (`run.sh`), from the counts and leave-one-out baselines of the 15 training libraries, which are in `R/stratum_assumption/inputs/`; see `analysis/stratum_assumption/README.md` |

The `.md` files next to the result tables are the same tables formatted for reading.

## Precision, and how the output was checked

The per-draw tables (`draws_all_*.tsv`, `methods_draws.tsv`, `draws_ruleout.tsv`) and the
summary tables of `main_brewery/` and `supplement_bwa/` are the files the analysis itself reads, so
Fig. 1 to 5, S1 to S3 and S7 to S14 come out the same as in the analysis run. The concordance
and rule-out summary tables are stored with 6 and 4 significant digits, while the analysis plotted
them at full precision. `make_all.py` therefore recomputes them from the per-draw tables with
the analysis functions (Fig. 6, S4, S6, and the right panel of S5). The only exception is the
median depth needed to rule out the truth karyotype (`nn_truth_reads_median`, left and middle
panels of Fig. S5). It comes from the per-draw power table of the brewery evidence sidecars, which
is not in the results, so it is plotted from the stored 4-digit value.

Check (`make_all.py` on the extracted archive `marthe-2.0.2-results`; every PDF and the
corresponding manuscript PDF rasterized at 100 dpi with MuPDF `mutool draw -r 100` and compared
pixel by pixel; maximum and mean absolute difference over the RGB channels, 0-255):

| Figure | max | mean |
|---|---|---|
| all 20 figures | 0 | 0 |

With `--stored-tables`, Fig. 6, S4, S5 and S6 differ from the manuscript by at most 19 of 255 in
53 to 807 pixels, because those tables are rounded. The PDF files themselves are not
byte-identical to the manuscript's because they record their creation date. With version 2.0.0
of the archive (`marthe-2.0.0-results`), whose `ruleout/` tables predate the revised Fig. S5,
the other 19 figures are identical as well, and Fig. S5 differs in its left and middle panels
(see below).

Units of Fig. S5 (revised figure). The depth n_needed that marthe reports counts retained
fragments (a draw's `n_used`), while N, N* and N50 count sampled reads. The revised Fig. S5
converts each n_needed to reads with the retention of its draw, n_needed × N / n_used (the
right panel from `draws_ruleout.tsv` with `n_used` of `main_brewery/draws_all_new.tsv`; the
left and middle panels from `nn_truth_reads_median`). The 2.0.0 results predate this and hold
only `nn_truth_median` (fragments); `make_all.py` then converts it with the median retention of
the same draws, which moves two markers of the left and middle panels by 3.3 % (aDNA 45,X) and
2.6 % (aDNA 47,XXY) and the others by at most 0.4 % (785 of 183,529 pixels differ from the
analysis figure, at most 159 of 255). With the `ruleout/` tables of the revised analysis (archive
version 2.0.2) the raster is identical to the manuscript's figure and differs from the figure the
analysis drew at full precision only by the 4-digit rounding (141 pixels, at most 14 of 255).

The tables written by `make_all.py` match the typeset numbers. `tab_prior.tsv` is identical to
the output of `analysis/prior_table.py` (default and legacy columns).
