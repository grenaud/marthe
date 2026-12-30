# paper/: reproducing the marthe manuscript

This folder holds the benchmark harness setup, the benchmark specifications, the analysis
scripts and the figure scripts behind the manuscript describing marthe 2. The caller itself
(`marthe.py`, `marthelib/`) and the generic benchmark code (`bench/`) live at the top of the
repository; the scripts here call them.

## Contents

| path               | what it holds |
|--------------------|---------------|
| `figures/`         | Plot-only scripts that redraw every figure of the main text and the supplement from the archived summary tables. `make_all.py` runs them all. `figures/README.md` maps every figure and table of the manuscript to its results tables and code. |
| `analysis/`        | The scripts that turn the benchmark outputs (per-draw calls, benches, rule-out tables) into the summary tables that the figures and the manuscript tables use. |
| `analysis/stratum_assumption/` | The test of the assumption that the bias of a fragment depends only on its stratum (length x GC; Table S1) and the statistics of the shipped baselines quoted in the Baseline section. It runs in seconds from a 32 MB input folder of fragment counts and baselines (`MARTHE_STRATA_INPUTS`, archived in the results record as `stratum_assumption/inputs/`) and the bundle (`BUNDLE`); see its `README.md`. |
| `benchmarks/`      | The benchmark setup, in the order of the Methods: data download, read pools, simulations, low-N and empirical downsampling, brewery alignment, present-day cell lines, competitor installation and the rule-out analysis. Specs that contain paths use `${MARTHE_WORK}/...` and are rendered with `benchmarks/render_spec.py`. |
| `rerun/`           | The final rescoring pass that produced the published numbers. |
| `env.example.sh`   | The shared environment for every script: copy it, edit the paths and `source` it. |
| `requirements.txt` | The Python package versions that made the published figures. |

### Environment variables

Every script reads its locations from these variables (see `env.example.sh`):

| variable         | meaning |
|------------------|---------|
| `MARTHE_CODE`    | repository root (scripts default it from their own location) |
| `MARTHE_WORK`    | working directory for read pools, bundles, baselines and benchmark outputs |
| `MARTHE_RESULTS` | the extracted results archive `marthe-2.0.2-results/` |
| `PY`, `SAMTOOLS`, `BWA`, `BREWERY` | the binaries to use |
| `GCREF`          | the hs37d5 FASTA |
| `BWAIDX`         | the BWA index of `GCREF` |
| `BUNDLE`         | the marthe reference bundle |

## Quick start: redraw all figures from the archived tables

The per-draw and summary tables of every analysis are in `marthe-2.0.2-results.tar.gz`, archived
at [10.5281/zenodo.25775736](https://doi.org/10.5281/zenodo.25775736) (version 2.0.2 of the data record; all versions:
[10.5281/zenodo.25254249](https://doi.org/10.5281/zenodo.25254249)). They are enough to redraw
every figure; no read data or benchmark run is needed.

    # Python 3.8 or later with the pinned versions (numpy 1.22.1, pandas 1.5.3,
    # matplotlib 3.5.1, scipy 1.7.3)
    python3 -m pip install -r paper/requirements.txt

    wget https://zenodo.org/records/25775736/files/marthe-2.0.2-results.tar.gz
    tar xzf marthe-2.0.2-results.tar.gz
    python3 paper/figures/make_all.py --results marthe-2.0.2-results --out figures_out

The archive has these parts (its `README.md` describes every file):

| directory          | used for |
|--------------------|----------|
| `main_brewery/`    | main text: reads aligned with brewery (simulations, empirical downsampling, method comparison, known libraries, aligner concordance) |
| `supplement_bwa/`  | supplement: the same analyses with reads aligned with BWA |
| `ruleout/`         | the rule-out analysis (flag rates, confident versus established calls, depth needed) |
| `present_day_bwa/` | the present-day cell lines (downsampling benchmark) |
| `baseline_sensitivity/` | the brewery-read draws called with the BWA-trained baselines (alignment and baseline sensitivity) |
| `chasm_threshold/` | the ChASM rows of the brewery benchmarks and the counts at the confidence thresholds 0.95 and 0.99 |
| `stratum_assumption/` | inputs and outputs of `analysis/stratum_assumption/run.sh` (the stratum assumption, baseline statistics) |
| `prior_policy/`    | the selection of the default prior policy among 42 candidates |
| `full_depth_calls/` | the full-depth calls of the empirical libraries (three references, both aligners, default and legacy prior) and of the present-day cell lines |
| `screen_survey/`   | the rerun of the screen on the 113 full-depth calls |

`make_all.py` reads the first four.

Apart from their creation-date metadata, the 20 redrawn PDFs rasterize identically to the
published ones at 100 dpi; see `figures/README.md`.

Rerunning the benchmarks themselves starts from the read data below and follows the numbered
steps in `benchmarks/`; it needs the reference (hs37d5), BWA, samtools, brewery and a cluster.

## Data availability

- The aneuploid ancient libraries (Rohrlach et al. 2024; Cassidy et al. 2020): European
  Nucleotide Archive runs ERR12448916 to ERR12448922 and ERR4304572.
- The other empirical libraries, from their original publications (see the table of libraries in the manuscript), in
  the European Nucleotide Archive under projects PRJEB39316 (cth842), PRJEB9733 (BC25 and
  HGDP00545, the latter also in PRJEB6463), PRJEB6090 (Ajv58), PRJEB11364 (Bichon), PRJEB2067
  (HGDP01224), PRJEB9586 (SS6004475), PRJEB8987 (Oase) and PRJEB31045 (prs012WGC), and in the
  Sequence Read Archive under studies SRP036155 (HGDP00868) and SRP033596 (La Braña).
- Library 22994: the reads were shared with us by the authors of Roca-Rada et al. (2022), "A
  1000-year-old case of Klinefelter's syndrome diagnosed by integrating morphology, osteology,
  and genetics", The Lancet 400:691-692, doi:10.1016/S0140-6736(22)01476-3. We cannot
  redistribute them; requests should be addressed to those authors. In the scripts its input
  appears only as the placeholder
  `<22994 BAM: available on request from the authors of Roca-Rada et al. 2022>`. The calls and
  tables derived from it are in the results archive.
- The present-day cell lines: Sequence Read Archive runs SRR6676163, SRR6676168 and SRR6061308,
  and European Nucleotide Archive run ERR14800371.
- The ChASM empirical count table: https://github.com/BenRohrlach/ChASM_RAnalyses.
- The reference bundles for hs37d5, GRCh38 and T2T-CHM13v2.0 with their baselines:
  [10.5281/zenodo.25254249](https://doi.org/10.5281/zenodo.25254249).

## Citation

Cite marthe with the concept DOI
[10.5281/zenodo.25245768](https://doi.org/10.5281/zenodo.25245768) (always the latest version;
see `CITATION.cff`) and the data with
[10.5281/zenodo.25254249](https://doi.org/10.5281/zenodo.25254249). The manuscript uses marthe 2.0.3,
[10.5281/zenodo.25775731](https://doi.org/10.5281/zenodo.25775731), and version 2.0.2 of the data,
[10.5281/zenodo.25775736](https://doi.org/10.5281/zenodo.25775736).
