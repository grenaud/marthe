# marthe — karyotype inference from (ultra-)low-coverage shotgun data

> **Dedication.** This software is dedicated to Marthe Gautier (1925–2022), who discovered the
> extra chromosome 21 that causes Down syndrome and who suffered sexism in academia: for
> decades the discovery was credited to her male colleagues, who had appropriated her research,
> gave her a wrong first name and misspelled her last name in scientific papers. She
> passed away recently, on 30 April 2022. We dedicate this software to her memory and
> scientific legacy.

`marthe.py` returns, for each BAM/CRAM, the posterior probability of every karyotype listed in a
config file (unaffected female/male, trisomies, sex-chromosome aneuploidies, microdeletions,
arm-level gains/losses). It is built for ancient DNA at a few thousand to a few million fragments.

How it works, in short:

* Each fragment is counted once, in the bin holding its leftmost reference position, and in a
  stratum given by its exact length and its reference GC. Single-end reads that reach the
  last sequencing cycle (fragment end unknown) get their own strata: strand × read GC × GC of
  250 bp of 5′-anchored context.
* `M[s, b]` is the number of positions in bin `b` where a fragment of stratum `s` could start
  and map uniquely, from GenMap tracks and the reference sequence. Conditioning on the stratum
  cancels any GC or length bias of the library, so no GC curve is fitted and no reference
  panel is needed.
* Karyotype `k` sets the dosage of each bin. Strays (ε, plus an extra Y-only εY), a mixture
  with an XX or XY partner (contamination or mosaicism, fraction c) and Dirichlet-multinomial
  overdispersion (τ) are integrated out on grids. Posterior = prior × marginal likelihood.
* The karyotypes and their priors live in `data/homo_sapiens.cfg`: one line per karyotype,
  ending with its birth incidence (for example `Down: a 21D 0.001`). Edit a copy and pass it
  with `--config` to change them.

## Install

Python ≥ 3.8 with `numpy`, `scipy` and `pysam`. `matplotlib` is optional (`--plot`).
Nothing is compiled.

    pip install numpy scipy pysam matplotlib     # or conda install -c bioconda pysam ...
    python3 marthe.py --help

Mappability tracks come from GenMap ≥ 1.3 (https://github.com/cpockrandt/genmap).

## Quick start: from BAMs to karyotype calls

The data are eight small hs37d5 BAMs, about 20,000 reads each: five simulated karyotypes, two
ancient trisomies from Rohrlach et al. 2024, and one of these trisomies downsampled to about
2,000 reads ([marthe_testdata.zip](https://drive.google.com/file/d/1g_2MC-k7IQxbR3lnx4JmPeejwKb4E_S4/view?usp=sharing), 10 MB; also in the data record [10.5281/zenodo.25254249](https://doi.org/10.5281/zenodo.25254249)).
marthe also needs the reference the reads were aligned to (hs37d5 FASTA with its `.fai`, 850 MB
compressed) and the hs37d5 bundle with its baseline (225 MB, from Zenodo; section 2 explains
how to build a bundle for another reference):

    wget -O marthe_testdata.zip 'https://drive.usercontent.google.com/download?id=1g_2MC-k7IQxbR3lnx4JmPeejwKb4E_S4&export=download&confirm=t'
    unzip marthe_testdata.zip
    wget https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/reference/phase2_reference_assembly_sequence/hs37d5.fa.gz
    gunzip hs37d5.fa.gz && samtools faidx hs37d5.fa
    mkdir -p bundles
    for f in hs37d5_E1.npz hs37d5_E1.json hs37d5_E1.baseline.npz; do
      wget -O bundles/$f https://zenodo.org/records/25254250/files/$f
    done

Call the karyotype of the eight BAMs:

    python3 marthe.py call --ref hs37d5.fa --bundle bundles/hs37d5_E1 -t 4 -o results/test marthe_testdata/bam/*.bam

With 4 threads this takes about 11 minutes the first time and about 1.5 minutes afterwards:
the BAMs hold single-end reads of 75 and 76 bp, and for each read length marthe first computes
a table of the positions where such a read maps uniquely (about 5 minutes each), saved next to
the bundle (`bundles/hs37d5_E1.trunc_R75.npz`, `...R76.npz`) and reused by later calls. The
call prints one line per sample:

    #sample        call              posterior  P(male)    N      qc
    CRU013_T18     Edwards_f         0.9795     4.436e-16  19478  dedup_by_position
    CRU024_T21_2k  unaffectedfemale  0.5714     0.008424   1923   dedup_by_position,strong_alternative:Down_f,euploid_not_established
    CRU024_T21     Down_f            1          2.893e-17  19516  dedup_by_position
    sim_X0         Turner            1          1.399e-14  19892  dedup_by_position
    sim_XX         unaffectedfemale  0.9993     1.436e-12  19636  dedup_by_position
    sim_XXY        klinefelter       0.9999     1          19661  dedup_by_position
    sim_XY         unaffectedmale    0.9995     1          19817  dedup_by_position
    sim_XY_T21     Down_m            1          1          19645  dedup_by_position,region_outlier:1:142600000-147000000

and writes `results/test.summary.tsv` (one row per sample) and `results/test.marthe.tsv` (one
row per sample and karyotype; both described in section 3). All seven full-size BAMs get their
true karyotype. `CRU024_T21_2k` is the trisomy 21 library downsampled to about 2,000 reads: too
few fragments to establish the call, which the `euploid_not_established` flag reports, with
`Down_f` as the strong alternative. `marthe_testdata/expected_calls.tsv` lists the true and
expected calls, and `marthe_testdata/run_test.sh` repeats the call and compares the two.

## 1. Mappability tracks (once per reference)

The tracks must be computed on the exact FASTA the reads were aligned to, including decoy and
alt contigs, because those decide what is unique. The index is built once and reused for
every K. Use `E=1` (one mismatch) for damaged ancient reads. The smallest K is the minimum
usable fragment length.

    G=/path/genmap                            # GenMap binary
    REF=/path/hs37d5.fa                       # samtools faidx'ed
    $G index --version-check 0 -F $REF -I genmap_index
    for K in 35 50 75 100; do
      $G map --version-check 0 -I genmap_index -O genmap_out/K${K}_E1 -K $K -E 1 -r -fs -T 8
    done

* Always pass `--version-check 0`. Without it GenMap contacts the network and can hang.
* Human genome: the index needs about 32 GB RAM, 10 GB disk and 30–50 min. Each `map` run
  needs about 15 GB RAM and 20–70 min at `-T 6` (E=1). Each `-r -fs` output is 1 byte per base
  (3.1 GB).
* Accepted inputs: raw `-r -fs` output (`*.freq8`, recommended), `-bg` bedgraph, `-w` wig, and
  packed `K{K}_E{E}.mask.npz` (`scripts/pack_mask.py`). K and E are read from the
  file or directory name (`K35_E1/...`), or given explicitly as `--genmap 35=path`.
* For a position and a fragment of length L, the track with the largest K ≤ L is used.
* `--genmap genmap_out` finds the `K*_E*` subdirectories by itself.

## 2. `prepare`: the reference bundle (once per reference and config)

Ready-made bundles for hs37d5, GRCh38 and T2T-CHM13v2.0, each with its baseline, are archived at
https://doi.org/10.5281/zenodo.25254249 (about 225 MB each). Download the `.npz`, `.json` and
`.baseline.npz` of a build into one directory and pass `--bundle DIR/<name>`; you can then skip
GenMap and `prepare`.

    python3 marthe.py prepare --ref $REF --genmap genmap_out -t 8 [--out bundles/hs37d5]

This writes `BUNDLE.npz` and `BUNDLE.json`. The bundle holds the bins, the strata, `M` for
four nested genome subsets (fractions 1, 1/4, 1/16 and 1/64 of 10 kb tiles, used at high
coverage) and the packed mappability masks. After `prepare`, `call --bundle` no longer needs
the GenMap files.

* Without `--out`, the bundle goes into the `--genmap` directory (or `--cache DIR`) as
  `marthe_bundle.<build>.<hash>`. `call --genmap` then finds it there.
* Bins are segments split into pieces of about `--binsize` (default 3e6) K35-mappable
  positions. Segment boundaries are chromosome ends, centromeres, PAR/XTR edges and every
  boundary of a config condition, so a bundle belongs to a config. If you change the config,
  re-run `prepare --config NEW.cfg`, or use `call --genmap`, which caches one bundle per config.
* Segments with less than 10 % of `--binsize` mappable positions get no bins and are listed;
  hs37d5 22p is one example. Conditions that only touch such segments are reported as
  `testable=no`.
* **Exclusion table.** Known hypervariable sequence listed in `data/exclude/<build>.tsv` is
  removed from the mappable positions (the packed masks, hence the bins' `M` and the counts),
  as if it were not unique. Exclusion edges are *not* segment boundaries, so the bins and
  regions stay the same except that a segment left without mappable positions disappears
  (printed as "segment removed by the exclusion table"; flagged `excluded` in the bundle
  header, which also records the table, its md5 and the excluded bp under `exclusions`).
  GRCh38 and CHM13: the acrocentric short arms 13p, 14p, 15p, 21p, 22p (chromosome start to the
  `acen` band); CHM13 also the T2T CenSat v2.1 satellite arrays (alpha HOR/diverged/monomeric,
  HSat1A/1B/2/3, beta, gamma, other satellites, rDNA; the `ct` transition regions are kept).
  GRCh37 has an empty table, so hs37d5 bundles are unchanged. `prepare --no-exclude` switches
  the table off; `prepare --exclude-table TSV` uses another table (columns chrom, start, end,
  class; 0-based half-open). Fragments starting in excluded sequence are reported as
  `not_unique` (or `outside_bins`). Bundles made before the table existed are still valid.
* Runtime for hs37d5: about 95 min single-threaded, or 12–15 min with `-t 8` (about 1.5 GB per
  process). The compressed bundle is about 50 MB plus 3–43 MB per K, falling roughly as 1/K (223 MB for hs37d5
  with the eight default K values).
* `--maxlen` (default 1000) is the longest fragment length in the length grid.
* The `M` of truncated single-end reads (one table per read length) is computed on first use
  and cached next to the bundle as `*.trunc_R<R>.npz`, or in `--cache`. This takes about 8 min
  per read length for a human genome.

## 3. `call`

    python3 marthe.py call --ref $REF --bundle bundles/hs37d5 -o results/run1 [-t 4] a.bam b.cram ...
    python3 marthe.py call --ref $REF --genmap genmap_out -o results/run1 a.bam     # builds/caches the bundle

Several BAMs are processed in parallel with `-t`. CRAM needs `--ref`. The format (BAM,
uncompressed BAM, SAM, bgzipped SAM, CRAM) is detected from the content, not from the file
name. Indexed BAMs are recommended: at high coverage only a subset of tiles is read, chosen
so that about `--target` (default 3e6) fragments are kept. Unindexed files are streamed whole and subset on the fly
(the subset level is raised while streaming, so memory stays bounded); indexing is faster.
Inputs can also be streams (standard input, `<(...)`, FIFOs), and `call --bam-out` passes the
alignment through as BAM: see *Streaming and pipelines* below.

Main options:

| option | default | meaning |
|---|---|---|
| `--config` | `data/homo_sapiens.cfg` | karyotype list and priors (grammar below) |
| `--no-arms`, `--arm-prior` | on, 1e-5 | gain and loss of every autosomal arm with ≥ 5 Mb mappable sequence, as extra karyotypes (sex-split) |
| `--minmapq` | 30 | read MAPQ filter |
| `--minlen` / `--maxlen` | smallest K / bundle max | fragment length limits (`--maxlen` cannot exceed the bundle's; truncated single-end reads are filtered on their read length R, a lower bound of their fragment length) |
| `--dedup` | auto | 5′-position+strand+length deduplication. `auto` applies it only to single-end data without duplicate flags (a warning is printed). Deduplicated input is expected. |
| `--target`, `--level` | 3e6, auto | genome subset at high coverage |
| `--contamination C` | grid | fix the mixture fraction to an external estimate |
| `--sex-prior incidence\|equal` | incidence | prior of the sex-chromosome karyotypes (see *Karyotype priors* below) |
| `--sex-aneuploidy-scale S` | 1 | with `--sex-prior incidence`: sex-chromosome conditions at S × incidence × P(sex) (S ≥ 1) |
| `--epsY-prior W1,W2,W3,W4` | equal | prior weights of the Y-stray grid εY = 0, 1e-5, 1e-4, 1e-3 (normalised; 0 drops a value) |
| `--epsY-prior-noY W1,W2,W3,W4` | 1,1,0.3,0 | εY prior weights of the karyotypes without a Y chromosome only (no Y copy in their dosage); legacy: `1,1,1,1` (= `--epsY-prior`) |
| `--x-aneuploidy-scale S` | 10 (1 with `--sex-prior equal` or `--sex-aneuploidy-scale` ≠ 1) | with `--sex-prior incidence` and `--sex-aneuploidy-scale 1`: only the X aneuploidies (klinefelter, Turner, XXX) at S × incidence × P(sex); legacy: 1 |
| `--rule-out NAME[,NAME...]\|none` | `Down,Edwards,Patau,klinefelter,Jacobs,Turner,XXX` | common aneuploidies a euploid call is checked against (summary `not_excluded`, `log10_bf_vs_ruleout`, `ruleout_alternative`, `n_needed_euploid`, flag `euploid_not_established`; excluded: the data favor the call by at least 20:1, the prior removed; see *Outputs*); a name without `_m`/`_f` means both sexes of an autosomal condition; `none`: no check (these columns `-`, no flag); output only |
| `--bins`, `--plot` | off | per-bin table, PNG per sample |
| `-t` | 1 | parallel BAMs |
| `--save-counts DIR` | off | also write each input's per-bin/stratum counts to `DIR/<sample>.counts.npz` |
| `--from-counts FILE...` | | call from saved counts instead of (or together with) BAMs; needs `--bundle` |
| `--no-dispersion` | on | switch off the region-level (chromosome-scale) dispersion σ_c |
| `--baseline FILE`, `--no-baseline` | `<bundle>.baseline.npz` if present | per-bin baseline correction (see `baseline` below) |
| `--keep-centromeres` | off | also use the bins inside the centromere (`acen` band) spans (see below) |
| `--no-screen` | screen on | no aberrant-bin/region screen: every model bin is used (exactly the model without the screen) |
| `--no-bin-screen` | on | screen whole regions only (no within-segment bin screen) |
| `--bam-out PATH` | off | pass-through: write every record of the single input, unchanged and in input order, as BAM to PATH (`-` = stdout, `/dev/fd/N`); see *Streaming and pipelines* |
| `--ubam` | off | with `--bam-out`: uncompressed BAM (BGZF level 0, as `samtools view -u`) |
| `--bam-out-threads N` | 0 | with `--bam-out`: extra BGZF compression threads |
| `--no-PG` | off | with `--bam-out`: no `@PG` line for marthe in the output header |
| `--sample NAME` | file name | sample name of the single input, whatever it is (file, stream or saved counts); default: the file name, for streams the `@RG` `SM` if all read groups share one, else `stdin` / `fdN` |
| `--screen-z Z` | 5 | robust z threshold of the bin and region screens (must be > 2) |
| `--screen-delta D` | 0.10 | region screen: never exclude a region within D (log ratio) of a dosage some karyotype explains |
| `--bin-screen-delta D` | 0.40 | bin screen: never exclude a bin within D (log ratio, ×0.67-×1.49) of its segment's level |
| `--cnv-flag-mb MB` | 8 | output only: flag `unexplained_cnv` (column `unexplained_cnv_mb`) for a stretch of contiguous bins removed by the screen that holds at least MB Mb of *mappable* sequence (8 Mb: 3 or more bins of the shipped bundles, about 10 Mb of euchromatin) at a coverage ratio ≤ ×0.75 or ≥ ×1.25; `0`: off (column `-`) |

**Centromere bins.** By default `call` leaves out the bins that lie inside the `acen`
cytoband span of their chromosome (`Build.centromere`; 15 bins in the hs37d5 bundle, 16 in
hg38, none in T2T, about 0.6 % of the mappable sequence). Their coverage depends on how the
reference models the centromere and on where the reads come from, not on copy number. They
are the most variable regions of real libraries, and in reads realigned from another build
they dominate σ_c. For example, hs37d5 simulations realigned to hg38, whose modelled
centromeres hs37d5 reads cannot cover, gave σ_c ≈ 0.16 and wrong calls with these bins and
σ_c ≈ 0.005 and correct calls without them. The bins are dropped when the model inputs are
built (counts and M columns, bins table, segments, stratum totals), so existing bundles and
counts caches work unchanged. The fragments in these bins are not part of `N`, and the bins are
not in `PREFIX.bins.tsv`. `--keep-centromeres` restores the full bin set, which was the
behaviour before this change.

**Karyotype priors.** The priors live in `data/homo_sapiens.cfg` (`--config`).
The default prior policy (since 2026-12-13) is the config's birth
incidences × P(sex) (section 6) with the X aneuploidies (klinefelter, Turner, XXX) at 10 × incidence
(`--x-aneuploidy-scale 10`) and εY prior weights 1,1,0.3,0 for the karyotypes without a Y
(`--epsY-prior-noY 1,1,0.3,0`). It is the policy `SX10_wnoY1,1,0.3,0` chosen by the
pre-registered re-scoring of the full_v1 benchmark (`work/bench/results/full_v1_evid/rescore`:
mean aneuploid accuracy at ≤ 1e5 reads 43.6 → 51.6 %, no extra euploid false positive, every
empirical library and ENA trisomy still called correctly; figures from the re-run with the
corrected priors of 2026-12-15 described below). The earlier (legacy) default policy, the config's incidences with
equal εY weights for every karyotype, is `--x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1`
(`marthe.LEGACY_PRIOR_ARGS`). Since 2026-12-15 every policy uses the corrected per-sex scaling
of the sex-chromosome conditions: their incidences (e.g. Klinefelter 1/650) are per birth of
their sex, so their prior is incidence × P(sex), as for the autosomal conditions; until then
their prior was the incidence itself (twice their share of births), and the config's 1q21.1
deletion incidence was 4.6e-8 (now 2.9e-4). The legacy flags therefore reproduce the earlier
code's outputs only for configs without M/F conditions and with the same incidences; the
shipped config gives different priors (and possibly calls) than before. `--x-aneuploidy-scale` has no fixed default:
unset, it is 10 with `--sex-prior incidence --sex-aneuploidy-scale 1` and 1 otherwise, so
`--sex-prior equal` or `--sex-aneuploidy-scale S` run without error, but with the default noY
εY weights (add `--epsY-prior-noY 1,1,1,1` for the results of the earlier code with those
options); an explicit S ≠ 1 with them is an error. Let n be the number of sex-chromosome
conditions (class `M` or `F`; n_sex those of one sex) and P0(sex) the header's sex fraction
(0.5).

* `--sex-aneuploidy-scale S` (S ≥ 1, with `incidence`): every sex-chromosome condition gets
  prior incidence × S × P0(sex); P(sex) = P0(sex) stays, so the unaffected karyotype of its sex
  absorbs the difference. It is an error if that leaves it no prior mass: with the shipped
  config the unaffected male prior is 0.4988 − 0.001286 S, so S < 387.9 (387.6 with the
  arm scan). A warning is logged when the unaffected karyotype is no longer the most probable
  karyotype of its sex a priori (shipped config: S > 242, where Klinefelter's S/650 × 0.5
  overtakes `unaffectedmale`).
* `--sex-prior equal`: the 2 + n sex-chromosome karyotypes (`unaffectedfemale`,
  `unaffectedmale` and every M/F condition) get the same total prior mass m = 1/(2 + n): every
  M/F condition has prior m, and P(sex) = m (1 + n_sex) (with the shipped config n = 5, m = 1/7,
  P(female) = 3/7, P(male) = 4/7).
* `--x-aneuploidy-scale S` (S ≥ 1; only with `incidence` and `--sex-aneuploidy-scale 1`;
  default 10 there): as `--sex-aneuploidy-scale` (prior incidence × S × P0(sex)), but only for
  the X aneuploidies, i.e. the
  sex-chromosome conditions whose changes touch X and no other chromosome (shipped config:
  klinefelter, Turner, XXX; not Jacobs or XXYY); decided from the conditions' copy-number
  changes, not their names.

In both cases the autosomal conditions keep prior incidence × P(sex) and are subtracted from the
unaffected karyotype of their sex, exactly as in section 6 (under `equal` the unaffected
karyotype keeps m minus its autosomal conditions), and the arm scan then adds its events at
`--arm-prior` × P(sex) (P(sex) = total prior of the sex), also taken from the unaffected
karyotype. The priors used are in `PREFIX.marthe.tsv` (column `prior`); a log line names a
policy other than the config's incidences. `--epsY-prior` sets the prior weights of the extra
Y-only stray share εY (default: equal weights); the 1e-3 grid value lets an XX karyotype explain
about half the Y reads of a male library. `--epsY-prior-noY` (default 1,1,0.3,0, whatever
`--epsY-prior` is) sets them for the karyotypes without a Y chromosome only (no Y copy in any
chromosome-Y bin of their dosage: `unaffectedfemale`, Turner, XXX and every `_f` condition), the
others keep `--epsY-prior`: a female library with many Y reads is then explained by the
male-DNA contamination mixture rather than by a large εY (`model.infer` `epsY_prior_k`). With
a bundle that has no chromosome-Y bins, where karyotypes with and without a Y cannot be told
apart, the default noY weights are not applied and an explicit `--epsY-prior-noY` different
(normalised) from the `--epsY-prior` weights is an error; noY weights equal (normalised) to the
others are no per-karyotype weights at all, so they are accepted there too (the earlier code
rejected any explicit `--epsY-prior-noY` on such a bundle). The legacy flags
`--x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1` give exactly the outputs of the earlier code
run without `--x-aneuploidy-scale` / `--epsY-prior-noY` (the earlier default prior). To get
the earlier results of a call with other prior options, add `--x-aneuploidy-scale 1` (implied by
`--sex-prior equal` or `--sex-aneuploidy-scale S` ≠ 1) and, if it had no `--epsY-prior-noY`,
`--epsY-prior-noY` equal to its `--epsY-prior` weights (1,1,1,1 without `--epsY-prior`).
(`config.recompute_priors`; `bench/rescore.py` re-scores benchmark draws under other policies
without rerunning the inference, from sidecars made under the legacy prior.)

**Aberrant-bin/region screen.** Before inference, each sample is screened for bins and
regions whose coverage no karyotype of the set can produce, and those are removed from the data
of *every* karyotype; the model then runs unchanged on the kept bins. This protects the calls
against a few aberrant regions: reads realigned from another build (T2T acrocentric short arms
at ratio 0.01, hg38 centromere models at 0.4-0.6), collapsed duplications, satellite-adjacent
bins, library artefacts. Without it, two or three such regions inflate σ_c (or drag the bin
concentration τ down) until a trisomy present in every bin of its chromosome is no longer
called. Two stages (design §7c):

* *Bins* (autosomal segments with ≥ 4 bins): a bin that deviates from its own segment's robust
  (weighted-median) level by more than 5 robust sd (on a variance-stabilised scale, so both
  tails have their nominal rate at small counts) and by more than ×0.67/×1.49 (log ratio 0.40)
  is excluded. Every karyotype has constant dosage along a segment, so no karyotype can explain
  it. A segment whose flagged bins carry half or more of its expected fragments has no reliable
  level and is excluded whole (`segment_heterogeneous`, also listed as `region_excluded`);
  nothing is excluded if more than 25 % of the bins are flagged (`bin_screen_overflow`).
* *Regions* (autosomal segments): the region totals are compared with the dosage of every
  karyotype at every mixture value of the grid, with a free intercept. A karyotype explains a
  region only coherently: at its best mixture value, at least half (by expected counts) of the
  regions it changes must fit, i.e. lie within 5 robust sd of the count *that karyotype*
  predicts (variance-stabilised, so a genuine deletion is not judged with the variance of
  twice its count) or within 0.10 in log ratio. A region that neither the euploid
  fit nor an accepted karyotype explains is excluded (at most a third of the regions, otherwise
  none: `dosage_screen_overflow`). Roughly, the explainable band of an arm or chromosome is
  ×0.45-×1.66, so ×0.02, ×0.3, ×2.5 regions always go and a trisomic chromosome (×1.5), an arm
  loss (×0.5) or a mosaic arm event never does.

The decision depends on the data only, not on any karyotype's prior or order, so the
karyotypes are compared on identical data, and a genuine event is never "explained away" (no
cap on its evidence). If nothing is excluded the output is bit-identical to `--no-screen`.
X and Y are never screened. The screen is off with fewer than 20 autosomal segments with bins
(log message). If exclusions leave fewer than 20 autosomal regions, σ_c is off for that sample
(`dispersion_off_after_screen`). `N` counts the fragments of the kept bins;
`N_excluded_screen` those of the excluded bins. With `--no-arms` there are no arm conditions,
so a whole-arm deviation becomes unexplainable and is excluded (consistent: it is not tested).
`baseline` never screens: a baseline must learn reproducible build artefacts, not drop them.
What the screen cannot do: an artefact whose region totals look exactly like a catalogued
(possibly mosaic) event, for example a whole arm at ×0.7 or ×1.3 or ×0.5, is indistinguishable from
that event by counts alone; such calls carry `mosaic_level_call` when they need a mosaic level,
and a sample with two or more such deviations that no single karyotype of the set explains
together carries `multiple_dosage_changes` (at least one of them is an artefact, the screen
cannot tell which). Without a baseline (`--no-baseline`, or a bundle without one)
reproducible build artefacts of single small regions look exactly like microdeletion or
microduplication syndromes (hs37d5 1q21.1 reads ×1.17-×1.85 in 16 of our 17 real libraries);
such calls carry `small_event_without_baseline`.
The screen also removes a genuine copy-number change that no karyotype of the set fits, and
the call then ignores it. For example, the interstitial 5p deletion of NA16595 (46,XX,
del(5)(p15.2p14.2), 15.4 Mb) is excluded as four bins at ×0.53-×0.67, because the catalogue's
cri du chat karyotypes are terminal, and the sample is called `unaffectedfemale` with posterior
1. Such large excluded stretches are reported, output only, by the flag `unexplained_cnv`, the
column `unexplained_cnv_mb` and a warning on stderr (see *Outputs* and `--cnv-flag-mb`).

**Counts cache.** Counting fragments is the slow part of `call`; inference takes a few
seconds. `--save-counts DIR` stores the per-sample counts (strata × bins, the filter statistics,
the sample name, the BAM path and the bundle fingerprint). `call --bundle B --from-counts
DIR/*.counts.npz` gives bit-identical output to calling the BAMs (only the `bam` column
differs). Counts made with another bundle are refused. Counts files may also be given as plain
positional inputs (any file ending in `.counts.npz`).

**Region dispersion (σ_c).** Real libraries and some simulations have chromosome-scale
departures from the expected shares (a few % to 15 % per chromosome) that are not karyotype
changes. By default each *region* (bundle segment: a stretch of constant dosage under every
karyotype, e.g. a chromosome arm) gets a random log-scale effect u_r ~ N(0, σ_c² + ω_r²) on
top of the bin-level Dirichlet-multinomial. σ_c is a per-sample nuisance parameter on the grid
{0, .005, .01, .02, .035, .05, .075, .1, .15, .2, .3} (prior 0.3 on 0, 0.07 on each other
value); ω_r is a per-region variance learned by `baseline` (0 without a baseline). A clean
sample gets σ_c ≈ 0 and the same call as before; a sample with many deviating chromosomes gets
a large σ_c and karyotypes are then judged on whether one region departs by much more than the
others. See `docs/design.md` §7.

**Baseline.** A sidecar `<bundle>.baseline.npz` (made by `marthe.py baseline`) holds a
per-bin multiplicative correction b_b of the expected share and the per-region variance ω_r²,
learned from euploid libraries. It corrects reference artefacts (collapsed duplications such
as 1q21.1 and 2p11.2, pericentromeric bins) that otherwise look like copy-number changes. It is
used automatically when present next to the bundle; `--baseline FILE` uses another file and
`--no-baseline` none. A baseline made for another bundle (fingerprint, bin count or segment
labels differ) is an error. The same is true for a baseline learned on another bin set: the file
stores the bins it covers (`model_bins`). A baseline learned with the centromere bins (any
file made before this change, or with `baseline --keep-centromeres`) is refused by a default
`call`, and the reverse is also refused. Relearn it, or use the matching
`--keep-centromeres` setting. The baseline shipped next to the hs37d5 bundle was relearned
without the centromere bins; the old one is kept as `hs37d5_E1.baseline.npz.v2_with_acen`.

Fragment rules:

* Reads are dropped if unmapped, secondary, supplementary, QC-fail, duplicate-flagged or below
  the MAPQ filter.
* For pairs, the pair must be proper and only the leftmost read is used; the span is
  `|TLEN|`. For single-end/merged reads, the span is the aligned span.
* A fragment is kept if its leftmost position is unique for its length, its span has no N, it
  lies outside PAR1/PAR2/XTR, and its length is within the limits.

### Outputs (`-o PREFIX`, default `marthe`)

* `PREFIX.marthe.tsv` has one row per sample and karyotype, with these columns:
  * `prior`, `posterior`.
  * `log10_bf_vs_unaffected`: log10 Bayes factor against the best unaffected karyotype. It
    does not depend on the priors.
  * `expected_log10_bf`: the expected log10 BF of the karyotype against its unaffected
    counterpart if it were true, at this sample's N (kept fragments, see the summary's `N`)
    and fitted nuisance values. It is an approximation: N_eff·KL(p_k‖p_ref)/ln 10 of the bin
    shares, with N_eff = N(1 + τ)/(N + τ), which is exact only for multinomial counts (τ = ∞)
    and a moment-based approximation for the Dirichlet-multinomial; with region dispersion a
    Gaussian approximation on the log region totals.
  * `callable`: whether that expected log BF exceeds ln 20 (natural log; log10 20 ≈ 1.301 on
    the scale of `expected_log10_bf`). If not, the sample is too shallow to detect this
    condition.
  * `testable`: whether the karyotype changes the dosage of at least one bin. If not, no
    amount of data can detect it on this reference.
* `PREFIX.summary.tsv` has one row per BAM:
  * `call`, `posterior`, `second`, `second_posterior` and `log10_bf_call` (log10 BF of the
    call against the unaffected karyotype of its sex; 0 for an unaffected call).
  * `call_callable`: whether the expected log BF of the call against its reference exceeds
    ln 20 (for an unaffected call the reference is the unaffected karyotype of the other sex,
    so for euploid calls it only says that the sex is resolved; see `not_excluded`).
  * `p_male`: the summed posterior of the male karyotypes.
  * `equivalent_to_call`: karyotypes with identical dosage on every bin (for example
    `Cat_eye` and `Cat_eye_longarm` on hs37d5).
  * `N`: kept fragments (after the read filters and the bin screen; fewer than the reads in
    the BAM). Also `level`, `truncated_R` and `truncated_fraction`.
  * Posterior means of `eps` and `epsY`.
  * τ, as `log10_tau_finite` and `p_tau_inf`.
  * `mixture`: contamination or mosaicism, reported as the effective value (mixing with an
    identical karyotype counts as 0). Also `p_mixture` and `mixture_partner_XY`.
  * Pearson `chi2`/`chi2_df`/`chi2_p` of the bins under the call.
  * `sigma_c` (posterior mean of the region-level dispersion), `p_sigma_c0` (posterior of
    σ_c = 0) and `baseline` (file name of the baseline used, `-` for none).
  * Screen: `screen_excluded_bins` (bin stage), `screen_excluded_regions` (region stage),
    `screen_excluded_frac` (fraction of the expected autosomal fragments in excluded bins),
    `screen_sigma` and `screen_phi` (the region stage's robust region scale σ̂ and bin
    overdispersion φ), `N_excluded_screen` (fragments in excluded bins, not part of `N`). All
    `-` with `--no-screen`.
  * `dropped_fragments`: fragments in strata with no mappable position.
  * `dropped_reasons`: the main reasons reads or fragments were not kept, with counts (for
    example `low_mapq:120,not_proper_pair:40,not_unique:12`). They are also printed as a
    warning when no fragment is kept or most reads are dropped.
  * `chi2`, `chi2_df`, `chi2_p`: Pearson χ² of the bin counts under the call. With region
    dispersion on it is split into the within-region bin residuals (DM at the MAP τ) and the
    region totals (DM plus (σ_c² + ω_r²)·μ_r², σ_c its posterior mean), so region-level
    variance that the model fits through σ_c is not counted as misfit; df = bins − 1.
  * `qc_flags`: `chi2_outlier` (χ² p < 1e-3), `call_not_callable`, `dedup_by_position`,
    `chromosome_scale_noise` (P(σ_c ≥ 0.035) > 0.95),
    `region_outlier:<chrom>:<start>-<end>` (a region (segment) whose standardised residual
    under the call exceeds 4 in size, given σ_c and ω_r; at most 3, largest first; often a
    reference artefact or an unmodelled CNV, check the region),
    `strong_alternative:<karyotype>` (the call is unaffected only through the prior: an
    aneuploid karyotype has log10 BF > 2 against unaffected, e.g. a low-level mosaic or a
    small CNV under chromosome-scale noise),
    `ref_fai_md5_differs`, `many_zero_M_fragments`, `no_fragments`.
  * Screen flags (see above):
    * `region_excluded:<chrom>:<start>-<end>(<ratio>)`: the region's coverage ratio (against
      the euploid fit) cannot be produced by any karyotype of the set; it was removed from the
      data of all karyotypes. Typical causes: reference-assembly differences (T2T acrocentric
      short arms), centromere models, a library artefact. Largest first, at most 8, then
      `region_excluded_more:<n>`.
    * `excluded_chromosome_scale:<chrom>(<ratio>)`: the excluded regions carry at least half of
      that autosome. **Inspect it**: a low-level mosaic aneuploidy (< 50 % of cells), a
      tetrasomy or another dosage outside the catalogue would look like this.
    * `bin_excluded:<chrom>:<start>-<end>(<ratio>)`: one bin deviates from the rest of its
      segment (satellite, duplication or reference artefact); at most 5, then
      `bin_excluded_more:<n>`.
    * `segment_heterogeneous:<region>` (half or more of the segment's bins deviate grossly
      from each other; the whole segment was excluded), `bin_screen_overflow`,
      `dosage_screen_overflow`, `dispersion_off_after_screen`.
    * `multiple_dosage_changes:<region>(<ratio>)+...`: regions off the euploid fit that
      karyotypes of the set explain, but no single karyotype explains together (for example a
      trisomy 21 plus a whole arm at ×0.5). At least one of them is an artefact that the screen
      cannot identify; the call may be the wrong one of the two. At most 4 regions listed.
    * `unexplained_cnv:<chrom>:<start>-<end>(<ratio>)` (output only, appended after every
      other flag; largest first, at most 3; also a warning on stderr): a large stretch of
      contiguous bins that the screen removed, at a coverage ratio that looks like a
      copy-number change. **Inspect it**: no karyotype of the set fits it (for example an
      interstitial deletion or duplication, or a terminal one whose breakpoint is not in
      the catalogue), so the call was made without it and says nothing about it. The
      excluded bins (`bin_excluded`) and regions (`region_excluded`, `segment_heterogeneous`)
      are merged into stretches of consecutive model bins of one chromosome. The bins left
      out by design (centromere bands, acrocentric short arms, masked regions) do not break a
      stretch. A loss next to a gain makes two stretches. The ratio is the
      expected-fragment-weighted mean of the screen's own ratios (a bin against its segment's
      level, a region against the euploid fit). A stretch is flagged when its bins hold at
      least `--cnv-flag-mb` Mb of mappable sequence (default 8, i.e. 3 or more bins of the
      shipped bundles, about 10 Mb of euchromatin) and its ratio is ≤ ×0.75 or ≥ ×1.25,
      that is, at least a single-copy change in half the cells. The span is measured in
      mappable sequence because bins next to heterochromatin are long but no richer in data
      (hg38 16:38.4-50.1M: 11.7 Mb, 3.0 Mb mappable). Smaller stretches and those closer to
      ×1 are the usual reference and GC biases: hg38 16q11.2 at ×1.6-×3.2 over 2 bins, 19p at
      ×0.90 (hg38, T2T) and 7q11.2 at ×1.15 in real libraries. Over the 112 existing calls of
      our real libraries (hs37d5, hg38, T2T), the flag fires only for NA16595
      (`unexplained_cnv:5:7600000-22910000(0.604)`). Low-level mosaic changes (< 50 % of
      cells) and stretches of 1-2 bins are not flagged. Whether a change is caught also
      depends on the screen excluding it in the first place. A deletion that spans less than
      half of a bin is usually not excluded. A whole arm or chromosome is called as the
      karyotype that fits it, not flagged.
  * `small_event_without_baseline`: no baseline correction was used and the call changes less
    than 1 % of the autosomal expected fragments (a microdeletion/duplication syndrome or a
    small segment). Without a baseline, reproducible reference/build artefacts of such regions
    produce the same signal (hs37d5 1q21.1 in real libraries); learn a baseline for the build
    or confirm independently.
  * `mosaic_level_call`: the call is not unaffected and is supported only at a mosaic level
    (P(mixture > 0 | call) > 0.5 and E[mixture | call] ≥ 0.15). Coverage artefacts over a whole
    arm produce the same signal; confirm such a call independently.
  * `euploid_not_established`: the call is unaffected (euploid) but the data do not exclude
    at least one common aneuploidy of its sex (`not_excluded` below is not empty): the BF of
    the call against it, the prior removed, is below 20, so the euploid call rests on the
    prior. At 1e3-3e3 reads a trisomic sample is often called euploid with a posterior of
    about 0.97. The flag is about the evidence observed in this sample. It fires whether the
    depth is too low to tell the karyotypes apart or the data actually favor the trisomy (e.g.
    a 47,XX,+21 library at about 2,200 fragments: called euploid with posterior 0.96 while the
    data favor `Down_f` 36:1). Comparing `n_needed_euploid` with `N`, next to
    `log10_bf_vs_ruleout`, tells the two cases apart (see `n_needed_euploid` below).
  * The six columns after `qc_flags` are output only. They change no call, posterior, other
    column or other flag:
    * `log10_bf_vs_second`: log10 Bayes factor of the call against `bf_alternative`, with the
      karyotype prior removed. `bf_alternative` is the karyotype with the highest posterior
      among those not equivalent to the call (equivalent: identical dosage on every bin used,
      see `equivalent_to_call`; `second` stays as it is, even when it is an equivalent
      karyotype). The value is [(log post_call − log post_alt) − (log prior_call − log
      prior_alt)] / ln 10, with the karyotype prior actually used (after `--sex-prior`,
      `--x-aneuploidy-scale` ...). It is computed as (m_call − m_alt) / ln 10 from the
      marginal log likelihoods m, so it does not underflow when post_alt is 0. Nuisance priors
      (e.g. the εY weights of `--epsY-prior-noY`) are part of the marginal likelihood. A small
      or negative value next to a high posterior means that the call rests on its prior. NA
      when every karyotype is equivalent to the call. Caveat for euploid calls: the runner-up
      is ranked by posterior, so it is often the euploid of the other sex (large prior). The
      value then measures sex resolution only, and a large positive value does not mean that
      a trisomy is excluded (e.g. +2.15 against `unaffectedfemale` for a 47,XY,+21 library at
      about 700 fragments, while the data slightly favor `Down_m`). For the common
      aneuploidies use `log10_bf_vs_ruleout` and `not_excluded`.
    * `not_excluded` (euploid calls only, else `-`): the checked karyotypes that the data do
      not exclude. The checked karyotypes are those of the `--rule-out` list of the call's sex.
      By default these are trisomy 21, 18 and 13 of that sex (`Down_m`/`Down_f`, `Edwards_*`,
      `Patau_*`); for a male call also 47,XXY `klinefelter` and 47,XYY `Jacobs`, and for a
      female call 45,X `Turner` and 47,XXX `XXX`. (The called euploid is the reference of each
      of these karyotypes: 45,X and 47,XXX are female conditions of the config, 47,XXY and
      47,XYY male.) A karyotype k is not excluded when the observed log10 BF of the call
      against it, (m_call − m_k) / ln 10 as for `log10_bf_vs_second`, is below log10 20 ≈
      1.301, i.e. the data favor the euploid by less than 20:1 (or favor k). It is also not
      excluded when it is equivalent to the call (identical dosage on every bin used, e.g. its
      chromosome excluded by the screen or absent from a partial bundle): it is untestable and
      can never be excluded. Its marginal likelihood is then that of the call, so its BF is 0
      and it would be listed anyway. The list is ordered by that BF, the weakest exclusion
      (smallest BF) first; ties keep the karyotype order. `-` means one of three things:
      every checked karyotype is excluded; the call is not euploid; or no karyotype of the
      `--rule-out` list applies to the call's sex (e.g. `--rule-out none`, or only female
      conditions listed for a male call). In the last case `n_needed_euploid` and
      `log10_bf_vs_ruleout` are `-` as well.
    * `n_needed_euploid` (euploid calls only, else `-`): the power of the depth, not the
      evidence. It is the smallest number of kept fragments N (the unit of the summary's `N`:
      fragments after the read filters and the bin screen, not reads sequenced or sampled) at
      which all the checked karyotypes would reach an expected log BF of ln 20 (natural log)
      against the called euploid, if each of them were true, with the fitted nuisance values
      (τ, ε, εY, mixture, σ_c, ω_r) held fixed. This is the computation of `expected_log10_bf`
      in `PREFIX.marthe.tsv` as a function of N, so it inherits its approximation; read it as
      an approximate depth, not a guarantee. The
      value is the first crossing on a log-spaced scan, refined by integer bisection: the
      expected log BF is not linear in N, and with region dispersion not necessarily
      monotone. `inf` means some checked karyotype can never reach ln 20 at these nuisance
      values (searched up to 1e12). Either it is untestable on this bin set (identical
      dosage), or its expected log BF saturates: with a finite τ the effective number of
      fragments tends to 1 + τ, and with σ_c > 0 or a baseline ω_r² the region variance never
      falls below σ_c² + ω_r². How to read it next to `not_excluded`: n_needed > `N` with a
      non-empty `not_excluded` means the depth is too low, so sequence more. n_needed ≤ `N`
      with a non-empty `not_excluded` means the depth suffices in expectation but the data do
      not favor the euploid: the karyotype may be present, so look at its BF. n_needed > `N`
      with an empty `not_excluded` means the evidence already excludes everything, although a
      sample of this depth usually would not.
    * `log10_bf_vs_ruleout`, `ruleout_alternative` (euploid calls only, else `-`): the
      smallest observed log10 BF of the call against the checked karyotypes, and the karyotype
      it is against. This is the first entry of `not_excluded` when that list is not empty.
      A negative value means the data favor that aneuploidy over the euploid call (e.g. −1.56
      against `Down_f`: 36:1 for trisomy 21). The value is ≥ log10 20 exactly when nothing is
      left in `not_excluded`. It is 0 for an equivalent (untestable) karyotype.
  * `unexplained_cnv_mb` (output only, the last column, after those six; it changes no call,
    posterior, other column or other flag): the total mappable Mb of the
    stretches flagged `unexplained_cnv` (all of them, not only the 3 listed). It is `0`
    when there are none, `-` without a screen (`--no-screen`) or with `--cnv-flag-mb 0`,
    and NA for `no_fragments`.
  * `status`: `ok`; `no_fragments` when no fragment was kept (no call is made, the call
    columns and the seven output-only columns above are NA, the karyotype table holds the prior,
    see `dropped_reasons`); or the error for a BAM that failed (including a worker process
    killed, e.g. out of memory). The other
    BAMs are still processed and the exit code is 1. Invalid options or unwritable output
    paths are reported before any work starts (exit code 2).
* `PREFIX.bins.tsv` (`--bins`) has one row per bin with these columns:
  * `observed`.
  * `expected_call` and `expected_unaffected`: the expected counts under the call and under
    the unaffected karyotype of the same sex.
  * `relative_dosage`: observed / expected at uniform dosage, on the copies / 2 scale. It is
    scaled so that the call's own expectation matches its dosage (1 for a diploid bin, 1.5
    for a trisomy).
  * `z_call`: the Pearson residual (`NA` for bins excluded by the screen).
  * `screen_excluded`: `0`, `bin` (bin stage) or `region` (region stage). Excluded bins keep
    their observed count; their expected counts are those of a clean bin (the kept bins'
    expectation extended to them).
* `PREFIX.<sample>.png` (`--plot`) shows the relative dosage per bin with the call's
  expectation, and the posterior of the top 10 karyotypes.

## 3a. Streaming and pipelines

Every BAM argument of `call` and `dump` can be a stream: `-` or `/dev/stdin` (standard input),
`/dev/fd/N` or `/proc/self/fd/N` (an open descriptor, e.g. bash process substitution
`<(...)` or `3<file`), or a named FIFO. BGZF-compressed BAM, uncompressed BAM (`samtools view
-u`, `brewery --ubam`), SAM, bgzipped SAM and CRAM (with `--ref`) are detected from the
content. Descriptors are read through the descriptor itself (never reopened by path, so
sockets work too).

    samtools view -u x.bam | marthe.py call --bundle B -o out/x -               # stdin
    marthe.py call --bundle B -o out/x <(samtools view -u x.bam)                # process substitution
    mkfifo x.fifo; samtools view -u x.bam > x.fifo & marthe.py call --bundle B -o out/x x.fifo

A stream is read once, sequentially and in full, in the main process (at most one input can
be standard input; streams are counted one after the other, regular files still in parallel
with `-t`). It has no index, so it is counted like an unindexed file: the subset level starts
at 0 and is raised while reading when more than 4 × `--target` / `keep_guess` reads are
stored (`keep_guess` = 0.5 in `fragments.DEFAULTS`; memory stays bounded; the result does
not depend on the read order, so unsorted aligner output is fine). The level may therefore
differ from the one an indexed copy of the same file gets from its index statistics. The
header checks (build, `@SQ`) are done on the same open handle.
The sample name of a stream is `--sample`, else the `@RG` `SM` if all read groups share one,
else `stdin` / `fdN`; `--save-counts` stores the input as given (`-`, `/dev/fd/63`). A
regular file keeps its file name as default name (even with `--bam-out`), so the same data
read from a file and from a stream get different default names (e.g. `HKI002.A0101_rmdup`
and `HKI002`): give `--sample` to make them agree. `dump --all-reads` needs indexed files and
refuses streams (exit 2). A descriptor that was not given to marthe (e.g. `/dev/fd/3`
without `3<file`, or standard input closed with `<&-`) is a usage error (exit 2).

**Pass-through (`call --bam-out`).** marthe can sit inside an alignment pipeline, read the
alignment once, count it and pass every record on unchanged:

    set -o pipefail
    brewery aln --adna --ubam IDX reads.bam \
      | marthe.py call --bundle B --sample S -o out/S --bam-out - --ubam - \
      | samtools sort -o S.bam -

* `--bam-out PATH` writes every record of the (single) input, unchanged and in input order,
  as BAM: unmapped, secondary, supplementary, QC-fail and duplicate reads, reads on contigs
  outside the bundle (decoys, alts, MT, EBV, ...), unmapped reads at the end, and the reads
  the genome subset skips; only the counting is subset, never the output. `-` or
  `/dev/stdout` is standard output, `/dev/fd/N` that descriptor (written through it, not
  reopened), anything else a file (an existing FIFO or device, e.g. `/dev/null`, is opened
  as it is). BAM is never written to a terminal (`--bam-out -` on a tty is refused). The header is the input's plus one `@PG` line (`ID:marthe`,
  `marthe.1`, ... if taken; `PN`, `VN`, `CL`, `PP` = the last `@PG` ID) unless `--no-PG`.
  `--ubam` writes uncompressed BAM (BGZF level 0, the layout of `samtools view -u`; best for
  a following `samtools sort`), otherwise BGZF at the default level, with
  `--bam-out-threads N` extra compression threads.
* `--bam-out` needs exactly one BAM/SAM/CRAM input (not a saved counts file). The input is
  always read sequentially in full, even an indexed file, so the counts are those of the
  unindexed path.
* The output is closed (EOF block written, descriptor closed) as soon as the input ends,
  before the inference, so `samtools sort` can finish while marthe infers.
* With `--bam-out -` nothing else is written to standard output: descriptor 1 is pointed at
  standard error for the rest of the run, so the summary table (normally on stdout) goes to
  stderr with the progress messages and warnings. The `-o PREFIX` files are written as usual.

Which output goes where:

| output | without `--bam-out -` | with `--bam-out -` |
|---|---|---|
| BAM records | — | stdout (or the `--bam-out` file/descriptor) |
| summary table (`#sample call posterior ...`) | stdout | stderr |
| progress, warnings, errors | stderr | stderr |
| `PREFIX.summary.tsv`, `.marthe.tsv`, `--bins`, `--plot`, `--save-counts` | files | files |

Errors (use `set -o pipefail`; the alignment is never silently lost or truncated):

| situation | `--bam-out` output | exit code |
|---|---|---|
| all fine | complete | 0 |
| errors before the input is opened (bundle not found, bad option value, usage errors) | nothing written (standard output stays empty, so the upstream program gets a broken pipe) | 2 |
| header fails marthe's checks (other build, no `@SQ`, contig mismatch) or any other error after the input is opened and before it is read | the whole input is still copied, then the error is reported (no karyotype call) | 2 |
| counting fails while reading (an exception) | the remaining records are still copied; the sample gets an error row | 1 |
| no fragments kept (e.g. empty or header-only input) | complete (header only for an empty input) | 1 |
| input truncated or corrupt (from a pipe, or a seekable input without its BGZF EOF block) | the records that could be read, then the output is closed normally (with an EOF block); the error is reported and the sample gets an error row | 1 |
| writing the output fails (the consumer exited: broken pipe; disk full) | marthe stops at once with a one-line error (no traceback) | 1 |
| the consumer exits before reading the end of the output (e.g. the last block of a small output) | detected when the output is closed (marthe waits until a pipe consumer has read everything or exited, at most 60 s); one-line error, no call | 1 |
| usage errors (two stdin inputs, `--bam-out` with several inputs or a counts file, `--ubam` without `--bam-out`, a closed descriptor, `--bam-out -` on a terminal, ...) | nothing written | 2 |

Without `--bam-out`, a seekable input (a file, or standard input redirected from a file)
without its BGZF EOF block is refused at once (exit 2). htslib prints its own line
(`[E::bgzf_flush] File write failed`) before marthe's message when the output fails.

A stream that ends exactly at a BGZF block boundary without the EOF block cannot be told from
a complete one (htslib checks the EOF block only on seekable files); with `pipefail` the
failure of the upstream program still fails the pipeline.

Throughput (fragment counting on one core, hs37d5 bundle; ERE004, 20.6M single-end reads,
level 0 in every mode; the stream is `samtools view -u` piped in):

| mode | read loop | whole count |
|---|---|---|
| indexed file (`call x.bam`; first run, cold reference cache) | 32 s (0.64 M reads/s) | 156 s |
| same file read sequentially (unindexed path) | 35 s (0.59 M/s) | 109 s |
| stream from stdin | 29 s (0.71 M/s) | 100 s |
| stream + `--bam-out --ubam` | 38 s (0.54 M/s) | 110 s |
| stream + `--bam-out` (BGZF level 6, no extra thread) | 150 s (0.14 M/s) | 223 s |

The pass-through costs about 0.45 µs per record with `--ubam`; compressing BGZF on the same
core costs about 6 µs per record (as `samtools view -b` on one thread): use `--ubam` into
`samtools sort`, or `--bam-out-threads N`. At high depth an indexed file is still faster,
since only the subset tiles are read; a stream is always read in full.

## 3b. `baseline`: learn the baseline correction

    python3 marthe.py call --bundle B --ref $REF --save-counts counts/ -o first lib1.bam lib2.bam ...
    python3 marthe.py baseline --bundle B -o B.baseline.npz counts/*.counts.npz [--sex lib7=F ...]

Each library is fitted with its own euploid karyotype: the sex given with `--sex SAMPLE=F|M`,
otherwise the library's own call (without baseline) if it is `unaffectedfemale` or
`unaffectedmale`; libraries called anything else are skipped with a warning. Per library and
bin the log residual y = log((n+½)/(E+½)) against the expected count E of that fit is taken
(X and Y relative to the sex-appropriate expectation; Y only from males). Per bin, a robust
(Huber) random-effects mean across libraries is shrunk by empirical Bayes with an adaptive
scale-mixture prior (so strong, consistent artefacts are kept and weak, noisy ones are shrunk to
0); bins seen in fewer than `--min-libs` (default 2) libraries keep b = 1. log b is clipped to
±1 and centred on the autosomes. ω_r² per region is the robust between-library variance of the
corrected region log-ratio, minus each library's own noise. Writing the output as
`<bundle>.baseline.npz` makes `call` use it by default. `baseline` uses the same bin set as
`call` (centromere bins left out); `baseline --keep-centromeres` learns a baseline for
`call --keep-centromeres`. Its karyotype and εY priors are pinned to the legacy prior, the
config's incidences and equal εY weights for every karyotype (`marthe.BASELINE_PRIOR`, i.e.
`--x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1`), independent of the `call` defaults of
`--sex-prior`, `--sex-aneuploidy-scale`, `--epsY-prior`, `--x-aneuploidy-scale` and
`--epsY-prior-noY`: changing those defaults (as on 2026-12-13: X-aneuploidy scale 10, noY εY
weights 1,1,0.3,0) does not change baseline learning, and existing baselines stay valid. (The
prior fix of 2026-12-15, M/F conditions at incidence × P(sex) and the 1q21.1 deletion at 2.9e-4,
does change this prior; it can only change which training library without `--sex` is called
euploid, which `baseline` logs, not the fit of a library it uses.)

Use libraries of the same kind as the samples to be called (sequencing protocol, read length,
ancient vs modern), and at least ~10. Do not include the samples being tested in the
training set when validating (leave-one-out).

## 4. `dump` (benchmarks)

    python3 marthe.py dump --ref $REF --bundle B -o out/x a.bam

This writes `out/x.<sample>.fragments.npz` and `.stats.json`. The npz has one entry per
fragment that passes the read-level filters, with these arrays: chrom index, start, length,
mapq, bin, stratum, passes_mask, reason (index into `reason_names`), crc32 of the read name,
tile_level, truncated, minus. `dump` uses MAPQ 0 and subset level 0 by default, so other
tools' filters can be re-applied.

`dump --all-reads [--gc-ref FULL.fa]` (benchmark harness, `bench/README.md`) records every
primary mapped read on every contig instead (duplicate-flagged and QC-fail ones included), with
marthe's verdict at `--minmapq` (default 30 then; `passes`, `read_reason`), the reference GC of
each read's window and its SEQ length; it needs an indexed BAM.

## 5. Builds and contig names

The build is detected from the lengths of the 24 canonical chromosomes in the BAM header or
FASTA index, whatever their names: `chr1`, `1`, `CM000663.2`, `CP068277.2`, `NC_000001.11`
all work. Supported builds:

* GRCh37 (hs37d5, hg19, b37): chr1 = 249,250,621.
* GRCh38: chr1 = 248,956,422.
* T2T-CHM13v2.0: chr1 = 248,387,328.

Other contigs (alts, decoys, chrM, EBV) are ignored for counting. CHM13 v1.x has no Y and is
refused. The BAM, `--ref` and the bundle must be the same build with the same canonical
lengths. Otherwise marthe stops with an error.

Shipped per build in `data/` (sources in `data/README.md`):

* cytobands, used for arms and band names;
* PAR1, PAR2 and XTR on X and Y (`sexchrom_masks.tsv`). These are always masked in both the
  counts and `M`.
* exclusion tables (`exclude/<build>.tsv`, see section 2), removed from the mappable positions
  at `prepare` unless `--no-exclude`.

## 6. Config grammar (`data/homo_sapiens.cfg`)

    build: GRCh37                 # optional; required only for explicit coordinates
    autosomes: 1 2 ... 22         # optional (default)
    sex: X Y                      # optional (default)
    unaffectedfemale: X X 0.5     # sex chromosomes + prior (rescaled to sum to 1)
    unaffectedmale: X Y 0.5
    Name: a|M|F <region><suffix> [<region><suffix> ...] <incidence>   # comment

* `a` marks an autosomal condition, with its incidence per birth. It is split into `Name_m`
  and `Name_f` with prior incidence × P(sex). `M` and `F` mark conditions of one sex, with
  their incidence per birth of that sex (Klinefelter 1/650 male births): their prior is
  incidence × P(sex) as well (the old marthe, and this one until 2026-12-15, used the incidence
  itself, twice the condition's share of births). The unaffected prior of each sex is its share
  minus that sex's conditions.
* A suffix of `d` removes one copy and `D` adds one. They can be repeated: `DD` adds two
  copies.
* A region can be any of these forms:
  * a chromosome: `21`, `X`;
  * an arm: `5p`, `22q`;
  * a band, which includes its sub-bands: `7q11.23`, `17p13.3`;
  * a band range: `5:pter-p15.2`, `15:q11-q13`, `18:q11.2-qter`;
  * explicit coordinates `chr:start-end` (1-based inclusive; these need `build:`).

  Bands resolve on the detected build, so one config serves GRCh37, GRCh38 and CHM13.
* Comments (`#`) and blank lines are allowed anywhere.

## 7. Tests

    cd code && nice -n 19 env OMP_NUM_THREADS=1 python3 -m pytest -q tests

`tests/conftest.py` keeps pytest's temporary files in `code/.pytest_tmp`, or in
`$MARTHE_TEST_TMP`, instead of `/tmp`. The suite is synthetic and fast, apart from
`test_e2e.py` (below), which uses real data and is skipped when that data is missing.
A few other tests also read real data, and the suite finds every such input through an
environment variable. Each of these tests is skipped when its input is missing (the variable is
unset and has no default, or the file does not exist):

| variable | used by | content |
|---|---|---|
| `MARTHE_E2E_DIR` | `test_e2e.py` | mini-genome FASTA and GenMap tracks (default `../work/e2e`) |
| `MARTHE_SIM_DIR` | `test_e2e.py` | simKaryo BAMs `Down_0_01.bam`, `nonAffectedFemale_0_01.bam`, `nonAffectedMale_0_01.bam` |
| `MARTHE_REF_GRCH37` | `test_genome.py` | hs37d5 FASTA with its `.fai` |
| `MARTHE_REF_GRCH38` | `test_genome.py` | GRCh38 FASTA without ALT contigs, UCSC names, with its `.fai` |
| `MARTHE_REF_CHM13` | `test_genome.py` | T2T-CHM13 v2.0 FASTA, GenBank names, with its `.fai` |
| `MARTHE_KARYOKAN_CFG` | `test_config.py` | `homosapiens_hg19.cfg` of the original karyokan code |
| `MARTHE_GENMAP` | `test_genmap.py` | GenMap binary (default `genmap` on the PATH) |

`test_dispersion.py` checks the σ_c integral (levels and log Bayes factors between
hypotheses, including small τ) against brute-force numerical integration, the region DM
maximum, the exactness of the grid pruning and the chromosome-scale-distortion case on a
synthetic genome; `test_baseline.py` covers the
baseline learner (injected offsets, shrinkage, ω_r, fingerprint checks), the `baseline`
subcommand and the counts-cache round trip. `test_acen.py` covers the exclusion of the
centromere bins: the bins are removed, `--keep-centromeres` restores the old output bit for bit,
counts caches still load, and a baseline learned on another bin set is refused.
`test_exclusions.py` covers the exclusion tables: shipped tables (GRCh37 empty, acrocentric
short arms ending at the `acen` band, CHM13 satellites), parsing errors, cleared mask bits,
`M` against brute force with exclusions, unchanged segment breakpoints, a wholly excluded
segment disappearing, the header record and `--no-exclude` (identical to a bundle without a
table).
`test_screen.py` covers the aberrant-bin/region screen on a synthetic genome with the real
GRCh37 karyotype set (config + arm scan): clean samples bit-identical to `--no-screen`; gross
region artefacts (×0.02/×0.3/×2.5) and single-bin artefacts (×5, ×0.02) removed exactly; the
coherence and majority rules (sub-arm piece at ×0.5 excluded, whole arm at ×0.5 called as an
arm loss; Edwards with 18p ×0.02 or 18q ×0.25); independence of karyotype order and priors;
both overflow caps; X/Y never screened; small segments; heterogeneous segments (below half
flagged: the flagged bins; half or more: the whole segment), including a block of 45 % of a
trisomic chromosome's bins at ×0.3; the exact (Poisson-enumerated) exclusion rate of a genuine
1-4-bin deletion at 40-660 fragments per bin (< 1e-5) and of a clean bin by the bin stage
(< 1e-5); the flags `multiple_dosage_changes` and `small_event_without_baseline`; the
region-aware χ² (calibrated under σ_c, flags a single-bin outlier); ω_r alignment on the
kept regions; the stratum totals of the kept bins; bounded influence of the robust scales;
few-region switch-off; the output columns, flags (`mosaic_level_call` on a whole arm at ×0.7,
`excluded_chromosome_scale`) and the CLI options. `test_cnvflag.py` covers the output-only flag
`unexplained_cnv`: the stretch logic (adjacency across the bins left out by design, a loss next
to a gain, chromosome ends, bridging of bins without expected fragments, ratios, mappable span)
and the thresholds; on the same synthetic genome, an interstitial loss (2 bins at ×0.5) and gain
(×1.5) and a sub-arm segment at ×0.5 that no karyotype fits are flagged while the call stays
euploid, a euploid sample and a trisomy with one ×5 bin are not, `--cnv-flag-mb` (threshold,
0 = off), `--no-screen` and `no_fragments`; and, against the unmodified code
(`$MARTHE_ORIG_CODE`, default the production code), byte-identical `.marthe.tsv` and
`.bins.tsv` and every old summary column and flag unchanged. A brute-force check of design §7c compares the
exact (quadrature) Bayes factor of the artefact mixture model with the screen's (drop the
region): they agree to 1e-6 relative, and the trisomy's evidence is uncapped (this identity
holds by construction far from the band edges; the tail-rate tests above cover the edges).
`test_streams.py` covers stream inputs and the pass-through: standard input as BGZF BAM,
uncompressed BAM, SAM, bgzipped SAM and CRAM, a FIFO, `/dev/fd/N`, `/proc/self/fd/N` and a
socket descriptor (subprocesses with `pass_fds`, through `tests/_synth_cli.py`); identical
counts (arrays and statistics) between a file read by the unindexed path and the same data
streamed, also with the adaptive subset level raised and with shuffled read order; the
pass-through (header + `@PG`, every record identical and in order, including unmapped,
secondary, supplementary, QC-fail, duplicate, decoy/MT reads); `--ubam` output made of stored
BGZF blocks; standard output carrying only BAM with `--bam-out -`; a wrong-build or `@SQ`-less
header copied in full with exit 2; a counting failure mid-stream (rest copied, exit 1); a
truncated input (a pipe; a seekable input with or without `--bam-out`, also one cut at a
block boundary); the consumer exiting early (exit 1, no hang, no traceback), also before the
last block of a small output; usage errors (including descriptors not given to marthe,
`dump --all-reads` on a stream); `--bam-out /dev/null` and a FIFO path; empty input;
`--no-PG`, `--sample` (also on a file without `--bam-out`), `@PG` chaining; `--save-counts` of a stream; mixed stream
and file inputs with `-t 2`; `dump` from standard input.
`test_ruleout.py` covers the output-only rule-out columns: `log10_bf_vs_second` against the
definition (posterior and prior differences), the skipping of equivalent karyotypes, ties and
posteriors that underflow to 0; `--rule-out` name resolution (default list on the shipped
config, sexes of 45,X / 47,XXY ...); `not_excluded`, `log10_bf_vs_ruleout` and
`ruleout_alternative` against the marginals by hand, at low N (all listed, weakest first) and
high N (all excluded, no flag), the ordering and ties, the threshold, ±inf / NaN BFs, an
equivalent (untestable) karyotype always listed (BF exactly 0 on a real inference), and a
trisomic sample called euploid by its prior at a depth with enough power (n_needed ≤ N):
flagged by the evidence; the expected log BF against a euploid at the sample's N equal to
`expected_log10_bf` (bin and region model) and, for the non-called euploid, to the value at
its own MAP; `n_needed_euploid` against the closed form of the bin model, as the first
crossing (h(n) ≥ ln 20 > h(n − 1)) under the region model, `inf` for saturation and
untestable karyotypes; the CLI end to end (against the BFs of `PREFIX.marthe.tsv`); and,
against the unmodified code (`$MARTHE_ORIG_CODE`, default the project's `code/`), identical
`.marthe.tsv`, `.bins.tsv` and old summary columns. `bench/tests/test_ruleout_bench.py`
compares `bench/ruleout.py` on sidecars of both formats with `marthe.py call` on draws of
real trisomy-21 libraries, and on existing format 1 sidecars of the realds benchmark with the
stored marginals.
`bench/tests/test_robustness_sets.py` smoke-tests the robustness-set generators
`bench/robustness/make_tb5.py` (TB5, TB5b) and `make_tb6.py` (TB6).

Code layout of the additions: `marthelib/model.py` (`region_delta`, `_laplace_delta`,
`region_loglik_max`, `_RegionDispersion`, `_region_loglik`, σ_c grid), `marthelib/baseline.py` (learner, sidecar file),
`marthelib/fragments.py` (`save_counts`, `load_counts`), `marthe.py` (`--save-counts`,
`--from-counts`, `--no-dispersion`, `--baseline`, `--no-baseline`, `baseline` subcommand,
`--keep-centromeres`: `model_bin_set`, `subset_bins`; `genome.centromere_bins`;
`fragments.model_inputs(keep=)`; `baseline.save/load(keep=)`), `marthelib/screen.py`
(aberrant-bin/region screen; `marthe.infer_counts`, `_infer_kept`, `expected_counts`,
`screen_options`; `fragments.subset_inputs`; `output.screen_flags`, `mosaic_level_call`);
rule-out columns: `model.euploid_elbf_state`, `elbf_vs_euploid`, `n_needed_vs_euploid`
(`InferenceResult.elbf_state`), `output.bf_alternative`, `log10_bf_between`,
`resolve_rule_out`, `rule_out`, `marthe.rule_out_indices` (`--rule-out`).

### End-to-end test (`tests/test_e2e.py`)

This test runs `call --genmap` on a mini-genome (hs37d5 chromosomes 21, 22, X and Y) with real
GenMap tracks, on the simKaryo simulations `Down_0_01`, `nonAffectedFemale_0_01` and
`nonAffectedMale_0_01` (0.01×, single-end 35–75 bp). A partial reference is not a complete
build, so it uses the hidden flag `--allow-partial`. With that flag, the build is detected
from the chromosomes that are present, and the bundle, the arm scan and the BAM contig mapping
are restricted to them. The inputs (`$MARTHE_E2E_DIR`, default `../work/e2e`; script
`scripts/make_genmap.sh`, about 15 min on one thread, which reads the hs37d5 FASTA from
`$MARTHE_REF_GRCH37` and takes `genmap` and `samtools` from the PATH, or from `$MARTHE_GENMAP`
and `$SAMTOOLS`; the simulations are read from `$MARTHE_SIM_DIR`):

    samtools faidx hs37d5.fa 21 22 X Y > ref/hs37d5_21_22_X_Y.fa && samtools faidx ref/hs37d5_21_22_X_Y.fa
    genmap index --version-check 0 -F ref/hs37d5_21_22_X_Y.fa -I genmap/index
    genmap map --version-check 0 -I genmap/index -O genmap/K35_E1 -K 35 -E 1 -r -fs -T 1   # and K 50

The first run builds the bundle and caches it in `genmap/`, which takes about 10 min on one
thread. Later runs take about 1 min. The expected calls are `Down_m`, `unaffectedfemale` and
`unaffectedmale`, each with posterior > 0.9. Because the GenMap index holds only these four
chromosomes, it misses repeats shared with the rest of the genome. A few reads that are
unique in the mini-genome therefore get MAPQ 0 in the real BAM, so 21p and the
pericentromeric bins are slightly under-counted. Whole-genome tracks do not have this problem.

## 8. Known limitations

* Several nuisance terms use a single parameter where the spec review recommends richer
  models (`docs/spec_review.md`, P1-4 and P1-5):
  * one τ for all bins (the region dispersion σ_c is on top of it, at segment level);
  * stray reads proportional to M, rather than a simulated stray profile Q;
  * no length-dependent contamination.
* The τ prior is flat on the grid until it is learned on euploid libraries
  (`data/tau_prior.tsv` is not used yet).
* Conditions on segments without mappable sequence (hs37d5 22p, for example) are untestable.
  Their posterior only reflects their prior.
* Mixture with a partner of the same dosage cannot be told apart from no mixture.
* The σ_c integral uses a Laplace approximation of the exact region DM (≤ 0.01 nats in a log
  Bayes factor against exact integration in the tests). With σ_c on, karyotypes are compared
  on region totals; the split within regions is shared by all karyotypes. It makes a call
  take ~20–30 s per sample (hs37d5 bundle, one thread) instead of ~5 s. Large σ_c lowers the power for small
  single-segment changes (1q21.1, cri-du-chat) in very noisy samples, as intended.
* With σ_c on, `callable` / `expected_log10_bf` use a Gaussian approximation on the region
  totals at the posterior mean σ_c and the learned ω_r, not the full integral.
* The σ_c grid and prior, the 0.035 flag threshold and the baseline settings were chosen
  while looking at the same simulated and real samples that are used to validate them
  (no independent hold-out set; the real-library check is leave-one-out for the baseline
  only).
* Reads realigned from another build still carry that build's sequence differences outside the
  centromeres. On hg38, hs37d5-simulated reads are 5–10 % low in 1q21.1 (1:143.2–147.5M),
  17p11 (16.1–22.7M), 20q11.21 (30.4–35.0M), 9q12–q21 (45.5–71.8M), 6q16 (92.1–95.6M) and
  Y:10.6–15.8M, and 6 % high at 10p13 (14.7–18.5M). These regions show up as `region_outlier`
  and in χ². They do not change the calls, but they lower the Klinefelter posterior to 0.94.
* The baseline is only as good as its training libraries; ancient, very low coverage or
  contaminated libraries add noise to ω_r.
* The aberrant-bin/region screen covers the autosomes only: artefacts on X/Y (XTR, Y
  heterochromatin) are not screened. Artefacts that coincide with a catalogued (possibly
  mosaic) event, such as a whole arm at ×0.7 or ×1.3, are kept: they can be called as a
  mosaic-level event (flag `mosaic_level_call`) and they still inflate σ_c, lowering (but in
  all tests not removing) the evidence for a co-occurring trisomy. Two or more such artefacts
  that different single karyotypes explain (e.g. two arms at ×0.5) can wreck a co-occurring
  trisomy call; they are flagged (`multiple_dosage_changes`), not removed. Above 25 % flagged
  bins or a third of the regions the screen does nothing (overflow flags), as without it.
* Copy-number changes outside the catalogue are not called. An interstitial deletion or
  duplication, or a terminal one with another breakpoint, is either excluded by the screen
  (then the call ignores it) or absorbed by the closest karyotype. For example, NA16595
  (interstitial 15.4 Mb 5p deletion; the catalogue's cri du chat karyotypes are terminal) is
  called `unaffectedfemale` with posterior 1. Large excluded stretches are only reported
  (`unexplained_cnv`, output only; ≥ 8 Mb mappable at ≤ ×0.75 or ≥ ×1.25). Smaller or mosaic
  ones are not flagged, and a change that the screen does not exclude is reported at most as
  `region_outlier`.
* Region deviations between the euploid band and the most mosaic level of the karyotype set
  (about ×1.105-×1.13 and ×0.83-×0.905 at depth: a trisomy in 20-26 % of cells, or a
  satellite-adjacent region at ×0.85) are excluded, while slightly smaller ones (×1.07) are
  kept and inflate σ_c, which can cost a co-occurring trisomy far more evidence than the
  exclusion of a slightly larger one. The screen does not make the evidence monotone in the
  artefact size; it removes what the karyotype set cannot produce.
* Without a baseline, excluding an aberrant bin raises the bin concentration τ (the outlier no
  longer inflates the bin-level dispersion). The systematic biases of small regions are then
  read at their face value: in 9 of 17 real hs37d5 libraries called without a baseline the
  1q21.1 segment (×1.17-×1.85) is called a 1q21.1 duplication (6 of 17 without the screen); all
  such calls carry `small_event_without_baseline`. With a baseline none is.

## Reproducing the manuscript

The folder [`paper/`](paper/README.md) holds what the manuscript needs: the benchmark setup and
specifications, the analysis scripts and the scripts that draw the figures. The per-draw and
summary tables of every analysis, together with the reference bundles, are archived at
[10.5281/zenodo.25254249](https://doi.org/10.5281/zenodo.25254249). All figures can be redrawn
from these tables without rerunning the benchmarks; see `paper/README.md`.

## Citation and license

Please cite marthe with the metadata in `CITATION.cff` (GitHub shows it under "Cite this
repository"). The archived releases share the concept DOI
[10.5281/zenodo.25245768](https://doi.org/10.5281/zenodo.25245768), which always resolves to the
latest version. Version 2.0.3 is the one described in the manuscript; its DOI will be added here
once Zenodo has published it. Version 2.0.1 has the DOI
[10.5281/zenodo.25392548](https://doi.org/10.5281/zenodo.25392548); the first archived version,
2.0.0, has the DOI [10.5281/zenodo.25245769](https://doi.org/10.5281/zenodo.25245769). marthe is
released under the MIT license (`LICENSE`).
