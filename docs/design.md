# marthe v2 — design (authoritative for implementation)

Read together with: `karyotype_model_spec.tex` (the original core model, written before the
implementation) and `spec_review.md` (amendments).
Where this file and the spec disagree, this file wins.

## 0. Constraints
- Python ≥3.8 (server python: /home/ctools/bin/python3 = 3.8.8, numpy 1.22, scipy 1.7, pysam 0.16, matplotlib 3.5).
  Dependencies limited to numpy, scipy, pysam (matplotlib optional for plots). No compiled extensions.
- Code lives in `/net/well/pool/projects2/gabriel/marthe/code/` (NOT `marthe/`, which is a symlink to the old project).
  - `code/marthe.py` — the single user-facing script (subcommands). May import from `code/martheutil/` only if the
    single file grows beyond ~2500 lines; prefer one file.
  - `code/data/` — shipped small assets (cytobands, PAR/XTR tables, configs).
  - `code/tests/` — pytest tests (pytest may need installing into `code/.venv` or `third_party/pylib`; check).
  - `code/bench/` — benchmark harness (separate from the tool).
- Server rules: ≤8 threads total across everything (GenMap is using 5 in the background, so dev/test gets 3),
  always `nice -n 19`, write only under the project directory.

## 1. User interface
```
marthe.py prepare --ref REF.fa --genmap GENMAP_OUT [--genmap ...] [--out BUNDLE] [-t N]
marthe.py call    --ref REF.fa (--bundle BUNDLE | --genmap GENMAP_OUT) [options] BAM [BAM ...]
marthe.py dump    (internal/benchmark) same as call but writes the per-fragment table, no inference
marthe.py call    --bundle BUNDLE [--save-counts DIR] [--from-counts F.counts.npz ...] [--no-dispersion]
                  [--baseline FILE | --no-baseline] ...
marthe.py baseline --bundle BUNDLE -o BUNDLE.baseline.npz [--sex S=F|M ...] [--min-libs 2] F.counts.npz ...
```
- Counts cache (`marthelib/fragments.py: save_counts/load_counts`): `<sample>.counts.npz` holds the strata ×
  bins count matrix n_sb, the stratum table, the filter statistics and a JSON header (version, sample, bam,
  level, truncated R, bundle fingerprint, build, n_bins). Calling from counts is bit-identical to calling the
  BAM; counts of another bundle are refused.
- Baseline sidecar (`marthelib/baseline.py`): `<bundle>.baseline.npz` with log b_b per bin, ω_r² per segment,
  the segment labels, bundle fingerprint and the training libraries. Used automatically by `call` when it
  exists; refused if fingerprint, bin count or segment labels differ.
- `call` with `--genmap` and no bundle builds the bundle on first use and caches it next to the mappability
  input (or `--cache DIR`). The mappability track is **required**: refuse to run without it, with a clear
  message showing the GenMap commands to produce one.
- Accepted GenMap inputs: a directory or files produced by `genmap map` with `-fs -r` (`*.freq8`, raw uint8),
  `-bg` (bedgraph), `-w` (wig), or our packed npz (`K{K}_E{E}.mask.npz`, see `marthelib/genmap.py`). Several K may be
  given; K is read from the file name / an explicit `--genmap K=path` form. A position is mappable for length L
  iff the value at that position in the track with the largest K ≤ L equals 1. If no K ≤ L exists the fragment
  length is not usable (min length = smallest K).
- BAM/CRAM input (CRAM needs `--ref`). Multiple BAMs processed in parallel with `-t`.
- Output: `PREFIX.marthe.tsv` (one row per karyotype: name, sex, prior, posterior, log10BF vs best unaffected,
  callable flag), `PREFIX.summary.tsv` (one row per BAM: call, posterior, second best, N fragments, build,
  ε/εY/τ/c posterior means, QC flags; output only: the prior-free log10 BF of the call against its best
  non-equivalent alternative, and for a euploid call the common aneuploidies (`--rule-out`) that the evidence
  does not exclude (observed prior-free log10 BF of the call against them < log10 20, or equivalent to the
  call), the weakest of them with its BF, and the N at which all of them would be excluded in expectation
  (power), flag `euploid_not_established` when the list is not empty; README *Outputs*),
  optional `PREFIX.bins.tsv` (observed vs expected per bin) and `--plot`.

## 2. Build and contig handling
- Build detection from @SQ lengths of chr1: 249250621 → GRCh37 (hg19/hs37d5/b37), 248956422 → GRCh38,
  248387328 → CHM13 (T2T). Name-agnostic: each @SQ is mapped to canonical `1..22,X,Y` by **length** against the
  build's canonical length table (verify all 24 lengths are unique per build; if not, fall back to name aliases:
  `chrN`, `N`, GenBank `CM0006xx`/`CP068xxx`/`CP086569`, RefSeq `NC_0000xx`).
- The FASTA given with `--ref` and the bundle must match the BAM (all 24 canonical lengths). Error otherwise.
- CHM13 v1.x has no Y: warn and disable Y-based karyotypes? → refuse unless `--allow-no-y`; ship v2.0.

## 3. Regions, segments, bins
- Shipped per build: UCSC cytoBand (hg19, hg38, hs1=T2T v2) in `code/data/`. Arms from `acen` bands.
- Masked always: PAR1, PAR2 on X and Y; X-transposed region (XTR) on X and Y; per-build coordinate table in
  `code/data/sexchrom_masks.tsv` with sources cited. N positions are never mappable.
- **Segments** = coarsest partition such that every condition's dosage is constant on each segment
  (breakpoints: chromosome ends, centromeres, every condition boundary, mask edges).
- **Bins** = segments split into pieces of ≈ `--binsize` mappable positions (default 3 Mb of K35 mappable
  positions; Y has ~3.7 Mb unique so it is ~1 bin). Bins with < 10% of the target size are merged into a
  neighbour within the same segment, or dropped if the segment itself is tiny (report dropped conditions).
- Fragment → bin by leftmost reference coordinate of the fragment (spec convention). Same rule for M.
- **Centromere bins left out (amendment, 2026-12).** By default the model uses only the bins outside the
  `acen` span of their chromosome (`genome.centromere_bins`). Segments are cut at that span, so each bin is
  either wholly inside it or wholly outside. That is 15 bins in hs37d5, 16 in hg38 and 0 in T2T. Their
  coverage reflects the reference's centromere model and the reads' origin, not dosage. They were the
  largest ω_r of the real-library baseline (0.08–0.30) and the b ≈ 1.41 artefact at 2:90.5M. On
  hs37d5-simulated reads realigned to hg38 they pushed σ_c to ≈ 0.16 and caused wrong calls (modelled hg38
  centromeres at ratio 0.4–0.9).
  The subset is applied at load time (`marthe.model_bin_set` → `Setup.keep`/`Setup.bins`;
  `fragments.model_inputs(keep=)` takes the columns of n_sb and M *before* the stratum totals Ns are formed,
  so the multinomial conditions on the kept bins). Bundles and counts caches are unchanged and stay
  full-bin. Baseline files store `model_bins` and are refused for another bin set (no subsetting: log b
  and ω_r were learned in fits that included the other bins). `--keep-centromeres` (call and baseline)
  gives the old bin set.

## 4. Fragments and strata
- Filters (defaults, all configurable): not unmapped/secondary/supplementary/QC-fail/duplicate-flagged;
  MAPQ ≥ 30; fragment length ≥ min K available (30 or 35) and ≤ 1000; for pairs: proper pair, count the
  leftmost read of the pair only (or read1 when same start), fragment span = [leftmost start, +|TLEN|).
  Single-end/merged: span = aligned reference span (reference_start, reference_end).
- **Duplicates**: if no read is dup-flagged and the library is SE, do simple 5′-position+strand+length dedup
  (warn). Document that pre-deduplicated input is expected.
- **Mappability filter on reads too**: a fragment is kept only if its start position is mappable for its
  length (same mask used for M). This keeps n and M consistent.
- **Complete-fragment class** (paired, merged, or SE read shorter than the read length): stratum = (Lgrid, GC bin)
  where Lgrid = nearest of {25..100 step 1, 105..200 step 5, 220..600 step 20, 650..1000 step 50},
  GC = fraction of G/C in the reference over the true span (reference, not read), GC bins of width 0.01
  (101 bins, bin = round(100*gc)).
- **Truncated class** (SE reads whose length equals the library's maximum read length, detected when ≥2% of
  reads sit at the max): stratum = (L, strand, readGC 5% bin, contextGC 5% bin), contextGC = GC of the 250 bp
  reference window starting at the read's 5′ end going in the read direction (+: [start, start+250),
  −: [end−250, end)). M for this class is computed lazily for the needed L and cached in the bundle cache.
- GC for fragments is computed with per-chromosome cumulative sums of a 0/1 GC indicator over the reference
  (uint32 cumsum, one chromosome in memory at a time); N counts excluded via a parallel N cumsum (fragments
  overlapping N are dropped).

## 5. Bundle (prepare)
`M[level][class-specific stratum, bin]` stored sparse/dense float64 in an `.npz` plus a JSON header (build,
contig map, lengths, K/E available, bins table, segments, masks, md5 of FAI). Computed per chromosome in
parallel (`-t`), vectorised numpy, for every Lgrid value.
- **Subset levels** for high coverage: genome tiled in 10 kb tiles; tile t is in level j (j=0,2,4,6,8 →
  fractions 1, 1/4, 1/16, 1/64, 1/256) iff `hash32(build, chrom, t) % 4**(j/2) == 0` (deterministic integer
  hash, e.g. splitmix). M is stored for each level. At call time, estimate mapped reads from the index
  (idxstats), choose the coarsest level whose expected kept fragments ≥ `--target` (default 3e6), and fetch
  only those tiles (merged into runs) counting fragments whose start lies inside a selected tile. No index →
  stream the whole file at level 0 with optional `--max-frags` early stop disabled (would bias).

## 6. Karyotypes
- Config grammar = old karyokan grammar (see the comments of `data/homo_sapiens.cfg`), fixed parser, plus:
  - coordinates may be cytoband expressions: `5:pter-p15.2d`, `7q11.23d`, `22qD`, `5pd`; or explicit
    `chr:start-end` which then requires a `build:` header line in the config.
  - `DD` (two extra copies) allowed (dosage +1.0).
- Shipped `code/data/homo_sapiens.cfg` = the old hg19 condition list rewritten with cytobands (verify each
  against the old hg19 coordinates; record any discrepancy), conditions: unaffected F/M, Down, Edwards, Patau,
  Cat-eye (+arms), 1q21.1 del/dup, Wolf-Hirschhorn, cri-du-chat (3), Williams, Jacobsen, Miller-Dieker,
  Smith-Magenis, DiGeorge, 22q13, Angelman/PW, distal 18q, Klinefelter, Turner, XXX, XXYY, XYY (Jacobs).
- **Arm-level scan** (on by default, `--no-arms` to disable): for every autosomal arm with ≥ 5 Mb mappable,
  gain and loss conditions (sex-split like `a`), prior `--arm-prior` default 1e-5 each.
- Priors: autosomal conditions split `_m`/`_f` at incidence×P(sex) (0.5); an M/F condition's incidence is per
  birth of its sex, so its prior is incidence×P(sex) too (the old code, and marthe until 2026-12-15, used the
  incidence itself, twice its share of births); unaffected M/F = P(sex) minus the conditions of that sex.
- **Callability**: for each condition, the expected log BF against its unaffected counterpart at the sample's N
  (retained fragments, after the read filters and the bin screen, not sampled reads) under the fitted nuisance
  parameters; flag `callable=no` when it cannot exceed log(20) on average (natural log). The expected log BF is an
  approximation: N_eff KL of the bin shares (exact only for multinomial counts, moment-based under the
  Dirichlet-multinomial), or a Gaussian approximation on the region totals under region dispersion.

## 7. Likelihood (spec + review amendments)
For karyotype k, mixture fraction c with partner k' ∈ {XX, XY}, strays ε (genome-wide, ∝ M) and ε_Y
(extra Y-only stray share), concentration τ:
- dosage per bin d(b) = (1−c) d_k(b) + c d_k'(b)
- D_s = Σ_b d(b) M_{b,s};  π(b|s) = d(b) M_{b,s} / D_s
- π̃(b|s) = (1−ε−ε_Y) π(b|s) + ε M_{b,s}/Σ_b M_{b,s} + ε_Y [b∈Y] M_{b,s}/Σ_{b∈Y} M_{b,s}
- p̄(b) = Σ_s N_s π̃(b|s) / N     (computed as mat-vecs: never loop over strata in Python)
- log L = DM(n_b | τ p̄) over bins (spec eq. dm, bins instead of regions); τ=∞ → multinomial.
- Grids (configurable): ε ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}; ε_Y ∈ {0, 1e-5, 1e-4, 1e-3}; c ∈ {0, .02, .05, .1, .2,
  .3, .5} with prior 0.8 on c=0, rest split equally over values × partner sex; τ ∈ {1e2, 3e2, 1e3, 3e3, 1e4, 3e4,
  1e5, 3e5, 1e6, ∞} equal weights (to be replaced by an empirical prior learned on euploid libraries:
  `code/data/tau_prior.tsv` if present).
- Posterior: log-sum-exp over nuisance grid with priors, then over karyotypes with config priors.
- Also report the stratified reference likelihood (spec eq. strat) behind `--debug` for tests.
- Rename c in output to "mixture (contamination or mosaicism)".
- Unusual-sample QC: Pearson χ² of bins under the MAP model and MAP τ; flag if p < 1e-3 after accounting for τ.
  With region dispersion on (§7a/b; amended robust/fix 2026-12-11) it is the sum of the within-region bin
  residuals given each region's total (DM inflation (n_r+τP_r)/(1+τP_r)) and the region totals with
  variance μ_r·(N+τ)/(1+τ) + (σ̄_c² + ω_r²)μ_r² (σ̄_c the posterior mean); df = B − 1. The bin-only χ² counted
  the region-level variance the model fits through σ_c as misfit (cth842 χ² p 1.8e-44 once its outlier bin
  was excluded and τ rose to 1e6).

### 7a. Baseline correction (amendment, 2026-12)
M_{b,s} ← b_b M_{b,s} before everything above (b_b = 1 without a baseline). Learning (`marthe.py baseline`):
each training library l is fitted under its euploid karyotype (given sex, or its own unaffected call) and
E_lb is the expected count at the MAP nuisance values. y_lb = log((n_lb+½)/(E_lb+½)), sampling variance
s²_lb = f_l/(E_lb+½) + κ_l, f_l = (N_l+τ_l)/(1+τ_l) the DM variance inflation of the library's euploid fit
(review fix F2; it was 1), κ_l = library excess variance (MAD of the standardised residuals). Per bin a Huber
random-effects (DerSimonian–Laird) mean m_b with s.e. se_b; then empirical-Bayes shrinkage with an adaptive
scale-mixture prior m_b ~ Σ_k w_k N(0, s_k²), s_k ∈ {0, .005, …, .64}, weights by EM (null pseudo-count):
log b_b = E[m_b | data], clipped to ±1, centred over autosomes. X/Y residuals are relative to the
sex-appropriate expectation; Y uses males only; bins seen in < min_libs libraries keep b = 1.
ω_r² = robust between-library variance of the corrected region log-ratio beyond its sampling variance
f_l/(E_lr+½) + σ_l² (+ max(0, m_r² − se_r²) for the uncorrected remainder). Baseline files: format 2.
QC: `region_outlier:<chrom:start-end>` when a region's standardised residual under the call (region
variance f/μ_r + σ̂_c² + ω_r², intercept removed) exceeds 4 in size (at most 3 flags).
Learned on the same bin set as the call (centromere bins left out by default, §3); the file records it
(`model_bins`, `centromeres` in meta) and a mismatch is an error.

### 7b. Region dispersion σ_c (amendment, spec_review P1-4)
Regions r = bundle segments (constant dosage under every karyotype). The region totals get a random
log-effect u_r ~ N(0, v_r), v_r = σ_c² + ω_r², independent of region size, on top of the bin DM
(whose own region-level variance is 1/(τ' p_r), τ' the DM concentration seen at region level):
  L_k(σ) = L_k^within × E_u[ DM(n_r | τ π_r(u)) ],  π_r(u) ∝ p̄_r e^{u_r}.
- Within-region split (identical for all karyotypes, so karyotypes are compared on region totals only):
  log L^within = logsumexp_{ref∈{XX,XY}} [DM_bins(ref) − DM_regions(ref)] − log 2.
  (Using each karyotype's own split let wrong large-region hypotheses absorb bin-level GC residuals by
  re-weighting D_s once σ_c is large.)
- Region integral (review fix, 2026-12): Laplace approximation in u of the exact region DM,
  Δ(σ) = log E_u[DM(n_r | τ π(u))] − log DM(n_r | τ p̄) ≈ ψ(û) − ½ log det(I + V P(û)),
  ψ(u) = log L(u) − log L(0) − ½ Σ u_r²/v_r, P the precision of the DM likelihood in u (diagonal + rank 2
  through the softmax, with digamma/trigamma of τp_r; Woodbury: O(R) per grid point). Start: per-region
  quasi-Poisson mode (4 scalar Newton steps), then one joint Newton step; grid points whose last step is
  > 0.02 (or whose precision is not positive definite) are refined with damped / backtracking steps if they
  are within the pruning margin of the best point of their karyotype. Δ(0) = 0 exactly (σ_c = ω = 0 is the
  original model). Checked against adaptive Gauss–Hermite quadrature: |error| ≤ 0.005 nats in log BF between
  hypotheses incl. small τ and ×1.5/×0.5 (tests/test_dispersion.py), ≤ 0.03 nats on real samples against
  importance sampling. The earlier Gaussian approximation on root deviances (anchored at each hypothesis)
  was off by 5–20 nats in log BF in the same tests and by up to ~300 nats on real samples (Review 1, F1);
  its saturated-model terms were also not a bound for finite τ (the region DM maximum over shares is not at
  p = n/N; gap up to ~30 nats at τ = 100; F3).
- Pruning: log L(u) ≤ log L_max (region_loglik_max, KKT by bisection), so a point's region-model log
  likelihood is ≤ split + log L_max; points whose bound + log prior weight is > 40 nats below the best
  evaluated point of their karyotype (and of every conditioning set of a nuisance summary) are skipped.
  Exact in tests and on three real samples (identical posteriors with everything evaluated).
- Cost: ~20–27 s per hs37d5 sample on one thread (was ~5–6 s with the Gaussian approximation).
- σ_c grid {0, .005, .01, .02, .035, .05, .075, .1, .15, .2, .3}, prior 0.3 on 0 and 0.07 on each other value,
  marginalised with the other nuisance parameters. Reported: posterior mean σ_c, P(σ_c = 0); QC flag
  `chromosome_scale_noise` when P(σ_c ≥ 0.035) > 0.95.
- Switched off automatically when the bundle has < 20 autosomal segments (σ_c not identifiable).

### 7c. Aberrant-bin/region screen (amendment, 2026-12; robust/SPEC.md, `marthelib/screen.py`)
Problem: a few aberrant regions (reads realigned from another build: T2T acrocentric p arms at ratio
0.001-0.02, hg38 centromere models at 0.4-0.6; collapsed duplications; library artefacts) inflated σ_c (or
dragged τ down) until a trisomy present in every bin of its chromosome was called unaffected. Decision
(judge, robust/SPEC.md): a per-sample, hypothesis-independent screen removes from the data of *every*
karyotype the autosomal units that no karyotype can explain; the model (stratified DM, σ_c Laplace,
baseline, grids) then runs unchanged on the kept bins B'. Heavy-tailed region priors and per-bin
spike-and-slab were rejected: any model in which the null may explain a unit as an "artefact" at a fixed
prior cost caps the BF of every event confined to that unit (≈ 6-8 log10 per region, ≈ 4.7 per bin; TB1
Down_1 72.4 → 8.5 log10), which lost 1q21.1 deletions and DiGeorge.

Notation: μ_b = N p_ref(b), p_ref = expected shares of the XX row at ε = ε_Y = 0 (stratum composition
included; X/Y never screened; XX and XY coincide on autosomes). Labels = `full_regions(bins.segment)`.
wmed = weighted lower median; χ²₁,med = 0.454936.
- **Stage A (bins within their segment).** Autosomal segments with ≥ SEG_MIN = 4 bins (all 1-3-bin syndrome
  segments are never bin-screened): ℓ_g = wmed_{b∈g}(log((n_b+½)/(μ_b+½)); w ∝ μ_b), m_b = μ_b e^{ℓ_g},
  y_b = log((n_b+½)/(m_b+½)), d_b = adev(n_b, m_b) with adev(n, m) = 2(√(n+3/8) − √(m+3/8))/√(m+3/8)
  (Anscombe on the log-ratio scale: ≈ log(n/m), Var ≈ φ/(m+3/8) in both tails). Scale over candidate
  bins with m_b > 20 (≥ 50 of them, else skipped): φ_A = max(1, median[(n_b−m_b)²/m_b]/χ²₁,med);
  σ_A² ≥ 0 solves median[d_b²/(φ_A/(m_b+3/8)+σ_A²)] = χ²₁,med (bisection on [0, 4]; 0 if already below).
  Flag |d_b| > Z·s_b and |y_b| > Δ_b, s_b² = φ_A/(m_b+3/8)+σ_A², Z = 5, Δ_b = 0.40 (×0.67-×1.49).
  Segment rule: if the flagged bins carry ≥ SEG_FRAC = ½ of the segment's μ, the weighted median has
  broken down and the segment has no reliable level: it is excluded whole (`segment_heterogeneous`, a
  region exclusion; hypothesis-independent because no karyotype changes dosage inside a segment);
  otherwise only its flagged bins are excluded (the median is still the clean level, also on a trisomic
  chromosome). Global cap: > 25 % of candidates flagged → none (`bin_screen_overflow`). Every karyotype
  and mixture scales a whole segment by one dosage, so the decision is karyotype-independent.
  (robust/fix, 2026-12-11: the first version used |y_b| > max(Z s_b, Δ_b) with s_b from the log
  ratio, whose lower tail is long at small m: clean bins were flagged at 2.6e-4 / 1.6e-4 per bin at
  m = 20 / 27 (now 3e-6 / 5e-6), which cost three TB3 calls 0.2-0.65 log10; and it capped a segment
  at 1/3 flagged bins and handed it to stage B, where e.g. 11/25 bins ×2.5 made a confident
  `arm_3p_gain` and 4/9 chr21 bins ×0.3 erased a Down call.)
- **Stage B (regions; on the bins kept by A, Ns recomputed).** n_r, μ_r region sums; x_r =
  log((n_r+½)/(μ_r+½)), w_r = μ_r/Σ_A μ. φ = max(1, median over autosomal bins with m'_b > 5 of
  (n_b−m'_b)²/m'_b / χ²₁,med), m'_b = μ_b n_r/μ_r. Every hypothesis h (the euploid fit, or condition k at
  mixture c) predicts a region count m_hr = μ_r e^{a_h + ℓ_hr}, and r *fits* h iff
  |adev(n_r, m_hr)| ≤ Z·sd_hr with sd_hr² = φ/(m_hr+3/8) + σ̂², or |x_r − a_h − ℓ_hr| ≤ Δ (Z = 5, Δ = 0.10):
  the noise is judged at the hypothesis's own level. Euploid fit a₀ = wmed(x; w), ℓ = 0; σ̂² solves
  median[adev(n_r, m_0r)²/(φ/(m_0r+3/8)+σ̂²)] = χ²₁,med. For condition k (unique autosomal dosage patterns)
  and c ∈ C = mixture grid ∪ {0}: ℓ_kcr = log(((1−c) d̄_kr + c d̄_ref,r)/d̄_ref,r), a_kc = wmed(x − ℓ_kc; w).
  With A_k = {r: d̄_kr ≠ d̄_ref,r}: c_k = argmin_c Σ_{A_k} w_r min(z²_kcr, 1), z_kcr = the smaller of the two
  normalised deviations; k accepted iff Σ_{A_k, fits} w ≥ ½ Σ_{A_k} w (coherence). r explained iff it fits
  the euploid fit or an accepted k at c_k; unexplained regions are excluded, unless more than 1/3 of the
  autosomal regions would be (`dosage_screen_overflow`, none excluded). Explainable band of an arm or
  chromosome with c ≤ 0.5 at depth: ≈ [0.45, 0.83] ∪ [0.905, 1.105] ∪ [1.13, 1.66]. Regions off the
  euploid fit that accepted conditions explain but no single accepted condition explains together are
  reported (`multiple_dosage_changes`): the set has no such combination, so one is an artefact that
  cannot be identified (two arms at ×0.5 wreck a co-occurring trisomy call: robust/review_repro E1).
  (robust/fix: the first version scaled every hypothesis's residual by the euploid count μ_r and used the
  log ratio; under a loss (count μ_r/2) the sd is √2 larger and the log ratio's lower tail is long, so a
  genuine deletion was excluded, and the condition made untestable, at 2.1e-3 (1 bin, 40 fragments per
  bin), 9.6e-4 (130), 3.6e-4 (2 × 660), not 5.7e-7. Now 3.2e-6, 7.7e-7, 3.8e-7 (exact Poisson
  enumeration, work/runs/robust_fix/tails_exact.txt; ≤ 4.5e-5 at 20 fragments per bin, which is
  P(n = 0)).)
- **Inference** on B': n_sb[:, B'], M[:, B'] (strata with zero M dropped, Ns recomputed:
  `fragments.subset_inputs`, the same code path as `model_inputs(keep=)`), D, partner_D, is_Y, regions =
  labels[B'], ω_r² of the kept regions (sorted-label order). Fewer than 20 autosomal regions left: σ_c off
  for this sample (`dispersion_off_after_screen`). Nothing excluded: bit-identical to `--no-screen`.
  region_z of excluded regions is NaN. `equivalent_to_call` and `testable` are computed on D[:, B']; a
  condition whose changed bins are all excluded is untestable for that sample and keeps its prior share
  among its equivalents. bins.tsv keeps every bin (`screen_excluded` 0/bin/region; expected counts of
  excluded bins = the kept-bin expectation extended to them, z NA).
- **Model behind the screen.** Each autosomal unit is clean (current model) or an artefact whose observed
  log ratio has a broad density with support only outside the explainable set E_U plus its margin (E_U =
  {0} for a bin relative to its segment; ∪_{k,c} {ℓ_kcr + a_kc} with coherence for a region). A unit far
  outside the margin has negligible clean likelihood under every hypothesis, so it contributes the same
  factor to every karyotype's marginal likelihood: dropping it is exact. A unit inside the margin has zero
  artefact density, so it is clean under every hypothesis: the null cannot explain chr21 at ×1.5 as an
  artefact (1.5 ∈ E_U, Down), and there is no evidence cap. The hard decision with Z = 5 approximates this.
  Its error is NOT small near the edges of E_U at depth: there Z sd ≪ Δ, the margin is Δ = 0.1 (≈ 30 sd at
  μ_r ~ 1e5), and E_U has gaps (×0.83-×0.905, ×1.105-×1.13: the c grid stops at 0.5). A region in a gap is
  dropped, one just inside the euploid band is kept and inflates σ_c: Down_1 with 3p ×1.07 / ×1.10 / ×1.12 /
  ×1.20 has log10 BF 40.0 / 31.5 / 71.0 (3p excluded) / 20.0 against 72.4 clean (robust/review_stats/
  cliff.py). The evidence is not monotone in the artefact size. Closing the gaps (treating everything
  between the bands as explainable) would make it monotone by keeping more artefacts, at a cost: the hg38
  pericentromeric regions at ×0.83-×0.89 and T2T 17:16.0-23.9M at ×0.88-0.90 (TB4) would be kept (Δ = 0.15,
  which keeps them, took Down from 39 to 25 log10). We keep the gaps: they are exactly the dosages the
  model's own karyotype set cannot produce. tests/test_screen.py checks the identity against the exact
  mixture-model Bayes factor by quadrature far from the edges (1e-6 relative; true by construction there)
  and the exclusion rates at the edges by exact Poisson enumeration.
- **Identifiability.** A genuine catalogued event is excluded only if its own region deviates by > 5 robust
  sd (and > Δ) from its predicted dosage or artefacts cover ≥ ½ of its changed mass (robust scales: 50 %
  breakdown; false exclusion ≈ 4e-7 to 3e-6 per unit for counts ≥ 40, by exact Poisson enumeration; the
  Gaussian 2Φ(−5) = 5.7e-7 holds only approximately at small counts). Gross artefacts (×0.02, ×0.3, ×2.5, ×5) are always
  removed. Artefacts that coincide with a catalogued (mosaic) condition (whole arm at ×0.7/×1.3, syndrome
  segment at ×0.5) are non-identifiable from counts in every design; they are kept and flagged by
  `mosaic_level_call` (call not unaffected, P(c>0 | call) > 0.5 and E[c_eff | call] ≥ 0.15; computed on the
  call's slice of the joint weights: `nuisance_means` `p_mixture_call`, `mixture_call`); two or more of them
  that need different conditions are flagged `multiple_dosage_changes`. Sub-segment artefacts are
  identifiable while they cover < ½ of their segment's mass; above that the segment is excluded whole.
  Without a baseline, reproducible biases of single small regions are non-identifiable from syndromes:
  hs37d5 1q21.1 (1:142.6-147M, one bin) reads ×1.17-×1.85 in 16 of the 17 real libraries without a
  baseline (Oase 0.85) and is called `1q21_1_duplication` in 6/17 without the screen and 9/17 with it (the screen removes the one
  aberrant bin that inflated the bin dispersion, τ 1e5 → 1e6); such calls carry
  `small_event_without_baseline` (call changes < 1 % of the autosomal μ, no baseline). With LOO
  baselines none is called.
- **Defaults** (`marthelib/screen.py`; CLI `--screen-z` (Z and Z_b), `--screen-delta`, `--bin-screen-delta`,
  `--no-bin-screen`, `--no-screen`): Z = 5 (≤ 5e-5 false exclusions per sample; 4/0.07 and 6/0.15 leave the
  calls of TB1, TB2, TB4 unchanged, TB2 exclusions 8/2/0); Δ = 0.10 (floor for deep samples where residual
  baseline/GC biases of 5-10 % dominate; 0.15 keeps hg38's pericentromeric 0.8-0.9 regions: σ_c 0.005 →
  0.02-0.03, Down log10 BF 39 → 25); H = ½; F = 1/3; SEG_MIN = 4; Z_b = 5, Δ_b = 0.40 (catches ×0.3/×0.02/
  ×2.5/×5 bins, leaves T2T satellite-adjacent 0.75-0.85 bins to τ); SEG_FRAC = ½ (the breakdown point of
  the segment median), BIN_MAX_FRAC = 25 % (the global scales are medians: 50 % breakdown);
  off with < 20 autosomal segments. The screen is not applied when learning a baseline (`baseline` must learn
  reproducible build artefacts; training libraries are curated euploids).
- **QC flags**: `region_excluded:R(x)` (≤ 8, largest expected mass first, then `region_excluded_more:n`),
  `bin_excluded:B(x)` (≤ 5, then `bin_excluded_more:n`), `segment_heterogeneous:R` (segment excluded whole),
  `multiple_dosage_changes:R1(x1)+R2(x2)...`, `small_event_without_baseline`, `bin_screen_overflow`,
  `dosage_screen_overflow`, `excluded_chromosome_scale:C(x)` (excluded regions hold ≥ ½ of an autosome's
  expected mass: a low-level mosaic beyond c ≤ 0.5 or a tetrasomy would look like this),
  `dispersion_off_after_screen`, `mosaic_level_call`. Summary columns `screen_excluded_bins`,
  `screen_excluded_regions`, `screen_excluded_frac`, `screen_sigma`, `screen_phi`, `N_excluded_screen`.
- **Unexplained copy-number change** (output only, 2026-12; `screen.excluded_segments`,
  `screen.unexplained_cnv`, `output.unexplained_cnv`, CLI `--cnv-flag-mb`). The screen also removes a
  genuine change that no karyotype fits: NA16595 (46,XX,del(5)(p15.2p14.2), interstitial 15.4 Mb; the
  catalogue's cri du chat karyotypes are terminal) lost 5:7.6-22.9M (4 bins, ×0.53-×0.67) to stage A and
  was called `unaffectedfemale` at posterior 1 with only `bin_excluded` flags. After the screen, the
  excluded units (stage-A bins with their ratio to the segment level; excluded regions, including
  heterogeneous segments, with their ratio to the euploid fit) are merged into stretches: maximal runs
  of consecutive autosomal model bins of one chromosome, all excluded, all on the same side of 1
  (non-excluded bins with μ_b = 0 are bridged; units with a non-finite ratio break the run). Model bins
  are adjacent across the bins left out by design (acen bands, acrocentric p arms, masks), which never
  break a run. Ratio = Σ μ_b x_b / Σ μ_b, as for `excluded_chromosome_scale`. Span = the bins' summed
  *mappable* bases: bins are equal-mappable (2.9-3.2 Mb, 84 % of their length in the shipped
  bundles), and those next to heterochromatin are long without carrying more data (hg38
  16:38.4-50.1M, 11.7 Mb long, 3.0 Mb mappable). Flagged (`unexplained_cnv:C:s-e(x)`, ≤ 3, largest first,
  appended after every other flag; summary column `unexplained_cnv_mb` = summed mappable Mb of all
  flagged stretches, last column; stderr warning) iff span ≥ 8 Mb (CNV_FLAG_MB: 3 or more bins, ≈ 10 Mb
  of euchromatin) and x ≤ 0.75 or ≥ 1.25 (CNV_FLAG_LOSS/GAIN: at least a single-copy change in half the
  cells, c = 0.5 the largest mixture of the grid). The excluded units already deviate by > Z sd, so
  the band only separates copy-number-scale changes from residual reference/GC biases (5-17 %).
  Survey (work/dev/cnvflag/survey_cnv.py: the screen re-run without inference on the saved counts of
  the 112 existing CLI calls of xbuild_all, brewery_calls and the present-day genomes, every screen
  exclusion and flag reproduced): only NA16595 fires. The nearest non-firing stretches are 19p at
  ×0.90 (HGDP00545 hg38/T2T, 16 Mb mappable), 7q11.2 at ×1.15 (cth842 hs37d5, 8.5 Mb) and hg38
  16q11.2 at ×1.7-×3.2 (3 libraries, 2 bins, 5.9 Mb). A 10 Mb *length* threshold with the same band would flag
  16q11.2 in 5 calls (1-2 bins, 11.5-19.5 Mb long); 5 Mb mappable flags it in 3; 10 Mb length with a
  ratio floor of only ×0.905/×1.105 (|log x| > Δ, the region floor) flags 7 calls (also 19p, 7q11.2); the band
  ×0.8/×1.2 gives the same result as ×0.75/×1.25. Nothing else changes: calls, posteriors and every other
  column and flag are identical.
- Cost: 0.02 s CPU per sample, 0.06-0.13 s when bins or regions are excluded (the column subset
  of the (strata × bins) arrays); calls ≈ 20-40 s either way on the shared server. Not covered: X/Y (needs sex-aware
  references), explainable whole-arm artefacts (still inflate σ_c; such calls carry
  `mosaic_level_call`).
- Validation (work/runs/robust/: run_validation.py, score.py -> tables.txt): TB1 sims 21/21 and
  marthe.tsv byte-identical to the model without the screen; TB2 17 real libraries: calls identical,
  posteriors within 0.022; TB3 injections 277/330 (was 270; 7 calls wrong -> right, none right -> wrong);
  TB4 hg38 --keep-centromeres 7/7 (was 4/7), old T2T bundle 7/7 (was 2/7), T2T track-A 7/7 unchanged;
  TB5 trisomies with 1-4 artefact regions 96/96, 54/54, 60/60 (was 14/96, 14/54, 18/60);
  TB6 sub-segment artefacts 24/24 (was 15/24).
- Revision robust/fix (2026-12-11; work/runs/robust_fix/: run_fix.py, score.py -> tables.txt, after
  a statistical and an adversarial review): Anscombe residuals at each hypothesis's own level (both
  stages), heterogeneous segments excluded whole at ≥ ½ flagged mass (was: left to stage B at > 1/3),
  global bin cap 25 % (was 10 %), `multiple_dosage_changes`, `small_event_without_baseline`, region-aware
  χ², finite CLI thresholds. TB1 21/21 byte-identical again; TB2 calls identical (Oase 0.5495 vs 0.580
  reference: one more pericentromeric bin, 16:76-79.4M at ×1.54, excluded; cth842 also excludes
  7:72.2-77.5M at ×1.18, 5.1 sd); TB3 277/330, no call changed against the first version, and only two
  correct calls lose > 0.1 log10 against the no-screen reference (−0.18, −0.23: the genuine 1p11 bin;
  the three false bin exclusions at 3e4-1e5 fragments are gone); `chi2_outlier` newly raised against
  the reference on 1 of 330 TB3 samples (36 with the first version); TB4, TB5 (all three sets), TB5b, TB6
  identical to the first version. Adversarial sets (robust/review_repro): scattered bin artefacts E3b
  16/16 (was 11/16; 12-16 % of the bins no longer overflow), blocks on the tested chromosome E4 26/28
  (was 17/28), partial-segment artefacts that made confident arm calls (11/25 bins ×2.5 etc.) now
  unaffected (6/6); other sets unchanged. Remaining: E1 dosage-exact artefacts (flagged, not fixed),
  overflow beyond a third of the regions (E3), mosaic gaps (E10), no-baseline 1q21.1 (flagged).

## 8. Tests that must pass (pytest, synthetic, fast)
All rows of the spec's "Required properties and tests" table, plus: build detection for hs37d5/hg19 chr-prefixed/
hg38/T2T-GenBank names; config parser round-trip incl. cytoband expressions; GenMap reader parity across
freq8/bedgraph/wig/npz on a tiny FASTA; M-table brute-force check on a tiny random genome; subset-level
invariance (posterior from level j on a deep synthetic sample ≈ level 0); prior-only output when N=0.

## 9. Benchmark (separate harness under code/bench/, after the tool works)
- `marthe.py dump` writes per-fragment arrays (bin, stratum, canonical chrom, MAPQ, length, passes-mask flag,
  read-name hash) for a capped random subset (≤ 20M) of a source BAM. Replicates at N ∈ {500, 1k, 2k, 5k, 10k,
  20k, 50k, 1e5, 1e6} fragments are drawn in memory; ChASM counts are taken from the same draw with ChASM's own
  filters (MAPQ≥25, len≥35, no mask).
- Truth sets: simKaryo sims (7 karyotypes; hs37d5); sims with imposed GC bias (thin by w(GC), unimodal, 5-fold
  and other shapes, different per replicate); **empirical thinning**: real euploid libraries with real GC bias
  turned into aneuploids by thinning (e.g. T21 = keep chr21 fully, other chromosomes at 2/3; XXY from male =
  keep X fully, autosomes+Y at 1/2; X0 from female = X at 1/2; XXX from female = non-X at 2/3; XYY from male =
  autosomes+X at 1/2). Real positive control 22994 (XXY, 0.04x).
- ChASM run per cohort (≥30 samples, mixed karyotypes, realistic prevalences inflated for power), plus with the
  ChASM_empirical.tsv panel from a different protocol.
- Metrics per N: accuracy of MAP call, fraction of calls with posterior ≥0.9 and their accuracy, euploid FPR,
  calibration curve; plots.
- hg38/T2T: realign simulated reads with bwa aln to hg38-noalt and T2T v2; check calls agree with hs37d5.
