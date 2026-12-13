# Critical review of `karyotype_model_spec.tex` (marthe model)

Reviewer: spec-review agent, 2026-12-07.
Scripts and raw outputs are in `/net/well/pool/projects2/gabriel/marthe/work/specreview/`:

| file | what it does |
|---|---|
| `regions.py` | parses `karyokan/config/homosapiens_hg19.cfg`, builds the breakpoint partition, dosage matrix and priors (autosomal conditions split M/F, unaffected = 0.5 - sum) ; region sizes from N-free 1 Mb windows (as the spec) or from snpable99 35-mer unique bp (`hs37d5/mappability/snpable99`) |
| `floors.py` → `floors.out` | floor table, ideal multinomial, eps = 0.002 fixed, c = 0 |
| `floors_nuis.py` → `floors_nuis.out` | same, but eps and (c, k') integrated over the spec grids/priors |
| `gc_trunc.py` → `gc_trunc.out`; `gc_trunc_fine.py` → `gc_trunc_fine.out` | exact-expectation test of the GC/length cancellation on real hs37d5 sequence (chr 1,4,13,17,18,19,21,22,X), with truncated single-end reads |
| `misc_checks.py` → `misc_checks.out` | cancellation on synthetic strata, information cost of stratifying, DM saturation, systematic-offset false positives, dedup saturation |
| `fp_checks.py` → `fp_checks.out` | false positives from systematic (non-random) errors on Y and on small subtelomeric segments, with tau/eps marginalised |

Overall verdict: the core idea (condition on a GC x length stratum so that the
unknown bias cancels, no fitted GC curve, fragment counted once, DM on region
totals) is sound and the algebra is correct. The weak points are (1) how the
stratum is defined in practice (bin width, truncated single-end reads), (2) a
single tau that forces a specific size-scaling of the residual noise and makes
Y/XYY and small segments either uncallable or mis-calibrated, (3) the stray-read
model tied to genome-wide eps proportional to M, (4) contamination that is
assumed to share the endogenous GC/length bias, and (5) an optimistic floor
table (it uses N-free windows, not unique mappable sequence, for Y).

---------------------------------------------------------------------------

## 1. Does conditioning on the stratum cancel w(g, l)?

**Algebra: yes.** If P(fragment at p) ∝ d(r(p)) w(s(p)) 1[mappable], then
P(r | s) = d(r) w(s) M_{r,s} / Σ_r' d(r') w(s) M_{r',s}, and w(s) cancels exactly.
Because w is a free parameter per stratum, the conditional likelihood is also the
profile likelihood; the stratum totals N_s carry *no* information about k (the
spec says "almost no"; it is exactly none under the stated model).

Synthetic check (`misc_checks.out` §1): strata built from per-chromosome GC
means, truth XX, N = 5e4, LLR(T21 vs XX):

| bias | stratified mean (sd) | no-GC model mean (sd) |
|---|---|---|
| flat | −57.7 (9.8) | −57.7 (9.8) |
| unimodal 5x | −57.6 (10.8) | −55.4 (10.8) |
| AT-rich | −59.9 (10.7) | −49.6 (10.7) |

The stratified LLR is unaffected by w; the uncorrected one drifts and the drift
grows linearly with N.

**Information cost of stratifying is negligible** (§1b): expected per-fragment
KL, stratified vs collapsed, ratio 1.0001 (XX vs T21, XY vs XYY) and 1.001
(XY vs XXY). Consequence: the "open choice" of bin width is *not* a
bias–variance trade-off as the spec suggests. Finer strata cost essentially
nothing because nothing is estimated per stratum; only strata with M = 0 must
be dropped. Use the finest strata the table can afford.

**But the cancellation is only as good as the claim "w is a function of the
observed stratum".** Real-sequence test (`gc_trunc*.out`): every position of
9 chromosomes (sampled every 97 bp, windows with N removed), aDNA-like lognormal
length distribution (median 55 bp, 30–300 bp), sampling weight w(GC of the
**true** fragment), expectations computed exactly (no sampling noise). The table
gives observed/expected − 1 after conditioning, dosage 1 everywhere.

| scenario | worst residual after conditioning | residual without any GC model |
|---|---|---|
| full fragment known, spec bins (2 %, tails pooled), unimodal or AT-rich bias | ≤ 0.12 % | up to ±20 % |
| full fragment known, spec bins, steep bias (exp(−8·GC)) | chr19 +1.0 %, chr22 +0.8 % | up to ±31 % |
| full fragment known, **0.5 % bins, no pooling**, any bias | 0.00 % | — |
| single-end, 50 cycles (≈55 % of fragments truncated), GC over read span (the spec's rule), AT-rich | chr19 −2.1 %, chr22 −1.9 %, chr17 −1.3 %, chr4 +0.7 % | — |
| same, steep bias | chr19 −3.7 %, chr22 −3.4 %, chr17 −2.2 %, chr4 +1.5 % | — |
| same, 75 cycles | ≤ 0.5 % | — |
| 50 cycles, strata = read-span GC × GC of a 250 bp window anchored at the read 5′ end (0.5 % bins) | ≤ 0.13 % for all three biases | — |
| 50 cycles, GC over a fixed 100 / 150 bp window instead of the read span | 0.1–1.7 % (better than the read span, worse than read × context) | — |

Conclusions:
* With the full fragment known, conditioning is exact once the GC bins are fine;
  the ~1 % residual with spec bins comes from 2 % bins plus the pooled
  <20 % and >70 % tails, which matter on GC-rich chromosomes (19, 22, 17) and in
  GC-rich subtelomeric segments (4p16.3, 17p13.3, 22q13).
* For truncated single-end reads, GC over the read span is a noisy proxy of
  fragment GC, and the error correlates with regional (isochore) GC, so it does
  not cancel. It biases exactly the GC-extreme chromosomes and segments.
  Adding a context-GC dimension fixes it in this test.

## 2. Single-end reads: how to define GC and length (recommended rule)

Classify every kept read into one of three types and record the type in the stratum:
1. **Merged pairs, and SE reads with adapter found/trimmed** (read length < cycles):
   the fragment is known. Stratum = (exact length L, exact GC count over [start, start+L)).
2. **Unmerged but properly paired**: the fragment span is known from the pair
   (TLEN). Use the insert span for GC and length; type 1 again. (The spec
   does not mention this case.)
3. **SE reads that reach the last cycle** (fragment ≥ read length, true end unknown):
   length class = "truncated at R" (one class per read length R present in the BAM);
   GC = joint (GC over the read span, GC over a fixed W = 250 bp window that starts at
   the read's **5′ end and extends in the read direction**). M for this class is built
   with exactly the same function of (position, strand), weight one per position.

Strand rule: anchor everything on the read's 5′ end (reverse-strand reads extend
leftwards). The "leftmost coordinate" rule is fine for type 1/2 because the span
is known, but for type 3 the leftmost coordinate of a reverse read is not the
fragment start. Use one rule (5′ anchor) for data and for M.

How to tell type 3 from type 1 without adapter info: read length == max read
length in the read group and no trimming tag. If the BAM gives no way to know,
treat reads at the modal maximum length as truncated.

## 3. Bin widths and length classes

* Replace the 2 % GC bins with pooled tails by the **exact GC count** for each
  exact length L (30..~120 bp), or 0.5–1 % bins for longer fragments. Do not pool
  tails. Drop strata with Σ_r M_{r,s} = 0 (and fragments in them) as the spec says.
* Replace the five length classes by **exact length** for L < ~70 bp (mappability and
  GC granularity 1/L change fastest there), then 5–10 bp classes. This also removes
  the need for the h(L)-weighted mixing of per-length M inside a class, which is
  exact only if w is constant within the class.
* The M table becomes R x (Σ_L (L+1)) ≈ 50 x 10^4 numbers per build/length set: small.

## 4. Coherence of the DM on region totals with the stratified multinomial

The collapse is coherent, and there is a clean way to say why. Write
n_{r,s} ~ Poisson(λ_s d(r) M_{r,s} u_r) with a free λ_s (= w) and a region
random effect u_r shared across strata. Then the likelihood factorises into
(a) the region totals n_r, with mean N p̄(r), p̄(r) = (1/N) Σ_s N_s π̃(r|s) after
plugging in λ̂_s; and (b) the split of each region's total across strata,
multinomial with probabilities ∝ λ_s M_{r,s}, in which d(r) cancels, so (b)
carries no karyotype information. With u_r ~ Gamma(τ p̄(r), ·) and conditioning
on N, (a) is exactly the spec's DM. So the spec's p̄ and Eq. (dm) are the right
object. Two consequences follow:

* The DM is a gamma–Poisson with shape τ·p̄(r). The relative variance of region r
  is then 1/(τ p̄(r)), so **residual noise is assumed to scale like 1/size**
  (independent bins). That is an assumption to test, not a given (§5).
  Equivalently, by the Dirichlet aggregation property, a DM on 1 Mb bins with
  concentration τ sums exactly to the DM on regions with the same τ.
* In DM, p̄ depends on k, so the dispersion of a region depends on the hypothesis
  (chr21 under T21 has 1.5x larger τ p̄, hence smaller relative variance). It is
  harmless but worth knowing when reading Bayes factors.

The Var(n_r) formula and the τ → ∞ limit in the spec are correct. "Collapsing
is slightly conservative" is correct for the variance. The test "the stratified
LLR is equal or slightly larger" holds **in expectation** (joint convexity of KL)
but not replicate by replicate. Restate the test as a mean over replicates.
The same applies to the "straight line through the origin" test: it holds for
the mean LLR over downsampling replicates (slope = KL), not for each downsample.

## 5. τ, large regions vs small segments, and whether bins are needed

Relative SD of a region share at N ≫ τ under the DM, sqrt((1−p)/(pτ))
(snpable99 sizes, `misc_checks.out` §2):

| region | share p | τ = 1e4 | τ = 1e5 | τ = 1e6 |
|---|---|---|---|---|
| chr21 | 1.2e-2 | 8.9 % | 2.8 % | 0.9 % |
| chrY in XY | 1.0e-3 | 31 % | 9.8 % | 3.1 % |
| Williams (1.5 Mb unique) | 8e-4 | 35 % | 11 % | 3.5 % |
| WHS 4p16.3 (2.6 Mb) | 1.4e-3 | 26 % | 8.3 % | 2.6 % |
| DiGeorge (3.8 Mb) | 2.1e-3 | 22 % | 6.9 % | 2.2 % |
| 1q21.1 (0.6 Mb) | 3e-4 | 55 % | 18 % | 5.5 % |

Evidence ceiling at N = 1e8 with τ known (§2): at τ = 1e4 the mean log BF is
3.1 for XYY vs XY and 12.2 for T21 vs XX (minimum 0.3), so **at τ = 1e4, XYY is
uncallable at any depth and T21 is sometimes uncallable**. At τ = 1e5 the
values are 30 and 114.

Problems:
1. **One τ ties the noise of Y and of small segments to the scatter of the large
   autosomes** via 1/(τp). If the real residual is dominated by
   chromosome-scale, size-independent effects (residual GC, mappability-table
   error, damage-dependent mapping), the autosomes give a small τ. The DM then
   inflates the uncertainty of Y and small segments by sqrt(p_chr/p_small). Y
   in particular is then far too uncertain, and XYY becomes uncallable at
   high coverage. If instead the residual is dominated by local events (CNVs,
   collapsed segmental duplications), small segments are *under*-dispersed.
2. With ~22 informative autosomal shares, τ is poorly determined. It is also
   driven by the GC-extreme chromosomes (19, 22, 17), which are exactly the ones
   that carry residual bias.

Recommendation: **use sub-chromosomal bins (1–5 Mb, ~600–3000) to estimate
the noise structure**, and keep the likelihood on condition regions:
* Model the relative variance of region r as v_r = σ_c² + 1/(τ_b p̄_r)
  (a size-independent chromosome-scale component plus a binomial-like component).
  Implement it as a region-specific DM/NB shape τ_r = 1/v_r. Use a negative
  binomial per region, which is the Poisson–gamma form from §4 with shape τ_r, or a
  DM whose α_r = τ_r p̄_r is not proportional to p̄_r. ChASM does the latter: it
  fits per-chromosome α from a panel.
* Estimate τ_b from the bin scatter within autosomes and σ_c from the
  chromosome scatter, both on euploid training libraries. That gives the prior;
  per sample, integrate a small grid around it.
* Diagnostic: if the τ fitted on bins is much larger than the τ fitted on
  chromosome totals, the noise is spatially correlated and a single-τ DM is
  anticonservative for whole chromosomes and over-conservative for small segments.
* Bins also give robustness: flag bins whose depth departs strongly from
  expectation (CNV, collapsed duplication). They also give QC plots and a
  ChASM-like "unusual sample" χ² (ChASM sums Z² over 19 autosomes and flags
  samples with more than 2 chromosomes at |Z| > 2). Marthe should output the same.

Systematic-offset robustness under the spec's DM with τ and ε marginalised
(`misc_checks.out` §2b, `fp_checks.out`; true τ = 3e5):
* chr21 systematically +6 %, −6 % or +10 % in a euploid female gives no false T21
  at any N (log BF −6 to −46).
* A male with Y × 1.3 shows no false XYY. With Y × 1.5, the median P(XYY) is small,
  but single replicates reach P = 1.0 at N ≥ 1e5. With Y × 0.7, no false Turner.
* A female with WHS segment × 0.85 gives no false call. With × 0.75, one replicate
  reaches P = 0.83 at N = 1e6. 17p13.3 × 0.8 and 22q13 × 0.85 give nothing.
So τ-marginalisation protects well against offsets up to about half the dosage
step. The concern is the opposite one: too little power for Y and small segments
when τ is small.

## 6. Identifiability

* **Mosaicism ≡ contamination by a euploid of the same sex.** (1−c)d_k + c d_k' is
  the dosage of a mosaic k/k'. 45,X/46,XX at fraction c is exactly "Turner + female
  contaminant c", and T21 mosaic is "T21 + contaminant". This matters because
  roughly half of Turner presentations are mosaic. Report the mixture fraction as
  "mixture (contamination or mosaicism)" and never as contamination. An external
  contamination estimate (mtDNA such as schmutzi or contamMix, X-heterozygosity in
  males such as ANGSD) is the only way to separate them, and fixing c to it (as the
  spec allows) then turns the residual mixture into a mosaic estimate. A grid
  capped at c = 0.5 means mosaics below 50 % aneuploid cells cannot be represented.
* **Turner + male contaminant** gives X = 0.5, Y = c/2. It is separated from
  XX + male contaminant by the X dosage (1 − c/2) and from XY by the Y deficit.
  It is confounded with **XY with a Y deficit** (loss of Y, or a Y mappability
  table that over-states M_Y): both have X = 0.5 and a Y share below the male
  expectation, and only the size of the Y deficit tells them apart. The model
  needs a learned per-build Y correction (§8, P2-10). In
  `fp_checks`, a male with Y × 0.7 never became Turner; at Y × 0.5 it will.
* **XYY vs XY** depends only on Y. Unique 35-mer Y on hs37d5 is 3.7 Mb (snpable99),
  not the 16 Mb of N-free windows used in the spec. XYY therefore has the highest
  floor (≈50k fragments even ideally, §7). Its Bayes factor is bounded by the
  Y overdispersion (§5). It is also sensitive to Y stray reads and Y-specific
  mapping efficiency. ChASM's weakest class is also XYY (85 % overall, 1.4 %
  misclassification above 60k reads).
* **XXY vs XX/XY mixtures**: integrating (c, k') doubles the XXY floor
  (7k → 15k, `floors_nuis.out`), because XY + female contamination and
  XX + male contamination absorb part of the XXY signal. This is the honest cost.
  Keep it.
* **Small deletions vs overdispersion**: see §5 and §7. Even ideally they need
  1e5–2e5 fragments. Some config segments are essentially untestable on hg19:
  1q21.1 has 0.6 Mb unique sequence (segmental duplications). Cat_eye_shortarm
  (22:1–15.06 Mb) has **0 bp** mappable, so the hypothesis has the same
  likelihood as euploid and its posterior equals its prior ratio forever. 15p and
  18:78.07 Mb–end are also 0 bp. The tool must compute, per condition and per
  sample, the maximum attainable log BF given N and the τ prior. It should mark
  conditions below a threshold as "not testable at this depth" instead of
  reporting a prior-dominated posterior. (Biologically, Cat-eye is an inv dup
  22pter–q11 marker. A p-arm-only duplication is not detectable by short-read
  counts on any build.)
* **Config coordinates are hg19.** hg38 and T2T need lifted configs. T2T also
  adds sequence to 22p, 15p and Y, so M and testability differ by build. Detect
  the build from the @SQ lengths and names (1 / chr1 / CP068277.2) and refuse
  unknown references, because the M table must come from the *exact* reference.
  That includes decoys (hs37d5 hs37d5 contig) and ALT contigs: uniqueness depends
  on them, and with ALT-unaware bwa-mem on hg38 the ALT-overlapping primary
  regions get MAPQ 0.

## 7. Fragment-number floor table

Recomputed with the config priors, ε = 0.002, posterior > 0.9 in ≥ 90 % of
400 replicates (`floors.out`, `floors_nuis.out`):

| karyotype | spec | N-free windows (spec assumptions) | snpable99 unique 35-mers | snpable99 + ε, c, k′ integrated |
|---|---|---|---|---|
| XXY | ~2,000 | 3,000 (0.85 at 2k) | 7,000 | **15,000** |
| X0 | ~5,000 | 5,000 | 10,000 | 10,000 |
| XXX | ~5,000 | 5,000 | 5,000 | 5,000 |
| T13 | ~10,000 | 7,000 | 7,000 | 7,000 |
| T18 | ~10,000 | 10,000 | 7,000 | 7,000 |
| T21 | ~20,000 | 15,000 | 15,000 | 15,000 |
| XYY | ~20,000 | 15,000 | **50,000** | **50,000** |
| XXYY | — | 15,000 | 50,000 | 50,000 |
| DiGeorge / Angelman-PW | — | 50,000 | 50–100k | — |
| Williams, WHS, Smith-Magenis | — | 1e5–2e5 | 1e5–2e5 | — |
| 1q21.1 dup | — | never (0 Mb) | > 5e5 | — |

* Under its own assumptions the spec's table is roughly right. It is slightly
  optimistic for XXY: at 2,000 fragments only 85 % of replicates reach 0.9.
* With realistic Y unique sequence (3.7 Mb, not 16 Mb) and the nuisance
  integration the spec itself prescribes, **XYY needs ~50k and XXY ~15k**. The
  claimed 3–30x advantage over ChASM's 60k therefore shrinks to ~1.2x for XYY
  and ~4x for XXY. These are still ideal floors (no overdispersion). Mappability
  at L = 50–100 is larger than at 35, so Y would gain somewhat for longer
  libraries. Rebuild the table from the actual genmap M per build and per
  length distribution.
* The metrics differ. ChASM's 60k is "≥ 95 % accuracy of the most probable class"
  on simulations; the spec's floor is "posterior > 0.9 in 90 % of replicates".
  Compare on the same metric in the benchmark.
* The step-like Turner column (0 → 1 between 3k and 5k) is real. It is driven
  by n_Y = 0 versus the male expectation, and it depends almost entirely on the
  Y unique size and on the stray-to-Y model.

## 8. Mismapping model: uniform-in-M ε or a learned profile?

Within a region only the total stray rate into the region matters, not its
internal profile. So the question is whether the **stray rate into Y (and
into small segments) is ε · M_r/ΣM with a single genome-wide ε**. It is not:
* Stray-to-Y reads in females come from X-degenerate homologies, from residual
  XTR, and from microbial and environmental reads. Their rate depends strongly on
  fragment length (30–35 bp is much worse) and on library (microbial load).
  A genome-wide ε has no reason to match the Y-specific rate.
* Under the spec, a female's Y share is at most 2ε relative to the male
  expectation, which is ≤ 2 % for ε ≤ 1e-2. A female library whose Y stray rate
  exceeds that is forced into "XX + male contaminant". That costs fit on X and
  pushes mass into odd combinations. ChASM has a dedicated Y parameter (ε+) for
  exactly this reason.

Recommendation:
* Precompute, per build × aligner × length, a **stray profile Q_{r,s}**: simulate
  XX fragments with aDNA-like damage and lengths (gargammel is installed in
  /home/ctools), map with the same aligner and filters, and record where
  fragments from outside each region land. Use π̃ = (1−ε)π + ε Q_{·,s}. Q depends
  on length, so this automatically gives ε a length dependence.
* Add a separate **ε_Y** for exogenous/microbial reads landing on Y, on a wider
  grid (up to ~10 % of the male Y expectation). Learn its prior from the
  empirical female libraries available (e.g. the KU and willerslev sets under
  /home/projects/gabriel/marthe). Also check it on extraction and library blanks
  if any exist.
* Keep ε on the autosomes for completeness. It is nearly unidentifiable there and
  matters little.
* Restrict Y to X-degenerate unique sequence with genmap -E ≥ 1 (see §10). That
  shrinks stray-prone sequence more than signal.

## 9. PAR / XTR

* Masking PAR1/PAR2 and the XTR in counts *and* M is correct. Write the masks
  per build. hs37d5 and the GRCh38 analysis set N-mask chrY PARs, but UCSC hg38
  and T2T-CHM13v2 do not, so PAR reads there get MAPQ 0 and must also be removed
  from M.
* Also mask (or rely on genmap with E ≥ 1 to remove) the high-identity X–Y blocks
  beyond the XTR: the ampliconic/palindromic Y and P1–P8. Damaged 30–40 bp reads
  differing by one mismatch can still "map uniquely" to the wrong copy when the
  copies differ only at a few positions.
* Optional, low priority: a PAR region with dosage (#X + #Y)/2 adds a little
  information (e.g. Turner + male contamination gives PAR 0.5 + c/2, while XY
  gives 1). It is not worth the build-specific complexity now.

## 10. aDNA specifics

* **Mappability track.** genmap with -K L and an error count E that matches the
  aligner. bwa aln -n 0.04 tolerates about 2 mismatches at 30–60 bp, so E = 0
  over-states uniqueness for damaged short reads, while E = 2 at 30 bp removes a
  lot of sequence. Use E = 1 for 30–49 bp and E = 2 for ≥ 50 bp, and validate
  against the gargammel simulation (which also yields Q in §8).
* Compute per length L = 30..60 exactly. Above 60, use a few lengths and
  interpolate (for E = 0, unique at L implies unique at L′ > L).
* **Minimum length.** 30 bp is usable only with exact per-length M, MAPQ ≥ 25–30
  and the learned stray profile. Below ~35 bp the microbial-to-human mismapping
  rises steeply, so the learned Q matters most there.
* **GC from the reference** (not the read) is correct, since it avoids
  deamination moving reads between bins.
* **Contaminant has a different length/GC bias.** The spec assumes endogenous
  and contaminant fragments share w(s). Modern contaminant DNA is longer and has
  a different GC profile, so the contaminant fraction is stratum-specific: c_s ∝
  c · w_c(s)/w_e(s). With constant c, the model is misspecified in exactly the
  regime where contamination matters (long-fragment strata are contaminant-rich).
  The stratified framework handles this naturally. Let c depend on the length
  class (e.g. logistic in L with a shared prior), or offer a "damaged reads only"
  mode (PMD-filtered) for contaminated libraries. Conditioning on terminal C→T as
  a stratum is tempting but breaks cancellation (damage probability depends on
  local C/CpG content). If used, M must count positions with a C at the terminal
  base.
* **Duplicates.** Undetected PCR duplicates inflate the variance by the mean
  family size at *all* N. The DM (≈ multinomial at N ≪ τ) does not cover this,
  so ultra-low-coverage calls become overconfident. Require duplicate removal and
  warn if the duplicate flag is absent. Conversely, duplicate removal by 5′
  position + strand on SE reads saturates at higher coverage and compresses
  dosage ratios (`misc_checks.out` §3, 50 bp fragments): a 1.5/1 ratio becomes
  1.496 at 1x, 1.464 at 10x and 1.398 at 30x. Since evidence saturates at
  N ≫ τ anyway, **downsample high-coverage BAMs to ~5–10 M fragments before
  counting**. That also fixes runtime. Alternatively, dedup merged reads on both ends.
* **Reference bias and divergence** (archaic or divergent individuals) lower the
  mapping rate in more divergent regions. This is size-independent per
  chromosome, so it goes into σ_c of §5.
* **Preservation and chromatin effects** (nucleosome-scale fragmentation,
  possible regional preservation differences) are not functions of fragment GC.
  The context-GC dimension of §2 absorbs part of them. The rest goes to the
  overdispersion. This is worth checking on the empirical euploid libraries with
  the bin-level residuals.

## 11. Smaller corrections to the text

* "N_s carry almost no information": with w free they carry none, and the
  conditional likelihood equals the profile likelihood.
* Cost: |K| ≈ 47 hypotheses (with segments) × (5 ε × 13 c/k′) × |S| × |R| is
  ≈ 1e7–1e8 operations with fine strata, not "a few million". This is still
  under a second in numpy. τ does not enter the stratum loop.
* Test table: rewrite "straight line through the origin" and "stratified LLR
  equal or slightly larger" as statements about the replicate mean (§4).
* Prior construction: conditions whose region has zero (or tiny) mappable size
  must be removed or flagged per build (§6).
* Record, per sample, the observed fraction of truncated SE reads and of each
  read type. These explain most library-to-library differences in residual GC.

---------------------------------------------------------------------------

## Prioritised amendments

**P1 (correctness; implement before benchmarking)**
1. Stratum = exact (length, GC count) for known fragments. Use 0.5–1 % bins for
   long fragments and no pooled tails. Use the TLEN span for unmerged pairs.
2. Truncated SE reads get their own length class per read length, with joint
   (read-span GC × 250 bp 5′-anchored context GC) strata, computed identically
   for M. Anchor on the 5′ end and the strand for both data and M.
3. Build M from genmap at exact lengths with E matched to the aligner, on the
   exact reference (decoys and ALTs included). Detect the build from the BAM
   header and use per-build configs and masks (PAR/XTR).
4. Replace the single τ with a region-specific dispersion v_r = σ_c² + 1/(τ_b p̄_r),
   with priors learned on euploid libraries from sub-chromosomal bins (§5).
5. Separate ε_Y (wider grid) and replace the M-proportional stray component by a
   simulated, length-dependent stray profile Q_{r,s}.
6. Per-condition testability: compute the attainable log BF at the sample's N and
   flag untestable conditions (Cat_eye_shortarm, 1q21.1, and small deletions at
   low N).

**P2 (robustness / honesty of output)**
7. Rename c to "mixture (contamination or mosaic)" and accept an external
   contamination estimate. Let c vary with the length class, or offer a damaged-only mode.
8. Downsample to ≤ ~10 M fragments, require deduplicated input, and warn when
   duplicates are unmarked.
9. Add bin-level QC and a ChASM-like χ²/Z "unusual sample" statistic. Report
   observed/expected for X, Y and each segment with intervals from the
   dispersion model.
10. Ship an optional per-build baseline correction b_r (per region and bin),
    learned once from public euploid libraries, as the panel-free answer to
    ChASM's user-supplied panel. It absorbs systematic M-table error, which the
    DM otherwise treats as random.

**P3 (documentation / benchmark)**
11. Replace the floor table with the recomputed one (§7) built from actual genmap
    M, and state the nuisance-integrated values. Compare to ChASM on the *same*
    metric (accuracy of the MAP class and posterior > 0.9), including XYY.
12. Rewrite the replicate-level tests as expectation-level tests (§4). Add the
    tests above: truncated-SE residual < 0.2 % on chr19/22; a female library with
    a high Y stray rate stays female without invoking contamination; a mosaic
    45,X/46,XX is reported as Turner with mixture c.
