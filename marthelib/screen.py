"""Aberrant-bin and aberrant-region screen (design section 7c; robust/SPEC.md).

A per-sample, hypothesis-independent pre-pass that removes from the data of *every*
karyotype the autosomal bins and regions whose coverage no karyotype of the set can
produce.  The model (stratified DM, sigma_c, baseline, all grids) then runs unchanged on
the kept bins, so all karyotypes are still compared on identical data.

Stage A (bins).  Every karyotype has constant dosage on a segment, so a bin that deviates
from its own segment's robust level cannot be explained by any of them.  For autosomal
segments with >= SEG_MIN model bins:

    l_g  = wmed_{b in g} log((n_b + 1/2) / (mu_b + 1/2))    (weights mu_b)
    m_b  = mu_b e^{l_g},   y_b = log((n_b + 1/2) / (m_b + 1/2)),   d_b = adev(n_b, m_b)
    s_b^2 = phi_A / (m_b + 3/8) + sigma_A^2               (robust, 50 % breakdown)
    flag  |d_b| > Z s_b  and  |y_b| > DELTA_BIN

adev is the variance-stabilised (Anscombe) deviation on the log scale, so the Z-sd rule has
its nominal rate in both tails at small counts.  A segment whose flagged bins carry >= SEG_FRAC
(1/2) of its expected fragments has no reliable level (the median breaks down) and is
excluded whole (flag ``segment_heterogeneous``: no karyotype changes dosage inside a segment,
so this is hypothesis-independent); otherwise only its flagged bins are excluded.  More than
BIN_MAX_FRAC of the candidate bins flagged overall: nothing is excluded
(``bin_screen_overflow``).

Stage B (regions; on the bins kept by stage A).  Region totals x_r = log((n_r + 1/2) /
(mu_r + 1/2)) are compared with the dosage of every condition k at every mixture value c,
with a free intercept per (k, c) (weighted median).  A region fits a hypothesis when its
variance-stabilised deviation from that hypothesis's own predicted count is within Z sd
(sd^2 = phi / (m + 3/8) + sigma^2) or its log ratio within DELTA of the prediction.  A
condition explains a region only if it fits coherently: at its best c, at least HALF (by
expected counts) of the autosomal regions it changes fit.  A region explained neither by the
euploid fit nor by an accepted condition is excluded (at most MAX_REGION_FRAC of the
autosomal regions; otherwise none, ``dosage_screen_overflow``).  Regions off the euploid fit
that need two or more different accepted conditions (no single one explains them all) are
reported (``multiple_dosage_changes``): the karyotype set has no such combination, so at
least one of them is an artefact the screen cannot identify.

mu_b = N p_ref(b): the expected shares of the XX reference at eps = epsY = 0 (stratum
composition included; X and Y are never screened, and the XX and XY rows coincide on the
autosomes).  The screen is the hard-assignment limit of a mixture model whose artefact
component only has support on dosages no karyotype can produce (design 7c): a unit far from
every explainable dosage contributes the same factor to every karyotype's likelihood, which
dropping it computes exactly; a unit within its margin is never available as an artefact, so
the evidence of a genuine event is not capped.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import fragments

# defaults (design 7c, table of section 2 of robust/SPEC.md)
Z = 5.0                    # robust z threshold of both stages (--screen-z)
DELTA = 0.10               # region stage: absolute floor of the log-ratio tolerance (--screen-delta)
DELTA_BIN = 0.40           # bin stage: absolute floor, log 1.49 (--bin-screen-delta)
HALF = 0.5                 # coherence: fraction of a condition's changed mass that must fit
MAX_REGION_FRAC = 1.0 / 3  # region stage overflow: never exclude more of the autosomal regions
SEG_MIN = 4                # bin stage: segments with fewer model bins are not bin-screened
SEG_FRAC = 0.5             # bin stage: flagged share (expected fragments) of a segment at which
#                            it has no reliable level and is excluded whole (heterogeneous)
BIN_MAX_FRAC = 0.25        # bin stage overflow: more flagged candidate bins -> exclude none
BIN_MIN_EXPECTED = 20.0    # bin stage scale: bins with m_b above this
BIN_MIN_SCALE_BINS = 50    # ... at least this many of them, else stage A is skipped
MIN_REGIONS = 20           # fewer autosomal regions: no screen (as MIN_DISPERSION_REGIONS)
# unexplained copy-number change (output only; excluded_segments / unexplained_cnv)
CNV_FLAG_MB = 8.0          # flag excluded stretches holding >= this many Mb of MAPPABLE sequence
#                            (--cnv-flag-mb): 3 or more bins of the shipped bundles (2.9-3.2 Mb
#                            mappable each, 84 % of their length), i.e. ~10 Mb of euchromatin
CNV_FLAG_LOSS = 0.75       # ... whose pooled ratio is <= this or >= CNV_FLAG_GAIN: at least a
CNV_FLAG_GAIN = 1.25       # single-copy change in half the cells (c = 0.5, the largest mixture)
CHI2_MED = 0.4549364231195724      # median of chi^2_1
_BISECT_STEPS = 60
_SIGMA2_MAX = 4.0


@dataclass
class ScreenResult:
    """Outcome of screen_sample for one sample (arrays over the model bins / regions)."""

    keep_bins: np.ndarray                  # (B,) bool: bins the model uses
    bin_excluded: np.ndarray               # (B,) bool: stage A
    region_labels: np.ndarray              # (R,) sorted unique region labels
    region_excluded: np.ndarray            # (R,) bool: stage B
    region_ratio: np.ndarray               # (R,) exp(e0_r) vs the euploid fit (NaN: not screened)
    bin_ratio: np.ndarray                  # (B,) exp(y_b) vs its segment (NaN: not screened)
    region_mu: np.ndarray                  # (R,) expected fragments (XX reference, all bins)
    bin_mu: np.ndarray                     # (B,) expected fragments (XX reference)
    auto_bins: np.ndarray                  # (B,) bool: autosomal bins
    sigma_region: float = float("nan")
    phi_region: float = float("nan")
    sigma_bin: float = float("nan")
    phi_bin: float = float("nan")
    heterogeneous: List[int] = field(default_factory=list)    # region indices excluded whole
    #                                                             by stage A (no reliable level)
    multiple_changes: Optional[np.ndarray] = None   # (R,) regions off the euploid fit that no
    #                                                 single accepted condition explains together
    overflow_bins: bool = False
    overflow_regions: bool = False
    accepted: list = field(default_factory=list)              # (k, c) accepted conditions (debug)
    flags: List[str] = field(default_factory=list)            # extra flags set by the caller
    region_names: Optional[list] = None                       # names of region_labels (output)
    bin_names: Optional[list] = None                          # names of the bins (output)

    @property
    def any_excluded(self) -> bool:
        return not bool(np.all(self.keep_bins))

    @property
    def n_excluded_bins(self) -> int:
        return int(self.bin_excluded.sum())

    @property
    def n_excluded_regions(self) -> int:
        return int(self.region_excluded.sum())

    def excluded_frac(self) -> float:
        """Fraction of the expected autosomal fragments in excluded bins."""
        tot = float(self.bin_mu[self.auto_bins].sum())
        return float(self.bin_mu[~self.keep_bins].sum()) / tot if tot > 0 else 0.0


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def autosomal_mask(chrom) -> np.ndarray:
    """(B,) bool: bins not on X, Y or the mitochondrion (chr prefix ignored)."""
    c = np.char.replace(np.char.upper(np.asarray(chrom).astype(str)), "CHR", "")
    return ~np.isin(c, ["X", "Y", "M", "MT"])


def _wmedian(x, w):
    """Weighted lower median along the last axis (x (..., R), w (R,) >= 0): the smallest value
    whose cumulative weight reaches half the total."""
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, axis=-1)
    xs = np.take_along_axis(x, o, axis=-1)
    cw = np.cumsum(np.asarray(w, dtype=float)[o], axis=-1)
    i = np.argmax(cw >= 0.5 * cw[..., -1:], axis=-1)
    return np.take_along_axis(xs, i[..., None], axis=-1)[..., 0]


def adev(n, m):
    """Variance-stabilised deviation of a count n from its expectation m on the log-ratio
    scale: 2 (sqrt(n + 3/8) - sqrt(m + 3/8)) / sqrt(m + 3/8) (Anscombe).  Under a Poisson
    (times phi) count it is close to N(0, phi / (m + 3/8)) in BOTH tails down to m ~ 10,
    unlike log((n + 1/2) / (m + 1/2)), whose lower tail is long at small m; to first order it
    equals log(n / m)."""
    r = np.sqrt(np.maximum(np.asarray(m, dtype=float), 0.0) + 0.375)
    return 2.0 * (np.sqrt(np.asarray(n, dtype=float) + 0.375) - r) / r


def _robust_scale(e2, v0):
    """sigma^2 >= 0 with median(e2 / (v0 + sigma^2)) = CHI2_MED (bisection on [0, 4]); 0 when
    the median is already <= CHI2_MED at sigma^2 = 0 (50 % breakdown point)."""
    if np.median(e2 / v0) <= CHI2_MED:
        return 0.0
    lo, hi = 0.0, _SIGMA2_MAX
    for _ in range(_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        if np.median(e2 / (v0 + mid)) > CHI2_MED:
            lo = mid
        else:
            hi = mid
    return hi


def reference_mu(Ns, M, ref_row, is_Y):
    """(B,) expected fragments N p_ref(b) of the XX reference at eps = epsY = 0."""
    from . import model
    N = float(np.sum(Ns))
    if N <= 0:
        return np.zeros(M.shape[1])
    return N * model.expected_shares(Ns, M, np.atleast_2d(ref_row), is_Y, 0.0, 0.0)[0]


# ------------------------------------------------------------------------------------------------
# stage A: bins within their segment
# ------------------------------------------------------------------------------------------------

def bin_stage(n_b, mu, labels, auto, z=Z, delta_bin=DELTA_BIN, seg_min=SEG_MIN,
              seg_frac=SEG_FRAC, max_frac=BIN_MAX_FRAC):
    """Within-segment bin screen.  ``n_b`` (B,) observed, ``mu`` (B,) expected (reference),
    ``labels`` (B,) segment labels, ``auto`` (B,) autosomal.  Returns (excluded (B,) bool,
    info dict(y (B,) log ratio to the segment level, phi, sigma, overflow, heterogeneous
    (labels of the segments to exclude whole; their bins are not in ``excluded``),
    n_flagged)).

    A bin is flagged when its variance-stabilised deviation from the segment level m_b is
    beyond Z sd (adev(n_b, m_b) / s_b, s_b^2 = phi_A / (m_b + 3/8) + sigma_A^2) AND its log
    ratio y_b is beyond the floor DELTA_BIN.  A segment whose flagged bins carry >= SEG_FRAC
    of its expected fragments has no reliable level (robust median breakdown) and is
    excluded whole (``heterogeneous``, done by screen_sample as a region exclusion); otherwise
    its flagged bins are.  More than ``max_frac`` of the candidate bins flagged: nothing is
    excluded (``overflow``)."""
    n_b = np.asarray(n_b, dtype=float)
    mu = np.asarray(mu, dtype=float)
    B = n_b.size
    excl = np.zeros(B, dtype=bool)
    y = np.full(B, np.nan)
    d = np.full(B, np.nan)
    m2 = np.full(B, np.nan)
    cand = np.zeros(B, dtype=bool)
    labs, ridx = np.unique(labels, return_inverse=True)
    members = [np.flatnonzero((ridx == g) & auto & (mu > 0)) for g in range(labs.size)]
    for idx in members:
        if idx.size < seg_min:
            continue
        xb = np.log((n_b[idx] + 0.5) / (mu[idx] + 0.5))
        lev = float(_wmedian(xb[None, :], mu[idx] / mu[idx].sum())[0])
        m2[idx] = mu[idx] * math.exp(lev)
        y[idx] = np.log((n_b[idx] + 0.5) / (m2[idx] + 0.5))
        d[idx] = adev(n_b[idx], m2[idx])
        cand[idx] = True
    info = dict(y=y, phi=float("nan"), sigma=float("nan"), overflow=False, heterogeneous=[],
                n_flagged=0)
    ok = cand & (m2 > BIN_MIN_EXPECTED)
    if ok.sum() < BIN_MIN_SCALE_BINS:
        return excl, info
    phi = max(1.0, float(np.median((n_b[ok] - m2[ok]) ** 2 / m2[ok]) / CHI2_MED))
    s2 = _robust_scale(d[ok] ** 2, phi / (m2[ok] + 0.375))
    with np.errstate(invalid="ignore"):
        s = np.sqrt(phi / (m2 + 0.375) + s2)
        bad = ok & (np.abs(d) > z * s) & (np.abs(y) > delta_bin)
    n_flag = int(bad.sum())
    overflow = bool(n_flag > max_frac * cand.sum())
    het = []
    if not overflow:
        for g, idx in enumerate(members):
            if idx.size < seg_min or not bad[idx].any():
                continue
            if mu[idx][bad[idx]].sum() >= seg_frac * mu[idx].sum():
                het.append(labs[g])        # no reliable level: the caller excludes it whole
            else:
                excl[idx] = bad[idx]
    info.update(phi=phi, sigma=math.sqrt(s2), overflow=overflow, heterogeneous=het,
                n_flagged=n_flag)
    return excl, info


# ------------------------------------------------------------------------------------------------
# stage B: dosage-aware coherent region screen
# ------------------------------------------------------------------------------------------------

def region_stage(n_b, mu, D, ref_row, labels, auto, mix_c, z=Z, delta=DELTA, half=HALF,
                 max_frac=MAX_REGION_FRAC, min_regions=MIN_REGIONS):
    """Region screen on the bins given (already without the stage-A bins).

    ``n_b``, ``mu`` (B,) observed and expected (reference) fragments; ``D`` (K, B) dosage of
    every karyotype; ``ref_row`` (B,) the reference dosage (XX); ``labels`` (B,) region labels;
    ``auto`` (B,) autosomal bins; ``mix_c`` mixture values (0 is always added).

    A region fits a hypothesis (euploid, or condition k at mixture c with its own intercept)
    when its variance-stabilised deviation from the hypothesis's OWN predicted count
    m_kcr = mu_r e^(a_kc + L_kcr) is within Z sd, sd^2 = phi / (m_kcr + 3/8) + sigma^2, or its
    log ratio is within ``delta`` of the prediction.  (Scaling by the reference count instead
    understates the sd of a loss by sqrt(2) and the log ratio has a long lower tail at small
    counts: genuine deletions were excluded ~1e-3 of the time.)

    Returns dict(labels (R,) sorted unique, excluded (R,), auto (R,), x (R,) residual log ratio
    vs the euploid fit e0 (NaN off the screened regions), s (R,) sd of the euploid fit, a0
    (the euploid intercept), sigma, phi, overflow, accepted [(k, c)], multiple (R,) bool: the
    regions off the euploid fit that accepted conditions explain but no single accepted
    condition explains together (at least one of them is then an artefact; QC flag
    multiple_dosage_changes))."""
    n_b = np.asarray(n_b, dtype=float)
    mu = np.asarray(mu, dtype=float)
    labs, ridx = np.unique(labels, return_inverse=True)
    R = labs.size
    nonauto = np.zeros(R, dtype=bool)
    np.logical_or.at(nonauto, ridx, ~auto)
    auto_r = ~nonauto
    out = dict(labels=labs, excluded=np.zeros(R, dtype=bool), auto=auto_r, x=np.full(R, np.nan),
               s=np.full(R, np.nan), a0=float("nan"), sigma=float("nan"), phi=float("nan"),
               overflow=False, accepted=[], multiple=np.zeros(R, dtype=bool))
    n_r = np.bincount(ridx, weights=n_b, minlength=R)
    mu_r = np.bincount(ridx, weights=mu, minlength=R)
    A = np.flatnonzero(auto_r & (mu_r > 0))
    if n_b.sum() <= 0 or A.size < min_regions:
        return out
    # bin overdispersion phi with the region level removed
    sc = np.where(mu_r > 0, n_r / np.where(mu_r > 0, mu_r, 1.0), 0.0)[ridx]
    m2 = mu * sc
    ok = auto & (m2 > 5)
    phi = float(np.median((n_b[ok] - m2[ok]) ** 2 / m2[ok]) / CHI2_MED) if ok.sum() > 20 else 1.0
    phi = max(phi, 1.0)
    nA, muA = n_r[A], mu_r[A]
    x = np.log((nA + 0.5) / (muA + 0.5))
    w = muA / muA.sum()
    # dosage per region (constant on a region): bin mean; unique autosomal patterns only
    # (sums of half-integer dosages are exact, so constant regions give exact means)
    cnt = np.bincount(ridx, minlength=R).astype(float)
    Rm = np.zeros((R, n_b.size))
    Rm[ridx, np.arange(n_b.size)] = 1.0
    Dr_all = (np.asarray(D, dtype=float) @ Rm.T)[:, A] / cnt[A]               # (K, Ra)
    dref = (np.asarray(ref_row, dtype=float) @ Rm.T)[A] / cnt[A]
    changed_all = np.abs(Dr_all - dref[None, :]) > 1e-9
    has = changed_all.any(axis=1)
    Dr_u, k_of = np.unique(Dr_all[has], axis=0, return_index=True)
    k_of = np.flatnonzero(has)[k_of]
    changed = np.abs(Dr_u - dref[None, :]) > 1e-9                              # (Ku, Ra)
    cv = np.asarray(sorted(set(float(c) for c in np.atleast_1d(mix_c)) | {0.0}))
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(((1 - cv)[None, :, None] * Dr_u[:, None, :] + cv[None, :, None] * dref)
                   / dref)                                                     # (Ku, C, Ra)
    L = np.where(np.isfinite(L), L, -20.0)
    # euploid fit and region scale (at the euploid prediction m0)
    a0 = float(_wmedian(x[None, :], w)[0])
    e0 = x - a0
    m0 = muA * math.exp(a0)
    d0 = adev(nA, m0)
    s2 = _robust_scale(d0 ** 2, phi / (m0 + 0.375))
    s0 = np.sqrt(phi / (m0 + 0.375) + s2)
    euploid_fit = (np.abs(d0) <= z * s0) | (np.abs(e0) <= delta)
    explained = euploid_fit.copy()
    accepted = []
    multiple = np.zeros(A.size, dtype=bool)
    if Dr_u.shape[0]:
        a = _wmedian(x[None, None, :] - L, w)                                  # (Ku, C)
        E = x[None, None, :] - a[..., None] - L                                # (Ku, C, Ra)
        with np.errstate(over="ignore"):
            m = muA[None, None, :] * np.exp(np.minimum(a[..., None] + L, 50.0))
        sd = np.sqrt(phi / (m + 0.375) + s2)
        dz = adev(nA[None, None, :], m) / (z * sd)                            # fits: |dz| <= 1
        with np.errstate(divide="ignore", invalid="ignore"):
            de = np.abs(E) / delta if delta > 0 else np.where(E == 0, 0.0, np.inf)
        fits = (np.abs(dz) <= 1.0) | (de <= 1.0)
        Z2 = np.minimum(np.minimum(dz ** 2, de ** 2), 1.0)
        wch = changed * w[None, :]                                             # (Ku, Ra)
        cost = (Z2 * wch[:, None, :]).sum(axis=-1)                             # (Ku, C)
        j = np.argmin(cost, axis=1)                                            # (Ku,)
        fit_j = fits[np.arange(j.size), j]                                     # (Ku, Ra)
        frac = (wch * fit_j).sum(axis=1) / wch.sum(axis=1)
        acc = frac >= half
        cover = acc[:, None] & changed & fit_j                                 # (Ku, Ra)
        explained |= np.any(cover, axis=0)
        accepted = [(int(k_of[i]), float(cv[j[i]])) for i in np.flatnonzero(acc)]
        rescued = explained & ~euploid_fit
        if rescued.any() and not np.any(np.all(cover[:, rescued], axis=1)):
            multiple = rescued
    excl = ~explained
    overflow = bool(excl.sum() > max_frac * A.size)
    if overflow:
        excl[:] = False
    out["excluded"][A] = excl
    out["multiple"][A] = multiple
    out["x"][A] = e0
    out["s"][A] = s0
    out.update(a0=a0, sigma=math.sqrt(s2), phi=phi, overflow=overflow, accepted=accepted)
    return out


# ------------------------------------------------------------------------------------------------
# both stages
# ------------------------------------------------------------------------------------------------

def screen_sample(n_sb, Ns, M, D, partner_D, is_Y, labels, chrom, mix_c, z=Z, delta=DELTA,
                  delta_bin=DELTA_BIN, bin_stage_on=True):
    """Two-stage screen of one sample.

    ``n_sb`` (S, B), ``Ns`` (S,), ``M`` (S, B) the model inputs (baseline applied);
    ``D`` (K, B) karyotype dosages, ``partner_D`` (2, B) (XX, XY); ``labels`` (B,) region
    (segment) labels; ``chrom`` (B,); ``mix_c`` the model's mixture values.
    Returns a ScreenResult."""
    n_sb = np.asarray(n_sb)
    n_b = np.asarray(n_sb.sum(axis=0), dtype=float)
    labels = np.asarray(labels)
    B = n_b.size
    auto = autosomal_mask(chrom)
    ref_row = np.asarray(partner_D)[0]
    mu = reference_mu(Ns, M, ref_row, is_Y)
    labs, ridx = np.unique(labels, return_inverse=True)
    R = labs.size
    res = ScreenResult(keep_bins=np.ones(B, dtype=bool), bin_excluded=np.zeros(B, dtype=bool),
                       region_labels=labs, region_excluded=np.zeros(R, dtype=bool),
                       region_ratio=np.full(R, np.nan), bin_ratio=np.full(B, np.nan),
                       region_mu=np.bincount(ridx, weights=mu, minlength=R), bin_mu=mu,
                       auto_bins=auto, multiple_changes=np.zeros(R, dtype=bool))
    if n_b.sum() <= 0:
        return res
    keep = np.ones(B, dtype=bool)
    if bin_stage_on:
        bad, info = bin_stage(n_b, mu, labels, auto, z=z, delta_bin=delta_bin)
        res.bin_excluded = bad
        res.bin_ratio = np.exp(info["y"])
        res.phi_bin, res.sigma_bin = info["phi"], info["sigma"]
        res.overflow_bins = info["overflow"]
        res.heterogeneous = [int(np.searchsorted(labs, g)) for g in info["heterogeneous"]]
        keep &= ~bad
        if res.heterogeneous:            # no reliable level: excluded whole (region exclusion)
            keep &= ~np.isin(labels, labs[res.heterogeneous])
    if keep.all():
        n1, mu1 = n_b, mu
    else:
        _, Ns1, n1, M1 = fragments.subset_inputs(n_sb, M, keep)
        n1 = np.asarray(n1, dtype=float)
        mu1 = reference_mu(Ns1, M1, ref_row[keep], np.asarray(is_Y)[keep])
    rs = region_stage(n1, mu1, np.asarray(D)[:, keep], ref_row[keep], labels[keep], auto[keep],
                      mix_c, z=z, delta=delta)
    pos = np.searchsorted(labs, rs["labels"])
    res.region_excluded[pos] = rs["excluded"]
    res.region_ratio[pos] = np.exp(rs["x"])
    res.multiple_changes[pos] = rs["multiple"]
    if res.heterogeneous:
        het = np.asarray(res.heterogeneous)
        res.region_excluded[het] = True
        if np.isfinite(rs["a0"]):        # coverage ratio of the segment vs the euploid fit
            scale = float(mu1.sum()) / max(float(mu[keep].sum()), 1e-300)
            n_r = np.bincount(ridx, weights=n_b, minlength=R)[het]
            m_r = res.region_mu[het] * scale
            res.region_ratio[het] = np.exp(np.log((n_r + 0.5) / (m_r + 0.5)) - rs["a0"])
    res.sigma_region, res.phi_region = rs["sigma"], rs["phi"]
    res.overflow_regions = rs["overflow"]
    res.accepted = rs["accepted"]
    keep &= ~np.isin(labels, labs[res.region_excluded])
    res.keep_bins = keep
    return res


def autosomal_region_count(labels, chrom) -> int:
    """Number of regions (labels) all of whose bins are autosomal."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return 0
    labs, ridx = np.unique(labels, return_inverse=True)
    nonauto = np.zeros(labs.size, dtype=bool)
    np.logical_or.at(nonauto, ridx, ~autosomal_mask(chrom))
    return int((~nonauto).sum())


# ------------------------------------------------------------------------------------------------
# excluded stretches (output only)
# ------------------------------------------------------------------------------------------------

def excluded_segments(scr, labels, chrom, start, end, mappable=None):
    """Contiguous stretches of excluded autosomal bins (output only: nothing here changes the
    screen, the data the model uses or any call).

    ``scr`` a ScreenResult, ``labels`` (B,) its region label of every model bin, ``chrom``,
    ``start``, ``end``, ``mappable`` (B,) the model bins in genome order (mappable: their
    mappable bases; None: their length).  Every excluded bin belongs to one
    excluded *unit*: itself (stage A) or its region (stage B, segment_heterogeneous), with the
    unit's coverage ratio as the screen reports it (bin: against its segment's level; region:
    against the euploid fit; the bin_excluded / region_excluded values).  A stretch is a
    maximal run of consecutive model bins of one chromosome that are all excluded, whose units
    all lie on the same side of 1 (a loss next to a gain is two stretches), bridging only
    non-excluded bins with no expected fragments (no information).  Consecutive model bins
    are adjacent: the bins the model leaves out by design (centromere bands, acrocentric short
    arms, masked regions) are not model bins and never break a stretch, but their length is not
    counted.  Units without a finite ratio (a heterogeneous segment without a region stage)
    belong to no stretch.

    Returns a list of dict(chrom, start, end (bp, first and last bin), length (bp: summed
    length of the stretch's bins), span (bp: their summed mappable bases), ratio
    (expected-fragment-weighted mean of the units' ratios, as excluded_chromosome_scale), mu
    (expected fragments), n_bins), largest span first.  The span is measured in mappable
    sequence because bins next to heterochromatin are long but hold no more mappable sequence
    than the others (hg38 16:38.4-50.1M, 11.7 Mb, 3.0 Mb mappable)."""
    if scr is None or not np.any(~scr.keep_bins):
        return []
    labels = np.asarray(labels)
    chrom = np.asarray(chrom).astype(str)
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    mapp = end - start if mappable is None else np.asarray(mappable, dtype=np.int64)
    mu = np.asarray(scr.bin_mu, dtype=float)
    B = mu.size
    ratio = np.full(B, np.nan)
    ex_lab = scr.region_labels[scr.region_excluded]
    rex = np.isin(labels, ex_lab)
    if rex.any():
        r_of = np.searchsorted(scr.region_labels, labels[rex])
        ratio[rex] = np.asarray(scr.region_ratio, dtype=float)[r_of]
    bex = np.asarray(scr.bin_excluded, dtype=bool)
    ratio[bex] = np.asarray(scr.bin_ratio, dtype=float)[bex]     # stage A wins (screen_status)
    ex = (bex | rex) & np.asarray(scr.auto_bins, dtype=bool) & np.isfinite(ratio) & (ratio > 0)
    side = np.sign(np.log(np.where(ex, ratio, 1.0)))
    out, cur = [], None

    def close(run):
        idx = np.asarray(run)
        w = mu[idx]
        r = float((w * ratio[idx]).sum() / w.sum()) if w.sum() > 0 else float(np.mean(ratio[idx]))
        out.append(dict(chrom=chrom[idx[0]], start=int(start[idx[0]]), end=int(end[idx[-1]]),
                        length=int((end[idx] - start[idx]).sum()), span=int(mapp[idx].sum()),
                        ratio=r, mu=float(w.sum()), n_bins=int(idx.size)))
    for b in range(B):
        if cur is not None and chrom[b] != chrom[cur[-1]]:
            close(cur)
            cur = None
        if ex[b] and side[b] != 0:
            if cur is not None and side[b] != side[cur[-1]]:
                close(cur)
                cur = None
            cur = [b] if cur is None else cur + [b]
        elif cur is not None and not (mu[b] <= 0 and not (bex[b] or rex[b])):
            close(cur)
            cur = None
    if cur is not None:
        close(cur)
    out.sort(key=lambda d: (-d["span"], d["chrom"], d["start"]))
    return out


def unexplained_cnv(segments, min_mb=CNV_FLAG_MB, loss=CNV_FLAG_LOSS, gain=CNV_FLAG_GAIN):
    """The excluded stretches (excluded_segments) that look like an unexplained copy-number
    change: span (mappable) >= ``min_mb`` Mb and pooled ratio <= ``loss`` or >= ``gain``.
    ``min_mb`` <= 0: none (the check is off).  Largest span first.

    The ratio band leaves out what the screen also excludes but is not a copy-number change
    of the catalogue's scale: residual reference/GC biases of 5-17 % (hg38 pericentromeric
    x0.83-x0.89, GC-rich 19p at x0.90, 7q11.2 at x1.15 in real libraries), i.e. anything
    closer to 1 than a single-copy change in half the cells."""
    if not min_mb or min_mb <= 0:
        return []
    return [s for s in segments if s["span"] >= min_mb * 1e6
            and (s["ratio"] <= loss or s["ratio"] >= gain)]
