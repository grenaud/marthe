"""Output tables and plots of ``marthe.py call`` (design section 1).

Files written per run (PREFIX given by ``--out``):

* ``PREFIX.marthe.tsv``   one row per (sample, karyotype): prior, posterior, log10 BF against the
  best unaffected karyotype, approximate expected log10 BF, callable / testable flags.
* ``PREFIX.summary.tsv``  one row per BAM: call, posterior, runner-up, P(male), N fragments, build,
  nuisance posterior means (eps, epsY, tau, mixture = contamination or mosaicism), QC flags,
  the prior-free log10 BF of the call against its best non-equivalent alternative and, for a
  euploid call, the rule-out of the common aneuploidies (not_excluded: those the observed
  evidence does not exclude; n_needed_euploid: the depth, in retained fragments, at which all
  of them would be excluded in expectation (approximate expected log BF);
  log10_bf_vs_ruleout / ruleout_alternative: the weakest of them) and
  unexplained_cnv_mb (Mb of large excluded stretches that look like a copy-number change no
  karyotype of the set fits; flag unexplained_cnv).
* ``PREFIX.bins.tsv``     (``--bins``) observed and expected fragments per bin under the MAP
  karyotype and under the unaffected karyotype of the same sex.
* ``PREFIX.<sample>.png`` (``--plot``) observed/expected per bin and the posterior of the top
  karyotypes.

The functions here only format results; they never run inference.
"""

import math
import os
import warnings
from collections import Counter

import numpy as np

KARYO_COLUMNS = ("sample", "karyotype", "sex", "kind", "prior", "posterior", "log10_bf_vs_unaffected",
                 "expected_log10_bf", "callable", "testable")
SUMMARY_COLUMNS = ("sample", "bam", "status", "build", "call", "posterior", "call_sex", "p_male",
                   "second", "second_posterior", "log10_bf_call", "call_callable", "equivalent_to_call",
                   "N", "level", "truncated_R", "truncated_fraction", "eps", "epsY",
                   "log10_tau_finite", "p_tau_inf", "mixture", "p_mixture", "mixture_partner_XY",
                   "sigma_c", "p_sigma_c0", "screen_excluded_bins", "screen_excluded_regions",
                   "screen_excluded_frac", "screen_sigma", "screen_phi", "N_excluded_screen",
                   "baseline", "chi2", "chi2_df", "chi2_p", "dropped_fragments", "dropped_reasons",
                   "qc_flags", "log10_bf_vs_second", "bf_alternative", "not_excluded",
                   "n_needed_euploid", "log10_bf_vs_ruleout", "ruleout_alternative",
                   "unexplained_cnv_mb")
SIGMA_FLAG_P = 0.95   # flag chromosome_scale_noise when P(sigma_c >= 0.035) exceeds this
REGION_Z_FLAG = 4.0   # flag region_outlier:<region> when a region's standardised residual
                      # under the call (model._region_diagnostics) exceeds this in size
REGION_FLAG_MAX = 3   # at most this many region_outlier flags (largest |z| first)
ALT_FLAG_LOG10_BF = 2.0   # flag strong_alternative:<karyotype> when the call is unaffected
                          # but an aneuploid karyotype has a log10 Bayes factor above this
                          # against the best unaffected one (the call rests on its prior)
BIN_COLUMNS = ("sample", "chrom", "start", "end", "mappable", "observed", "expected_call",
               "expected_unaffected", "ratio_unaffected", "relative_dosage", "z_call",
               "screen_excluded")
SCREEN_REGION_FLAG_MAX = 8    # region_excluded flags listed (largest expected mass first)
SCREEN_BIN_FLAG_MAX = 5       # bin_excluded flags listed
SCREEN_MULTIPLE_FLAG_MAX = 4  # regions listed in multiple_dosage_changes
CNV_FLAG_MAX = 3              # unexplained_cnv flags listed (largest span first)
SMALL_EVENT_FRAC = 0.01       # small_event_without_baseline: the call changes less than this
#                               share of the expected autosomal fragments (and no baseline)
MOSAIC_FLAG_P = 0.5           # mosaic_level_call: P(c > 0 | call) above this ...
MOSAIC_FLAG_C = 0.15          # ... and E[c_eff | call] at least this
# Rule-out of common aneuploidies for euploid calls (summary columns not_excluded,
# n_needed_euploid, log10_bf_vs_ruleout, ruleout_alternative, flag euploid_not_established;
# rule_out): karyotype names of the config, a name without the _m / _f suffix of an
# autosomal condition standing for both (resolve_rule_out).
# Shipped config: trisomy 21 / 18 / 13 (Down_*, Edwards_*, Patau_*), 47,XXY (klinefelter, M),
# 47,XYY (Jacobs, M), 45,X (Turner, F), 47,XXX (XXX, F).  A euploid call is checked against
# the listed karyotypes whose reference (config.reference_indices) is the called karyotype,
# i.e. the aneuploid ones of its own sex.
RULE_OUT_DEFAULT = ("Down", "Edwards", "Patau", "klinefelter", "Jacobs", "Turner", "XXX")
LOG10_20 = math.log10(20.0)   # rule_out: a karyotype is excluded when the observed log10 BF of
                              # the euploid call against it is at least this (20:1)


def fmt(x):
    """Format one cell: floats with 6 significant digits, bools as yes/no, None as NA."""
    if x is None:
        return "NA"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "NA"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return "%.6g" % x
    if isinstance(x, (np.integer,)):
        return str(int(x))
    return str(x)


def write_tsv(path, rows, columns):
    """Write dict rows as a TSV with a header line (missing keys -> NA)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("\t".join(columns) + "\n")
        for r in rows:
            fh.write("\t".join(fmt(r.get(c)) for c in columns) + "\n")
    os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------------------------
# rows
# ----------------------------------------------------------------------------------------------

def testable(D, ref_index):
    """(K,) bool: karyotype k differs in dosage from its reference in at least one bin."""
    D = np.asarray(D)
    if D.shape[1] == 0:
        return np.zeros(D.shape[0], dtype=bool)
    return np.any(D != D[np.asarray(ref_index)], axis=1)


def karyotype_rows(sample, conds, res, is_testable):
    """One dict per karyotype for PREFIX.marthe.tsv."""
    elbf = res.expected_log_bf if res.expected_log_bf is not None else np.full(len(conds), np.nan)
    rows = []
    for k, c in enumerate(conds):
        rows.append(dict(sample=sample, karyotype=c.name, sex=c.sex, kind=c.kind, prior=c.prior,
                         posterior=float(res.post[k]),
                         log10_bf_vs_unaffected=float(res.log10_bf_vs_unaffected[k]),
                         expected_log10_bf=float(elbf[k]) / math.log(10.0),
                         callable=bool(res.callable[k]), testable=bool(is_testable[k])))
    return rows


def equivalents(D, k):
    """Indices of the other karyotypes with exactly the same dosage as k in every bin."""
    D = np.asarray(D)
    same = np.all(D == D[k], axis=1)
    same[k] = False
    return np.flatnonzero(same)


def bf_alternative(res, D, k=None):
    """Index of the runner-up of the call k (default: the MAP karyotype) for
    log10_bf_vs_second: the karyotype with the highest posterior among those NOT equivalent to
    k (equivalents: identical dosage in every bin of ``D``) and other than k.  Ordered by the
    log posterior (finite where the posterior underflows to 0), ties by the marginal log
    likelihood, then by index.  None when every karyotype is k or equivalent to it."""
    k = int(res.map_index) if k is None else int(k)
    K = np.asarray(res.post).size
    skip = np.zeros(K, dtype=bool)
    skip[k] = True
    skip[equivalents(D, k)] = True
    if skip.all():
        return None
    cand = np.flatnonzero(~skip)

    def key(x):
        x = np.asarray(x, dtype=float)[cand]
        return -np.where(np.isnan(x), -np.inf, x)
    order = np.lexsort((cand, key(res.marginal_loglik), key(res.log_post)))   # last key first
    return int(cand[order[0]])


def log10_bf_between(res, k, alt):
    """log10 Bayes factor of karyotype k against karyotype alt with the karyotype prior removed,
    [(log post_k - log post_alt) - (log prior_k - log prior_alt)] / ln 10, computed as
    (marginal_loglik[k] - marginal_loglik[alt]) / ln 10: model.infer sets log_post = log_prior +
    marginal_loglik - const with the karyotype prior actually used (after --sex-prior,
    --x-aneuploidy-scale ...), and the nuisance priors (e.g. the per-karyotype epsY weights of
    --epsY-prior-noY) are part of the marginal likelihood.  Log scale throughout: no underflow
    when post_alt is 0.  +inf when only alt is impossible, NaN when both are."""
    m = np.asarray(res.marginal_loglik, dtype=float)
    with np.errstate(invalid="ignore"):
        return float((m[int(k)] - m[int(alt)]) / math.log(10.0))


def resolve_rule_out(conds, names=None, strict=None):
    """Indices (sorted) of the aneuploid karyotypes of ``conds`` named in ``names`` (default:
    RULE_OUT_DEFAULT; an empty list: none).  A name matches the karyotype of that name, or the
    _m and _f karyotypes of an autosomal condition (``Down`` -> Down_m, Down_f).  ``strict``
    (default: True when ``names`` is given): a name that matches no karyotype, or names an
    unaffected karyotype, is a ValueError; the default list silently skips the names the
    config does not have."""
    strict = names is not None if strict is None else strict
    names = RULE_OUT_DEFAULT if names is None else tuple(names)
    out = set()
    for n in names:
        hit = [i for i, c in enumerate(conds)
               if c.name == n or (c.cls == "a" and c.name in (n + "_m", n + "_f"))]
        if strict and not hit:
            raise ValueError("no karyotype named %r (nor %s_m / %s_f)" % (n, n, n))
        if any(conds[i].is_unaffected for i in hit):
            if strict:
                raise ValueError("%r is an unaffected karyotype, not an aneuploidy" % n)
            hit = [i for i in hit if not conds[i].is_unaffected]
        out.update(hit)
    return np.array(sorted(out), dtype=np.int64)


def rule_out(res, conds, rule_out_idx=None, D=None):
    """Rule-out of common aneuploidies for a euploid call (evidence): dict(not_excluded,
    log10_bf_vs_ruleout, ruleout_alternative, n_needed_euploid, binding, flag, checked, bf).
    For a call that is an unaffected karyotype e, the checked karyotypes are those of
    ``rule_out_idx`` (default: resolve_rule_out(conds)) whose reference (res.ref_index,
    config.reference_indices) is e, i.e. the aneuploid ones of e's sex.  For each, the OBSERVED
    log10 BF of the call against it, the karyotype prior removed (log10_bf_between: (m_e -
    m_k) / ln 10 from res.marginal_loglik).

    * not_excluded: comma list of the checked karyotypes whose observed log10 BF is below
      log10 20 (NaN counts as below), and of those equivalent to the call (identical dosage on
      every bin of ``D``, output.equivalents: untestable, never excluded; their BF is the
      marginal difference, 0 when the likelihoods are identical), ordered by that BF ascending
      (the weakest first; ties: karyotype order); '-' if none.
    * log10_bf_vs_ruleout / ruleout_alternative: the smallest of those BFs over all checked
      karyotypes and its karyotype (first in that order).
    * n_needed_euploid (power, not evidence): the smallest N (retained fragments, after the
      read filters and the bin screen; not sampled reads) at which all checked karyotypes
      would reach an (approximate) EXPECTED log BF of ln 20 against e, at e's fitted nuisance
      values
      (model.n_needed_vs_euploid; inf: never); binding: the karyotype that binds there; '-'
      without res.elbf_state.
    * flag (euploid_not_established): not_excluded is not empty.

    bf: {name: observed log10 BF} of the checked karyotypes.  For a non-euploid call, no
    karyotype to check, or no fragments: every column '-', no flag."""
    out = dict(not_excluded="-", n_needed_euploid="-", log10_bf_vs_ruleout="-",
               ruleout_alternative="-", binding=None, flag=False, checked=[], bf={})
    if res.N <= 0 or conds is None:
        return out
    e = int(res.map_index)
    if not conds[e].is_unaffected:
        return out
    idx = resolve_rule_out(conds) if rule_out_idx is None else np.asarray(rule_out_idx, int)
    ref = np.asarray(res.ref_index)
    ks = np.array([k for k in idx if ref[k] == e and not conds[k].is_unaffected], dtype=np.int64)
    if ks.size == 0:
        return out
    bf = np.array([log10_bf_between(res, e, k) for k in ks])
    eq = set(equivalents(D, e).tolist()) if D is not None else set()
    order = np.lexsort((ks, np.where(np.isnan(bf), -np.inf, bf)))        # last key first
    low = [int(j) for j in order if int(ks[j]) in eq or not bf[j] >= LOG10_20]
    j0 = int(order[0])
    out.update(not_excluded=",".join(conds[ks[j]].name for j in low) or "-", flag=bool(low),
               checked=[conds[k].name for k in ks], log10_bf_vs_ruleout=float(bf[j0]),
               ruleout_alternative=conds[ks[j0]].name,
               bf={conds[k].name: float(v) for k, v in zip(ks, bf)})
    st = getattr(res, "elbf_state", None)
    if st is not None:
        from . import model
        n, b = model.n_needed_vs_euploid(st, e, ks)
        out.update(binding=conds[b].name, n_needed_euploid=int(n) if math.isfinite(n) else n)
    return out


def region_names(bins, regions):
    """'chrom:start-end' of every region of the region-dispersion model, in its order
    (model.full_regions: labels sorted, unlabelled bins one region each, appended)."""
    from . import model
    r = model.full_regions(regions)
    chrom = np.asarray(bins["chrom"]).astype(str)
    start, end = np.asarray(bins["start"]), np.asarray(bins["end"])
    out = []
    for lab in np.unique(r):
        idx = np.flatnonzero(r == lab)
        out.append("%s:%d-%d" % (chrom[idx[0]], int(start[idx].min()), int(end[idx].max())))
    return out


def region_outliers(res, names):
    """Names of the regions with |region_z| > REGION_Z_FLAG (largest first, at most
    REGION_FLAG_MAX)."""
    z = getattr(res, "region_z", None)
    if z is None or names is None:
        return []
    z = np.abs(np.asarray(z, dtype=float))
    z = np.where(np.isfinite(z), z, 0.0)           # NaN: region excluded by the screen
    o = [int(i) for i in np.argsort(-z, kind="stable") if z[i] > REGION_Z_FLAG]
    return [names[i] if i < len(names) else "region%d" % i for i in o[:REGION_FLAG_MAX]]


def strong_alternative(res, conds):
    """Name of the aneuploid karyotype with the largest log10 BF against the best unaffected
    one when the call is unaffected and that BF exceeds ALT_FLAG_LOG10_BF, else None."""
    if conds is None or res.N <= 0:
        return None
    k = int(res.map_index)
    if not conds[k].is_unaffected:
        return None
    bf = np.asarray(res.log10_bf_vs_unaffected, dtype=float)
    alt = np.array([not c.is_unaffected for c in conds])
    if not alt.any():
        return None
    i = int(np.flatnonzero(alt)[np.argmax(bf[alt])])
    return conds[i].name if bf[i] > ALT_FLAG_LOG10_BF else None


def bin_names(bins):
    """'chrom:start-end' of every bin."""
    chrom = np.asarray(bins["chrom"]).astype(str)
    return ["%s:%d-%d" % (c, int(a), int(b)) for c, a, b in zip(chrom, bins["start"], bins["end"])]


def screen_status(scr, labels):
    """(B,) bins.tsv ``screen_excluded`` value: 0, 'bin' (stage A) or 'region' (stage B);
    all 0 without a screen result.  ``labels``: the screen's region label of every bin."""
    if scr is None:
        return None
    out = np.zeros(scr.keep_bins.size, dtype=object)
    out[:] = 0
    out[np.isin(np.asarray(labels), scr.region_labels[scr.region_excluded])] = "region"
    out[scr.bin_excluded] = "bin"
    return out


def mosaic_level_call(res, conds):
    """True when the call is not unaffected and is supported only at a mosaic (mixture) level:
    P(c > 0 | call) > MOSAIC_FLAG_P and E[c | call] >= MOSAIC_FLAG_C.  Such calls are
    indistinguishable from arm-scale coverage artefacts (design 7c)."""
    if conds is None or res.N <= 0:
        return False
    if conds[int(res.map_index)].is_unaffected:
        return False
    nm = res.nuisance_means or {}
    return (nm.get("p_mixture_call", 0.0) > MOSAIC_FLAG_P
            and nm.get("mixture_call", 0.0) >= MOSAIC_FLAG_C - 1e-12)


def screen_flags(scr):
    """QC flags of a screen.ScreenResult (empty list for None)."""
    if scr is None:
        return []
    flags = []
    rn = scr.region_names
    bn = scr.bin_names

    def rname(r):
        return rn[r] if rn is not None and r < len(rn) else "region%d" % r
    if scr.overflow_bins:
        flags.append("bin_screen_overflow")
    if scr.overflow_regions:
        flags.append("dosage_screen_overflow")
    ex = np.flatnonzero(scr.region_excluded)
    ex = ex[np.argsort(-scr.region_mu[ex], kind="stable")]
    flags += ["region_excluded:%s(%.3g)" % (rname(r), scr.region_ratio[r])
              for r in ex[:SCREEN_REGION_FLAG_MAX]]
    if ex.size > SCREEN_REGION_FLAG_MAX:
        flags.append("region_excluded_more:%d" % (ex.size - SCREEN_REGION_FLAG_MAX))
    eb = np.flatnonzero(scr.bin_excluded)
    eb = eb[np.argsort(-scr.bin_mu[eb], kind="stable")]
    flags += ["bin_excluded:%s(%.3g)" % (bn[b] if bn is not None else "bin%d" % b,
                                         scr.bin_ratio[b]) for b in eb[:SCREEN_BIN_FLAG_MAX]]
    if eb.size > SCREEN_BIN_FLAG_MAX:
        flags.append("bin_excluded_more:%d" % (eb.size - SCREEN_BIN_FLAG_MAX))
    flags += ["segment_heterogeneous:%s" % rname(r) for r in scr.heterogeneous]
    mc = getattr(scr, "multiple_changes", None)
    if mc is not None and np.any(mc):
        r = np.flatnonzero(mc)
        r = r[np.argsort(-scr.region_mu[r], kind="stable")]
        txt = "+".join("%s(%.3g)" % (rname(i), scr.region_ratio[i])
                       for i in r[:SCREEN_MULTIPLE_FLAG_MAX])
        if r.size > SCREEN_MULTIPLE_FLAG_MAX:
            txt += "+%d_more" % (r.size - SCREEN_MULTIPLE_FLAG_MAX)
        flags.append("multiple_dosage_changes:" + txt)
    flags += excluded_chromosome_scale(scr)
    flags += list(scr.flags)
    return flags


def excluded_chromosome_scale(scr, frac=0.5):
    """excluded_chromosome_scale:<chrom>(<ratio>) for every autosome whose excluded regions
    carry >= ``frac`` of its expected fragments (ratio: their mass-weighted coverage ratio
    against the euploid fit)."""
    if scr is None or not scr.region_excluded.any() or scr.region_names is None:
        return []
    out = []
    chrom_r = np.array([n.split(":")[0] for n in scr.region_names])
    for c in _unique_in_order(chrom_r[scr.region_excluded]):
        on = chrom_r == c
        tot = float(scr.region_mu[on].sum())
        ex = on & scr.region_excluded
        mex = float(scr.region_mu[ex].sum())
        if tot > 0 and mex >= frac * tot:
            ratio = float((scr.region_mu[ex] * scr.region_ratio[ex]).sum()) / mex
            out.append("excluded_chromosome_scale:%s(%.3g)" % (c, ratio))
    return out


def unexplained_cnv_flags(segments):
    """unexplained_cnv:<chrom>:<start>-<end>(<ratio>) of the first CNV_FLAG_MAX stretches of
    screen.unexplained_cnv (largest span first)."""
    return ["unexplained_cnv:%s:%d-%d(%.3g)" % (s["chrom"], s["start"], s["end"], s["ratio"])
            for s in segments[:CNV_FLAG_MAX]]


def unexplained_cnv(scr, labels, bins, min_mb=None):
    """Output-only check for a large copy-number change that no karyotype of the set fits and
    the screen therefore removed (e.g. an interstitial deletion when the catalogue's version of
    the syndrome is terminal): (flags, unexplained_cnv_mb, segments).

    ``scr`` the sample's screen.ScreenResult (None: screen off), ``labels`` (B,) its region
    label of every model bin, ``bins`` the model bins table, ``min_mb`` the span threshold in
    Mb of mappable sequence (--cnv-flag-mb; None: screen.CNV_FLAG_MB; 0: off).  The excluded
    stretches (screen.excluded_segments) whose bins hold >= min_mb Mb of mappable sequence and
    whose pooled coverage ratio is <= screen.CNV_FLAG_LOSS or >= screen.CNV_FLAG_GAIN
    (screen.unexplained_cnv) are reported, largest first: the flags (at most CNV_FLAG_MAX) and
    their summed mappable Mb (2 decimals; 0 if none).  unexplained_cnv_mb is '-' (no flag)
    without a screen or with the check off.  Nothing else is changed: the call was made
    without the excluded bins."""
    from . import screen as screen_mod
    min_mb = screen_mod.CNV_FLAG_MB if min_mb is None else float(min_mb)
    if scr is None or min_mb <= 0:
        return [], "-", []
    segs = screen_mod.excluded_segments(scr, labels, bins["chrom"], bins["start"], bins["end"],
                                        bins.get("mappable"))
    hit = screen_mod.unexplained_cnv(segs, min_mb)
    return unexplained_cnv_flags(hit), round(sum(s["span"] for s in hit) / 1e6, 2), hit


def small_event_without_baseline(res, conds, D, bin_mass, auto, baseline):
    """True when no baseline correction is used and the call is a small autosomal event: its
    dosage differs from its sex's unaffected karyotype on less than SMALL_EVENT_FRAC of the
    expected autosomal fragments (``bin_mass`` (B,) expected fragments of the bins of ``D``
    (K, B); ``auto`` (B,) autosomal).  Without a baseline, reproducible build artefacts of
    single small regions (e.g. hs37d5 1q21.1 at x1.17-1.85 in 16 of 17 real libraries) look
    exactly like such events (design 7c)."""
    if baseline or conds is None or res.N <= 0:
        return False
    k = int(res.map_index)
    if conds[k].is_unaffected:
        return False
    ref = [i for i, c in enumerate(conds) if c.is_unaffected and c.sex == conds[k].sex]
    if not ref:
        return False
    D = np.asarray(D, dtype=float)
    mass = np.asarray(bin_mass, dtype=float)
    auto = np.asarray(auto, dtype=bool)
    ch = auto & (np.abs(D[k] - D[ref[0]]) > 1e-9)
    tot = float(mass[auto].sum())
    return bool(ch.any() and tot > 0 and float(mass[ch].sum()) < SMALL_EVENT_FRAC * tot)


def qc_flags(res, sc_stats, mi, call_callable, region_names=None, conds=None):
    """List of QC flag strings for the summary (``region_names``: names of the model's
    regions, for region_outlier flags; ``conds``: the karyotypes, for strong_alternative and
    mosaic_level_call; the screen flags come from ``res.screen``)."""
    flags = []
    if res.N <= 0:
        flags.append("no_fragments")
    if res.chi2.get("flag"):
        flags.append("chi2_outlier")
    if (res.nuisance_means or {}).get("p_sigma_large", 0.0) > SIGMA_FLAG_P:
        flags.append("chromosome_scale_noise")
    if not call_callable:
        flags.append("call_not_callable")
    if sc_stats.get("dedup_applied"):
        flags.append("dedup_by_position")
    if sc_stats.get("ref_fai_md5_match") is False:
        flags.append("ref_fai_md5_differs")
    tot = res.N + mi.get("dropped_fragments", 0)
    if tot > 0 and mi.get("dropped_fragments", 0) > 0.01 * tot:
        flags.append("many_zero_M_fragments")
    flags += ["region_outlier:%s" % n for n in region_outliers(res, region_names)]
    alt = strong_alternative(res, conds)
    if alt is not None:
        flags.append("strong_alternative:%s" % alt)
    if mosaic_level_call(res, conds):
        flags.append("mosaic_level_call")
    flags += screen_flags(getattr(res, "screen", None))
    return flags


def drop_reasons(sc_stats):
    """[(reason, count)] of reads and fragments not kept (read filters such as unmapped,
    low_mapq, duplicate_flag, not_proper_pair, and fragment filters such as not_unique),
    largest first."""
    out = Counter()
    out.update({k: v for k, v in sc_stats.get("read_filters", {}).items() if v})
    out.update({k: v for k, v in sc_stats.get("fragment_filters", {}).items()
                if v and k != "kept"})
    return sorted(out.items(), key=lambda kv: (-kv[1], kv[0]))


def format_reasons(reasons, top=5):
    """'low_mapq:120,unmapped:5' for the ``top`` reasons."""
    return ",".join("%s:%d" % kv for kv in reasons[:top])


def summary_row(sample, bam, build_name, conds, res, D, sc_stats, mi, region_names=None,
                rule_out_idx=None):
    """One dict per BAM for PREFIX.summary.tsv.

    Without kept fragments the posterior is the prior: no call is made (status
    ``no_fragments``, call columns NA) and ``dropped_reasons`` says why.  ``rule_out_idx``:
    indices of the karyotypes checked by the rule-out of a euploid call (rule_out; None: the
    default list RULE_OUT_DEFAULT, an empty array: none).  The columns log10_bf_vs_second,
    bf_alternative, not_excluded, n_needed_euploid, log10_bf_vs_ruleout, ruleout_alternative
    and the flag euploid_not_established (appended last) are output only: every other value is
    as without them."""
    reasons = format_reasons(drop_reasons(sc_stats)) or "-"
    if res.N <= 0:
        return dict(sample=sample, bam=bam, status="no_fragments", build=build_name, N=0,
                    level=sc_stats.get("level"), dropped_fragments=mi.get("dropped_fragments", 0),
                    dropped_reasons=reasons, qc_flags="no_fragments")
    post = np.asarray(res.post)
    k = int(res.map_index)
    order = np.argsort(-post, kind="stable")
    second = int(order[1]) if order.size > 1 else None
    male = np.array([c.sex == "M" for c in conds])
    nm = res.nuisance_means
    call_callable = bool(res.callable[k])
    eq = equivalents(D, k)
    scr = getattr(res, "screen", None)
    sc_cols = dict(screen_excluded_bins="-", screen_excluded_regions="-",
                   screen_excluded_frac="-", screen_sigma="-", screen_phi="-",
                   N_excluded_screen="-")
    if scr is not None:
        sc_cols = dict(screen_excluded_bins=scr.n_excluded_bins,
                       screen_excluded_regions=scr.n_excluded_regions,
                       screen_excluded_frac=scr.excluded_frac(), screen_sigma=scr.sigma_region,
                       screen_phi=scr.phi_region,
                       N_excluded_screen=int(mi.get("screen_excluded_fragments", 0)))
    alt = bf_alternative(res, D, k)
    ro = rule_out(res, conds, rule_out_idx, D)
    flags = qc_flags(res, sc_stats, mi, call_callable, region_names, conds)
    if ro["flag"]:
        flags.append("euploid_not_established")
    return dict(
        sample=sample, bam=bam, status="ok", build=build_name, call=conds[k].name,
        posterior=float(post[k]), call_sex=conds[k].sex, p_male=float(post[male].sum()),
        second=conds[second].name if second is not None else None,
        second_posterior=float(post[second]) if second is not None else None,
        log10_bf_call=float(res.log10_bf_vs_unaffected[k]), call_callable=call_callable,
        equivalent_to_call=",".join(conds[i].name for i in eq) or "-",
        N=int(round(res.N)), level=sc_stats.get("level"), truncated_R=sc_stats.get("truncated_R"),
        truncated_fraction=sc_stats.get("truncated_fraction"),
        eps=nm.get("eps"), epsY=nm.get("epsY"), log10_tau_finite=nm.get("log10_tau_finite"),
        p_tau_inf=nm.get("p_tau_inf"), mixture=nm.get("mixture"), p_mixture=nm.get("p_mixture"),
        mixture_partner_XY=nm.get("mixture_partner_XY"),
        sigma_c=nm.get("sigma"), p_sigma_c0=nm.get("p_sigma0"),
        chi2=res.chi2.get("stat"), chi2_df=res.chi2.get("df"), chi2_p=res.chi2.get("pvalue"),
        dropped_fragments=mi.get("dropped_fragments", 0), dropped_reasons=reasons,
        qc_flags=",".join(flags) or "-",
        log10_bf_vs_second=log10_bf_between(res, k, alt) if alt is not None else None,
        bf_alternative=conds[alt].name if alt is not None else None,
        not_excluded=ro["not_excluded"], n_needed_euploid=ro["n_needed_euploid"],
        log10_bf_vs_ruleout=ro["log10_bf_vs_ruleout"],
        ruleout_alternative=ro["ruleout_alternative"], **sc_cols)


def error_row(sample, bam, message):
    """Summary row for a BAM that failed."""
    return dict(sample=sample, bam=bam, status="error: %s" % " ".join(str(message).split()))


def dosage_scale(expected_call, expected_uniform, d_call):
    """Median over bins of expected_call / (expected_uniform * d_call): dividing
    observed / expected_uniform by it gives a relative dosage on the copies / 2 scale, in which
    the call's own expectation is close to its dosage d_call."""
    eu = np.asarray(expected_uniform, dtype=float)
    d = np.asarray(d_call, dtype=float)
    ok = (eu > 0) & (d > 0)
    if not ok.any():
        return 1.0
    return float(np.median(np.asarray(expected_call, dtype=float)[ok] / (eu[ok] * d[ok]))) or 1.0


def relative_dosage(n_b, expected_uniform, scale):
    """observed / expected at uniform dosage, divided by ``scale`` (NaN where not defined)."""
    eu = np.asarray(expected_uniform, dtype=float)
    ok = eu > 0
    return np.where(ok, np.asarray(n_b, dtype=float) / np.where(ok, eu, 1.0) / scale, np.nan)


def bin_rows(sample, bins, n_b, expected_call, expected_ref, z, expected_uniform=None,
             d_call=None, screen=None):
    """One dict per bin for PREFIX.bins.tsv (relative dosage needs expected_uniform, d_call;
    ``screen`` (B,): the screen_excluded value of every bin, see screen_status; None: 0)."""
    rows = []
    rel = np.full(len(bins["start"]), np.nan)
    if expected_uniform is not None and d_call is not None:
        rel = relative_dosage(n_b, expected_uniform,
                              dosage_scale(expected_call, expected_uniform, d_call))
    for b in range(len(bins["start"])):
        e_ref = float(expected_ref[b])
        rows.append(dict(sample=sample, chrom=str(bins["chrom"][b]), start=int(bins["start"][b]),
                         end=int(bins["end"][b]), mappable=int(bins["mappable"][b]),
                         observed=int(n_b[b]), expected_call=float(expected_call[b]),
                         expected_unaffected=e_ref,
                         ratio_unaffected=float(n_b[b]) / e_ref if e_ref > 0 else None,
                         relative_dosage=float(rel[b]), z_call=float(z[b]),
                         screen_excluded=screen[b] if screen is not None else 0))
    return rows


# ----------------------------------------------------------------------------------------------
# plot
# ----------------------------------------------------------------------------------------------

def plot_sample(path, sample, bins, n_b, expected_call, expected_uniform, d_call, conds, post,
                call_name, top=10):
    """Two-panel PNG: relative dosage per bin (observed / expected at uniform dosage, scaled so
    that diploid autosomes are at 1) with the call's expectation as a step line, and the
    posterior of the ``top`` karyotypes.  Returns the path, or None without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    scale = dosage_scale(expected_call, expected_uniform, d_call)
    ratio = relative_dosage(n_b, expected_uniform, scale)
    exp_ratio = relative_dosage(expected_call, expected_uniform, scale)
    chrom = np.asarray(bins["chrom"]).astype(str)
    x = np.arange(len(chrom))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw=dict(height_ratios=[3, 2]))
    colors = ("#4C72B0", "#DD8452")
    for i, c in enumerate(_unique_in_order(chrom)):
        sel = chrom == c
        ax1.plot(x[sel], ratio[sel], "o", ms=3, color=colors[i % 2])
        ax1.text(x[sel].mean(), 0.02, c, ha="center", va="bottom", fontsize=7,
                 transform=ax1.get_xaxis_transform())
    ax1.step(x, exp_ratio, where="mid", color="k", lw=1, label="expected under %s" % call_name)
    ax1.axhline(1.0, color="grey", lw=0.5, ls=":")
    ax1.set_ylabel("relative dosage (copies / 2)")
    ax1.set_xlabel("bin")
    ax1.set_ylim(0, max(2.2, float(np.nanmax(np.r_[ratio[np.isfinite(ratio)], 1.0])) * 1.05))
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title("%s: call %s" % (sample, call_name))
    order = np.argsort(-np.asarray(post), kind="stable")[:top]
    ax2.barh(np.arange(order.size)[::-1], np.asarray(post)[order], color="#55A868")
    ax2.set_yticks(np.arange(order.size)[::-1])
    ax2.set_yticklabels([conds[i].name for i in order], fontsize=8)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("posterior")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # "Tight layout not applied" on odd panels
        fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _unique_in_order(a):
    """Unique values of a sequence in first-appearance order."""
    seen, out = set(), []
    for v in a:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


# ----------------------------------------------------------------------------------------------
# dump
# ----------------------------------------------------------------------------------------------

def write_dump(path, arrays, chroms):
    """Write the per-fragment arrays of fragments.dump() as a compressed npz (+ JSON stats)."""
    import json
    cols = {k: v for k, v in arrays.items() if isinstance(v, np.ndarray)}
    cols["chrom_names"] = np.array(list(chroms))
    cols["reason_names"] = np.array(list(arrays.get("reasons", ())))
    if "read_reasons" in arrays:
        cols["read_reason_names"] = np.array(list(arrays["read_reasons"]))
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **cols)
    os.replace(tmp, path)
    stats = dict(arrays.get("stats", {}))
    stats.pop("options", None)
    with open(path[:-4] + ".stats.json" if path.endswith(".npz") else path + ".stats.json",
              "w") as fh:
        json.dump(stats, fh, indent=1, default=_json_default)
    return path


def _json_default(o):
    """JSON fallback for numpy scalars and other objects."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
