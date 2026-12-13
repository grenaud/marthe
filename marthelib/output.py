"""Output tables and plots of ``marthe.py call`` (design section 1).

Files written per run (PREFIX given by ``--out``):

* ``PREFIX.marthe.tsv``   one row per (sample, karyotype): prior, posterior, log10 BF against the
  best unaffected karyotype, expected log10 BF, callable / testable flags.
* ``PREFIX.summary.tsv``  one row per BAM: call, posterior, runner-up, P(male), N fragments, build,
  nuisance posterior means (eps, epsY, tau, mixture = contamination or mosaicism), QC flags.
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
                   "qc_flags")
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
SMALL_EVENT_FRAC = 0.01       # small_event_without_baseline: the call changes less than this
#                               share of the expected autosomal fragments (and no baseline)
MOSAIC_FLAG_P = 0.5           # mosaic_level_call: P(c > 0 | call) above this ...
MOSAIC_FLAG_C = 0.15          # ... and E[c_eff | call] at least this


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


def summary_row(sample, bam, build_name, conds, res, D, sc_stats, mi, region_names=None):
    """One dict per BAM for PREFIX.summary.tsv.

    Without kept fragments the posterior is the prior: no call is made (status
    ``no_fragments``, call columns NA) and ``dropped_reasons`` says why."""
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
        qc_flags=",".join(qc_flags(res, sc_stats, mi, call_callable, region_names, conds)) or "-",
        **sc_cols)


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
