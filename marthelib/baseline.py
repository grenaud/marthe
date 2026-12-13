"""Per-build baseline correction learned from euploid libraries (spec_review amendment 10).

The M tables predict the share of fragments of every bin from mappability alone.  Real
libraries show reproducible departures from it: collapsed segmental duplications and
pericentromeric sequence (1q21.1, 2p11.2, 18p11.21, ...) receive more reads than their
unique-K-mer mappability predicts, other bins fewer.  The model treats such departures as
random; when they are systematic they become false microduplication / arm calls.

A baseline file holds, for one bundle (checked by its fingerprint):

* ``log_b`` (B,): a multiplicative correction b_b of the expected share of every bin, applied
  as M[s, b] <- M[s, b] * b_b (every stratum, strays included);
* ``omega2`` (R,): a per-region extra variance omega_r^2 of the region (segment) totals
  between libraries, beyond the sample's own chromosome-scale sigma_c and the counting
  noise; it enters the region-level dispersion of the model (model.region_delta,
  model._RegionDispersion);
* ``model_bins`` (B,): the bundle bins the model used (``call`` leaves out the bins inside
  the centromere acen bands unless ``--keep-centromeres``); ``log_b`` is over these bins, and
  the file is refused by a call that uses another bin set.  Files without it cover all bins.

Learning (``learn``) from libraries with known euploid karyotype (XX or XY):

1. per library l and bin b: observed n_lb and expected E_lb under the library's own
   euploid fit (sex-appropriate dosage, so X and Y bins are learned relative to the
   expectation of the library's sex and never absorb a sex-chromosome dosage); residual
   y_lb = log((n_lb + 1/2) / (E_lb + 1/2)), sampling variance s2_lb = f_l/(E_lb + 1/2) + k_l
   with f_l = (N_l + tau_l)/(1 + tau_l) the library's Dirichlet-multinomial variance
   inflation at its fitted concentration tau_l (1 if not given) and k_l its robust (MAD)
   excess variance over autosomal bins.  Y bins use
   male libraries only.
2. per bin: random-effects mean m_b of y_lb over libraries (DerSimonian-Laird
   between-library variance, then Huber-weighted iterations: one aberrant library cannot
   set the baseline) with standard error se_b.
3. empirical-Bayes shrinkage toward b = 1 with an adaptive (scale-mixture) prior: the true
   log b_b ~ sum_k pi_k N(0, s_k^2) on a fixed grid of scales s_k (0 to 0.64), the weights
   pi_k fitted by EM over autosomal bins (as in "adaptive shrinkage"); log b_b is the
   posterior mean given m_b ~ N(log b_b, se_b^2).  Most bins have tiny effects and are
   shrunk to ~0, while large, precisely measured effects (1q21.1, 2p11.2) are kept; bins
   seen in few or shallow libraries (large se_b) shrink most; bins informed by fewer than
   ``min_libs`` libraries get b = 1.  log b is clipped to +-``max_log`` and centred
   (expected-share-weighted mean 0 over autosomal bins).
4. per region (segment): after the correction, residual log ratios of region totals per
   library (library intercept removed), with sampling variance = counting variance
   (f_l / (E + 1/2), the same DM inflation the model applies) + the
   library's own chromosome-scale variance sigma_l^2 (robust, over large autosomal
   regions); omega_r^2 = the robust (Huber / DerSimonian-Laird) between-library variance
   plus the remaining squared mean (beyond its standard error).

The correction is multiplicative and learned from euploids only, so an aneuploidy in a
called sample still shows as a dosage change of 1.5 (or 0.5) relative to the baseline.
"""

import json
import os

import numpy as np

BASELINE_VERSION = 2          # 2: counting variance with the DM inflation f_l
SUFFIX = ".baseline.npz"


class BaselineError(ValueError):
    """Unusable baseline file (wrong bundle, format)."""


def default_path(bundle_npz_path):
    """<bundle>.baseline.npz next to the bundle (path with or without .npz)."""
    p = str(bundle_npz_path)
    if p.endswith(".npz"):
        p = p[:-4]
    return p + SUFFIX


# ------------------------------------------------------------------------------------------
# robust helpers
# ------------------------------------------------------------------------------------------

def _mad_var(x):
    """(1.4826 MAD)^2 of a 1-D array (0 for fewer than 3 values)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return 0.0
    return float((1.4826 * np.median(np.abs(x - np.median(x)))) ** 2)


def _weighted_median(y, w):
    """Weighted median of y (weights w > 0)."""
    o = np.argsort(y)
    cw = np.cumsum(w[o])
    return float(y[o][np.searchsorted(cw, 0.5 * cw[-1])])


def random_effects_mean(y, s2, huber=2.5, iters=10):
    """Robust random-effects mean of y with sampling variances s2.

    Returns (mean, standard error^2, between-study variance tau2).  tau2 by
    a robust start (MAD), then Huber-weighted iterations of the mean, with DerSimonian-Laird
    on winsorised values for tau2."""
    y, s2 = np.asarray(y, float), np.asarray(s2, float)
    k = y.size
    if k == 0:
        return 0.0, np.inf, 0.0
    w = 1.0 / s2
    if k == 1:
        return float(y[0]), float(s2[0]), 0.0
    m = _weighted_median(y, w)
    tau2 = max(0.0, _mad_var(y) - float(np.median(s2)))       # robust start
    for _ in range(iters):
        v = s2 + tau2
        r = (y - m) / np.sqrt(v)
        h = np.minimum(1.0, huber / np.maximum(np.abs(r), 1e-12))
        wh = h / v
        m_new = float((wh * y).sum() / wh.sum())
        # DerSimonian-Laird on winsorised values (|r| capped at the Huber constant), so a
        # single outlying library cannot inflate tau2
        yw = m + np.clip(y - m, -huber * np.sqrt(v), huber * np.sqrt(v))
        mf = float((w * yw).sum() / w.sum())
        Q = float((w * (yw - mf) ** 2).sum())
        den = w.sum() - (w ** 2).sum() / w.sum()
        tau2_new = max(0.0, (Q - (k - 1.0)) / den) if den > 0 else 0.0
        done = abs(m_new - m) < 1e-10 and abs(tau2_new - tau2) < 1e-12
        m, tau2 = m_new, tau2_new
        if done:
            break
    se2 = 1.0 / float((1.0 / (s2 + tau2)).sum())
    return m, se2, tau2


# ------------------------------------------------------------------------------------------
# learning
# ------------------------------------------------------------------------------------------

def learn(libs, bins, regions, min_libs=2, max_log=1.0, huber=2.5):
    """Learn a baseline from euploid libraries.

    ``libs``: list of dicts with ``name``, ``sex`` ("F" or "M"), ``n_b`` (B,) observed and
    ``E_b`` (B,) expected fragments per bin under the library's euploid fit and optionally
    ``f`` the DM variance inflation (N + tau) / (1 + tau) of that fit (default 1).
    ``bins``: bundle bins (``chrom`` used), ``regions`` (B,) region (segment) labels.
    Returns a dict of arrays (see the module docstring) plus diagnostics."""
    chrom = np.asarray(bins["chrom"]).astype(str)
    is_Y, is_X = chrom == "Y", chrom == "X"
    auto = ~(is_X | is_Y)
    B = chrom.size
    L = len(libs)
    if L == 0:
        raise ValueError("no libraries to learn a baseline from")
    Y = np.full((L, B), np.nan)
    S2 = np.full((L, B), np.nan)
    kappa = np.zeros(L)
    f = np.array([lib_f(lib) for lib in libs])
    for i, lib in enumerate(libs):
        n = np.asarray(lib["n_b"], float)
        E = np.asarray(lib["E_b"], float)
        if n.shape != (B,) or E.shape != (B,):
            raise ValueError("library %s: counts do not match the bundle's %d bins"
                             % (lib["name"], B))
        use = E > 0
        if lib["sex"] != "M":
            use &= ~is_Y                       # Y bins: male libraries only
        y = np.log((n + 0.5) / (E + 0.5))
        a = use & auto
        kappa[i] = max(0.0, _mad_var(y[a]) - float(np.median(f[i] / (E[a] + 0.5))))
        Y[i, use] = y[use]
        S2[i, use] = f[i] / (E[use] + 0.5) + kappa[i]
    m = np.zeros(B)
    se2 = np.full(B, np.inf)
    tau2 = np.zeros(B)
    nlib = np.isfinite(Y).sum(axis=0)
    for b in range(B):
        ok = np.isfinite(Y[:, b])
        if ok.sum() >= min_libs:
            m[b], se2[b], tau2[b] = random_effects_mean(Y[ok, b], S2[ok, b], huber)
    have = nlib >= min_libs
    a = have & auto
    pi = ash_weights(m[a], se2[a]) if a.any() else np.r_[1.0, np.zeros(len(ASH_SCALES) - 1)]
    post = np.where(have, ash_posterior_mean(m, np.where(have, se2, 1.0), pi), 0.0)
    A = float((pi * ASH_SCALES ** 2).sum())
    log_b = np.clip(post, -max_log, max_log)
    Ebar = np.nanmean(np.where(np.isfinite(Y), np.array([lib["E_b"] for lib in libs], float),
                               np.nan), axis=0)
    wa = np.where(auto & np.isfinite(Ebar), Ebar, 0.0)
    if wa.sum() > 0:
        log_b = log_b - float((wa * log_b).sum() / wa.sum())
    log_b[~have] = 0.0
    labels, omega2, sig2 = region_variance(libs, regions, log_b, is_Y, auto)
    return dict(log_b=log_b, omega2=omega2, region_labels=labels, raw_mean=m, se2=se2,
                tau2=tau2, n_libs=nlib, prior_var=A, prior_weights=pi, lib_kappa=kappa,
                lib_sigma2=sig2, lib_f=f,
                lib_names=[lib["name"] for lib in libs], lib_sexes=[lib["sex"] for lib in libs])


def lib_f(lib):
    """DM variance inflation f_l of a library dict (``f``; 1 if absent or not finite)."""
    f = lib.get("f", 1.0)
    f = 1.0 if f is None else float(f)
    if not np.isfinite(f) or f < 1.0:
        raise ValueError("library %s: variance inflation f must be >= 1 (got %r)"
                         % (lib.get("name"), f))
    return f


ASH_SCALES = np.array([0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64])


def _ash_lik(m, se2):
    """(n, K) likelihoods of m under the prior scales (m ~ N(0, s_k^2 + se2))."""
    v = ASH_SCALES[None, :] ** 2 + np.asarray(se2, float)[:, None]
    return np.exp(-0.5 * np.asarray(m, float)[:, None] ** 2 / v) / np.sqrt(2 * np.pi * v)


def ash_weights(m, se2, iters=500, null_pseudo=1.0):
    """Mixture weights pi_k of the scale-mixture prior by EM (a pseudo-count on the null
    scale s = 0 keeps the estimate conservative)."""
    lik = _ash_lik(m, se2) + 1e-300
    K = lik.shape[1]
    pi = np.full(K, 1.0 / K)
    prior = np.zeros(K)
    prior[0] = null_pseudo
    for _ in range(iters):
        r = lik * pi
        r /= r.sum(axis=1, keepdims=True)
        new = (r.sum(axis=0) + prior) / (r.shape[0] + prior.sum())
        if np.max(np.abs(new - pi)) < 1e-10:
            pi = new
            break
        pi = new
    return pi


def ash_posterior_mean(m, se2, pi):
    """Posterior mean of the true effects given estimates m with variances se2."""
    m, se2 = np.asarray(m, float), np.asarray(se2, float)
    r = _ash_lik(m, se2) * pi
    r /= np.maximum(r.sum(axis=1, keepdims=True), 1e-300)
    s2 = ASH_SCALES[None, :] ** 2
    return (r * m[:, None] * s2 / (s2 + se2[:, None])).sum(axis=1)


def region_variance(libs, regions, log_b, is_Y, auto, big_frac=0.004):
    """(labels (R,), omega2 (R,), sigma_l^2 (L,)): extra between-library variance of the
    region totals after the baseline correction (module docstring, step 4)."""
    regions = np.asarray(regions)
    labels = np.unique(regions[regions >= 0])
    R, L = labels.size, len(libs)
    Rm = (regions[None, :] == labels[:, None]).astype(float)
    reg_Y = (Rm @ is_Y.astype(float)) > 0
    reg_auto = (Rm @ (~auto).astype(float)) == 0
    b = np.exp(log_b)
    Yr = np.full((L, R), np.nan)
    V = np.full((L, R), np.nan)
    sig2 = np.zeros(L)
    for i, lib in enumerate(libs):
        n = Rm @ np.asarray(lib["n_b"], float)
        E = Rm @ (np.asarray(lib["E_b"], float) * b)
        f = lib_f(lib)
        use = E > 0
        if lib["sex"] != "M":
            use &= ~reg_Y
        tot_n, tot_E = n[use].sum(), E[use].sum()
        if tot_E <= 0:
            continue
        E = E * (tot_n / tot_E)
        y = np.log((n + 0.5) / (E + 0.5))
        big = use & reg_auto & (E >= big_frac * tot_n)
        if big.sum() >= 3:
            y = y - _weighted_median(y[big], E[big])
            sig2[i] = max(0.0, _mad_var(y[big]) - float(np.median(f / (E[big] + 0.5))))
        Yr[i, use] = y[use]
        V[i, use] = f / (E[use] + 0.5) + sig2[i]
    omega2 = np.zeros(R)
    for r in range(R):
        ok = np.isfinite(Yr[:, r])
        if ok.sum() >= 2:
            mr, se2r, t2 = random_effects_mean(Yr[ok, r], V[ok, r])
            omega2[r] = t2 + max(0.0, mr * mr - se2r)
    return labels, omega2, sig2


# ------------------------------------------------------------------------------------------
# files
# ------------------------------------------------------------------------------------------

def model_bins(bundle, keep=None):
    """Index array of the bundle bins a baseline covers: ``keep`` (the bins the model uses, see
    ``call --keep-centromeres``), or all bins."""
    if keep is None:
        return np.arange(int(bundle.n_bins), dtype=np.int64)
    return np.asarray(keep, dtype=np.int64)


def save(path, learned, bundle, meta=None, keep=None):
    """Write a baseline file for ``bundle`` (its fingerprint is stored and checked on load).

    ``keep``: index array of the bundle bins the model used when learning (None: all bins);
    ``learned["log_b"]`` is over these bins.  It is stored (``model_bins``) and a baseline is
    only applied to a call that uses the very same bins."""
    mb = model_bins(bundle, keep)
    if np.asarray(learned["log_b"]).shape != (mb.size,):
        raise ValueError("baseline has %d bins, the model %d" % (np.asarray(learned["log_b"]).size,
                                                                  mb.size))
    info = dict(version=BASELINE_VERSION, bundle_fingerprint=bundle.fingerprint,
                build=bundle.build, n_bins=int(bundle.n_bins), n_model_bins=int(mb.size),
                centromeres="kept" if mb.size == int(bundle.n_bins) else "excluded",
                libraries=list(learned.get("lib_names", [])),
                sexes=list(learned.get("lib_sexes", [])), prior_var=float(learned["prior_var"]))
    info.update(meta or {})
    arrays = {k: np.asarray(learned[k]) for k in ("log_b", "omega2", "region_labels", "raw_mean",
                                                  "se2", "tau2", "n_libs", "lib_kappa",
                                                  "lib_sigma2", "lib_f", "prior_weights")
              if k in learned}
    arrays["model_bins"] = mb
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(info)), **arrays)
    os.replace(tmp, path)
    return path


def load(path, bundle, keep=None):
    """dict(log_b (B',), omega2 (R,), region_labels (R,), meta) of a baseline file; raises
    BaselineError if it was learned for another bundle or for another set of model bins
    (``keep``, see ``save``: e.g. learned with the centromere bins and applied without them,
    or the other way round) or does not fit its bins.  Files without ``model_bins`` (made
    before the centromere exclusion) cover all bundle bins."""
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            out = {k: z[k] for k in z.files if k != "meta"}
    except (OSError, KeyError, ValueError) as exc:
        raise BaselineError("cannot read baseline %s: %s" % (path, exc))
    if meta.get("version") != BASELINE_VERSION:
        raise BaselineError("baseline %s has format %s, expected %d"
                            % (path, meta.get("version"), BASELINE_VERSION))
    if meta.get("bundle_fingerprint") != bundle.fingerprint:
        raise BaselineError("baseline %s was learned for another bundle (fingerprint %s..., "
                            "this bundle %s...): relearn it with 'marthe.py baseline'"
                            % (path, str(meta.get("bundle_fingerprint"))[:12],
                               bundle.fingerprint[:12]))
    want = model_bins(bundle, keep)
    have = np.asarray(out.get("model_bins", np.arange(int(meta.get("n_bins", -1)))),
                      dtype=np.int64)
    if not np.array_equal(have, want):
        if have.size > want.size:
            why = ("was learned with the bins inside the centromere (acen) bands, which this "
                   "call leaves out: relearn it with 'marthe.py baseline' (the default "
                   "excludes them) or call with --keep-centromeres")
        elif have.size < want.size:
            why = ("was learned without the bins inside the centromere (acen) bands, which "
                   "this call uses (--keep-centromeres): call without --keep-centromeres or "
                   "relearn it with 'marthe.py baseline --keep-centromeres'")
        else:
            why = "covers other bins than this call uses"
        raise BaselineError("baseline %s %s (%d bins, the model %d)"
                            % (path, why, have.size, want.size))
    labels = np.unique(np.asarray(bundle.bins["segment"])[want])
    labels = labels[labels >= 0]
    if out["log_b"].shape != (want.size,) or not np.array_equal(out["region_labels"], labels):
        raise BaselineError("baseline %s does not match the bundle's bins/segments" % path)
    out["meta"] = meta
    return out
