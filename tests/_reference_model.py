"""FROZEN reference copy of marthelib/model.py (before the speed rewrite).

Do not edit: tests/test_model_regression.py compares the optimised marthelib.model.infer
against this implementation.
"""
# ---- original module docstring follows ----
"""Karyotype likelihood and posterior (design.md section 7).

For karyotype k, mixture fraction c with partner k' in {XX, XY}, strays eps
(genome-wide, proportional to M) and epsY (extra Y-only stray share) and a
Dirichlet-multinomial concentration tau:

    d(b)      = (1 - c) d_k(b) + c d_k'(b)
    D_s       = sum_b d(b) M[s, b]
    pi(b|s)   = d(b) M[s, b] / D_s
    pi~(b|s)  = (1-eps-epsY) pi(b|s) + eps M[s,b]/M_s + epsY [b in Y] M[s,b]/MY_s
    p(b)      = sum_s N_s pi~(b|s) / N
    log L     = DM(n_b | tau p)     (multinomial when tau = inf)

Everything is computed with mat-vecs over strata (never a Python loop over
strata or bins).  Strata without Y-mappable positions cannot receive Y strays,
and strata whose dosage-weighted mass D_s is zero (e.g. Y-only strata in an XX
karyotype) cannot receive dosage-proportional fragments; in both cases the
missing component is dropped and the stratum's mixture renormalised, so that
sum_b pi~(b|s) = 1 for every stratum.

Arrays: Ns (S,), n_b (B,), M (S, B) dense ndarray or scipy.sparse matrix,
D (K, B) dosage = copies/2, partner_D (2, B) rows [XX, XY], is_Y (B,) bool.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2 as chi2_dist

LN20 = math.log(20.0)

DEFAULT_GRIDS = {
    "eps": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "eps_prior": None,            # None = equal weights
    "epsY": [0.0, 1e-5, 1e-4, 1e-3],
    "epsY_prior": None,
    "c": [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
    "c0_prior": 0.8,              # prior mass on c = 0 (rest split over c x partner)
    "tau": [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, np.inf],
    "tau_prior": None,
}

PARTNER_NAMES = ("XX", "XY")


# --------------------------------------------------------------------------
# Grids
# --------------------------------------------------------------------------

def _norm_log_weights(values, weights) -> np.ndarray:
    """Log of normalised prior weights (equal weights when ``weights`` is None)."""
    n = len(values)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("bad prior weights %r for grid %r" % (weights, values))
    with np.errstate(divide="ignore"):
        return np.log(w / w.sum())


@dataclass
class Grids:
    """Expanded nuisance grids with log prior weights.

    ``mix`` lists (c, partner index); ``stray`` lists (eps, epsY).
    """

    mix_c: np.ndarray
    mix_partner: np.ndarray
    mix_lp: np.ndarray
    eps: np.ndarray
    epsY: np.ndarray
    stray_lp: np.ndarray
    tau: np.ndarray
    tau_lp: np.ndarray


def make_grids(grids: Optional[dict] = None) -> Grids:
    """Expand a grid specification (defaults: DEFAULT_GRIDS) into a Grids object."""
    g = dict(DEFAULT_GRIDS)
    if grids:
        unknown = set(grids) - set(DEFAULT_GRIDS)
        if unknown:
            raise ValueError("unknown grid keys: %s" % ", ".join(sorted(unknown)))
        g.update(grids)
    eps = np.asarray(g["eps"], dtype=float)
    epsY = np.asarray(g["epsY"], dtype=float)
    if np.any(eps <= 0) or np.any(epsY < 0) or np.any(eps[:, None] + epsY[None, :] >= 1):
        raise ValueError("need eps > 0, epsY >= 0 and eps + epsY < 1")
    lp_e = _norm_log_weights(eps, g["eps_prior"])
    lp_y = _norm_log_weights(epsY, g["epsY_prior"])
    E, Y = np.meshgrid(eps, epsY, indexing="ij")
    stray_lp = (lp_e[:, None] + lp_y[None, :]).ravel()
    mix_c, mix_p, mix_lp = _mixture_grid(g["c"], g["c0_prior"])
    tau = np.asarray(g["tau"], dtype=float)
    if np.any(tau <= 0):
        raise ValueError("tau must be > 0 (use inf for the multinomial)")
    return Grids(mix_c, mix_p, mix_lp, E.ravel(), Y.ravel(), stray_lp, tau,
                 _norm_log_weights(tau, g["tau_prior"]))


def _mixture_grid(cvals, c0_prior):
    """(c, partner) combinations and log priors: c0_prior on c=0, rest equal."""
    cvals = [float(c) for c in cvals]
    if any(c < 0 or c >= 1 for c in cvals) or len(set(cvals)) != len(cvals):
        raise ValueError("c grid must hold distinct values in [0, 1)")
    nonzero = [c for c in cvals if c > 0]
    combos = [(0.0, 0)] if 0.0 in cvals else []
    combos += [(c, p) for c in nonzero for p in (0, 1)]
    w = []
    for c, _ in combos:
        if c == 0.0:
            w.append(c0_prior if nonzero else 1.0)
        else:
            rest = (1.0 - c0_prior) if 0.0 in cvals else 1.0
            w.append(rest / (2 * len(nonzero)))
    w = np.asarray(w)
    with np.errstate(divide="ignore"):
        lp = np.log(w / w.sum())
    return (np.array([c for c, _ in combos]), np.array([p for _, p in combos], dtype=int), lp)


# --------------------------------------------------------------------------
# Stratum precomputation
# --------------------------------------------------------------------------

def _rowsum(M) -> np.ndarray:
    """Row sums of a dense or sparse matrix as a 1-D array."""
    return np.asarray(M.sum(axis=1)).ravel()


def _tmul(M, W) -> np.ndarray:
    """M.T @ W as a dense ndarray (M dense or sparse)."""
    out = M.T @ W
    return np.asarray(out.todense() if sparse.issparse(out) else out)


class _Strata:
    """Sample-level quantities that do not depend on the karyotype."""

    def __init__(self, Ns, n_b, M, is_Y):
        self.M = M.tocsr() if sparse.issparse(M) else np.asarray(M, dtype=float)
        S, B = self.M.shape
        self.Ns = np.asarray(Ns, dtype=float).reshape(S)
        self.n_b = np.asarray(n_b, dtype=float).reshape(B)
        self.is_Y = np.asarray(is_Y, dtype=bool).reshape(B)
        self.N = float(self.Ns.sum())
        if np.any(self.Ns < 0) or np.any(self.n_b < 0):
            raise ValueError("negative counts")
        if abs(self.n_b.sum() - self.N) > 1e-6 * max(1.0, self.N):
            raise ValueError("sum(n_b)=%g differs from sum(Ns)=%g" % (self.n_b.sum(), self.N))
        self.Ms = _rowsum(self.M)
        if np.any((self.Ms <= 0) & (self.Ns > 0)):
            raise ValueError("strata with fragments but no mappable positions; drop them")
        self.MYs = _rowsum(self.M[:, self.is_Y]) if self.is_Y.any() else np.zeros(S)
        self.y_ok = self.MYs > 0
        self.rows_y = np.flatnonzero(self.y_ok)
        self.rows_n = np.flatnonzero(~self.y_ok)
        self.M_y = self.M[self.rows_y]
        self.M_n = self.M[self.rows_n]
        self.w0 = np.where(self.Ms > 0, self.Ns / np.where(self.Ms > 0, self.Ms, 1.0), 0.0)
        self.wY = np.where(self.y_ok, self.Ns / np.where(self.y_ok, self.MYs, 1.0), 0.0)
        self.G1 = _tmul(self.M, self.w0 * self.y_ok)
        self.G2 = _tmul(self.M, self.w0 * ~self.y_ok)
        self.GY = _tmul(self.M, self.wY) * self.is_Y


def _mixture_terms(st: _Strata, Dmix: np.ndarray, Ds: np.ndarray) -> dict:
    """Karyotype-dependent pieces of p(b) for one mixture setting.

    Dmix (K, B) dosage, Ds (S, K) = M @ Dmix.T.  Returns A1, A2 (K, B): the
    dosage term from strata with / without Y positions, and the zero-stratum
    corrections C1, C2, CY (K, B) or None when no stratum has D_s = 0.
    """
    pos = Ds > 0
    W = np.where(pos, st.Ns[:, None] / np.where(pos, Ds, 1.0), 0.0)
    A1 = Dmix * _tmul(st.M_y, W[st.rows_y]).T
    A2 = Dmix * _tmul(st.M_n, W[st.rows_n]).T
    zero = ~pos & (st.Ns[:, None] > 0)
    out = {"A1": A1, "A2": A2, "C1": None, "C2": None, "CY": None}
    if zero.any():
        rows = np.flatnonzero(zero.any(axis=1))
        Mz, z = st.M[rows], zero[rows].astype(float)
        out["C1"] = _tmul(Mz, z * (st.w0 * st.y_ok)[rows, None]).T
        out["C2"] = _tmul(Mz, z * (st.w0 * ~st.y_ok)[rows, None]).T
        out["CY"] = _tmul(Mz, z * st.wY[rows, None]).T * st.is_Y
    return out


def _shares(st: _Strata, t: dict, eps: np.ndarray, epsY: np.ndarray) -> np.ndarray:
    """p(b) for every stray setting: array (E, K, B) (E = len(eps))."""
    e = eps[:, None, None]
    y = epsY[:, None, None]
    keep = 1.0 - e - y
    pN = keep * (t["A1"] + t["A2"] / (1.0 - y))
    pN = pN + e * (st.G1 + st.G2 / (1.0 - y)) + y * st.GY
    if t["C1"] is not None:
        pN = pN + e * (t["C1"] * (1.0 / (e + y) - 1.0) + t["C2"] * (1.0 / e - 1.0 / (1.0 - y)))
        pN = pN + y * t["CY"] * (1.0 / (e + y) - 1.0)
    if st.N <= 0:
        return np.zeros_like(pN)
    return pN / st.N


# --------------------------------------------------------------------------
# Likelihood of bin totals
# --------------------------------------------------------------------------

def _loglik_from_shares(p: np.ndarray, n_b: np.ndarray, N: float, tau: float) -> np.ndarray:
    """DM (or multinomial for tau=inf) log likelihood over the last axis.

    Bins with n=0 contribute exactly 0 and are skipped; p=0 with n>0 gives -inf.
    The multinomial coefficient is omitted (same for every model).
    """
    nz = n_b > 0
    pz = p[..., nz]
    n = n_b[nz]
    impossible = np.any(pz <= 0, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if np.isinf(tau):
            ll = (n * np.log(pz)).sum(axis=-1)
        else:
            a = tau * pz
            ll = (gammaln(n + a) - gammaln(a)).sum(axis=-1)
            ll = ll + (gammaln(tau) - gammaln(N + tau))
    return np.where(impossible, -np.inf, ll)


def stratified_loglik(n_sb, M, d, eps: float = 0.0) -> float:
    """Reference stratified log likelihood sum_{s,b} n_sb log pi~(b|s) (spec eq. strat).

    ``d`` is a (B,) dosage vector; ``eps`` adds the M-proportional stray term.
    Pure numpy over a dense (S, B) table; used only in tests.
    """
    n_sb = np.asarray(n_sb, dtype=float)
    M = np.asarray(M.todense() if sparse.issparse(M) else M, dtype=float)
    d = np.asarray(d, dtype=float)
    Ds = M @ d
    with np.errstate(divide="ignore", invalid="ignore"):
        pi = (d[None, :] * M) / Ds[:, None]
        pi = (1.0 - eps) * pi + eps * M / M.sum(axis=1, keepdims=True)
        terms = np.where(n_sb > 0, n_sb * np.log(pi), 0.0)
    return float(terms.sum())


def expected_shares(Ns, M, D, is_Y, eps: float, epsY: float, c: float = 0.0,
                    partner_d=None) -> np.ndarray:
    """p(b) (K, B) for every karyotype at fixed nuisance values."""
    D = np.atleast_2d(np.asarray(D, dtype=float))
    n_fake = np.zeros(D.shape[1])
    Ns = np.asarray(Ns, dtype=float)
    n_fake[0] = Ns.sum()          # only the total is checked here
    st = _Strata(Ns, n_fake, M, is_Y)
    Dmix = D if c == 0 else (1.0 - c) * D + c * np.asarray(partner_d, dtype=float)[None, :]
    Ds = np.asarray(st.M @ Dmix.T)
    t = _mixture_terms(st, Dmix, Ds)
    return _shares(st, t, np.array([float(eps)]), np.array([float(epsY)]))[0]


def loglik_fixed(Ns, n_b, M, D, is_Y, eps: float, epsY: float = 0.0, c: float = 0.0,
                 partner_d=None, tau: float = np.inf) -> np.ndarray:
    """Collapsed log likelihood (K,) of every karyotype at fixed nuisance values."""
    D = np.atleast_2d(np.asarray(D, dtype=float))
    st = _Strata(Ns, n_b, M, is_Y)
    Dmix = D if c == 0 else (1.0 - c) * D + c * np.asarray(partner_d, dtype=float)[None, :]
    Ds = np.asarray(st.M @ Dmix.T)
    t = _mixture_terms(st, Dmix, Ds)
    p = _shares(st, t, np.array([float(eps)]), np.array([float(epsY)]))[0]
    return _loglik_from_shares(p, st.n_b, st.N, float(tau))


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------

@dataclass
class InferenceResult:
    """Posterior over karyotypes plus diagnostics (arrays indexed by karyotype k)."""

    log_post: np.ndarray
    post: np.ndarray
    log10_bf_vs_unaffected: np.ndarray
    map_index: int
    nuisance_means: Dict[str, float]
    chi2: Dict[str, object]
    expected_n_b: np.ndarray
    callable: np.ndarray
    marginal_loglik: np.ndarray
    expected_log_bf: np.ndarray = None
    map_nuisance: Dict[str, float] = field(default_factory=dict)
    ref_index: np.ndarray = None
    is_unaffected: np.ndarray = None
    N: float = 0.0


def _grid_loglik(st: _Strata, D, partner_D, G: Grids) -> np.ndarray:
    """Log likelihood over (mixture, stray, tau, k): array (J, E, T, K)."""
    K = D.shape[0]
    J, E, T = len(G.mix_c), len(G.eps), len(G.tau)
    out = np.empty((J, E, T, K))
    MD = np.asarray(st.M @ D.T)                    # (S, K)
    MP = np.asarray(st.M @ partner_D.T)            # (S, 2)
    for j in range(J):
        c, pi = G.mix_c[j], G.mix_partner[j]
        Dmix = (1.0 - c) * D + c * partner_D[pi][None, :]
        Ds = (1.0 - c) * MD + c * MP[:, pi][:, None]
        p = _shares(st, _mixture_terms(st, Dmix, Ds), G.eps, G.epsY)
        for ti, tau in enumerate(G.tau):
            out[j, :, ti, :] = _loglik_from_shares(p, st.n_b, st.N, tau)
    return out


def _default_unaffected(D, partner_D) -> np.ndarray:
    """Karyotypes whose dosage equals the XX or XY partner dosage."""
    return np.array([any(np.array_equal(row, pr) for pr in partner_D) for row in D])


def _default_ref_index(D, partner_D, is_unaff, mass) -> np.ndarray:
    """Heuristic reference: nearest unaffected karyotype by mappable-weighted L1.

    Prefer passing ``ref_index`` (config.reference_indices) explicitly.
    """
    unaff = np.flatnonzero(is_unaff)
    if unaff.size == 0:
        raise ValueError("no unaffected karyotype found; pass is_unaffected")
    dist = np.abs(D[:, None, :] - D[unaff][None, :, :]) @ mass   # (K, U)
    dist[unaff, np.arange(unaff.size)] = np.inf                  # never self
    ref = unaff[np.argmin(dist, axis=1)]
    return ref


def _effective_c(D, partner_D, G: Grids) -> np.ndarray:
    """(J, K) mixture fraction that changes the dosage: 0 when the partner's
    dosage equals karyotype k's (mixing k with itself is a no-op)."""
    same = np.array([[np.array_equal(D[k], partner_D[p]) for k in range(D.shape[0])]
                     for p in (0, 1)])                               # (2, K)
    return np.where(same[G.mix_partner], 0.0, G.mix_c[:, None])


def _mixture_lp_per_k(G: Grids, c_eff: np.ndarray) -> np.ndarray:
    """(J, K) log prior of the mixture states for each karyotype.

    Mixing karyotype k with a partner of identical dosage is a no-op, so for the
    unaffected karyotypes the c > 0 states with the same-sex partner are the
    c = 0 state again.  They get prior 0 here and the remaining (effective) c > 0
    states share 1 - P(c = 0), so that every karyotype has the same prior mass on
    "no mixture" (spec: 0.8).  Without a c = 0 state in the grid (fixed
    --contamination) the grid prior is used unchanged for every karyotype.
    """
    J, K = c_eff.shape
    w = np.exp(G.mix_lp)
    zero = G.mix_c == 0
    if not zero.any():
        return np.repeat(G.mix_lp[:, None], K, axis=1)
    w0 = float(w[zero].sum())
    W = np.repeat(w[:, None], K, axis=1)
    real = c_eff > 0                                                  # (J, K)
    W[~real & ~zero[:, None]] = 0.0                                   # no-op c > 0 states
    rest = W.sum(axis=0) - w0                                         # (K,)
    has = rest > 0
    W[:, has] *= np.where(real[:, has], (1.0 - w0) / rest[has], 1.0)
    W[np.ix_(zero, ~has)] = 1.0 / zero.sum()
    with np.errstate(divide="ignore"):
        return np.log(W)


def _nuisance_summary(lw: np.ndarray, G: Grids, c_eff: np.ndarray) -> Dict[str, float]:
    """Posterior means of the nuisance parameters from joint log weights (J,E,T,K).

    The mixture is reported as its effective value (see _effective_c).
    """
    w = np.exp(lw - logsumexp(lw))
    pe, pt = w.sum(axis=(0, 2, 3)), w.sum(axis=(0, 1, 3))
    pjk = w.sum(axis=(1, 2))                                         # (J, K)
    finite = np.isfinite(G.tau)
    lt = float((pt[finite] * np.log10(G.tau[finite])).sum() / max(pt[finite].sum(), 1e-300))
    mixed = c_eff > 0
    p_mixed = float(pjk[mixed].sum())
    p_xy = float(pjk[mixed & (G.mix_partner[:, None] == 1)].sum())
    return {
        "eps": float((pe * G.eps).sum()),
        "epsY": float((pe * G.epsY).sum()),
        "mixture": float((pjk * c_eff).sum()),
        "p_mixture": p_mixed,
        "mixture_partner_XY": p_xy / p_mixed if p_mixed > 0 else 0.0,
        "p_tau_inf": float(pt[~finite].sum()),
        "log10_tau_finite": lt,
    }


def _map_nuisance(ll_k: np.ndarray, G: Grids, mix_lp_k=None) -> Dict[str, float]:
    """MAP nuisance values for one karyotype from its (J, E, T) log likelihood.

    ``mix_lp_k`` (J,): the karyotype's mixture log prior (default: the grid's)."""
    mlp = G.mix_lp if mix_lp_k is None else mix_lp_k
    lw = ll_k + mlp[:, None, None] + G.stray_lp[None, :, None] + G.tau_lp[None, None, :]
    j, e, t = np.unravel_index(int(np.argmax(lw)), lw.shape)
    return {"mixture": float(G.mix_c[j]), "partner": int(G.mix_partner[j]),
            "eps": float(G.eps[e]), "epsY": float(G.epsY[e]), "tau": float(G.tau[t])}


def _shares_at(st: _Strata, D, partner_D, th: dict) -> np.ndarray:
    """p(b) (K, B) at one nuisance setting ``th`` (from _map_nuisance)."""
    c = th["mixture"]
    Dmix = (1.0 - c) * D + c * partner_D[th["partner"]][None, :]
    Ds = np.asarray(st.M @ Dmix.T)
    t = _mixture_terms(st, Dmix, Ds)
    return _shares(st, t, np.array([th["eps"]]), np.array([th["epsY"]]))[0]


def _n_eff(N: float, tau: float) -> float:
    """Effective number of fragments under the DM: N (1+tau) / (N+tau)."""
    if N <= 0:
        return 0.0
    return N if np.isinf(tau) else N * (1.0 + tau) / (N + tau)


def _expected_log_bf(P: np.ndarray, ref: np.ndarray, N: float, tau: float) -> np.ndarray:
    """Expected log BF of k vs ref[k] when k is true: N_eff * KL(p_k || p_ref)."""
    Q = P[ref]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P * (np.log(P) - np.log(Q)), 0.0)
    return _n_eff(N, tau) * terms.sum(axis=1)


def _pearson(n_b, p, N, tau) -> Dict[str, object]:
    """Pearson chi2 of bin totals under shares p with DM variance inflation."""
    use = p > 0
    infl = 1.0 if np.isinf(tau) else (N + tau) / (1.0 + tau)
    var = N * p * (1.0 - p) * infl
    z = np.zeros_like(p)
    ok = use & (var > 0)
    z[ok] = (n_b[ok] - N * p[ok]) / np.sqrt(var[ok])
    df = max(int(use.sum()) - 1, 0)
    stat = float((z ** 2).sum())
    pval = float(chi2_dist.sf(stat, df)) if df > 0 else 1.0
    return {"stat": stat, "df": df, "pvalue": pval, "flag": bool(pval < 1e-3), "z": z,
            "tau": float(tau)}


def infer(Ns, n_b, M, D, log_prior, partner_D, is_Y, grids: Optional[dict] = None,
          ref_index: Optional[Sequence[int]] = None,
          is_unaffected: Optional[Sequence[bool]] = None) -> InferenceResult:
    """Posterior over karyotypes with nuisance parameters integrated on grids.

    ``ref_index[k]`` is the karyotype k is compared with for callability
    (config.reference_indices); ``is_unaffected`` marks the unaffected
    karyotypes used for the Bayes factors.  Both default to a heuristic based
    on equality of dosage rows with ``partner_D``.
    """
    D = np.atleast_2d(np.asarray(D, dtype=float))
    partner_D = np.asarray(partner_D, dtype=float).reshape(2, D.shape[1])
    log_prior = np.asarray(log_prior, dtype=float).reshape(D.shape[0])
    st = _Strata(Ns, n_b, M, is_Y)
    G = make_grids(grids)
    ll = _grid_loglik(st, D, partner_D, G)                          # (J, E, T, K)
    c_eff = _effective_c(D, partner_D, G)                           # (J, K)
    mix_lp = _mixture_lp_per_k(G, c_eff)                            # (J, K)
    lth = (mix_lp[:, None, None, :] + G.stray_lp[None, :, None, None]
           + G.tau_lp[None, None, :, None])
    marg = logsumexp(ll + lth, axis=(0, 1, 2))                      # (K,)
    if st.N == 0:
        marg = np.zeros_like(marg)
        post = np.exp(log_prior) / np.exp(log_prior).sum()          # prior, exactly
        with np.errstate(divide="ignore"):
            log_post = np.log(post)
    else:
        log_post = log_prior + marg
        log_post = log_post - logsumexp(log_post)
        post = np.exp(log_post)

    is_unaff = (_default_unaffected(D, partner_D) if is_unaffected is None
                else np.asarray(is_unaffected, dtype=bool))
    mass = np.asarray(st.M.sum(axis=0)).ravel()
    ref = (_default_ref_index(D, partner_D, is_unaff, mass) if ref_index is None
           else np.asarray(ref_index, dtype=int))
    best_unaff = np.max(marg[is_unaff])
    log10_bf = (marg - best_unaff) / math.log(10.0)

    k_map = int(np.argmax(log_post))
    th = _map_nuisance(ll[..., k_map], G, mix_lp[:, k_map])
    P = _shares_at(st, D, partner_D, th)
    elbf = _expected_log_bf(P, ref, st.N, th["tau"])
    return InferenceResult(
        log_post=log_post, post=post, log10_bf_vs_unaffected=log10_bf, map_index=k_map,
        nuisance_means=_nuisance_summary(ll + lth + log_prior[None, None, None, :], G, c_eff),
        chi2=_pearson(st.n_b, P[k_map], st.N, th["tau"]),
        expected_n_b=st.N * P[k_map], callable=elbf > LN20, marginal_loglik=marg,
        expected_log_bf=elbf, map_nuisance=th, ref_index=ref, is_unaffected=is_unaff,
        N=st.N)
