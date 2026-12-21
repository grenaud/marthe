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
from scipy.special import digamma, gammaln, logsumexp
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
    # region-level (chromosome-scale) dispersion sigma_c (only used when infer() gets
    # ``regions``); [0.0] = off (the original model).  DISPERSION_GRIDS is the call default.
    "sigma": [0.0],
    "sigma_prior": None,
}

# sigma_c grid and prior used by ``marthe.py call`` (see region_delta): a point mass of 0.3
# on sigma_c = 0, the rest spread evenly on a roughly log-spaced grid up to 0.3 (very noisy
# libraries, e.g. Oase, sit at the top of the grid)
DISPERSION_GRIDS = {
    "sigma": [0.0, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3],
    "sigma_prior": [0.3] + [0.07] * 10,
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
    sigma: np.ndarray = field(default_factory=lambda: np.zeros(1))
    sigma_lp: np.ndarray = field(default_factory=lambda: np.zeros(1))
    # the epsY grid itself (Y,), its log prior weights (Y,) and the epsY index of every stray
    # setting (E,) (stray settings are eps-major: e = i_eps * Y + i_epsY)
    epsY_values: np.ndarray = None
    epsY_lp: np.ndarray = None
    epsY_index: np.ndarray = None
    # the eps part of stray_lp (E,): stray_lp = stray_eps_lp + epsY_lp[epsY_index] (used with
    # per-karyotype epsY prior weights, infer(..., epsY_prior_k=...))
    stray_eps_lp: np.ndarray = None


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
    sigma = np.asarray(g["sigma"], dtype=float).ravel()
    if sigma.size == 0 or np.any(sigma < 0) or np.unique(sigma).size != sigma.size:
        raise ValueError("sigma grid must hold distinct values >= 0")
    return Grids(mix_c, mix_p, mix_lp, E.ravel(), Y.ravel(), stray_lp, tau,
                 _norm_log_weights(tau, g["tau_prior"]), sigma,
                 _norm_log_weights(sigma, g["sigma_prior"]), epsY, lp_y,
                 np.tile(np.arange(epsY.size), eps.size), np.repeat(lp_e, epsY.size))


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
# Likelihood on the nuisance grid (fast path of infer)
#
# The grid has J mixture states x E stray settings x T concentrations x K
# karyotypes (13 x 20 x 10 x ~200 by default).  Evaluating every point costs
# two lnGamma per bin, so infer() evaluates exactly only the points that can
# matter; the result is the same as evaluating everything (tests/
# test_model_regression.py compares with the frozen original implementation,
# tests/_reference_model.py).
#
#   * Exact pruning.  g(n, a) = lnGamma(n + a) - lnGamma(a) = sum_{i<n} log(a + i)
#     is concave in a, so for fixed tau the DM log likelihood
#     L(p) = sum_b g(n_b, tau p_b) - g(N, tau) is concave in p and lies below its
#     tangent plane at any anchor p0:  L(p) <= L(p0) + sum_b G_b (p_b - p0_b),
#     G_b = tau (psi(n_b + tau p0_b) - psi(tau p0_b))  (n_b / p0_b for tau = inf).
#     p(j, e, k) is linear in the karyotype terms (A1, A2, ...), so the bound of
#     every grid point needs only inner products of G with those terms.
#     Anchors: one per karyotype (c = 0, middle stray setting), then one per
#     (karyotype, tau) at the best bounded point of the tau slice.  A point is
#     evaluated unless its bound plus log prior weight is more than
#     _PRUNE_NATS below the best exactly evaluated point of its karyotype, and
#     below the best point of each conditioning set of a conditional summary
#     (mixed states, mixed with an XY partner, finite tau: _nuisance_summary)
#     under the joint weights.  Unevaluated points get ll = -inf; the mass they
#     could carry is below J*E*T*exp(-_PRUNE_NATS) ~ 1e-14 of every sum the
#     results are made of, far below their floating-point noise.
#   * Exact values (_dm_cols): lnGamma differences for bins with n > _SMALL_N;
#     n log tau + n log p + log prod_{i=1}^{n-1} (1 + i/(tau p)) for smaller n
#     (the n log p part is shared by all tau).  When most bins have
#     n > _SMALL_N (larger N) all bins use lnGamma differences, summed in the
#     same (sequential) order as _loglik_from_shares, and p is computed with
#     the same operations as _shares: the values are then bit-identical to the
#     original implementation, which matters because the log likelihood is
#     ~1e7 at N = 1e6 and its own rounding noise ~1e-8.
#   * Layout: shares are (E, bins, K) blocks or (bins, points) batches, so that
#     the elementwise work runs over long contiguous arrays.
# --------------------------------------------------------------------------

_PRUNE_NATS = 40.0
_SMALL_N = 8
_GEMM_CHUNK = 4_000_000          # max elements of one stacked weight matrix (S x jc*K)


class _BinPlan:
    """Bins with fragments in evaluation order, then the empty bins.

    Order: n > _SMALL_N (lnGamma differences), 2 <= n <= _SMALL_N sorted by
    decreasing n (rising-factorial products), n == 1, n == 0.  When most bins
    with fragments have n > _SMALL_N (or counts are not integers), all of them
    use lnGamma differences in their natural order: the sums over bins are then
    computed exactly as in _loglik_from_shares, which matters at large N where
    the log likelihood is ~1e7 and its rounding noise ~1e-9.
    """

    def __init__(self, n_b: np.ndarray):
        idx = np.arange(n_b.size)
        integer = bool(np.all(n_b == np.round(n_b)))
        pos = n_b > 0
        if integer and np.count_nonzero(n_b > _SMALL_N) < 0.5 * np.count_nonzero(pos):
            large = idx[n_b > _SMALL_N]
            small = idx[(n_b > 1) & (n_b <= _SMALL_N)]
            small = small[np.argsort(-n_b[small], kind="stable")]
            ones = idx[n_b == 1]
        else:
            large, small, ones = idx[pos], idx[:0], idx[:0]
        self.order = np.concatenate([large, small, ones, idx[~pos]])
        self.inv = np.argsort(self.order)
        self.BL, self.BS, self.B1 = large.size, small.size, ones.size
        self.Bz = self.BL + self.BS + self.B1
        self.n = n_b[self.order[:self.Bz]]
        self.nc = self.n[:, None]                                  # column vector
        nS = self.n[self.BL:self.BL + self.BS]
        top = int(nS.max()) if nS.size else 1
        self.cS = [int((nS > i).sum()) for i in range(1, top)]   # bins with n > i
        self.Nso = float(self.n[self.BL:].sum())


class _Work:
    """Reusable scratch arrays (fresh large numpy allocations cost page faults)."""

    def __init__(self):
        self._bufs = {}

    def get(self, name: str, shape) -> np.ndarray:
        n = int(np.prod(shape))
        buf = self._bufs.get(name)
        if buf is None or buf.size < n:
            buf = self._bufs[name] = np.empty(max(n, 1))
        return buf[:n].reshape(shape)


def _binsum(x: np.ndarray) -> np.ndarray:
    """Sequential sum over the bin axis (-2) of x (..., Bz, C), as numpy sums the
    bins in _loglik_from_shares (bin axis outermost in memory there)."""
    if x.shape[-1] == 1 or not x.flags.c_contiguous:
        return np.cumsum(x, axis=-2)[..., -1, :]
    return x.sum(axis=-2)


class _ColBatch:
    """Shares X (..., Bz, C) of a batch of grid points (bins in plan order on axis
    -2, points on the last axis) plus the tau-independent pieces of their exact
    log likelihood (see _dm_cols).  Scratch arrays live in ``ws``."""

    def __init__(self, X: np.ndarray, plan: _BinPlan, need_inf: bool, ws: _Work,
                 tag: str = ""):
        self.plan, self.ws, self.tag = plan, ws, tag
        self.imp = np.any(X <= 0, axis=-2)                 # impossible points: -inf
        if self.imp.any():
            np.moveaxis(X, -2, -1)[self.imp] = 1.0         # placeholder (finite logs)
        self.X = X
        lo = plan.BL
        self.logX = np.log(X, out=ws.get(tag + "logX", X.shape)) if need_inf else None
        self.Lso = self.inv = None
        if plan.BS + plan.B1:
            if need_inf:
                lso = self.logX[..., lo:, :]
            else:
                lso = np.log(X[..., lo:, :], out=ws.get(tag + "lso", X[..., lo:, :].shape))
            self.Lso = np.einsum("...bc,b->...c", lso, plan.n[lo:])   # sum n log p, n <= _SMALL_N
            sm = X[..., lo:lo + plan.BS, :]
            self.inv = np.divide(1.0, sm, out=ws.get(tag + "inv", sm.shape))

    def take(self, mask: np.ndarray) -> "_ColBatch":
        """The points selected by ``mask`` (the shape of X without the bin axis) as
        a 2-D batch (Bz, R), points in C order of the mask."""
        ws, t = self.ws, self.tag + "take_"
        out = _ColBatch.__new__(_ColBatch)
        out.plan, out.ws, out.tag, out.imp = self.plan, ws, t, self.imp[mask]

        def sub(x):
            return None if x is None else np.moveaxis(x, -2, 0)[:, mask]
        out.X, out.logX, out.inv = sub(self.X), sub(self.logX), sub(self.inv)
        out.Lso = None if self.Lso is None else self.Lso[mask]
        return out


def _dm_cols(cb: _ColBatch, tau: float, N: float) -> np.ndarray:
    """Exact DM (multinomial for tau = inf) log likelihood of every point of a batch.

    Same quantity as _loglik_from_shares:  sum_b g(n_b, tau p_b) - g(N, tau),
    g(n, a) = lnGamma(n + a) - lnGamma(a), with
      * n > _SMALL_N:       g by lnGamma differences;
      * 1 <= n <= _SMALL_N: g = n log tau + n log p + log prod_{i=1}^{n-1} (1 + i / (tau p)).
    Returns an array of the shape of X without the bin axis.
    """
    plan, ws, X = cb.plan, cb.ws, cb.X
    if np.isinf(tau):
        t = np.multiply(cb.logX, plan.nc, out=ws.get("t", X.shape))
        out = _binsum(t)
    else:
        out = np.zeros(cb.imp.shape)
        if plan.BL:
            xl = X[..., :plan.BL, :]
            a = np.multiply(xl, tau, out=ws.get("a", xl.shape))
            t = np.add(a, plan.nc[:plan.BL], out=ws.get("t", xl.shape))
            gammaln(t, out=t)
            t -= gammaln(a, out=a)
            out += _binsum(t)
        if plan.BS + plan.B1:
            out += cb.Lso + plan.Nso * math.log(tau)
        if plan.BS:
            x = np.multiply(cb.inv, 1.0 / tau, out=ws.get("x", cb.inv.shape))
            c2 = plan.cS[1] if len(plan.cS) > 1 else 0         # bins with n >= 3 come first
            if c2:
                rp = np.add(x[..., :c2, :], 1.0, out=ws.get("rp", x[..., :c2, :].shape))
                y = ws.get("y", rp.shape)
                for i, c in enumerate(plan.cS[1:], start=2):
                    yc = np.multiply(x[..., :c, :], float(i), out=y[..., :c, :])
                    yc += 1.0
                    rp[..., :c, :] *= yc
                out += np.log(rp, out=rp).sum(axis=-2)
            if c2 < plan.BS:                                   # n == 2: log(1 + x)
                x2 = x[..., c2:, :]
                out += np.log1p(x2, out=x2).sum(axis=-2)
        out += gammaln(tau) - gammaln(N + tau)
    out[cb.imp] = -np.inf
    return out


def _dm_grad(X: np.ndarray, tau: float, plan: _BinPlan) -> np.ndarray:
    """d/dp_b of the DM log likelihood at the points X (Bz, C) (see _dm_cols)."""
    if np.isinf(tau):
        return plan.nc / X
    a = tau * X
    return tau * (digamma(a + plan.nc) - digamma(a))


class _GridTerms:
    """Karyotype-dependent pieces of p(b) for every mixture state, bins in plan order.

    p(j, e, k) = [keep_e (A1 + A2 / (1 - y_e)) + gE_e + gY_e + corrections] / N,
    as in _shares; A1, A2 (J, B, K); the zero-stratum corrections C1, C2, CY
    (J, B, K) are None when no (state, karyotype) has a stratum with D_s = 0.
    """

    def __init__(self, st: _Strata, D: np.ndarray, partner_D: np.ndarray, G: Grids,
                 plan: _BinPlan):
        o = plan.order
        K, B = D.shape
        J = len(G.mix_c)
        self.N, self.plan, self.J, self.K, self.B = st.N, plan, J, K, B
        MD = np.asarray(st.M @ D.T)                    # (S, K)
        MP = np.asarray(st.M @ partner_D.T)            # (S, 2)
        self.A1 = np.empty((J, B, K))
        self.A2 = np.empty((J, B, K)) if st.rows_n.size else None
        self.C1 = self.C2 = self.CY = None
        dense = not sparse.issparse(st.M)
        pairs = [(np.ascontiguousarray(st.M_y.T) if dense else st.M_y, st.rows_y, self.A1)]
        if st.rows_n.size:
            pairs.append((np.ascontiguousarray(st.M_n.T) if dense else st.M_n, st.rows_n, self.A2))
        S = max(st.M.shape[0], 1)
        jc = max(1, min(J, _GEMM_CHUNK // max(S * K, 1)))
        for j0 in range(0, J, jc):
            js = range(j0, min(J, j0 + jc))
            Ds = np.empty((MD.shape[0], len(js) * K))                     # (S, jc*K)
            for i, j in enumerate(js):                                    # as in the reference
                c, blk = G.mix_c[j], Ds[:, i * K:(i + 1) * K]
                if c == 0:
                    blk[...] = MD                     # == 1.0 * MD + 0.0 * MP exactly
                else:
                    np.multiply(MD, 1.0 - c, out=blk)
                    blk += c * MP[:, G.mix_partner[j]][:, None]
            pos = Ds > 0
            allpos = bool(pos.all())
            W = (np.divide(st.Ns[:, None], Ds, out=Ds) if allpos else
                 np.divide(st.Ns[:, None], Ds, out=np.zeros_like(Ds), where=pos))
            for Mr, rows, A in pairs:
                Wr = W if rows.size == W.shape[0] else W[rows]
                U = Mr @ Wr if dense else _tmul(Mr, Wr)                  # (B, jc*K)
                for i, j in enumerate(js):
                    c, pi = G.mix_c[j], G.mix_partner[j]
                    Dmix = (1.0 - c) * D + c * partner_D[pi][None, :]
                    A[j] = (Dmix.T * U[:, i * K:(i + 1) * K])[o]
            if not allpos:
                zero = ~pos & (st.Ns[:, None] > 0)
                if zero.any():
                    self._corrections(st, zero, js, K, J, B, o)
        self.G1, self.G2, self.GY = st.G1[o], st.G2[o], st.GY[o]
        self.eps, self.y = G.eps, G.epsY
        self.keep = 1.0 - G.eps - G.epsY
        self.oy = 1.0 - G.epsY
        e, y = G.eps[:, None], G.epsY[:, None]
        self.gE = e * (self.G1 + self.G2 / (1.0 - y))                     # (E, B)
        self.gY = y * self.GY
        if self.C1 is not None:
            e, y = G.eps, G.epsY
            self.c1 = 1.0 / (e + y) - 1.0
            self.c2 = 1.0 / e - 1.0 / (1.0 - y)
            self.cy = 1.0 / (e + y) - 1.0

    def _corrections(self, st, zero, js, K, J, B, o):
        """Zero-stratum corrections (see _mixture_terms) for the states ``js``."""
        if self.C1 is None:
            self.C1, self.C2, self.CY = (np.zeros((J, B, K)) for _ in range(3))
        isY = st.is_Y[o][:, None]
        for i, j in enumerate(js):
            z = zero[:, i * K:(i + 1) * K]
            if not z.any():
                continue
            rows = np.flatnonzero(z.any(axis=1))
            Mz, zf = st.M[rows], z[rows].astype(float)
            self.C1[j] = _tmul(Mz, zf * (st.w0 * st.y_ok)[rows, None])[o]
            self.C2[j] = _tmul(Mz, zf * (st.w0 * ~st.y_ok)[rows, None])[o]
            self.CY[j] = _tmul(Mz, zf * st.wY[rows, None])[o] * isY

    def block(self, j: int, out: np.ndarray) -> np.ndarray:
        """Shares of all (e, k) of mixture state j: out (E, nb, K) (nb = out.shape[1]).

        Same operations, in the same order, as _shares (bit-identical values)."""
        nb = out.shape[1]
        if self.N <= 0:
            out[...] = 0.0
            return out
        A1 = self.A1[j, :nb]
        for e in range(out.shape[0]):
            P = out[e]
            if self.A2 is not None:
                np.divide(self.A2[j, :nb], self.oy[e], out=P)
                P += A1
                P *= self.keep[e]
            else:
                np.multiply(A1, self.keep[e], out=P)
            P += self.gE[e, :nb, None]
            P += self.gY[e, :nb, None]
            if self.C1 is not None:
                P += self.eps[e] * (self.C1[j, :nb] * self.c1[e] + self.C2[j, :nb] * self.c2[e])
                P += self.y[e] * self.CY[j, :nb] * self.cy[e]
            P /= self.N
        return out

    def cols(self, j, e, k, nb: Optional[int] = None) -> np.ndarray:
        """Shares of the grid points (j[r], e[r], k[r]): array (nb, R) (nb defaults to Bz).

        Same operations, in the same order, as _shares (bit-identical values)."""
        nb = self.plan.Bz if nb is None else nb
        j, e, k = np.asarray(j), np.asarray(e), np.asarray(k)
        if self.N <= 0:
            return np.zeros((nb, k.size))
        p = self.A1[j, :nb, k]                                            # (R, nb)
        if self.A2 is not None:
            p = p + self.A2[j, :nb, k] / self.oy[e][:, None]
        p *= self.keep[e][:, None]
        p += self.gE[e, :nb]
        p += self.gY[e, :nb]
        if self.C1 is not None:
            ee, yy = self.eps[e][:, None], self.y[e][:, None]
            p += ee * (self.C1[j, :nb, k] * self.c1[e][:, None]
                       + self.C2[j, :nb, k] * self.c2[e][:, None])
            p += yy * self.CY[j, :nb, k] * self.cy[e][:, None]
        p /= self.N
        return np.ascontiguousarray(p.T)

    def region_counts(self, Rm: np.ndarray) -> np.ndarray:
        """Expected region totals N p_r of every (j, e, k): array (J, E, K, R).

        ``Rm`` (R, B): 0/1 region membership of the bins in plan order.  p_r is the
        sum of p_b over the region's bins (same linear terms as block())."""
        R = Rm.shape[0]

        def rs(X):                                          # (J, B, K) -> (J, K, R)
            return None if X is None else np.ascontiguousarray(np.swapaxes(np.matmul(Rm, X), 1, 2))
        A1, A2, C1, C2, CY = (rs(x) for x in (self.A1, self.A2, self.C1, self.C2, self.CY))
        gam = (self.gE + self.gY) @ Rm.T                                  # (E, R)
        E = len(self.keep)
        out = np.empty((self.J, E, self.K, R))
        for e in range(E):
            P = A1 if A2 is None else A1 + A2 / self.oy[e]
            P = P * self.keep[e] + gam[e]
            if C1 is not None:
                P = P + self.eps[e] * (C1 * self.c1[e] + C2 * self.c2[e])
                P = P + self.y[e] * CY * self.cy[e]
            out[:, e] = P
        return out

    def inner(self, Gr: np.ndarray) -> np.ndarray:
        """sum_b Gr[t, b, k] p_b(j, e, k) for every grid point: array (J, E, T, K)."""
        T, Bz, K = Gr.shape

        def ip(X):                                          # (J, B, K) -> (J, 1, T, K)
            return np.stack([np.einsum("jbk,bk->jk", X[:, :Bz], Gr[t]) for t in range(T)],
                            axis=1)[:, None]

        keep, oy = self.keep[None, :, None, None], self.oy[None, :, None, None]
        out = ip(self.A1)
        if self.A2 is not None:
            out = out + ip(self.A2) / oy
        out = out * keep
        gam = self.gE[:, :Bz] + self.gY[:, :Bz]                            # (E, Bz)
        out = out + np.stack([gam @ Gr[t] for t in range(T)], axis=1)[None]
        if self.C1 is not None:
            e = self.eps[None, :, None, None]
            y = self.y[None, :, None, None]
            out = out + e * (ip(self.C1) * self.c1[None, :, None, None]
                             + ip(self.C2) * self.c2[None, :, None, None])
            out = out + y * ip(self.CY) * self.cy[None, :, None, None]
        return out / self.N if self.N > 0 else np.zeros_like(out)


def _anchor_bound(tm: _GridTerms, ja: np.ndarray, ea: np.ndarray, taus: np.ndarray,
                  need: np.ndarray, ws: _Work):
    """Tangent bounds from anchors: anchor (ja[t, k], ea[t, k]) serves the tau_t slice
    of karyotype k, for (t, k) with ``need``.

    Returns the exact values L0 (T, K) at the anchors (-inf where not needed)
    and the bound UB (J, E, T, K) (+inf where there is no usable anchor).
    """
    plan = tm.plan
    T, K = need.shape
    L0 = np.full((T, K), -np.inf)
    Gr = np.zeros((T, plan.Bz, K))
    off = np.zeros((T, K))
    ok = np.zeros((T, K), bool)
    same = bool(np.all(ja == ja[:1]) and np.all(ea == ea[:1]))
    X_all = tm.cols(ja[0], ea[0], np.arange(K)) if same else None
    for t, tau in enumerate(taus):
        idx = np.flatnonzero(need[t])
        if not idx.size:
            continue
        X = X_all[:, idx] if same else tm.cols(ja[t, idx], ea[t, idx], idx)
        good = np.all(X > 0, axis=0)
        idx, X = idx[good], X[:, good]
        if not idx.size:
            continue
        ok[t, idx] = True
        L0[t, idx] = _dm_cols(_ColBatch(X.copy(), plan, np.isinf(tau), ws, "anc_"), tau, tm.N)
        g = _dm_grad(X, tau, plan)
        Gr[t][:, idx] = g
        off[t, idx] = L0[t, idx] - (g * X).sum(axis=0)
    with np.errstate(invalid="ignore"):
        UB = off[None, None] + tm.inner(Gr)
    UB[:, :, ~ok] = np.inf                                                # no bound
    return L0, UB


def _eval_points(tm: _GridTerms, G: Grids, ll: np.ndarray, done: np.ndarray,
                 todo: np.ndarray, ws: _Work):
    """Evaluate the grid points ``todo`` (J, E, T, K) exactly into ``ll``; mark them in
    ``done`` (with any extra points evaluated on the way)."""
    plan, N = tm.plan, tm.N
    E, K = todo.shape[1], todo.shape[3]
    tinf = np.isinf(G.tau)
    # evaluating unneeded points of a block vs gathering the needed ones: lnGamma
    # evaluations are expensive, the small-count path is cheap
    full = 0.9 if plan.BL > plan.BS + plan.B1 else 0.5
    for j in range(todo.shape[0]):
        sj = todo[j]                                                      # (E, T, K)
        need = sj.any(axis=1)                                             # (E, K)
        nneed = np.count_nonzero(need)
        if not nneed:
            continue
        need_inf = bool(np.any(sj[:, tinf, :]))
        if nneed >= 0.5 * need.size:          # whole block: no gathering, extra points are harmless
            X = tm.block(j, ws.get("X", (E, plan.Bz, K)))
            cb = _ColBatch(X, plan, need_inf, ws)
            for t, tau in enumerate(G.tau):
                r = sj[:, t, :]
                nr = np.count_nonzero(r)
                if nr == 0:
                    continue
                if nr >= full * r.size:
                    ll[j, :, t, :] = _dm_cols(cb, tau, N)
                    done[j, :, t, :] = True
                else:
                    e_idx, k_idx = np.nonzero(r)
                    ll[j, e_idx, t, k_idx] = _dm_cols(cb.take(r), tau, N)
                    done[j, e_idx, t, k_idx] = True
        else:
            e_idx, k_idx = np.nonzero(need)
            cb = _ColBatch(tm.cols(np.full(e_idx.size, j), e_idx, k_idx), plan, need_inf, ws)
            sel = sj[e_idx, :, k_idx]                                    # (R, T)
            for t, tau in enumerate(G.tau):
                r = sel[:, t]
                nr = np.count_nonzero(r)
                if nr == 0:
                    continue
                sub = cb if nr == r.size else cb.take(r)
                ll[j, e_idx[r], t, k_idx[r]] = _dm_cols(sub, tau, N)
                done[j, e_idx[r], t, k_idx[r]] = True


def _grid_loglik(st: _Strata, D, partner_D, G: Grids, lth: Optional[np.ndarray] = None,
                 prune: bool = True, log_prior: Optional[np.ndarray] = None,
                 groups: Sequence[np.ndarray] = (), ext: Optional[dict] = None):
    """Log likelihood over (mixture, stray, tau, k): array (J, E, T, K), and the terms.

    ``lth`` (J, E, T, K): log prior weights of the grid points.  With ``prune``
    (and lth given), a point is evaluated only if it can carry more than
    exp(-_PRUNE_NATS) of the posterior mass of its karyotype or of any of the
    point sets ``groups`` (boolean arrays broadcastable to (J, E, T, K)) under
    the joint weights ll + lth + log_prior[k]; the groups are the conditioning
    sets of conditional summaries (see _nuisance_summary).  Points not
    evaluated get -inf (see the section comment); points with lth = -inf are
    never evaluated.

    ``ext`` (evidence split, see infer): a dict with ``blocks``, a list of (J, E) integer
    block labels; the returned ll is unchanged and ext["ll"] receives a copy in which
    every block of every karyotype is also evaluated relative to the block's own best
    point (_extend_grid_blocks).
    """
    K = D.shape[0]
    J, E, T = len(G.mix_c), len(G.eps), len(G.tau)
    plan = _BinPlan(st.n_b)
    tm = _GridTerms(st, D, partner_D, G, plan)
    if st.N <= 0:
        if ext is not None:
            ext["ll"] = np.zeros((J, E, T, K))
        return np.zeros((J, E, T, K)), tm
    ll = np.full((J, E, T, K), -np.inf)
    todo = np.ones((J, E, T, K), bool) if lth is None else np.isfinite(lth)
    done = np.zeros((J, E, T, K), bool)
    ws = _Work()
    if not (prune and lth is not None):
        _eval_points(tm, G, ll, done, todo, ws)
        if ext is not None:
            ext["ll"] = ll.copy()
        return ll, tm
    zero = np.flatnonzero(G.mix_c == 0)
    j0 = int(zero[0]) if zero.size else 0
    e0 = int(np.lexsort((np.abs(np.log(G.eps) - np.median(np.log(G.eps))), G.epsY))[0])
    # round A: one anchor per karyotype
    L0, UB = _anchor_bound(tm, np.full((T, K), j0), np.full((T, K), e0), G.tau,
                           np.ones((T, K), bool), ws)
    ll[j0, e0] = L0
    done[j0, e0] = True
    # round B: one anchor per (karyotype, tau) at the best bounded point, for the
    # tau slices that round A cannot rule out entirely
    with np.errstate(invalid="ignore"):
        lub = (UB + lth).reshape(J * E, T, K)
        best = np.argmax(lub, axis=0)                                     # (T, K)
        mA = np.max(L0 + lth[j0, e0], axis=0)                             # (K,)
        needB = np.take_along_axis(lub, best[None], axis=0)[0] >= mA - _PRUNE_NATS
    jb, eb = best // E, best % E
    L1, UB1 = _anchor_bound(tm, jb, eb, G.tau, needB, ws)
    tt, kb = np.nonzero(needB)
    ll[jb[tt, kb], eb[tt, kb], tt, kb] = L1[tt, kb]
    done[jb[tt, kb], eb[tt, kb], tt, kb] = True
    np.minimum(UB, UB1, out=UB)
    # per-karyotype pruning
    with np.errstate(invalid="ignore"):
        m = np.max(np.where(done, ll + lth, -np.inf), axis=(0, 1, 2))     # (K,)
        todo &= ~done & (UB + lth >= m - _PRUNE_NATS)
    _eval_points(tm, G, ll, done, todo, ws)
    # conditioning sets of the summaries: pruning relative to each set's best point
    if len(groups):
        lpk = np.zeros(K) if log_prior is None else np.asarray(log_prior, dtype=float)
        ok = np.isfinite(lth)
        with np.errstate(invalid="ignore"):
            ub = UB + lth + lpk
            lw = ll + lth + lpk
        for g in groups:
            Q = np.broadcast_to(g, ll.shape) & ok
            if not Q.any():
                continue
            open_ = Q & ~done
            mq = np.max(lw[Q & done], initial=-np.inf)
            i = np.argmax(np.where(open_, ub, -np.inf))
            if open_.flat[i] and ub.flat[i] > mq:          # make sure the set's best is exact
                one = np.zeros_like(done)
                one.flat[i] = True
                _eval_points(tm, G, ll, done, one, ws)
                with np.errstate(invalid="ignore"):
                    lw = ll + lth + lpk
                mq = max(mq, lw.flat[i])
            extra = Q & ~done & (ub >= mq - _PRUNE_NATS)
            if extra.any():
                _eval_points(tm, G, ll, done, extra, ws)
                with np.errstate(invalid="ignore"):
                    lw = ll + lth + lpk
    if ext is not None:
        ll_x, done_x = ll.copy(), done.copy()
        _extend_grid_blocks(tm, G, ll_x, done_x, UB, lth, ext.get("blocks", ()), ws)
        ext["ll"] = ll_x
    return ll, tm


def _block_masks(labels: np.ndarray, shape) -> list:
    """Boolean masks (broadcastable to ``shape`` (J, E, T, K)) of the blocks of a (J, E)
    integer label array."""
    lab = np.asarray(labels)[:, :, None, None]
    return [lab == b for b in np.unique(lab)]


def _extend_grid_blocks(tm: "_GridTerms", G: Grids, ll: np.ndarray, done: np.ndarray,
                        UB: np.ndarray, lth: np.ndarray, blocks, ws: "_Work"):
    """Evidence split: evaluate (in place, into ``ll`` / ``done``) every point of each block
    (a set of (mixture, stray) states, e.g. one epsY value) whose bound is within
    _PRUNE_NATS of the best evaluated point of the same block and karyotype, after making
    sure that the block's best bounded point is evaluated: the per-karyotype pruning of
    _grid_loglik applied to every block separately.  Iterated until no point is added."""
    K = ll.shape[3]
    ok = np.isfinite(lth)
    with np.errstate(invalid="ignore"):
        ubw = np.where(ok, UB + lth, -np.inf)
    for labels in blocks:
        for bm in _block_masks(labels, ll.shape):
            Q = np.broadcast_to(bm, ll.shape) & ok
            if not Q.any():
                continue
            def best():
                with np.errstate(invalid="ignore"):
                    return np.where(done & Q, ll + lth, -np.inf).max(axis=(0, 1, 2))   # (K,)
            # the block's best bounded point first (raises the floor before the bulk)
            fo = np.where(Q & ~done, ubw, -np.inf).reshape(-1, K)
            i = np.argmax(fo, axis=0)
            top = fo[i, np.arange(K)]
            first = np.isfinite(top) & (top > best())
            if first.any():
                one = np.zeros_like(done)
                one.reshape(-1, K)[i[first], np.flatnonzero(first)] = True
                _eval_points(tm, G, ll, done, one, ws)
            while True:                            # the floor only rises: ends
                todo = Q & ~done & (ubw >= (best() - _PRUNE_NATS)[None, None, None, :])
                if not todo.any():
                    break
                _eval_points(tm, G, ll, done, todo, ws)


# --------------------------------------------------------------------------
# Region-level (chromosome-scale) dispersion
#
# The bin-level DM gives a region r (a segment: the coarsest pieces of constant
# dosage under every karyotype, design section 3) a relative variance 1/(tau p_r)
# that shrinks with its size.  Chromosome-scale effects (residual GC or
# mappability error, subsampling artefacts, library-specific mapping of
# pericentromeric sequence) are size independent.  Following spec_review
# amendment 4, region totals get a multiplicative random effect,
#     p_r(u) = mu_r e^{u_r} / sum_s mu_s e^{u_s},   u_r ~ N(0, v_r) independently,
#     v_r = sigma_c^2 + omega_r^2,
# so that their relative variance is sigma_c^2 + omega_r^2 + 1/(tau p_r) (+ Poisson).
# sigma_c is one per sample, integrated on a grid with a prior (DISPERSION_GRIDS,
# sigma_c = 0 included); omega_r is an optional per-region extra variance learned
# from euploid libraries (baseline file).  The split of a region's total over its
# bins stays the bin-level DM (exactly: DM(n_b | tau p) = DM(n_r | tau p_r) x
# prod_r DM(n_b in r | n_r, tau p_b)).
#
# The effect enters as the log likelihood correction
#     Delta(sigma) = log E_u[L(u)] - log L(0),   L(u) = DM(n_r | tau p(u))
# (multinomial for tau = inf), so that Delta = 0 at sigma_c = omega = 0 and the
# original model is recovered exactly.  Delta is computed by a Laplace
# approximation in u (_laplace_delta): Newton steps on
#     psi(u) = log L(u) - log L(0) - 1/2 sum_r u_r^2 / v_r
# from the separable start u_r = log(n_r / mu_r) I_r v_r / (1 + I_r v_r)
# (I_r = n_r / f_tau the information of a region's log rate), refined region by
# region on the quasi-Poisson scale (_START_STEPS scalar Newton steps), then
# _LAPLACE_STEPS joint Newton steps (each u_r moves by at most _STEP_MAX); grid
# points whose last step exceeds _NEWTON_TOL (or whose precision is not positive
# definite) and whose weight is within the pruning margin of the best point of
# their karyotype are iterated to convergence with backtracking
# (_RegionDispersion.evaluate); the rest keep the unconverged value, which only
# matters for points that cannot affect the posterior.  Then
#     Delta = psi(u^) - 1/2 log det(I + V P(u^)),
# P the precision of the exact DM region likelihood.  P is diagonal plus rank 2 in
# u (the softmax), so a step and the determinant cost O(R) per grid point.  The
# DM is used as it is (lnGamma, digamma, trigamma of tau p_r): a quasi-Poisson
# version (n / f, mu / f) is off by tens of nats for libraries with small tau.
# Against importance sampling / quadrature of the exact integral the error is
# below 0.15 nats in Delta and below 0.01 nats in a log Bayes factor between
# karyotypes (tests/test_dispersion.py; <= 0.03 nats on real samples), including
# hypotheses far from the data
# (an earlier Gaussian approximation on root deviances anchored at the hypothesis
# was off by 5-300 nats there and favoured false gains).
#
# Grid points are pruned exactly as in _grid_loglik: log L(u) <= log L_max, the
# region likelihood at its maximum over the shares (region_loglik_max), so
# Delta <= log L_max - log L(0) and the region-model log likelihood of a point is
# at most split + log L_max (split: the shared bin-level term, _region_loglik).
# A point is evaluated unless that bound plus its log prior weight is more than
# _PRUNE_NATS below the best evaluated point of its karyotype (and of each
# conditioning set of a nuisance summary).  Concentrations tau are visited from
# the best bound down, so the bests are found early.
#
# With region effects on, the karyotypes are compared on the region totals only
# and the bin-level DM is evaluated for the two euploid karyotypes only
# (_region_loglik).
# --------------------------------------------------------------------------

def region_matrix(regions: np.ndarray) -> np.ndarray:
    """(R, B) 0/1 membership matrix from per-bin region labels (labels < 0: no region)."""
    regions = np.asarray(regions)
    labs = np.unique(regions[regions >= 0])
    return (regions[None, :] == labs[:, None]).astype(float)


def _f_tau(N: float, tau: np.ndarray) -> np.ndarray:
    """DM variance inflation (N + tau) / (1 + tau) of region totals (1 for tau = inf)."""
    tau = np.asarray(tau, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.where(np.isinf(tau), 1.0, (N + tau) / (1.0 + tau))


_PSI_SHIFT = 6.0


def _psi_tri(x: np.ndarray):
    """(digamma, trigamma) of x > 0: asymptotic series, after the recurrences
    psi(x) = psi(x + 1) - 1/x, psi'(x) = psi'(x + 1) + 1/x^2 below _PSI_SHIFT
    (relative error < 1e-9)."""
    x = np.array(x, dtype=float)
    small = x < _PSI_SHIFT
    anys = bool(small.any())
    if anys:
        xs = x[small]
        ap, at = np.zeros_like(xs), np.zeros_like(xs)
        for _ in range(int(_PSI_SHIFT)):
            m = xs < _PSI_SHIFT
            if not m.any():
                break
            inv = 1.0 / xs[m]
            ap[m] -= inv
            at[m] += inv * inv
            xs[m] += 1.0
        x[small] = xs
    r = 1.0 / x
    r2 = r * r
    psi = np.log(x)
    psi -= 0.5 * r
    psi -= r2 * (1.0 / 12 - r2 * (1.0 / 120 - r2 * (1.0 / 252 - r2 * (1.0 / 240 - r2 / 132))))
    tri = r + r2 * (0.5 + r * (1.0 / 6 - r2 * (1.0 / 30 - r2 * (1.0 / 42 - r2 / 30))))
    if anys:
        psi[small] += ap
        tri[small] += at
    return psi, tri


def region_loglik(n: np.ndarray, mu: np.ndarray, tau: float) -> np.ndarray:
    """Region-level DM log likelihood sum_r [lnGamma(n_r + tau p_r) - lnGamma(tau p_r)]
    of shares p = mu / sum(mu) over the last axis (sum_r n_r log p_r for tau = inf),
    without the constant lnGamma(tau) - lnGamma(N + tau).  Regions with n_r = 0 add 0;
    -inf where some n_r > 0 has mu_r = 0."""
    n = np.asarray(n, dtype=float)
    mu = np.asarray(mu, dtype=float)
    nz = n > 0
    s = mu.sum(axis=-1, keepdims=True)
    p = mu[..., nz] / np.where(s > 0, s, 1.0)
    nn = n[nz]
    bad = np.any(p <= 0, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if np.isinf(tau):
            out = (nn * np.log(p)).sum(axis=-1)
        else:
            a = tau * p
            out = (gammaln(nn + a) - gammaln(np.where(a > 0, a, 1.0))).sum(axis=-1)
    return np.where(bad, -np.inf, out)


def region_loglik_max(n: np.ndarray, tau: float) -> float:
    """sup over shares p of region_loglik(n, p, tau).  For finite tau the maximum is not at
    p = n / N: with a = tau p it solves psi(n_r + a_r) - psi(a_r) = lambda on n_r > 0
    (a_r = 0 on n_r = 0, sum a = tau); lambda and the a_r by bisection."""
    n = np.asarray(n, dtype=float)
    nn = n[n > 0]
    if nn.size == 0:
        return 0.0
    if np.isinf(tau):
        return float((nn * np.log(nn / nn.sum())).sum())

    def a_of(lam):
        lo, hi = np.full(nn.shape, -50.0), np.full(nn.shape, 50.0)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            a = np.exp(mid)
            low = digamma(nn + a) - digamma(a) > lam                  # a below the solution
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        return np.exp(0.5 * (lo + hi))
    lo, hi = -60.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if a_of(math.exp(mid)).sum() > tau:
            lo = mid
        else:
            hi = mid
    a = a_of(math.exp(0.5 * (lo + hi)))
    a *= tau / a.sum()
    return float((gammaln(nn + a) - gammaln(a)).sum())


_LAPLACE_STEPS = 1       # Newton steps from the separable start (errors: section comment)


def _newton_pass(c, u, v, n, nn, nz, allnz, tau, N, full=False):
    """One Newton step of _laplace_delta at u: (step, h, det) (``full``: also v times the
    gradient and v times the likelihood's diagonal precision)."""
    e = np.exp(c + u)
    p = e / e.sum(axis=1, keepdims=True)
    if np.isinf(tau):
        G = np.broadcast_to(n, p.shape)
        W = N
        dg = N * p
        C = None
    else:
        a = tau * (p if allnz else p[:, nz])
        psi1, tri1 = _psi_tri(nn + a)
        psi0, tri0 = _psi_tri(a)
        psi1 -= psi0
        g = a * psi1
        tri1 -= tri0
        tri1 *= a * a
        tri1 += g
        if allnz:
            G, C = g, tri1
        else:
            G, C = np.zeros_like(p), np.zeros_like(p)
            G[:, nz], C[:, nz] = g, tri1
        W = G.sum(axis=1, keepdims=True)
        dg = W * p - C
    gv = G - p * W
    gv *= v
    gv -= u                                      # v * gradient of psi
    h = v * dg
    h += 1.0
    np.reciprocal(h, out=h)
    ev = v * h
    Dg = gv * h
    evp = ev * p
    k11 = (evp * p).sum(axis=1)
    y0 = (p * Dg).sum(axis=1)
    if C is None:
        det = k11 * N - 1.0
        step = Dg - evp * (N * y0 / det)[:, None]
    else:
        evC = ev * C
        k12 = 1.0 + (evp * C).sum(axis=1)
        k22 = C.sum(axis=1) + W[:, 0] + (evC * C).sum(axis=1)
        y1 = (C * Dg).sum(axis=1)
        det = k11 * k22 - k12 * k12
        step = Dg - evp * ((k22 * y0 - k12 * y1) / det)[:, None]
        step -= evC * ((k11 * y1 - k12 * y0) / det)[:, None]
    if full:
        return step, h, det, gv, v * dg
    return step, h, det


def _psi_obj(c, u, v, nn, nz, allnz, tau):
    """log L(u) - 1/2 sum u^2 / v (without log L(0)) of every row."""
    e = np.exp(c + u)
    lp = e.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        if np.isinf(tau):
            l1 = (nn * (c[:, nz] + u[:, nz] - np.log(lp))).sum(axis=1)
        else:
            a = tau * (e if allnz else e[:, nz]) / lp
            l1 = (gammaln(nn + a) - gammaln(a)).sum(axis=1)
        pen = np.where(v > 0, u * u / np.where(v > 0, v, 1.0), 0.0).sum(axis=1)
    return l1 - 0.5 * pen


_STEP_MAX = 1.0           # largest Newton step of one u_r
_START_STEPS = 4          # region-wise quasi-Poisson Newton steps of the start
_NEWTON_MAX = 100         # steps of the refinement of slow rows
_LAPLACE_STATS = {"refined": 0, "fallback": 0}     # diagnostics (counts since import)
_NEWTON_TOL = 0.02        # last step above this after _LAPLACE_STEPS: refine those rows
                          # (the error after a step is ~ its square)


def _laplace_delta(c: np.ndarray, n: np.ndarray, tau: float, v: np.ndarray,
                   l0: np.ndarray, steps: int = _LAPLACE_STEPS, refine: bool = True,
                   return_conv: bool = False):
    """Delta = log E_u[L(u)] - log L(0) by the Laplace approximation (section comment).

    ``c`` (M, R) log expected region totals (-inf where mu_r = 0; sum exp(c) = N),
    ``n`` (R,) observed totals, ``v`` (M, R) variances of u_r (>= 0; u_r = 0 where
    v_r = 0), ``l0`` (M,) region_loglik at u = 0.  Returns (M,).

    With x_r = log(tau p_r), G_r = dL/dx_r = a (psi(n + a) - psi(a)) and
    C_r = dG_r/dx_r (a = tau p_r; G = n, C = 0 for tau = inf), the gradient of
    log L in u is G - p W (W = sum G) and its negative Hessian
    diag(W p - C) + C p' + p C' - (sum C + W) p p'.  With the prior, P = D + U M U'
    (D diagonal, U = [p, C], M = [[-(sum C + W), 1], [1, 0]]): steps and the
    determinant by Woodbury, K2 = M^-1 + U' D^-1 U (2 x 2), det P = -det D det K2.
    ``steps`` Newton steps (each u_r moves by at most _STEP_MAX) for every row; with
    ``refine``, rows whose last step exceeds _NEWTON_TOL or whose precision is not
    positive definite continue with backtracking steps.  The determinant and the
    diagonal are those of the last step's state.  Without ``refine`` such rows keep
    psi at the current u (a lower bound of psi at the mode) and, if needed, a diagonal
    determinant; ``return_conv`` also returns which rows met the criterion."""
    M, R = c.shape
    n = np.asarray(n, dtype=float)
    N = float(n.sum())
    nz = n > 0
    allnz = bool(nz.all())
    nn = n[nz]
    f = 1.0 if np.isinf(tau) else (N + tau) / (1.0 + tau)
    I = n / f
    mu = np.exp(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(nz & (mu > 0), np.log(np.where(nz, n, 1.0) / np.where(mu > 0, mu, 1.0)), 0.0)
    Iv = I * v
    u = w * Iv / (1.0 + Iv)
    # refine the start region by region on the quasi-Poisson scale (concave in u_r):
    # max_u I (u - (mu/n)(e^u - 1)) - u^2 / (2 v), mu/n e^w = 1
    m = np.where(nz, I * np.exp(-w), 0.0)                       # mu / f where n > 0
    for _ in range(_START_STEPS):
        em = m * np.exp(u)
        u += v * (I - em - u / np.where(v > 0, v, 1.0)) / (1.0 + v * em) * (v > 0)
    args = (n, nn, nz, allnz, tau, N)
    big = np.zeros(M)
    for _ in range(max(steps, 1)):
        step, h, det = _newton_pass(c, u, v, *args)
        big = np.abs(step).max(axis=1)
        step *= np.minimum(1.0, _STEP_MAX / np.maximum(big, 1e-300))[:, None]
        u = u + step
    bad = ~((big < _NEWTON_TOL) & (det < 0) & np.all(h > 0, axis=1))
    conv = ~bad
    if bad.any() and not refine:
        q = np.flatnonzero(~((det < 0) & np.all(h > 0, axis=1)))
        if q.size:
            _, _, _, _, vdg = _newton_pass(c[q], u[q], v[q], *args, full=True)
            h[q] = 1.0 / (1.0 + np.maximum(vdg, 0.0))
            det[q] = -1.0
    elif bad.any():
        r = np.flatnonzero(bad)
        cr, vr, ur = c[r], v[r], u[r]
        obj = _psi_obj(cr, ur, vr, nn, nz, allnz, tau)
        for _ in range(_NEWTON_MAX):
            st, hr, detr, gv, vdg = _newton_pass(cr, ur, vr, *args, full=True)
            pd = (detr < 0) & np.all(hr > 0, axis=1)
            fin = pd & (np.abs(st).max(axis=1) < _NEWTON_TOL)
            if fin.all():
                break
            # Newton where the precision is positive definite, else a diagonally scaled
            # gradient step; at most _STEP_MAX per u_r; halved until psi does not decrease
            dirn = np.where(pd[:, None], st, gv / (1.0 + np.abs(vdg)))
            b = np.abs(dirn).max(axis=1)
            dirn *= np.minimum(1.0, _STEP_MAX / np.maximum(b, 1e-300))[:, None]
            scale = np.where(fin, 0.0, 1.0)
            for _ in range(30):
                val = _psi_obj(cr, ur + scale[:, None] * dirn, vr, nn, nz, allnz, tau)
                ok = (val >= obj - 1e-9 * np.abs(obj)) | (scale == 0)
                if ok.all():
                    break
                scale = np.where(ok, scale, 0.5 * scale)
            scale = np.where(ok, scale, 0.0)
            ur = ur + scale[:, None] * dirn
            obj = _psi_obj(cr, ur, vr, nn, nz, allnz, tau)
        st, hr, detr, gv, vdg = _newton_pass(cr, ur, vr, *args, full=True)
        u[r], h[r], det[r] = ur, hr, detr
        pd = (detr < 0) & np.all(hr > 0, axis=1)
        if not pd.all():
            # no positive definite mode found (only far in the tails of absurd hypotheses):
            # diagonal approximation of the determinant
            q = r[~pd]
            h[q] = 1.0 / (1.0 + np.maximum(vdg[~pd], 0.0))
            det[q] = -1.0
        _LAPLACE_STATS["fallback"] += int((~pd).sum())
        _LAPLACE_STATS["refined"] += int(r.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = _psi_obj(c, u, v, nn, nz, allnz, tau) - l0
        d += 0.5 * np.log(h).sum(axis=1) - 0.5 * np.log(-det)
    ok = np.isfinite(d) & (det < 0) & np.all(h > 0, axis=1)
    if not ok.all():
        raise FloatingPointError("region dispersion: Laplace step failed at %d of %d grid points"
                                 % (int((~ok).sum()), M))
    return (d, conv) if return_conv else d


_LAPLACE_CHUNK = 1 << 18          # elements (pairs x regions) per batch


def _delta_pairs(logmu: np.ndarray, n: np.ndarray, tau: float, V: np.ndarray,
                 l0: np.ndarray, pairs: np.ndarray, refine: bool = True):
    """Delta (S, P) of P points (logmu (P, R), l0 (P,)) for the variance rows V (S, R) at
    the (sigma, point) pairs ``pairs`` (S, P) bool; 0 for rows of zeros, -inf elsewhere.
    Without ``refine`` also returns the (S, P) convergence flags (_laplace_delta)."""
    P, R = logmu.shape
    S = V.shape[0]
    out = np.full((S, P), -np.inf)
    conv = np.ones((S, P), dtype=bool)
    zero = ~np.any(V > 0, axis=1)
    out[zero] = np.where(pairs[zero], 0.0, -np.inf)
    ss, pp = np.nonzero(pairs & ~zero[:, None])
    qc = max(1, _LAPLACE_CHUNK // max(R, 1))
    for q0 in range(0, ss.size, qc):
        s_, p_ = ss[q0:q0 + qc], pp[q0:q0 + qc]
        out[s_, p_], conv[s_, p_] = _laplace_delta(logmu[p_], n, tau, V[s_], l0[p_],
                                                   refine=refine, return_conv=True)
    return out if refine else (out, conv)


def _delta_batch(logmu: np.ndarray, n: np.ndarray, tau: float, V: np.ndarray,
                 l0: np.ndarray) -> np.ndarray:
    """Delta (S, P) of P points at every sigma value (a row of zeros in V gives 0)."""
    return _delta_pairs(logmu, n, tau, V, l0, np.ones((V.shape[0], logmu.shape[0]), bool))


def _log_or_ninf(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), -np.inf)


def region_delta(mu: np.ndarray, n_r: np.ndarray, N: float, tau: np.ndarray,
                 sigma: np.ndarray, omega2: Optional[np.ndarray] = None) -> np.ndarray:
    """Delta(sigma) (section comment) of every row of expected region totals ``mu``
    (..., R), unpruned: array (S, ..., T) over sigma values and tau values (0 where
    sigma = 0 and no omega2; -inf where some n_r > 0 has mu_r = 0)."""
    mu = np.asarray(mu, dtype=float)
    n_r = np.asarray(n_r, dtype=float)
    shp, R = mu.shape[:-1], mu.shape[-1]
    mu = mu.reshape(-1, R)
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
    om = np.zeros(R) if omega2 is None else np.asarray(omega2, dtype=float)
    V = sigma[:, None] ** 2 + om[None, :]
    out = np.zeros((len(sigma), mu.shape[0], len(tau)))
    s = mu.sum(axis=1, keepdims=True)
    logmu = _log_or_ninf(mu * (float(np.sum(n_r)) / np.where(s > 0, s, 1.0)))
    bad = np.any((mu <= 0) & (n_r > 0), axis=1)
    ok = ~bad
    for t, tt in enumerate(tau):
        l0 = region_loglik(n_r, mu[ok], tt)
        out[:, ok, t] = _delta_batch(logmu[ok], n_r, float(tt), V, l0)
    out[:, bad, :] = -np.inf
    return out.reshape((len(sigma),) + shp + (len(tau),))


def full_regions(regions: np.ndarray) -> np.ndarray:
    """Region labels with every unlabelled bin (label < 0) made a region of its own."""
    r = np.asarray(regions).astype(np.int64).copy()
    free = np.flatnonzero(r < 0)
    if free.size:
        r[free] = (r.max(initial=-1) + 1) + np.arange(free.size)
    return r


class _RegionDispersion:
    """Region totals, Delta(sigma) on the (pruned) grid and its summaries.

    After ``prepare``: ``n_r`` (R,), ``logmu`` (J, E, K', R) log expected region totals
    of the karyotypes and the two partner rows, ``l0`` (J, E, T, K') region_loglik,
    ``lmax`` (T,) region_loglik_max, ``impossible`` (J, E, K').  After ``run``:
    ``delta`` (S, J, E, T, K) Delta per sigma value (-inf where not evaluated),
    ``lmarg`` (J, E, T, K) the sigma-marginal correction logsumexp_s(Delta_s + log
    prior_s) (-inf where not evaluated), ``done`` the evaluated points."""

    def __init__(self, regions, n_b, G: Grids, omega2=None):
        regions = full_regions(regions)
        self.Rm = region_matrix(regions)
        R = self.Rm.shape[0]
        self.n_r = self.Rm @ np.asarray(n_b, dtype=float)
        om = np.zeros(R)
        if omega2 is not None:
            o = np.asarray(omega2, dtype=float).ravel()
            om[:min(R, o.size)] = o[:R]                 # extra unlabelled-bin regions: 0
        self.omega2 = om
        self.G = G
        self.V = G.sigma[:, None] ** 2 + om[None, :]                     # (S, R)
        self.delta = self.lmarg = self.done = None
        self.unref = None        # evaluated points left unconverged (not refined): (J, E, T, K)

    def prepare(self, tm: "_GridTerms"):
        G = self.G
        mu = tm.region_counts(self.Rm[:, tm.plan.order])                   # (J, E, K', R)
        nz = self.n_r > 0
        self.impossible = np.any((mu <= 0) & nz, axis=-1)
        s = mu.sum(axis=-1, keepdims=True)
        mu = mu * (tm.N / np.where(s > 0, s, 1.0))
        self.logmu = _log_or_ninf(mu)
        J, E, K2, R = mu.shape
        self.l0 = np.empty((J, E, len(G.tau), K2))
        for t, tau in enumerate(G.tau):
            self.l0[:, :, t, :] = region_loglik(self.n_r, mu, float(tau))
        self.lmax = np.array([region_loglik_max(self.n_r, float(tau)) for tau in G.tau])

    def evaluate(self, t: int, sel: np.ndarray, base=None, floor=None):
        """Evaluate Delta at the points ``sel`` (J, E, K) of concentration t.  Grid
        points whose Laplace mode needs more than _LAPLACE_STEPS Newton steps are
        refined to convergence when their weight base + Delta_s + log prior_s (``base``
        (J, E, K): log likelihood at u = 0 plus nuisance log prior) is within
        _PRUNE_NATS of ``floor`` (K,) (all of them without ``floor``); the others keep
        the unconverged value, a lower bound up to the determinant term."""
        jj, ee, kk = np.nonzero(sel)
        if jj.size == 0:
            return
        G = self.G
        tau = float(G.tau[t])
        lm, l0 = self.logmu[jj, ee, kk], self.l0[jj, ee, t, kk]
        pairs = np.ones((len(G.sigma), jj.size), dtype=bool)
        d, conv = _delta_pairs(lm, self.n_r, tau, self.V, l0, pairs, refine=False)
        unref = np.zeros(jj.size, dtype=bool)
        if not conv.all():
            redo = ~conv
            if floor is not None:
                with np.errstate(invalid="ignore"):
                    w = base[jj, ee, kk][None, :] + d + G.sigma_lp[:, None]
                redo &= w >= floor[kk][None, :] - _PRUNE_NATS - math.log(len(G.sigma))
            if redo.any():
                cols = np.flatnonzero(redo.any(axis=0))
                d2 = _delta_pairs(lm[cols], self.n_r, tau, self.V, l0[cols], redo[:, cols])
                d[:, cols] = np.where(redo[:, cols], d2, d[:, cols])
            unref = (~conv & ~redo).any(axis=0)
        if self.unref is not None:
            self.unref[jj, ee, t, kk] = unref
        self.delta[:, jj, ee, t, kk] = d
        self.lmarg[jj, ee, t, kk] = logsumexp(d + G.sigma_lp[:, None], axis=0)
        self.done[jj, ee, t, kk] = True

    def run(self, ll, lth, ub, log_prior, groups):
        """Evaluate Delta wherever it can matter (section comment).  ``ll`` (J, E, T, K)
        region-model log likelihood at u = 0 (-inf: impossible), ``lth`` the log prior
        weights of the nuisance values, ``ub`` (J, E, T, 1) the bound on ll + Delta."""
        G = self.G
        J, E, T, K = ll.shape
        self.delta = np.full((len(G.sigma), J, E, T, K), -np.inf)
        self.lmarg = np.full((J, E, T, K), -np.inf)
        self.done = np.zeros((J, E, T, K), dtype=bool)
        self.unref = np.zeros((J, E, T, K), dtype=bool)
        possible = np.isfinite(ll) & np.isfinite(lth)
        with np.errstate(invalid="ignore"):
            bound = np.where(possible, ub + lth, -np.inf)

        def weights():
            with np.errstate(invalid="ignore"):
                return np.where(self.done, ll + lth + self.lmarg, -np.inf)

        def eval_mask(mask):
            for t in range(T):
                sel = mask[:, :, t, :] & ~self.done[:, :, t, :]
                if sel.any():
                    self.evaluate(t, sel)
        # a first exactly evaluated point per karyotype: its best point at u = 0
        start = np.zeros_like(possible)
        with np.errstate(invalid="ignore"):
            w0 = np.where(possible, ll + lth, -np.inf).reshape(-1, K)
        has = np.isfinite(w0).any(axis=0)
        flat = start.reshape(-1, K)
        flat[np.argmax(w0, axis=0)[has], np.flatnonzero(has)] = True
        eval_mask(start)
        best = np.max(weights(), axis=(0, 1, 2))                             # (K,)
        for t in np.argsort(-np.max(bound, axis=(0, 1, 3)), kind="stable"):
            sel = possible[:, :, t, :] & ~self.done[:, :, t, :] & \
                (bound[:, :, t, :] >= best - _PRUNE_NATS)
            if sel.any():
                with np.errstate(invalid="ignore"):
                    base = ll[:, :, t, :] + lth[:, :, t, :]
                self.evaluate(t, sel, base, best)
                best = np.maximum(best, np.max(weights()[:, :, t, :], axis=(0, 1)))
        # conditioning sets of the nuisance summaries (joint weights with the karyotype prior)
        lpk = np.zeros(K) if log_prior is None else np.asarray(log_prior, dtype=float)
        for g in groups:
            Q = np.broadcast_to(g, ll.shape) & possible
            if not Q.any():
                continue
            bq = bound + lpk
            for _ in range(2):
                lw = weights() + lpk
                mq = np.max(lw[Q & self.done], initial=-np.inf)
                open_ = Q & ~self.done
                i = int(np.argmax(np.where(open_, bq, -np.inf)))
                if not (open_.flat[i] and bq.flat[i] > mq):
                    break
                one = np.zeros_like(open_)
                one.flat[i] = True
                eval_mask(one)
            lw = weights() + lpk
            mq = np.max(lw[Q & self.done], initial=-np.inf)
            eval_mask(Q & ~self.done & (bq >= mq - _PRUNE_NATS))


# Unconverged points of a block are refined only within this margin of the block's best
# (rd.run uses _PRUNE_NATS): a point further below adds < exp(-20) of the block's mass,
# so the split changes by ~1e-11 nats, and the refinement was most of the extra time
# (N = 1e4 draw: +22 % instead of +68 % over the main inference).
_EVID_REFINE_NATS = 20.0


def _extend_region_blocks(rd: "_RegionDispersion", ll, lth, ub, blocks) -> np.ndarray:
    """Evidence split under the region model: after rd.run, the sigma-marginal correction
    (J, E, T, K) with every block (a set of (mixture, stray) states, e.g. one epsY value) of
    every karyotype evaluated relative to the block's own best point, exactly as rd.run does
    per karyotype: the block's best point at u = 0 first, the points left unconverged within
    _EVID_REFINE_NATS of the block's best refined, then every point whose bound is within
    _PRUNE_NATS of the block's best, until no point is added.  rd's own arrays (the result of rd.run, used by
    infer) are restored unchanged; returns the extended lmarg."""
    G = rd.G
    J, E, T, K = ll.shape
    keep = (rd.delta.copy(), rd.lmarg.copy(), rd.done.copy(), rd.unref.copy())
    lth = np.broadcast_to(lth, ll.shape)
    possible = np.isfinite(ll) & np.isfinite(lth)
    with np.errstate(invalid="ignore"):
        bound = np.where(possible, ub + lth, -np.inf)
        base = ll + lth
    slack = _EVID_REFINE_NATS + math.log(len(G.sigma))

    def best(Q):
        with np.errstate(invalid="ignore"):
            w = np.where(rd.done & Q, ll + lth + rd.lmarg, -np.inf)
        return w.max(axis=(0, 1, 2))                                          # (K,)

    def eval_mask(mask, floor):
        for t in range(T):
            sel = mask[:, :, t, :]
            if sel.any():
                rd.evaluate(t, sel, base[:, :, t, :], floor)
    for labels in blocks:
        for bm in _block_masks(labels, ll.shape):
            Q = np.broadcast_to(bm, ll.shape) & possible
            if not Q.any():
                continue
            mk = best(Q)
            new = ~np.isfinite(mk) & Q.reshape(-1, K).any(axis=0)
            if new.any():                          # the block's best point at u = 0 first
                w0 = np.where(Q & ~rd.done, base, -np.inf).reshape(-1, K)
                one = np.zeros(Q.shape, dtype=bool)
                one.reshape(-1, K)[np.argmax(w0, axis=0)[new], np.flatnonzero(new)] = True
                eval_mask(one, None)
            for _ in range(50):                    # the floor only rises: ends
                mk = best(Q)
                with np.errstate(invalid="ignore"):
                    w = ll + lth + rd.lmarg
                redo = Q & rd.done & rd.unref & (w >= (mk - slack)[None, None, None, :])
                todo = Q & ~rd.done & (bound >= (mk - _PRUNE_NATS)[None, None, None, :])
                if not (redo.any() or todo.any()):
                    break
                if redo.any():
                    eval_mask(redo, None)          # refine every unconverged row
                if todo.any():
                    eval_mask(todo, mk)
    lmarg = rd.lmarg
    rd.delta, rd.lmarg, rd.done, rd.unref = keep
    return lmarg


def _region_loglik(st: _Strata, D, partner_D, G: Grids, regions, region_var=None, lth=None,
                   log_prior=None, groups=(), ext: Optional[dict] = None):
    """Log likelihood (J, E, T, K) of the region-dispersion model at u = 0 (the
    correction rd.lmarg is added by the caller; -inf at unevaluated points), its
    _GridTerms (karyotypes D then the two partner rows) and the _RegionDispersion.

    The DM over bins factorises exactly into the region totals and the split of
    every region's total over its bins: DM(n_b | tau p) = DM(n_r | tau p_r) x W.
    Regions are segments of constant dosage, so a karyotype changes the split W
    only through the stratum normalisers D_s (the GC/length composition of its
    dosage change).  Once region-level departures are cheap (sigma_c > 0) that
    second-order lever lets a wrong large-region hypothesis (an arm gain, X0 vs XY)
    absorb bin-level GC residuals of real libraries.  Here the split is therefore
    the same for every karyotype: that of the euploid karyotypes (XX and XY,
    mixed with weights 1/2) at the same nuisance values,
        log L_k = log sum_ref 1/2 exp(DM_bins(n | p_ref) - DM_regions(n | p_ref))
                  + DM_regions(n | p_k)
    (region_loglik; its missing constant cancels).  Karyotypes are thus compared
    on the region totals; the bins inform the nuisance values (tau, eps, mixture)."""
    K = D.shape[0]
    Dx = np.vstack([D, partner_D])
    plan = _BinPlan(st.n_b)
    tm = _GridTerms(st, Dx, partner_D, G, plan)
    J, E, T = len(G.mix_c), len(G.eps), len(G.tau)
    rd = _RegionDispersion(regions, st.n_b, G, region_var)
    if st.N <= 0:
        return np.zeros((J, E, T, K)), tm, None
    rd.prepare(tm)
    ll_p, _ = _grid_loglik(st, partner_D, partner_D, G, None, prune=False)    # (J, E, T, 2)
    with np.errstate(invalid="ignore"):
        split = logsumexp(ll_p - rd.l0[..., K:], axis=-1) - math.log(2.0)     # (J, E, T)
    ll = split[..., None] + rd.l0[..., :K]
    ll[np.broadcast_to(rd.impossible[:, :, None, :K], ll.shape)] = -np.inf
    ub = (split + rd.lmax[None, None, :])[..., None]
    if lth is None:
        lth = np.zeros((J, E, T, K))
    rd.run(ll, np.broadcast_to(lth, ll.shape), ub, log_prior, groups)
    if ext is not None:
        ext["ll"] = ll + _extend_region_blocks(rd, ll, lth, ub, ext.get("blocks", ()))
    return ll, tm, rd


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
    expected_log_bf: np.ndarray = None  # approximate expected log BF (nats) of k against
                                        # ref_index[k] if k were true, at N retained fragments
    map_nuisance: Dict[str, float] = field(default_factory=dict)
    ref_index: np.ndarray = None
    is_unaffected: np.ndarray = None
    N: float = 0.0
    region_z: np.ndarray = None       # (R,) standardised region residuals (region model)
    screen: object = None             # screen.ScreenResult of the aberrant-bin/region screen
                                      # (set by marthe.infer_counts; None: screen off)
    evidence: dict = None             # evidence split (infer(..., evidence=...)); None: off
    elbf_state: dict = None           # ingredients of the expected log BF against each
                                      # unaffected karyotype (euploid_elbf_state; None: N = 0)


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


SIGMA_LARGE = 0.035       # sigma_c >= this: chromosome-scale noise (QC flag)


def _sigma_summary(ll: np.ndarray, lw0: np.ndarray, rd: "_RegionDispersion",
                   G: Grids) -> Dict[str, float]:
    """Posterior mean of sigma_c and P(sigma_c = 0) from the DM log likelihood ``ll``,
    the other log weights ``lw0`` (J, E, T, K) and the per-sigma corrections."""
    with np.errstate(invalid="ignore"):
        base = ll + lw0
        lws = np.array([logsumexp(base + rd.delta[i]) + G.sigma_lp[i]
                        for i in range(len(G.sigma))])
    if not np.any(np.isfinite(lws)):
        return {"sigma": 0.0, "p_sigma0": 1.0, "p_sigma_large": 0.0}
    w = np.exp(lws - logsumexp(lws))
    return {"sigma": float((w * G.sigma).sum()), "p_sigma0": float(w[G.sigma == 0].sum()),
            "p_sigma_large": float(w[G.sigma >= SIGMA_LARGE - 1e-12].sum())}


def _map_index(ll_k: np.ndarray, G: Grids, mix_lp_k=None, stray_lp_k=None):
    """(j, e, t) grid indices of the MAP nuisance values of one karyotype (``stray_lp_k`` (E,):
    its stray log prior with per-karyotype epsY weights; default the grid's)."""
    mlp = G.mix_lp if mix_lp_k is None else mix_lp_k
    slp = G.stray_lp if stray_lp_k is None else stray_lp_k
    lw = ll_k + mlp[:, None, None] + slp[None, :, None] + G.tau_lp[None, None, :]
    return tuple(int(i) for i in np.unravel_index(int(np.argmax(lw)), lw.shape))


def _map_nuisance(ll_k: np.ndarray, G: Grids, mix_lp_k=None, stray_lp_k=None) -> Dict[str, float]:
    """MAP nuisance values for one karyotype from its (J, E, T) log likelihood.

    ``mix_lp_k`` (J,): the karyotype's mixture log prior (default: the grid's); ``stray_lp_k``
    (E,): its stray log prior (default: the grid's)."""
    j, e, t = _map_index(ll_k, G, mix_lp_k, stray_lp_k)
    return {"mixture": float(G.mix_c[j]), "partner": int(G.mix_partner[j]),
            "eps": float(G.eps[e]), "epsY": float(G.epsY[e]), "tau": float(G.tau[t])}


def _shares_at_grid(tm: _GridTerms, j: int, e: int) -> np.ndarray:
    """p(b) (K, B) of every karyotype at grid state (j, e), bins in natural order."""
    P = tm.block(j, np.empty((len(tm.keep), tm.B, tm.K)))[e]           # (B, K)
    return np.ascontiguousarray(P.T[:, tm.plan.inv])


def _n_eff(N: float, tau: float) -> float:
    """Effective number of fragments under the DM: N (1+tau) / (N+tau)."""
    if N <= 0:
        return 0.0
    return N if np.isinf(tau) else N * (1.0 + tau) / (N + tau)


def _expected_log_bf(P: np.ndarray, ref: np.ndarray, N: float, tau: float) -> np.ndarray:
    """Approximate expected log BF (natural log) of k vs ref[k] when k is true:
    N_eff * KL(p_k || p_ref), with the nuisance values fixed (P: the bin shares at them).

    N counts retained fragments (the fragments of the kept bins, after the read filters and the
    bin screen; not sampled or sequenced reads), and N_eff = N (1 + tau) / (N + tau) (_n_eff).
    Exact for fixed multinomial shares (tau = inf, N_eff = N): the expected log likelihood
    ratio of N multinomial draws.  At finite tau it is a moment-based approximation to the
    divergence of the Dirichlet-multinomial count models (the multinomial divergence with N
    replaced by N_eff), not that divergence itself: for two bins, N = 1000, tau = 100 and
    shares 0.15 against 0.10 the exact beta-binomial KL is 1.033 nats and this gives 1.123
    (0.10 against 0.15: 1.138 and 1.000).  Output only (callable, expected_log10_bf); the
    region-model counterpart is _region_diagnostics."""
    Q = P[ref]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P * (np.log(P) - np.log(Q)), 0.0)
    return _n_eff(N, tau) * terms.sum(axis=1)


def _region_diagnostics(P: np.ndarray, ref: np.ndarray, k_map: int, rd: "_RegionDispersion",
                        N: float, tau: float, sigma: float):
    """Approximate expected log BF (natural log) and region residuals under the
    region-dispersion model (the counterpart of _expected_log_bf; output only).

    A Gaussian approximation on the log region totals, not the exact expected log BF of the
    region model; N counts retained fragments (after the read filters and the bin screen, not
    sampled reads).  With region effects the karyotypes are compared on the region totals
    only, with a region variance f_tau / mu_r + sigma_c^2 + omega_r^2 (sigma_c: its
    posterior mean) on the log scale, so the expected log BF of k against ref[k] when k is true is the
    Gaussian one, 1/2 [sum a x^2 - (sum a x)^2 / sum a] (flat intercept), with
    x_r = log((mu_kr + 1/2) / (mu_ref,r + 1/2)) and a_r = 1 / (f / (max(mu_kr, mu_ref,r)
    + 1/2) + sigma^2 + omega_r^2).  region_z: standardised residuals
    (x_r - xbar) sqrt(a_r) of the observed region totals under the MAP call (the
    same variances), the intercept xbar removed.  Returns (elbf (K,), region_z (R,))."""
    f = float(_f_tau(N, tau))
    mu = N * P @ rd.Rm.T                                              # (K, R)
    var0 = sigma * sigma + rd.omega2
    x = np.log((mu + 0.5) / (mu[ref] + 0.5))
    a = 1.0 / (f / (np.maximum(mu, mu[ref]) + 0.5) + var0)
    sa = a.sum(axis=1)
    elbf = 0.5 * ((a * x * x).sum(axis=1) - (a * x).sum(axis=1) ** 2 / sa)
    m = mu[k_map]
    xo = np.log((rd.n_r + 0.5) / (m + 0.5))
    ao = 1.0 / (f / (m + 0.5) + var0)
    z = (xo - (ao * xo).sum() / ao.sum()) * np.sqrt(ao)
    return elbf, z


# ----------------------------------------------------------------------------------------------
# Expected log BF against a euploid karyotype as a function of N (rule-out of common
# aneuploidies for euploid calls; output only: nothing here changes the inference)
# ----------------------------------------------------------------------------------------------

N_NEEDED_MAX = 1e12       # n_needed_vs_euploid: searched up to this many fragments (beyond: inf)
_N_GRID_PER_DECADE = 40   # n_needed_vs_euploid: log-spaced scan before the integer bisection


def euploid_elbf_state(terms, ll, G: Grids, mix_lp, stray_k, is_unaff, k_map, P, tau_map,
                       N, sigma, rd: Optional["_RegionDispersion"]) -> dict:
    """Compact ingredients of the expected log BF of every karyotype k against each unaffected
    (euploid) karyotype e, if k were true, at N fragments, with the nuisance values fixed at e's
    own MAP values (mixture, eps, epsY, tau; with region dispersion also sigma_c = its
    posterior mean and the baseline omega_r^2), exactly as InferenceResult.expected_log_bf is
    computed for the call against its reference (_expected_log_bf, _region_diagnostics).  For
    the call itself (e = k_map) the shares P and tau of the call's MAP grid point are reused;
    for another unaffected karyotype its own MAP grid point (as if it were the call; its own
    per-karyotype epsY weights ``stray_k`` (E, K) when given).

    Returns dict(mode 'bins' | 'regions', N, sigma, omega2 (R,) or None,
    euploids={e: dict(tau, kl (K,))} (bins: KL(p_k || p_e) of the bin shares) or
    {e: dict(tau, pr (K, R))} (regions: the region shares p_k Rm^T)); small (K x R floats per
    euploid), so that the results of many samples can be kept."""
    region = rd is not None and rd.lmarg is not None
    K = P.shape[0]
    eus = {}
    for e in np.flatnonzero(np.asarray(is_unaff, dtype=bool)):
        e = int(e)
        if e == k_map:
            Pe, tau_e = P, float(tau_map)
        else:
            slp = None if stray_k is None else stray_k[:, e]
            j, s, t = _map_index(ll[..., e], G, mix_lp[:, e], slp)
            Pe, tau_e = _shares_at_grid(terms, j, s)[:K], float(G.tau[t])
        if region:
            eus[e] = dict(tau=tau_e, pr=Pe @ rd.Rm.T)
        else:
            Q = Pe[e]
            with np.errstate(divide="ignore", invalid="ignore"):
                kl = np.where(Pe > 0, Pe * (np.log(Pe) - np.log(Q)), 0.0)
            eus[e] = dict(tau=tau_e, kl=kl.sum(axis=1))
    return dict(mode="regions" if region else "bins", N=float(N), sigma=float(sigma),
                omega2=(np.asarray(rd.omega2, dtype=float).copy() if region else None),
                euploids=eus)


def elbf_vs_euploid(state: dict, e: int, ks=None, N=None) -> np.ndarray:
    """Approximate expected log BF (natural log) of karyotypes ``ks`` (default: all) against the
    unaffected karyotype ``e`` if k were true, at ``N`` retained fragments (default: the
    sample's; a scalar or a 1-D array of n values; fragments after the read filters and the bin
    screen, not sampled reads), the nuisance values fixed at e's MAP values
    (euploid_elbf_state).  The approximations of _expected_log_bf (N_eff(N, tau) KL: exact
    only for fixed multinomial shares) and _region_diagnostics (Gaussian on the region totals
    with variance f_tau / (mu + 1/2) + sigma_c^2 + omega_r^2).  Returns
    (len(ks),) for a scalar N, else (n, len(ks))."""
    eu = state["euploids"][int(e)]
    scalar = N is None or np.ndim(N) == 0
    Ns = np.atleast_1d(np.asarray(state["N"] if N is None else N, dtype=float))
    tau = eu["tau"]
    if state["mode"] == "bins":
        kl = eu["kl"] if ks is None else eu["kl"][np.asarray(ks, dtype=int)]
        neff = np.array([_n_eff(float(n), tau) for n in Ns])
        out = neff[:, None] * kl[None, :]
    else:
        pr = eu["pr"] if ks is None else eu["pr"][np.asarray(ks, dtype=int)]     # (k, R)
        pe = eu["pr"][int(e)]                                                       # (R,)
        var0 = state["sigma"] * state["sigma"] + state["omega2"]
        out = np.empty((Ns.size, pr.shape[0]))
        for i, n in enumerate(Ns):
            f = float(_f_tau(n, tau))
            mu, me = n * pr, n * pe
            x = np.log((mu + 0.5) / (me + 0.5))
            a = 1.0 / (f / (np.maximum(mu, me) + 0.5) + var0)
            sa = a.sum(axis=1)
            out[i] = 0.5 * ((a * x * x).sum(axis=1) - (a * x).sum(axis=1) ** 2 / sa)
    return out[0] if scalar else out


def n_needed_vs_euploid(state: dict, e: int, ks, target: float = LN20,
                        n_max: float = N_NEEDED_MAX):
    """Smallest number of retained fragments N (an integer >= 1; fragments after the read
    filters and the bin screen, as the sample's N, not sampled reads) at which every karyotype
    of ``ks`` has an approximate expected log BF (natural log; default target ln 20) >=
    ``target`` against the unaffected karyotype ``e`` (elbf_vs_euploid, the nuisance values
    held at their fitted values), and the karyotype that binds there (the
    smallest expected log BF at that N).  (inf, k) when some karyotype stays below the target
    up to ``n_max`` (k: the smallest at n_max): untestable (identical dosage on the bins used)
    or saturated (finite tau: N_eff -> 1 + tau; under the region model the region variance
    never drops below sigma_c^2 + omega_r^2, and with finite tau f_tau / mu tends to a
    constant).  The expected log BF need not be monotone in N under the region model: the
    result is the first crossing on a log-spaced scan (_N_GRID_PER_DECADE points per decade
    from 1 to n_max, plus the sample's own N), refined by integer bisection between the last
    scan point below the target and the first at or above it, so that n satisfies
    h(n) >= target > h(n - 1) (h: the minimum over ``ks``), and n <= the sample's N whenever
    h(N) >= target there.  (nan, None) for an empty ``ks``."""
    ks = np.asarray(ks, dtype=int).ravel()
    if ks.size == 0:
        return float("nan"), None

    def hmin(n):
        return elbf_vs_euploid(state, e, ks, np.asarray(n, dtype=float)).min(axis=-1)
    decades = math.log10(n_max)
    grid = np.rint(np.logspace(0.0, decades, int(round(decades * _N_GRID_PER_DECADE)) + 1))
    grid = np.unique(np.r_[grid, round(max(state["N"], 1.0))])
    grid = grid[(grid >= 1) & (grid <= n_max)]
    v = elbf_vs_euploid(state, e, ks, grid)                                       # (n, k)
    ok = np.flatnonzero(v.min(axis=1) >= target)
    if ok.size == 0:
        return float("inf"), int(ks[int(np.argmin(v[-1]))])
    i = int(ok[0])
    hi = int(grid[i])
    if i > 0:
        lo = int(grid[i - 1])
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if hmin([mid])[0] >= target:
                hi = mid
            else:
                lo = mid
    return float(hi), int(ks[int(np.argmin(elbf_vs_euploid(state, e, ks, float(hi))))])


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


def _pearson_regions(n_b, p, N, tau, rd: "_RegionDispersion", sigma: float) -> Dict[str, object]:
    """Pearson chi2 under the region-dispersion model (region dispersion on): the bin-level
    DM residuals are taken within each region (given its observed total: the within-region
    split, inflation (n_r + tau P_r) / (1 + tau P_r)), and the region totals get the DM
    variance plus (sigma_c^2 + omega_r^2) mu_r^2 of the region effects (sigma_c: its posterior
    mean).  The two parts are uncorrelated and add to df = B - 1, as _pearson.  Without this the
    region-level variance the model fits through sigma_c showed up as a chi2 excess.  ``z``
    stays the plain bin-level DM residual of _pearson (bins.tsv)."""
    base = _pearson(n_b, p, N, tau)
    Rm = rd.Rm
    n_b = np.asarray(n_b, dtype=float)
    use = p > 0
    Pr = Rm @ p                                                        # (R,)
    n_r = Rm @ n_b
    lab = np.argmax(Rm, axis=0)                                        # region of every bin
    inb = Rm.sum(axis=0) > 0
    pr_b = Pr[lab]
    ok = use & inb & (pr_b > 0)
    q = np.zeros_like(p)
    q[ok] = p[ok] / pr_b[ok]
    with np.errstate(invalid="ignore", divide="ignore"):
        tp = np.inf if np.isinf(tau) else tau * Pr
        infl_r = np.ones_like(Pr) if np.isinf(tau) else (n_r + tp) / (1.0 + tp)
        v_in = n_r[lab] * q * infl_r[lab]                     # Pearson form: df |r| - 1
    w_ok = ok & (v_in > 0)
    stat_in = float((((n_b - n_r[lab] * q) ** 2)[w_ok] / v_in[w_ok]).sum())
    nb_r = np.bincount(lab[ok], minlength=Pr.size)
    df_in = int(np.maximum(nb_r - 1, 0).sum())
    m_r = N * Pr
    infl = 1.0 if np.isinf(tau) else (N + tau) / (1.0 + tau)
    v_r = m_r * infl + (sigma * sigma + rd.omega2[:Pr.size]) * m_r ** 2     # df R - 1
    r_ok = (Pr > 0) & (v_r > 0)
    stat_r = float((((n_r - m_r) ** 2)[r_ok] / v_r[r_ok]).sum())
    # bins outside any region (none with full_regions labels): plain DM terms
    out_b = use & ~inb
    stat_out = float((base["z"][out_b] ** 2).sum())
    stat = stat_in + stat_r + stat_out
    df = max(df_in + int(r_ok.sum()) + int(out_b.sum()) - 1, 0)
    pval = float(chi2_dist.sf(stat, df)) if df > 0 else 1.0
    return {"stat": stat, "df": df, "pvalue": pval, "flag": bool(pval < 1e-3), "z": base["z"],
            "tau": float(tau), "stat_within": stat_in, "stat_regions": stat_r}


def _evidence_split(ll: np.ndarray, lth: np.ndarray, G: Grids, mix_lp: np.ndarray,
                    evidence: str, epsY_lp_k: Optional[np.ndarray] = None) -> dict:
    """res.evidence of infer: marginal log likelihood split by epsY value (and mixture state)
    from the (extended) log likelihood ``ll`` (J, E, T, K) and log prior weights ``lth``
    (``epsY_lp_k`` (K, Y): per-karyotype epsY log prior weights, None: the grid's)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return _evidence_split_(ll + lth, G, mix_lp, evidence, epsY_lp_k)


def _evidence_split_(lw, G, mix_lp, evidence, epsY_lp_k=None):
    Y = G.epsY_values.size
    L = np.full((lw.shape[3], Y), np.nan)
    for y in range(Y):
        if epsY_lp_k is not None:
            ok = np.isfinite(epsY_lp_k[:, y])
            if ok.any():
                L[ok, y] = (logsumexp(lw[:, G.epsY_index == y], axis=(0, 1, 2))[ok]
                            - epsY_lp_k[ok, y])
        elif np.isfinite(G.epsY_lp[y]):
            L[:, y] = logsumexp(lw[:, G.epsY_index == y], axis=(0, 1, 2)) - G.epsY_lp[y]
    out = {"epsY": np.asarray(G.epsY_values, dtype=float).copy(),
           "epsY_lp": np.asarray(G.epsY_lp, dtype=float).copy(), "L_epsY": L}
    if epsY_lp_k is not None:
        # no single epsY prior: epsY_lp is NaN (a reader expecting one fails loudly) and the
        # per-karyotype weights are in epsY_lp_k (K, Y)
        out["epsY_lp"] = np.full(Y, np.nan)
        out["epsY_lp_k"] = np.asarray(epsY_lp_k, dtype=float).copy()
    if evidence == "epsY+mix":
        Lm = logsumexp(lw, axis=(1, 2)) - mix_lp                             # (J, K)
        Lm[~np.isfinite(mix_lp)] = np.nan
        out.update(mix_c=np.asarray(G.mix_c, dtype=float).copy(),
                   mix_partner=np.asarray(G.mix_partner).copy(), mix_lp=mix_lp.T.copy(),
                   L_mix=Lm.T.copy())
    return out


def infer(Ns, n_b, M, D, log_prior, partner_D, is_Y, grids: Optional[dict] = None,
          ref_index: Optional[Sequence[int]] = None,
          is_unaffected: Optional[Sequence[bool]] = None,
          regions: Optional[np.ndarray] = None,
          region_var: Optional[np.ndarray] = None,
          evidence: Optional[str] = None,
          epsY_prior_k: Optional[np.ndarray] = None) -> InferenceResult:
    """Posterior over karyotypes with nuisance parameters integrated on grids.

    ``ref_index[k]`` is the karyotype k is compared with for callability
    (config.reference_indices); ``is_unaffected`` marks the unaffected
    karyotypes used for the Bayes factors.  Both default to a heuristic based
    on equality of dosage rows with ``partner_D``.

    ``regions`` (B,) region label of every bin (segments; < 0: none) switches on the
    region-level dispersion (section comment above) with the grid's ``sigma`` values;
    ``region_var`` (R,) adds a known extra variance omega_r^2 per region (in the order
    of the sorted region labels).  Without regions, or with sigma = [0] and no
    region_var, the model is the original one (bit for bit).

    ``evidence`` "epsY" (or "epsY+mix") also returns, in res.evidence, the marginal log
    likelihood of every karyotype split by epsY grid value (and by mixture state):
    L_epsY[k, y] = log sum over the other nuisances (mixture, eps, tau, sigma; their prior
    weights) at epsY = y, so that logsumexp_y(L_epsY[k, y] + epsY_lp[y]) = marginal_loglik[k]
    (L_mix[k, j] likewise with mix_lp[j, k], NaN where that prior weight is 0).  Every block
    (epsY value, mixture state) of every karyotype is evaluated relative to its own best point
    (the pruning margin _PRUNE_NATS applied per block, not only per karyotype), so that the
    split stays exact when blocks are reweighted, even to 0.  The extra points are kept apart:
    every other output, marginal_loglik included, is the same as without ``evidence``.  The
    logsumexp identity then holds up to the pruned mass (< exp(-_PRUNE_NATS) relative).

    ``epsY_prior_k`` (K, Y): per-karyotype prior weights of the epsY grid (each row >= 0, not
    all 0, normalised per row; 0 drops that value for that karyotype), replacing the grid's
    epsY prior (``grids["epsY_prior"]``) for every karyotype: the prior of a grid point of
    karyotype k is mix_lp[j, k] + eps_lp + log w[k, epsY] + tau_lp.  None (default): the
    grid's epsY prior for all karyotypes (the original model, bit for bit).  With
    ``evidence``, L_epsY is relative to these weights (res.evidence["epsY_lp_k"]; its
    "epsY_lp" is NaN).
    """
    if evidence not in (None, "epsY", "epsY+mix"):
        raise ValueError("evidence must be None, 'epsY' or 'epsY+mix'")
    D = np.atleast_2d(np.asarray(D, dtype=float))
    partner_D = np.asarray(partner_D, dtype=float).reshape(2, D.shape[1])
    log_prior = np.asarray(log_prior, dtype=float).reshape(D.shape[0])
    st = _Strata(Ns, n_b, M, is_Y)
    G = make_grids(grids)
    c_eff = _effective_c(D, partner_D, G)                           # (J, K)
    mix_lp = _mixture_lp_per_k(G, c_eff)                            # (J, K)
    epsY_lp_k = stray_k = None
    if epsY_prior_k is None:
        lth = (mix_lp[:, None, None, :] + G.stray_lp[None, :, None, None]
               + G.tau_lp[None, None, :, None])
    else:
        W = np.asarray(epsY_prior_k, dtype=float)
        if W.shape != (D.shape[0], G.epsY_values.size) or not np.all(np.isfinite(W)):
            raise ValueError("epsY_prior_k must be a finite (K, Y) = (%d, %d) array"
                             % (D.shape[0], G.epsY_values.size))
        epsY_lp_k = np.array([_norm_log_weights(G.epsY_values, w) for w in W])   # (K, Y)
        stray_k = G.stray_eps_lp[:, None] + epsY_lp_k.T[G.epsY_index, :]           # (E, K)
        lth = (mix_lp[:, None, None, :] + stray_k[None, :, None, :]
               + G.tau_lp[None, None, :, None])
    mixed = (c_eff > 0)[:, None, None, :]                           # summary conditioning sets
    groups = [mixed, mixed & (G.mix_partner == 1)[:, None, None, None],
              np.isfinite(G.tau)[None, None, :, None]]
    sig, rd = {}, None
    ext = None
    if evidence:
        J, E = len(G.mix_c), len(G.eps)
        blocks = [np.broadcast_to(G.epsY_index[None, :], (J, E))]
        if evidence == "epsY+mix":
            blocks.append(np.broadcast_to(np.arange(J)[:, None], (J, E)))
        ext = {"blocks": blocks}
    if regions is not None and (np.any(G.sigma > 0) or
                                (region_var is not None and np.any(np.asarray(region_var) > 0))):
        ll, terms, rd = _region_loglik(st, D, partner_D, G, regions, region_var, lth,
                                       log_prior, groups, ext)
        if rd is not None and rd.lmarg is not None:
            sig = _sigma_summary(ll, lth + log_prior[None, None, None, :], rd, G)
            ll = ll + rd.lmarg                                      # sigma-marginal likelihood
    else:
        ll, terms = _grid_loglik(st, D, partner_D, G, lth, log_prior=log_prior,
                                 groups=groups, ext=ext)            # (J, E, T, K)
    marg = logsumexp(ll + lth, axis=(0, 1, 2))                      # (K,)
    evid = None
    if evidence:
        evid = _evidence_split(ext.get("ll", ll) if st.N > 0 else np.zeros_like(ll), lth, G,
                               mix_lp, evidence, epsY_lp_k)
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
    slp_map = None if stray_k is None else stray_k[:, k_map]
    th = _map_nuisance(ll[..., k_map], G, mix_lp[:, k_map], slp_map)
    j_map, e_map, _ = _map_index(ll[..., k_map], G, mix_lp[:, k_map], slp_map)
    P = _shares_at_grid(terms, j_map, e_map)[:D.shape[0]]
    lw_all = ll + lth + log_prior[None, None, None, :]
    nm = _nuisance_summary(lw_all, G, c_eff)
    nm.update(sig or {"sigma": 0.0, "p_sigma0": 1.0, "p_sigma_large": 0.0})
    # mixture conditional on the called karyotype (QC flag mosaic_level_call)
    if st.N > 0:
        nk = _nuisance_summary(lw_all[..., k_map:k_map + 1], G, c_eff[:, k_map:k_map + 1])
        nm["p_mixture_call"], nm["mixture_call"] = nk["p_mixture"], nk["mixture"]
    else:
        nm["p_mixture_call"], nm["mixture_call"] = 0.0, 0.0
    region_z = None
    if rd is not None and rd.lmarg is not None:
        elbf, region_z = _region_diagnostics(P, ref, k_map, rd, st.N, th["tau"], nm["sigma"])
        chi2 = _pearson_regions(st.n_b, P[k_map], st.N, th["tau"], rd, nm["sigma"])
    else:
        elbf = _expected_log_bf(P, ref, st.N, th["tau"])
        chi2 = _pearson(st.n_b, P[k_map], st.N, th["tau"])
    elbf_state = None
    if st.N > 0:                    # output only (rule-out of common aneuploidies)
        elbf_state = euploid_elbf_state(terms, ll, G, mix_lp, stray_k, is_unaff, k_map, P,
                                        th["tau"], st.N, nm["sigma"], rd)
    return InferenceResult(
        log_post=log_post, post=post, log10_bf_vs_unaffected=log10_bf, map_index=k_map,
        nuisance_means=nm,
        chi2=chi2,
        expected_n_b=st.N * P[k_map], callable=elbf > LN20, marginal_loglik=marg,
        expected_log_bf=elbf, map_nuisance=th, ref_index=ref, is_unaffected=is_unaff,
        N=st.N, region_z=region_z, evidence=evid, elbf_state=elbf_state)
