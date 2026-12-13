"""Region-level (chromosome-scale) dispersion sigma_c of marthelib.model (spec_review
amendment 4): the Laplace approximation of the region-effect integral against brute-force
numerical integration (levels and, above all, log Bayes factors between hypotheses), the
region DM likelihood and its maximum, the digamma/trigamma helper, exactness of the grid
pruning, the sigma_c = 0 path, and the behaviour on a synthetic genome with
chromosome-scale distortion (the simKaryo *_0_01 case)."""

import itertools
import os
import sys

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from marthelib import model  # noqa: E402
import test_model as TM  # noqa: E402


# --------------------------------------------------------------------------
# region_delta against brute-force integration
# --------------------------------------------------------------------------

def _dm_regions(n, p, tau):
    """Region-level DM (multinomial for tau = inf) log likelihood, rows of p."""
    if np.isinf(tau):
        return (n * np.log(p)).sum(-1)
    a = tau * p
    return (gammaln(n + a) - gammaln(a)).sum(-1) + gammaln(tau) - gammaln(n.sum() + tau)


def _brute_delta(n, p, tau, var, nodes=20):
    """log E_u[DM(n | tau pi(u))] - log DM(n | tau p), u_r ~ N(0, var_r) independent,
    pi(u) = p e^u / sum p e^u, by adaptive Gauss-Hermite quadrature (nodes centred on the
    mode of the integrand and scaled by its curvature)."""
    R = len(p)
    sd = np.sqrt(var)

    def h(u):
        u = np.atleast_2d(u)
        q = p * np.exp(u)
        q = q / q.sum(-1, keepdims=True)
        return (_dm_regions(n, q, tau) - 0.5 * ((u / sd) ** 2).sum(-1)
                - np.log(sd * np.sqrt(2 * np.pi)).sum())
    u0 = np.log(np.maximum(n, 0.5) / n.sum() / p)
    m = minimize(lambda u: -h(u)[0], u0 - u0.mean(), method="BFGS",
                 options=dict(gtol=1e-10)).x
    e = 1e-4
    H = np.zeros((R, R))
    for i in range(R):
        for j in range(R):
            ei, ej = np.eye(R)[i] * e, np.eye(R)[j] * e
            H[i, j] = (h(m + ei + ej) - h(m + ei - ej) - h(m - ei + ej) + h(m - ei - ej))[0] / (4 * e * e)
    C = np.linalg.inv(-H)
    Lc = np.linalg.cholesky(C)
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    X = np.array(list(itertools.product(x, repeat=R)))
    W = np.prod(np.array(list(itertools.product(w, repeat=R))), axis=1)
    U = m + X @ Lc.T
    logphi = -0.5 * (X ** 2).sum(1) - 0.5 * np.log(np.linalg.det(2 * np.pi * C))
    return logsumexp(h(U) - logphi + np.log(W / W.sum())) - _dm_regions(n, p, tau)


CASES = [(2000, np.inf, 0.05), (2000, 3e4, 0.1), (20000, np.inf, 0.02), (20000, 3e4, 0.1),
         (200000, np.inf, 0.1), (200000, 3e4, 0.05)]


@pytest.mark.parametrize("N,tau,sigma", CASES)
def test_region_delta_matches_bruteforce(N, tau, sigma):
    rng = np.random.RandomState(int(N) % 97 + int(sigma * 100))
    p = rng.dirichlet(np.ones(3) * 3)
    true = p * np.exp(rng.normal(0, 0.08, 3))
    n = rng.multinomial(N, true / true.sum()).astype(float)
    approx = model.region_delta(N * p, n, N, np.array([tau]), np.array([sigma]))[0, 0]
    exact = _brute_delta(n, p, tau, np.full(3, sigma ** 2))
    assert abs(approx - exact) < 0.2 + 0.01 * abs(exact)


def test_region_delta_with_region_variance_and_large_departure():
    """omega_r^2 per region, and one region 1.5x its expectation (a trisomy-sized step)."""
    p = np.array([0.5, 0.3, 0.15, 0.05])
    true = p * np.array([1.0, 1.0, 1.0, 1.5])
    n = np.round(20000 * true / true.sum())
    N = n.sum()
    om = np.array([0.0, 0.0, 0.02, 0.2]) ** 2
    for tau, sigma in ((np.inf, 0.05), (3e4, 0.1)):
        approx = model.region_delta(N * p, n, N, np.array([tau]), np.array([sigma]), om)[0, 0]
        exact = _brute_delta(n, p, tau, sigma ** 2 + om, nodes=14)
        assert abs(approx - exact) < 0.3 + 0.01 * abs(exact)


def test_region_delta_zero_without_dispersion():
    rng = np.random.RandomState(3)
    mu = rng.uniform(10, 1e4, (4, 5, 7))
    n = rng.poisson(mu[0, 0]).astype(float)
    d = model.region_delta(mu, n, n.sum(), np.array([1e3, np.inf]), np.array([0.0, 0.1]))
    assert d.shape == (2, 4, 5, 2)
    assert np.all(d[0] == 0.0) and np.all(np.isfinite(d[1]))


# Review 1 finding 1 (regression): the old Gaussian approximation of Delta was accurate in
# level for the hypothesis that fits but not for the others, so the log Bayes factor
# between hypotheses was off by up to ~20 nats here (and hundreds on real samples).
BF_CASES = [(tau, sig, fac) for tau in (1e2, 1e3, 3e4, np.inf) for sig in (0.05, 0.15)
            for fac in (1.5, 0.5)]


@pytest.mark.parametrize("tau,sigma,fac", BF_CASES)
def test_region_log_bf_between_hypotheses_matches_quadrature(tau, sigma, fac):
    """Data from the euploid hypothesis (with region effects); log marginal likelihood
    ratio of euploid vs one region x1.5 / x0.5 (omega_r = 0 on that region) within 0.1
    nats of adaptive quadrature, also at small tau."""
    p0 = np.array([0.45, 0.3, 0.15, 0.1])
    p1 = p0.copy()
    p1[3] *= fac
    p1 /= p1.sum()
    rng = np.random.RandomState(int(fac * 10) + int(sigma * 100))
    q = p0 * np.exp(rng.normal(0, sigma, 4))
    N = 20000
    n = rng.multinomial(N, q / q.sum()).astype(float)
    om = np.array([0.0, 0.0, 0.02, 0.0]) ** 2
    v = sigma ** 2 + om

    def approx(p):
        d = model.region_delta(N * p, n, N, np.array([tau]), np.array([sigma]), om)[0, 0]
        return _dm_regions(n, p, tau) + d
    exact = [_dm_regions(n, p, tau) + _brute_delta(n, p, tau, v, nodes=14) for p in (p0, p1)]
    a0, a1 = approx(p0), approx(p1)
    assert abs((a0 - a1) - (exact[0] - exact[1])) < 0.1
    assert abs(a0 - exact[0]) < 0.1 and abs(a1 - exact[1]) < 0.1


def test_laplace_far_hypothesis_converges():
    """A hypothesis far from the data (one region x2, another x0.5, sigma small) needs
    more than the default Newton steps; the refinement reaches the mode and the value
    matches the quadrature."""
    p = np.array([0.4, 0.3, 0.2, 0.1])
    true = p * np.array([1.0, 1.0, 0.5, 2.0])
    n = np.round(50000 * true / true.sum())
    N = n.sum()
    for tau in (1e3, np.inf):
        approx = model.region_delta(N * p, n, N, np.array([tau]), np.array([0.05]))[0, 0]
        exact = _brute_delta(n, p, tau, np.full(4, 0.05 ** 2), nodes=14)
        assert abs(approx - exact) < 0.1 + 1e-3 * abs(exact)


@pytest.mark.parametrize("tau", [3e2, 1e4, 1e6, np.inf])
def test_region_loglik_and_its_maximum(tau):
    """region_loglik differences are exact DM log likelihood ratios; region_loglik_max is
    the supremum (Review 1 finding 3: for finite tau it is not at p = n / N, by up to
    tens of nats at small tau, so a saturated-model shortcut is not a bound)."""
    rng = np.random.RandomState(5)
    p = rng.dirichlet(np.ones(6))
    n = rng.multinomial(50000, p).astype(float)
    N = n.sum()
    p2 = p * np.array([1.3, 1, 1, 0.7, 1, 1])
    p2 /= p2.sum()
    d = model.region_loglik(n, N * p, tau) - model.region_loglik(n, N * p2, tau)
    assert abs(d - (_dm_regions(n, p, tau) - _dm_regions(n, p2, tau))) < 1e-6 * max(1, abs(d))
    lmax = model.region_loglik_max(n, tau)
    sat = float(model.region_loglik(n, n, tau))
    assert lmax >= sat - 1e-6
    cand = rng.dirichlet(n + 1, 2000)
    assert np.all(model.region_loglik(n, cand, tau) <= lmax + 1e-6)
    if not np.isinf(tau):
        # a local perturbation of the optimal shares does not improve it
        best = minimize(lambda x: -model.region_loglik(n, np.exp(x), tau), np.log(n / N),
                        method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-8,
                                                           fatol=1e-10)).fun
        assert -best <= lmax + 1e-3 and -best >= lmax - 1e-2


def test_psi_tri_matches_scipy():
    from scipy.special import digamma, polygamma
    x = np.concatenate([10 ** np.linspace(-6, 8, 2000), [0.5, 1.0, 5.999, 6.0, 6.001]])
    psi, tri = model._psi_tri(x)
    np.testing.assert_allclose(psi, digamma(x), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(tri, polygamma(1, x), rtol=1e-8)


# --------------------------------------------------------------------------
# infer: sigma_c = 0 path and synthetic genome
# --------------------------------------------------------------------------

class FineGenome(TM.Genome):
    """TM.Genome with 8 bins per autosome, 6 on X and 2 on Y (bin-level scatter then
    pins tau, as on the real ~3 Mb bins, so chromosome-scale departures are not absorbed
    by a small tau)."""

    def __init__(self, seed=1):
        rng = np.random.RandomState(seed)
        nb = {c: (6 if c == "X" else 2 if c == "Y" else 8) for c in TM.CHROMS}
        self.chrom = np.array([c for c in TM.CHROMS for _ in range(nb[c])])
        size = np.array([TM.SIZE_MB[TM.CHROMS.index(c)] / nb[c] for c in self.chrom])
        gc = np.array([TM.GC_MEAN[TM.CHROMS.index(c)] for c in self.chrom])
        gc = gc + rng.normal(0, 0.008, gc.size)
        dens = np.exp(-0.5 * ((TM.GC_GRID[:, None] - gc[None, :]) / 0.06) ** 2)
        dens /= dens.sum(axis=0, keepdims=True)
        self.M = np.concatenate([lm * dens * size[None, :] * 1e6 for lm in TM.LEN_MAP], axis=0)
        self.s_gc = np.tile(TM.GC_GRID, TM.LENGTHS.size)
        self.s_len = np.repeat(TM.LENGTHS, TM.GC_GRID.size)
        self.is_Y = self.chrom == "Y"
        self.B = self.chrom.size
        self.karyotypes()


@pytest.fixture(scope="module")
def g():
    return FineGenome()


def _regions(g):
    """One region per chromosome of the synthetic genome."""
    return np.array([TM.CHROMS.index(c) for c in g.chrom])


def _run(g, n_sb, dispersion, grids=None):
    Ns, n_b, M = TM.collapse(g, n_sb)
    gr = dict(model.DISPERSION_GRIDS) if dispersion else None
    if grids:
        gr = dict(gr or {}, **grids)
    return model.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y, gr, ref_index=g.ref,
                       regions=_regions(g) if dispersion else None)


def test_sigma_zero_grid_is_the_original_model(g):
    rng = np.random.RandomState(11)
    n_sb = TM.simulate(g, rng, g.D[g.idx["T21_m"]], 30000, eps=1e-3)
    Ns, n_b, M = TM.collapse(g, n_sb)
    a = model.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y, ref_index=g.ref)
    b = model.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y, {"sigma": [0.0]},
                    ref_index=g.ref, regions=_regions(g))
    assert np.array_equal(a.log_post, b.log_post)
    assert np.array_equal(a.marginal_loglik, b.marginal_loglik)
    assert a.map_nuisance == b.map_nuisance


def _distortion(g, rng, big=True):
    """Per-chromosome multiplicative distortion like the name-hash subsampled simKaryo
    *_0_01 files: chr11-15 and 22 up, chr16-19 down, chr13 +20 %, the rest N(0, 0.03)."""
    w = {c: float(np.exp(rng.normal(0, 0.03))) for c in TM.CHROMS}
    if big:
        for c in ("11", "12", "14", "15", "22"):
            w[c] = 1.10
        for c in ("16", "17", "18", "19"):
            w[c] = 0.92
        w["13"] = 1.20
    w["X"] = w["Y"] = 1.0
    return np.array([w[c] for c in g.chrom])


def test_chromosome_scale_distortion_no_confident_trisomy(g):
    """Many chromosomes off by ~10 % and chr13 by +20 %: without region dispersion a
    (mosaic) trisomy 13 absorbs the excess; with it sigma_c is learned (~0.05-0.1) and the
    euploid call stands.  A true trisomy 21 under the same distortion is still called."""
    rng = np.random.RandomState(7)
    w = _distortion(g, rng)
    n_sb = TM.simulate(g, rng, g.D[g.idx["XX"]] * w, 400000, eps=1e-3)
    base = _run(g, n_sb, False)
    disp = _run(g, n_sb, True)
    assert base.post[g.idx["XX"]] < 0.5                       # the failure being fixed
    assert disp.post[g.idx["XX"]] > 0.95
    assert disp.post[g.idx["T13_f"]] < 0.01
    assert 0.04 <= disp.nuisance_means["sigma"] <= 0.15
    assert disp.nuisance_means["p_sigma_large"] > 0.95
    n_sb = TM.simulate(g, rng, g.D[g.idx["T21_f"]] * w, 400000, eps=1e-3)
    t21 = _run(g, n_sb, True)
    assert t21.post[g.idx["T21_f"]] > 0.95


@pytest.mark.parametrize("name,N", [("XX", 100000), ("T21_m", 100000), ("XYY", 1000000),
                                    ("X0", 100000), ("XXY", 100000)])
def test_clean_sample_calls_unchanged(g, name, N):
    """No chromosome-scale noise: sigma_c ~ 0 and the call and its posterior as without."""
    rng = np.random.RandomState(N % 1000 + len(name))
    w = _distortion(g, rng, big=False) ** 0.1                 # ~0.3 % noise
    n_sb = TM.simulate(g, rng, g.D[g.idx[name]] * w, N, eps=1e-3)
    base = _run(g, n_sb, False)
    disp = _run(g, n_sb, True)
    k = g.idx[name]
    assert base.map_index == k and disp.map_index == k
    assert abs(disp.post[k] - base.post[k]) < 0.1
    assert disp.post[k] > 0.99 or base.post[k] < 0.99
    assert disp.nuisance_means["sigma"] < 0.02
    assert disp.nuisance_means["p_sigma_large"] < 0.5


def test_dispersion_without_fragments_returns_prior(g):
    S = g.M.shape[0]
    r = model.infer(np.zeros(S), np.zeros(g.B), g.M, g.D, g.log_prior, g.partner, g.is_Y,
                    dict(model.DISPERSION_GRIDS), ref_index=g.ref, regions=_regions(g))
    np.testing.assert_allclose(r.post, np.exp(g.log_prior) / np.exp(g.log_prior).sum())


def test_pruned_grid_gives_the_same_posterior(g, monkeypatch):
    """Delta is evaluated only where it can matter (pruning bound, refinement of
    unconverged Newton steps only near the best points): the posterior and the nuisance
    summaries equal those with every grid point evaluated and refined."""
    rng = np.random.RandomState(7)
    w = _distortion(g, rng)
    n_sb = TM.simulate(g, rng, g.D[g.idx["T21_f"]] * w, 400000, eps=1e-3)
    a = _run(g, n_sb, True)
    ev = model._RegionDispersion.evaluate
    monkeypatch.setattr(model, "_PRUNE_NATS", 1e9)
    monkeypatch.setattr(model._RegionDispersion, "evaluate",
                        lambda self, t, sel, base=None, floor=None: ev(self, t, sel))
    b = _run(g, n_sb, True)
    np.testing.assert_allclose(a.post, b.post, atol=1e-9)
    np.testing.assert_allclose(a.log_post[a.post > 1e-12], b.log_post[a.post > 1e-12],
                               atol=1e-6)
    for key in ("sigma", "p_sigma_large", "p_sigma0"):
        assert abs(a.nuisance_means[key] - b.nuisance_means[key]) < 1e-9


def test_region_z_flags_outlying_region(g):
    """A single region (chr 5) 25 % off with no chromosome-scale noise elsewhere: the
    region residual of the call exceeds the QC threshold there and nowhere else."""
    from marthelib import output
    rng = np.random.RandomState(4)
    w = np.where(g.chrom == "5", 1.25, 1.0)
    n_sb = TM.simulate(g, rng, g.D[g.idx["XX"]] * w, 400000, eps=1e-3)
    r = _run(g, n_sb, True)
    names = ["chr%s" % c for c in TM.CHROMS]
    z = np.abs(r.region_z)
    assert z.shape == (len(TM.CHROMS),)
    assert np.argmax(z) == TM.CHROMS.index("5") and z.max() > output.REGION_Z_FLAG
    flags = output.region_outliers(r, names)
    assert flags and flags[0] == "chr5"


def test_strong_alternative_flag():
    """Review 2 finding 2: an unaffected call whose posterior rests on the prior against an
    aneuploidy with log10 BF > 2 is flagged; a call with no strong alternative is not."""
    from types import SimpleNamespace as NS
    from marthelib import output
    conds = [NS(name="unaffectedfemale", is_unaffected=True),
             NS(name="unaffectedmale", is_unaffected=True),
             NS(name="Down_f", is_unaffected=False), NS(name="Patau_f", is_unaffected=False)]
    res = NS(N=1e5, map_index=0, log10_bf_vs_unaffected=np.array([0.0, -5.0, 2.5, 1.0]),
             chi2={}, nuisance_means={}, region_z=None)
    assert output.strong_alternative(res, conds) == "Down_f"
    assert "strong_alternative:Down_f" in output.qc_flags(res, {}, {}, True, None, conds)
    res.log10_bf_vs_unaffected = np.array([0.0, -5.0, 1.5, 1.0])
    assert output.strong_alternative(res, conds) is None
    res.map_index, res.log10_bf_vs_unaffected = 2, np.array([0.0, -5.0, 9.0, 1.0])
    assert output.strong_alternative(res, conds) is None


def test_full_regions_labels_unlabelled_bins():
    r = model.full_regions(np.array([0, 0, -1, 2, -1]))
    assert list(r[[0, 1, 3]]) == [0, 0, 2] and len(set(r[[2, 4]]) - {0, 2}) == 2
