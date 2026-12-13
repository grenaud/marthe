"""Tests for marthelib.model on a synthetic genome (count level, deterministic seeds).

Covers the rows of the spec's 'Required properties and tests' table that can
be checked at count level, plus algebraic checks of the implementation
against brute-force per-stratum formulas.
"""

import math
import os
import sys

import numpy as np
import pytest
from scipy import sparse
from scipy.special import gammaln

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from marthelib import model  # noqa: E402

# --------------------------------------------------------------------------
# Synthetic genome
# --------------------------------------------------------------------------

CHROMS = [str(i) for i in range(1, 23)] + ["X", "Y"]
SIZE_MB = [249, 243, 198, 191, 181, 171, 159, 146, 141, 136, 135, 134, 115, 107, 103, 90,
           81, 78, 59, 63, 48, 51, 155, 10]
GC_MEAN = [.417, .402, .397, .382, .395, .396, .407, .401, .413, .416, .416, .408, .385,
           .409, .422, .448, .455, .398, .483, .441, .408, .480, .395, .390]
GC_GRID = np.round(np.arange(0.20, 0.705, 0.01), 2)
LENGTHS = np.array([40, 60, 100])
LEN_MAP = np.array([0.70, 0.85, 0.92])          # mappable fraction by length


class Genome:
    """Bins (2 per autosome, 3 on X, 1 on Y), strata = GC x length, table M (S, B)."""

    def __init__(self, seed=1):
        rng = np.random.RandomState(seed)
        nb = {c: (3 if c == "X" else 1 if c == "Y" else 2) for c in CHROMS}
        self.chrom = np.array([c for c in CHROMS for _ in range(nb[c])])
        size = np.array([SIZE_MB[CHROMS.index(c)] / nb[c] for c in self.chrom])
        gc = np.array([GC_MEAN[CHROMS.index(c)] for c in self.chrom])
        gc = gc + rng.normal(0, 0.008, gc.size)
        dens = np.exp(-0.5 * ((GC_GRID[:, None] - gc[None, :]) / 0.06) ** 2)
        dens /= dens.sum(axis=0, keepdims=True)
        self.M = np.concatenate([lm * dens * size[None, :] * 1e6 for lm in LEN_MAP], axis=0)
        self.s_gc = np.tile(GC_GRID, LENGTHS.size)
        self.s_len = np.repeat(LENGTHS, GC_GRID.size)
        self.is_Y = self.chrom == "Y"
        self.B = self.chrom.size
        self.karyotypes()

    def dosage(self, x=2, y=0, extra=None):
        """Dosage vector for a karyotype with x X's, y Y's and autosomal gains."""
        d = np.ones(self.B)
        d[self.chrom == "X"] = x / 2.0
        d[self.chrom == "Y"] = y / 2.0
        for c, delta in (extra or {}).items():
            d[self.chrom == c] += delta / 2.0
        return d

    def karyotypes(self):
        """Small karyotype list with config-like priors."""
        spec = [("XX", 2, 0, None, None), ("XY", 1, 1, None, None),
                ("T21_f", 2, 0, {"21": 1}, 5e-4), ("T21_m", 1, 1, {"21": 1}, 5e-4),
                ("T18_f", 2, 0, {"18": 1}, 1e-4), ("T18_m", 1, 1, {"18": 1}, 1e-4),
                ("T13_f", 2, 0, {"13": 1}, 2.5e-5), ("T13_m", 1, 1, {"13": 1}, 2.5e-5),
                ("XXY", 2, 1, None, 1.5e-3), ("X0", 1, 0, None, 4e-4),
                ("XXX", 3, 0, None, 1e-3), ("XYY", 1, 2, None, 1e-3)]
        self.names = [s[0] for s in spec]
        self.D = np.array([self.dosage(x, y, e) for _, x, y, e, _ in spec])
        sex = ["F" if (y == 0) else "M" for _, x, y, _, _ in spec]
        prior = np.array([0.0 if p is None else p for *_, p in spec])
        for i, nm in enumerate(self.names[:2]):
            s = "F" if nm == "XX" else "M"
            prior[i] = 0.5 - sum(prior[j] for j in range(2, len(spec)) if sex[j] == s)
        self.log_prior = np.log(prior)
        self.partner = self.D[:2].copy()
        self.ref = np.array([1, 0] + [0 if s == "F" else 1 for s in sex[2:]])
        self.idx = {n: i for i, n in enumerate(self.names)}


def pi_tilde(M, d, eps=0.0, epsY=0.0, is_Y=None):
    """Brute-force per-stratum pi~(b|s) with renormalisation of missing parts."""
    S, B = M.shape
    is_Y = np.zeros(B, bool) if is_Y is None else is_Y
    out = np.zeros((S, B))
    for s in range(S):
        Ds, Ms, MY = (d * M[s]).sum(), M[s].sum(), M[s, is_Y].sum()
        parts, w = [], []
        if Ds > 0:
            parts.append(d * M[s] / Ds)
            w.append(1 - eps - epsY)
        parts.append(M[s] / Ms)
        w.append(eps)
        if MY > 0:
            parts.append(np.where(is_Y, M[s], 0) / MY)
            w.append(epsY)
        w = np.array(w) / sum(w)
        out[s] = sum(wi * pi for wi, pi in zip(w, parts))
    return out


def simulate(g, rng, d, N, w_gc=None, w_len=None, eps=0.0, epsY=0.0):
    """Draw n_sb: stratum weight = bias x dosage-weighted mass, then pi~(b|s)."""
    w = np.ones(g.M.shape[0])
    if w_gc is not None:
        w = w * w_gc(g.s_gc)
    if w_len is not None:
        w = w * w_len(g.s_len)
    q = (w * (g.M @ d))[:, None] * pi_tilde(g.M, d, eps, epsY, g.is_Y)
    n = rng.multinomial(N, (q / q.sum()).ravel()).reshape(q.shape)
    return n


def collapse(g, n_sb):
    """(Ns, n_b, M) restricted to strata with fragments."""
    keep = n_sb.sum(axis=1) > 0
    return n_sb[keep].sum(axis=1), n_sb[keep].sum(axis=0), g.M[keep]


def run(g, n_sb, grids=None):
    Ns, n_b, M = collapse(g, n_sb)
    return model.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y, grids,
                       ref_index=g.ref)


def unimodal_5fold(gc):
    return 1.0 + 4.0 * np.exp(-0.5 * ((gc - 0.45) / 0.05) ** 2)


@pytest.fixture(scope="module")
def g():
    return Genome()


# --------------------------------------------------------------------------
# Algebra against brute force
# --------------------------------------------------------------------------

def tiny_case(seed=3):
    """5 bins (last is Y), strata incl. a Y-only stratum and strata without Y."""
    rng = np.random.RandomState(seed)
    M = rng.uniform(1, 10, size=(6, 5))
    M[0, :4] = 0.0          # Y-only stratum
    M[1, 4] = 0.0           # no Y positions
    M[2, 4] = 0.0
    is_Y = np.array([False, False, False, False, True])
    Ns = np.array([3.0, 5, 7, 11, 13, 2])
    D = np.array([[1, 1, 1, 1, 0], [1, 1, 0.5, 1, 0.5], [1.5, 1, 1, 1, 0]])
    return M, Ns, D, is_Y


@pytest.mark.parametrize("eps,epsY,c,partner", [
    (1e-3, 0.0, 0.0, 0), (1e-2, 1e-3, 0.0, 0), (3e-3, 1e-4, 0.2, 1), (1e-4, 1e-5, 0.5, 0)])
def test_shares_match_brute_force(eps, epsY, c, partner):
    M, Ns, D, is_Y = tiny_case()
    P = model.expected_shares(Ns, M, D, is_Y, eps, epsY, c, D[partner])
    for k in range(D.shape[0]):
        d = (1 - c) * D[k] + c * D[partner]
        ref = (Ns[:, None] * pi_tilde(M, d, eps, epsY, is_Y)).sum(axis=0) / Ns.sum()
        np.testing.assert_allclose(P[k], ref, rtol=1e-12, atol=1e-15)
        assert P[k].sum() == pytest.approx(1.0, abs=1e-12)


def test_sparse_M_gives_same_result():
    M, Ns, D, is_Y = tiny_case()
    n_b = np.array([10, 9, 8, 7, 7.0])
    a = model.loglik_fixed(Ns, n_b, M, D, is_Y, 1e-3, 1e-4, 0.1, D[1], 1e4)
    b = model.loglik_fixed(Ns, n_b, sparse.csr_matrix(M), D, is_Y, 1e-3, 1e-4, 0.1, D[1], 1e4)
    np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("tau", [50.0, 1e4, np.inf])
def test_loglik_matches_dm_formula(tau):
    M, Ns, D, is_Y = tiny_case()
    n_b = np.array([10, 9, 0, 13, 9.0])
    P = model.expected_shares(Ns, M, D, is_Y, 1e-3, 1e-4)
    ll = model.loglik_fixed(Ns, n_b, M, D, is_Y, 1e-3, 1e-4, tau=tau)
    N = n_b.sum()
    for k in range(D.shape[0]):
        p = P[k]
        if np.isinf(tau):
            ref = (n_b * np.log(p)).sum()
        else:
            ref = (gammaln(tau) - gammaln(N + tau)
                   + (gammaln(n_b + tau * p) - gammaln(tau * p)).sum())
        assert ll[k] == pytest.approx(ref, rel=1e-12)


def test_dm_tends_to_multinomial():
    M, Ns, D, is_Y = tiny_case()
    n_b = np.array([10, 9, 3, 13, 6.0])
    a = model.loglik_fixed(Ns, n_b, M, D, is_Y, 1e-3, tau=1e8)
    b = model.loglik_fixed(Ns, n_b, M, D, is_Y, 1e-3, tau=np.inf)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_zero_probability_bin_with_count_is_minus_inf():
    M, Ns, D, is_Y = tiny_case()
    M = M[1:3]                       # strata without Y: Y bin has p = 0
    Ns = np.array([5.0, 7.0])
    n_b = np.array([3, 3, 3, 2, 1.0])
    ll = model.loglik_fixed(Ns, n_b, M, D, is_Y, 1e-3, tau=np.inf)
    assert np.all(np.isneginf(ll))
    ll0 = model.loglik_fixed(Ns, np.array([3, 3, 3, 3, 0.0]), M, D, is_Y, 1e-3, tau=1e3)
    assert np.all(np.isfinite(ll0))   # p = 0 and n = 0 is skipped


def test_single_stratum_collapsed_equals_stratified():
    M, Ns, D, is_Y = tiny_case()
    M1 = M[3:4]
    n = np.array([[4, 7, 1, 9, 3.0]])
    for k in range(D.shape[0]):
        a = model.loglik_fixed(n.sum(1), n[0], M1, D[k:k + 1], is_Y, 1e-3)[0]
        b = model.stratified_loglik(n, M1, D[k], eps=1e-3)
        assert a == pytest.approx(b, rel=1e-12)


def test_input_validation():
    M, Ns, D, is_Y = tiny_case()
    with pytest.raises(ValueError, match="differs"):
        model.loglik_fixed(Ns, np.ones(5), M, D, is_Y, 1e-3)
    M2 = M.copy()
    M2[5] = 0
    with pytest.raises(ValueError, match="no mappable"):
        model.loglik_fixed(Ns, np.full(5, Ns.sum() / 5), M2, D, is_Y, 1e-3)
    with pytest.raises(ValueError):
        model.make_grids({"eps": [0.0]})
    with pytest.raises(ValueError):
        model.make_grids({"bogus": [1]})


def test_grids_priors():
    G = model.make_grids()
    assert len(G.mix_c) == 13 and len(G.eps) == 20 and len(G.tau) == 10
    assert np.exp(G.mix_lp[G.mix_c == 0]).sum() == pytest.approx(0.8)
    assert np.exp(G.mix_lp).sum() == pytest.approx(1.0)
    assert np.exp(G.stray_lp).sum() == pytest.approx(1.0)
    assert np.exp(G.tau_lp).sum() == pytest.approx(1.0)
    fixed = model.make_grids({"c": [0.03]})
    assert len(fixed.mix_c) == 2 and np.allclose(np.exp(fixed.mix_lp), 0.5)


def test_mixture_prior_same_for_every_karyotype(g):
    """P(effective c = 0) is c0_prior (0.8) for every karyotype, including the
    unaffected ones whose same-sex-partner mixtures are no-ops (regression)."""
    G = model.make_grids()
    c_eff = model._effective_c(g.D, g.partner, G)
    w = np.exp(model._mixture_lp_per_k(G, c_eff))                      # (J, K)
    np.testing.assert_allclose(w.sum(axis=0), 1.0)
    np.testing.assert_allclose((w * (c_eff == 0)).sum(axis=0), 0.8)
    for k in (g.idx["XX"], g.idx["XY"], g.idx["T21_f"]):
        real = c_eff[:, k] > 0
        np.testing.assert_allclose(w[real, k], 0.2 / real.sum())
    fixed = model.make_grids({"c": [0.03]})
    cf = model._effective_c(g.D, g.partner, fixed)
    np.testing.assert_allclose(np.exp(model._mixture_lp_per_k(fixed, cf)), 0.5)


def test_marginal_matches_brute_force_with_per_k_mixture_prior(g):
    """infer's marginal likelihood = brute-force sum over the grid with the
    per-karyotype mixture prior; unaffected karyotypes get no 0.9 vs 0.8 bonus."""
    rng = np.random.RandomState(5)
    Ns, n_b, M = collapse(g, simulate(g, rng, g.D[g.idx["XX"]], 3000))
    grids = {"eps": [1e-3], "epsY": [0.0], "tau": [np.inf]}
    res = model.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y, grids,
                      ref_index=g.ref)
    G = model.make_grids(grids)
    for k in (g.idx["XX"], g.idx["XY"], g.idx["T21_f"]):
        terms = []
        for j in range(len(G.mix_c)):
            c, p = G.mix_c[j], G.mix_partner[j]
            ll = model.loglik_fixed(Ns, n_b, M, g.D[[k]], g.is_Y, 1e-3, 0.0, c, g.partner[p])[0]
            eff = 0.0 if np.array_equal(g.D[k], g.partner[p]) else c
            w = 0.8 if c == 0 else (0.0 if eff == 0 else None)
            terms.append((ll, w))
        n_real = sum(1 for _, w in terms if w is None)
        lw = [ll + math.log(w if w is not None else 0.2 / n_real) for ll, w in terms if w != 0.0]
        assert res.marginal_loglik[k] == pytest.approx(np.logaddexp.reduce(lw), rel=1e-10)


# --------------------------------------------------------------------------
# Spec table: zero fragments
# --------------------------------------------------------------------------

def test_zero_fragments_posterior_equals_prior(g):
    prior = np.exp(g.log_prior) / np.exp(g.log_prior).sum()
    for S in (0, 7):
        res = model.infer(np.zeros(S), np.zeros(g.B), g.M[:S], g.D, g.log_prior,
                          g.partner, g.is_Y, ref_index=g.ref)
        np.testing.assert_array_equal(res.post, prior)
        np.testing.assert_array_equal(res.log10_bf_vs_unaffected, 0.0)
        assert not res.callable.any()
        assert res.chi2["pvalue"] == 1.0
        G = model.make_grids()
        c_eff = model._effective_c(g.D, g.partner, G)               # (J, K)
        mlp = model._mixture_lp_per_k(G, c_eff)
        want = (np.exp(mlp) * c_eff * prior[None, :]).sum()
        assert res.nuisance_means["mixture"] == pytest.approx(want, rel=1e-10)
        assert res.nuisance_means["eps"] == pytest.approx(np.mean(G.eps))


def test_self_mixture_not_reported(g):
    """Mixing a karyotype with an identical partner is a no-op and must not
    show up as mixture in the summary (XY sample, XY partner)."""
    rng = np.random.RandomState(91)
    r = run(g, simulate(g, rng, g.D[g.idx["XY"]], 100000, eps=1e-3))
    assert r.map_index == g.idx["XY"]
    assert r.nuisance_means["mixture"] < 0.01
    assert r.map_nuisance["mixture"] == 0.0


# --------------------------------------------------------------------------
# Spec table: LLR linear in N (tau = inf, eps and c fixed)
# --------------------------------------------------------------------------

def _llr(g, n_sb, a, b, eps=1e-3):
    Ns, n_b, M = collapse(g, n_sb)
    ll = model.loglik_fixed(Ns, n_b, M, g.D[[a, b]], g.is_Y, eps, 0.0, 0.0, None, np.inf)
    return ll[0] - ll[1]


def test_llr_exactly_linear_under_exact_scaling(g):
    rng = np.random.RandomState(11)
    n = simulate(g, rng, g.D[g.idx["T21_f"]], 20000)
    a, b = g.idx["T21_f"], g.idx["XX"]
    base = _llr(g, n, a, b)
    for m in (2, 5, 17):
        assert _llr(g, m * n, a, b) == pytest.approx(m * base, rel=1e-10)


def test_llr_linear_in_N_on_downsampling_mean(g):
    rng = np.random.RandomState(12)
    full = simulate(g, rng, g.D[g.idx["T21_f"]], 400000)
    a, b = g.idx["T21_f"], g.idx["XX"]
    fracs = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    means, ses, Ns = [], [], []
    for f in fracs:
        v = [_llr(g, rng.binomial(full, f), a, b) for _ in range(60)]
        means.append(np.mean(v))
        ses.append(np.std(v) / np.sqrt(len(v)))
        Ns.append(f * full.sum())
    means, ses, Ns = map(np.array, (means, ses, Ns))
    # weighted straight-line fit; intercept consistent with 0, slope = per-fragment LLR
    X = np.vstack([np.ones_like(Ns), Ns]).T
    W = 1 / ses ** 2
    cov = np.linalg.inv(X.T @ (W[:, None] * X))
    coef = cov @ X.T @ (W * means)
    assert abs(coef[0]) < 4 * math.sqrt(cov[0, 0]) + 0.5
    assert coef[1] > 0
    resid = (means - X @ coef) / ses
    assert np.all(np.abs(resid) < 4.5)


# --------------------------------------------------------------------------
# Spec table: same counts, longer fragments
# --------------------------------------------------------------------------

def test_longer_fragments_change_result_only_through_strata(g):
    """No read-length input exists: rescaling each stratum's mappable count
    (e.g. a longer-fragment table with a different mappable fraction) or
    relabelling strata leaves the result unchanged, at any nuisance values."""
    rng = np.random.RandomState(21)
    n = simulate(g, rng, g.D[g.idx["XXY"]], 30000, eps=1e-3)
    Ns, n_b, M = collapse(g, n)
    r0 = model.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y, ref_index=g.ref)
    scale = rng.uniform(0.2, 3.0, size=M.shape[0])
    perm = rng.permutation(M.shape[0])
    r1 = model.infer(Ns[perm], n_b, (scale[:, None] * M)[perm], g.D, g.log_prior,
                     g.partner, g.is_Y, ref_index=g.ref)
    np.testing.assert_allclose(r1.log_post, r0.log_post, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(r1.expected_n_b, r0.expected_n_b, rtol=1e-9)
    # the same counts in strata with a genuinely different (length-dependent)
    # mappability pattern change the result only through M
    M_long = M * np.where(g.is_Y, 1.5, 1.0)[None, :]
    r2 = model.infer(Ns, n_b, M_long, g.D, g.log_prior, g.partner, g.is_Y, ref_index=g.ref)
    assert not np.allclose(r2.log_post, r0.log_post)


# --------------------------------------------------------------------------
# Spec table: GC and length bias of arbitrary shape
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bias", ["gc_unimodal_5fold", "gc_at_rich", "length", "gc_x_length"])
def test_bias_cancels_exactly_in_expectation(g, bias):
    """Noise-free expected counts of an XX library with an arbitrary GC/length
    bias: the true karyotype's shares reproduce the bin totals exactly (any bias
    shape), the truth beats every alternative including a GC-rich trisomy, while
    a model without strata is visibly off on GC-extreme chromosomes."""
    w = {"gc_unimodal_5fold": unimodal_5fold(g.s_gc),
         "gc_at_rich": np.exp(-8 * g.s_gc),
         "length": np.where(g.s_len == 40, 3.0, np.where(g.s_len == 60, 1.0, 0.4)),
         "gc_x_length": unimodal_5fold(g.s_gc) * (g.s_len / 40.0) ** -1.5}[bias]
    d = g.D[g.idx["XX"]]
    q = (w * (g.M @ d))[:, None] * pi_tilde(g.M, d)
    n = 1e6 * q / q.sum()
    Ns, n_b = n.sum(1), n.sum(0)
    D = np.vstack([d] + [g.dosage(2, 0, {c: dl}) for c in ("19", "22", "4", "21")
                         for dl in (1, -1)])
    P = model.expected_shares(Ns, g.M, D[:1], g.is_Y, 1e-12, 0.0)[0]
    np.testing.assert_allclose(1e6 * P, n_b, rtol=1e-8, atol=1e-6)
    ll = model.loglik_fixed(Ns, n_b, g.M, D, g.is_Y, 1e-3)
    assert np.argmax(ll) == 0
    naive = model.expected_shares(np.array([1e6]), g.M.sum(0, keepdims=True), D[:1],
                                  g.is_Y, 1e-12, 0.0)[0]
    if bias.startswith("gc"):
        rel = n_b[~g.is_Y] / (1e6 * naive[~g.is_Y]) - 1
        assert np.max(np.abs(rel)) > 0.05


@pytest.mark.parametrize("truth,N", [("T21_f", 15000), ("XXY", 8000), ("T18_m", 8000)])
def test_gc_length_bias_posteriors_match_unbiased(g, truth, N):
    rng = np.random.RandomState(31 + len(truth))
    d = g.D[g.idx[truth]]
    k, ref = g.idx[truth], g.ref[g.idx[truth]]
    w_len = lambda L: np.where(L == 40, 3.0, np.where(L == 60, 1.0, 0.4))
    res = {"flat": [], "bias": []}
    for _ in range(25):
        for name, kw in (("flat", {}), ("bias", {"w_gc": unimodal_5fold, "w_len": w_len})):
            r = run(g, simulate(g, rng, d, N, eps=1e-3, **kw))
            res[name].append((r.log10_bf_vs_unaffected[k] - r.log10_bf_vs_unaffected[ref],
                              r.post[k]))
    f, b = np.array(res["flat"]), np.array(res["bias"])
    se = math.sqrt(f[:, 0].var() / len(f) + b[:, 0].var() / len(b))
    assert abs(f[:, 0].mean() - b[:, 0].mean()) < 4 * se
    assert abs(f[:, 1].mean() - b[:, 1].mean()) < 0.12


# --------------------------------------------------------------------------
# Spec table: stray Y in an XX sample; XX/XY mixture
# --------------------------------------------------------------------------

@pytest.mark.parametrize("eps,epsY,N", [(1e-3, 0.0, 100000), (3e-3, 0.0, 300000),
                                        (1e-2, 0.0, 300000), (1e-3, 1e-3, 300000)])
def test_stray_Y_in_XX_stays_female(g, eps, epsY, N):
    rng = np.random.RandomState(41)
    n_y = 0
    for _ in range(3):
        n = simulate(g, rng, g.D[g.idx["XX"]], N, eps=eps, epsY=epsY)
        n_y += n[:, g.is_Y].sum()
        r = run(g, n)
        assert r.map_index == g.idx["XX"]
        assert r.post[g.idx["XX"]] > 0.99
        # c = 0.02 male contamination is nearly indistinguishable from strays
        assert r.nuisance_means["mixture"] < 0.05
    if eps * N >= 1000:
        assert n_y > 0


def test_xx_xy_mixture_not_called_xxy(g):
    rng = np.random.RandomState(51)
    d = 0.8 * g.D[g.idx["XX"]] + 0.2 * g.D[g.idx["XY"]]
    for N in (200000, 1000000):
        r = run(g, simulate(g, rng, d, N, eps=1e-3))
        assert r.post[g.idx["XXY"]] < 1e-3
        assert r.map_index == g.idx["XX"]
        assert r.map_nuisance["mixture"] == pytest.approx(0.2)
        assert r.map_nuisance["partner"] == 1
        assert abs(r.nuisance_means["mixture"] - 0.2) < 0.03
    # sanity: real XXY at the same depth is called XXY
    r = run(g, simulate(g, rng, g.D[g.idx["XXY"]], 200000, eps=1e-3))
    assert r.map_index == g.idx["XXY"] and r.post[g.idx["XXY"]] > 0.99


# --------------------------------------------------------------------------
# Spec table: stratified reference against the collapsed form at tau = inf
# --------------------------------------------------------------------------

def test_stratified_vs_collapsed(g):
    rng = np.random.RandomState(61)
    truth = g.idx["T21_f"]
    others = [g.idx[n] for n in ("XX", "T18_f", "T13_f", "XXX", "X0")]
    ks = [truth] + others
    diffs, same_rank = [], 0
    R = 40
    for _ in range(R):
        n = simulate(g, rng, g.D[truth], 20000, w_gc=unimodal_5fold)
        Ns, n_b, M = collapse(g, n)
        n_kept = n[n.sum(1) > 0]
        coll = model.loglik_fixed(Ns, n_b, M, g.D[ks], g.is_Y, 0.0)
        strat = np.array([model.stratified_loglik(n_kept, M, g.D[k]) for k in ks])
        same_rank += np.array_equal(np.argsort(-coll), np.argsort(-strat))
        diffs.append((strat[0] - strat[1:]) - (coll[0] - coll[1:]))
        assert np.argmax(coll) == np.argmax(strat)
    diffs = np.array(diffs)
    mean, se = diffs.mean(axis=0), diffs.std(axis=0) / math.sqrt(R)
    assert np.all(mean > -3 * se - 1e-9)
    assert same_rank >= 0.9 * R


# --------------------------------------------------------------------------
# Outputs: Bayes factors, callability, chi2, expected counts
# --------------------------------------------------------------------------

def test_outputs_and_callability(g):
    rng = np.random.RandomState(71)
    r = run(g, simulate(g, rng, g.D[g.idx["T21_m"]], 200000, eps=1e-3))
    K = g.D.shape[0]
    assert r.post.shape == (K,) and r.post.sum() == pytest.approx(1.0)
    assert r.map_index == g.idx["T21_m"]
    assert max(r.log10_bf_vs_unaffected[:2]) == 0.0
    assert r.log10_bf_vs_unaffected[g.idx["T21_m"]] > 2
    assert r.expected_n_b.sum() == pytest.approx(200000)
    assert r.callable[g.idx["T21_m"]] and r.callable[g.idx["XXY"]]
    assert not r.chi2["flag"]
    assert r.chi2["df"] == g.B - 1
    small = run(g, simulate(g, rng, g.D[g.idx["XY"]], 50, eps=1e-3))
    assert not small.callable[g.idx["T21_m"]]


def test_default_reference_heuristic_matches_explicit_for_autosomal(g):
    rng = np.random.RandomState(81)
    Ns, n_b, M = collapse(g, simulate(g, rng, g.D[g.idx["XX"]], 5000))
    r = model.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y)
    assert list(np.flatnonzero(r.is_unaffected)) == [0, 1]
    for n in ("T21_f", "T21_m", "T18_f", "T13_m", "XXX", "XYY"):
        assert r.ref_index[g.idx[n]] == g.ref[g.idx[n]]
