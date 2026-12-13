"""Regression test: the optimised model.infer against the frozen pre-optimisation
implementation (tests/_reference_model.py) on random problems.

Required: log posteriors equal within 1e-8 (absolute) and posterior means of the
nuisance parameters within 1e-8; every other output must agree as well.  The
problems cover dense and sparse M, strata without Y positions (A2 terms),
Y-only strata (zero D_s for female karyotypes: correction terms), mixtures,
overdispersed and multinomial data, N from 0 to 1e6, integer and non-integer
counts, and non-default grids (no c = 0 state, no tau = inf, single values).
"""

import os
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _reference_model as ref  # noqa: E402
from marthelib import model  # noqa: E402

N_PROBLEMS = 24


def _genome(rng):
    """Bins (autosomal 'arms', X, Y), karyotypes and a GC x length table M."""
    n_arm = rng.randint(4, 12)
    arm_len = rng.randint(2, 9, n_arm)
    nX, nY = rng.randint(2, 7), rng.randint(1, 4)
    arm = np.concatenate([np.full(n, i) for i, n in enumerate(arm_len)] + [np.full(nX + nY, -1)])
    chrom = np.array(["A"] * int(arm_len.sum()) + ["X"] * nX + ["Y"] * nY)
    B = chrom.size
    is_Y = chrom == "Y"
    size = rng.uniform(1e6, 8e6, B)
    gc = rng.uniform(0.36, 0.48, B)
    mapf = np.where(is_Y, rng.uniform(0.1, 0.4), rng.uniform(0.6, 0.95, B))
    L = np.sort(rng.choice(np.arange(30, 400), rng.randint(2, 9), replace=False)).astype(float)
    G = np.round(np.arange(0.20, 0.701, 0.02), 2)
    rows = []
    for ln in L:
        sd = np.sqrt(0.04 ** 2 + gc * (1 - gc) / ln)
        dens = np.exp(-0.5 * ((G[:, None] - gc[None, :]) / sd[None, :]) ** 2)
        dens /= dens.sum(axis=0, keepdims=True)
        rows.append(np.round(dens * (size * mapf)[None, :] * min(1.0, ln / 100.0)))
    M = np.concatenate(rows, axis=0)
    s_gc = np.tile(G, L.size)
    if rng.rand() < 0.4:                       # strata without Y positions (A2 path)
        M[np.ix_(s_gc > 0.55, is_Y)] = 0.0
    if rng.rand() < 0.4:                       # Y-only strata (zero D_s for XX: corrections)
        extra = np.zeros((rng.randint(1, 4), B))
        extra[:, is_Y] = rng.randint(1, 2000, (extra.shape[0], nY))
        M = np.concatenate([M, extra], axis=0)
        s_gc = np.concatenate([s_gc, np.full(extra.shape[0], 0.45)])

    def dosage(x, y, arm_delta=None):
        d = np.ones(B)
        d[chrom == "X"], d[chrom == "Y"] = x / 2.0, y / 2.0
        if arm_delta is not None:
            d[arm == arm_delta[0]] += arm_delta[1] / 2.0
        return d

    D, prior, sexes = [dosage(2, 0), dosage(1, 1)], [0.0, 0.0], ["F", "M"]
    for _ in range(rng.randint(2, 14)):
        a, delta = rng.randint(n_arm), rng.choice([-1, 1, 2])
        for sx, (x, y) in (("F", (2, 0)), ("M", (1, 1))):
            D.append(dosage(x, y, (a, delta)))
            prior.append(10 ** rng.uniform(-6, -3))
            sexes.append(sx)
    for x, y in [(2, 1), (1, 0), (3, 0), (1, 2)][:rng.randint(0, 5)]:
        D.append(dosage(x, y))
        prior.append(10 ** rng.uniform(-4, -3))
        sexes.append("F" if y == 0 else "M")
    D, prior, sexes = np.array(D), np.array(prior), np.array(sexes)
    for i, s in ((0, "F"), (1, "M")):
        prior[i] = 0.5 - prior[2:][sexes[2:] == s].sum()
    ref_index = np.array([1, 0] + [0 if s == "F" else 1 for s in sexes[2:]])
    return dict(M=M, D=D, log_prior=np.log(prior), partner=D[:2].copy(), is_Y=is_Y,
                ref_index=ref_index, s_gc=s_gc)


def _sample(g, rng, N, integer=True):
    """(Ns, n_b, M) restricted to observed strata."""
    K = g["D"].shape[0]
    k = rng.choice([0, 1, rng.randint(K)])
    c = 0.0 if rng.rand() < 0.6 else rng.uniform(0.02, 0.4)
    d = (1 - c) * g["D"][k] + c * g["partner"][rng.randint(2)]
    eps, epsY = 10 ** rng.uniform(-4, -2), (0.0 if rng.rand() < 0.5 else 10 ** rng.uniform(-5, -3))
    M = g["M"]
    w = (1.0 + 3.0 * np.exp(-0.5 * ((g["s_gc"] - 0.45) / 0.07) ** 2)) * (M @ d + eps * M.sum(1))
    if N == 0:
        keep = np.flatnonzero(M.sum(1) > 0)[:5]
        return np.zeros(keep.size), np.zeros(M.shape[1]), M[keep]
    Ns = rng.multinomial(N, w / w.sum()).astype(float)
    keep = Ns > 0
    Ns, M = Ns[keep], M[keep]
    Ds, Ms, MY = M @ d, M.sum(1), M[:, g["is_Y"]].sum(1)
    pi = np.where(Ds[:, None] > 0, d * M / np.where(Ds > 0, Ds, 1)[:, None], 0.0)
    piY = np.where(MY[:, None] > 0, M * g["is_Y"] / np.where(MY > 0, MY, 1)[:, None], 0.0)
    pt = (1 - eps - epsY) * pi + eps * M / Ms[:, None] + epsY * piY
    p = Ns @ (pt / pt.sum(1, keepdims=True)) / Ns.sum()
    tau = rng.choice([np.inf, 10 ** rng.uniform(2.5, 5.5)])
    if np.isfinite(tau):
        p = rng.gamma(np.maximum(tau * p, 1e-300))
    n_b = rng.multinomial(N, p / p.sum()).astype(float)
    if not integer:                            # weighted counts: rescale both consistently
        f = rng.uniform(0.3, 0.9)
        Ns, n_b = Ns * f, n_b * f
    return Ns, n_b, M


def _grids(rng):
    """Default grids most of the time, else one of several non-default ones."""
    choice = rng.randint(8)
    if choice == 0:
        return {"c": [0.1]}                                  # fixed mixture: no c = 0 state
    if choice == 1:
        return {"tau": [1e2, 1e3, 1e4, 1e5], "epsY": [0.0]}  # no tau = inf
    if choice == 2:
        return {"eps": [1e-3], "epsY": [0.0, 1e-4], "c": [0.0, 0.1], "tau": [1e4, np.inf]}
    return None


def _problem(seed):
    rng = np.random.RandomState(1000 + seed)
    g = _genome(rng)
    N = [0, 50, 300, 1000, 3000, 10_000, 100_000, 1_000_000][seed % 8] if seed else 0
    integer = seed % 7 != 3
    Ns, n_b, M = _sample(g, rng, N, integer)
    if seed % 5 == 2:
        M = sparse.csr_matrix(M)
    return g, (Ns, n_b, M), _grids(rng)


def _run(mod, g, data, grids):
    Ns, n_b, M = data
    return mod.infer(Ns, n_b, M, g["D"], g["log_prior"], g["partner"], g["is_Y"], grids,
                     ref_index=g["ref_index"])


@pytest.mark.parametrize("seed", range(N_PROBLEMS))
def test_infer_matches_frozen_reference(seed):
    g, data, grids = _problem(seed)
    a = _run(ref, g, data, grids)
    b = _run(model, g, data, grids)
    fin = np.isfinite(a.log_post)
    assert np.array_equal(fin, np.isfinite(b.log_post))
    assert np.max(np.abs(a.log_post[fin] - b.log_post[fin]), initial=0.0) <= 1e-8
    for key, val in a.nuisance_means.items():
        assert abs(val - b.nuisance_means[key]) <= 1e-8, key
    fm = np.isfinite(a.marginal_loglik)
    assert np.array_equal(fm, np.isfinite(b.marginal_loglik))
    assert np.max(np.abs(a.marginal_loglik[fm] - b.marginal_loglik[fm]), initial=0.0) <= 1e-8
    np.testing.assert_allclose(b.log10_bf_vs_unaffected, a.log10_bf_vs_unaffected,
                               rtol=0, atol=1e-8)
    np.testing.assert_allclose(b.post, a.post, rtol=1e-8, atol=1e-12)
    assert a.map_index == b.map_index
    assert a.map_nuisance == b.map_nuisance
    np.testing.assert_allclose(b.expected_n_b, a.expected_n_b, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(b.expected_log_bf, a.expected_log_bf, rtol=1e-9, atol=1e-9)
    assert np.array_equal(a.callable, b.callable)
    for key in ("stat", "pvalue", "tau"):
        np.testing.assert_allclose(b.chi2[key], a.chi2[key], rtol=1e-9, atol=1e-12)
    assert (a.chi2["df"], a.chi2["flag"]) == (b.chi2["df"], b.chi2["flag"])
    np.testing.assert_allclose(b.chi2["z"], a.chi2["z"], rtol=1e-9, atol=1e-9)
    assert a.N == b.N


@pytest.mark.parametrize("seed", [3, 5, 6, 10, 13])
def test_grid_loglik_exact_and_pruning_safe(seed):
    """Unpruned grid equals the reference grid; pruned points are negligible."""
    g, (Ns, n_b, M), grids = _problem(seed)
    G = model.make_grids(grids)
    st_r = ref._Strata(Ns, n_b, M, g["is_Y"])
    ll_ref = ref._grid_loglik(st_r, g["D"], g["partner"], G)
    st = model._Strata(Ns, n_b, M, g["is_Y"])
    c_eff = model._effective_c(g["D"], g["partner"], G)
    mlp = model._mixture_lp_per_k(G, c_eff)
    lth = mlp[:, None, None, :] + G.stray_lp[None, :, None, None] + G.tau_lp[None, None, :, None]
    full, _ = model._grid_loglik(st, g["D"], g["partner"], G, lth, prune=False)
    on = np.isfinite(lth)                      # lth = -inf points are never evaluated
    assert np.array_equal(np.isfinite(ll_ref)[on], np.isfinite(full)[on])
    use = on & np.isfinite(ll_ref)
    np.testing.assert_allclose(full[use], ll_ref[use], rtol=1e-12, atol=1e-9)
    pruned, _ = model._grid_loglik(st, g["D"], g["partner"], G, lth)
    ev = np.isfinite(pruned)
    np.testing.assert_allclose(pruned[ev], ll_ref[ev], rtol=1e-12, atol=1e-9)
    lw = ll_ref + lth
    best = np.max(lw, axis=(0, 1, 2))
    gone = ~ev & np.isfinite(lw)
    limit = np.broadcast_to(best - model._PRUNE_NATS + 1e-6, lw.shape)
    assert np.all(lw[gone] < limit[gone])
