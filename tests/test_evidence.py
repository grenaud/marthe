"""model.infer(..., evidence=...): the marginal log likelihood split by epsY grid value (and by
mixture state), on the synthetic genomes of test_model.py / test_dispersion.py, with the
bin-level model and with the region dispersion."""
import os
import sys

import numpy as np
import pytest
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import test_dispersion as TD  # noqa: E402
import test_model as TM  # noqa: E402
from marthelib import model  # noqa: E402

FIELDS = ("post", "log_post", "marginal_loglik", "log10_bf_vs_unaffected", "expected_log_bf",
          "expected_n_b", "callable")


@pytest.fixture(scope="module")
def g():
    return TD.FineGenome()


def _infer(g, n_sb, disp, grids=None, **kw):
    Ns, n_b, M = TM.collapse(g, n_sb)
    gr = dict(model.DISPERSION_GRIDS) if disp else None
    if grids:
        gr = dict(gr or {}, **grids)
    return model.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y, gr, ref_index=g.ref,
                       regions=TD._regions(g) if disp else None, **kw)


CASES = [("XY", 300000, True), ("XXY", 20000, True), ("XX", 50000, True),
         ("XY", 3000000, False), ("X0", 100000, False), ("XX", 5000, False)]


@pytest.fixture(scope="module", params=CASES, ids=["%s-%d-%s" % (a, b, "disp" if c else "bins")
                                                   for a, b, c in CASES])
def case(request, g):
    name, N, disp = request.param
    rng = np.random.RandomState(N % 997 + len(name))
    n_sb = TM.simulate(g, rng, g.D[g.idx[name]], N, eps=1e-3, epsY=2e-4)
    a = _infer(g, n_sb, disp)
    b = _infer(g, n_sb, disp, evidence="epsY+mix")
    return dict(n_sb=n_sb, disp=disp, a=a, b=b, name=name, N=N)


def test_evidence_does_not_change_any_result(case):
    a, b = case["a"], case["b"]
    for f in FIELDS:
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    assert a.map_index == b.map_index and a.map_nuisance == b.map_nuisance
    assert a.nuisance_means == b.nuisance_means
    assert np.array_equal(a.chi2["z"], b.chi2["z"]) and a.chi2["stat"] == b.chi2["stat"]
    assert a.evidence is None and b.evidence is not None


def test_split_reproduces_marginal(case):
    ev, marg = case["b"].evidence, case["a"].marginal_loglik
    assert ev["L_epsY"].shape == (marg.size, len(model.DEFAULT_GRIDS["epsY"]))
    assert np.array_equal(ev["epsY"], model.DEFAULT_GRIDS["epsY"])
    rec = logsumexp(ev["L_epsY"] + ev["epsY_lp"][None, :], axis=1)
    assert np.abs(rec - marg).max() < 1e-6
    Lm = np.where(np.isnan(ev["L_mix"]), -np.inf, ev["L_mix"] + ev["mix_lp"])
    assert np.abs(logsumexp(Lm, axis=1) - marg).max() < 1e-6
    # no-op mixture states (unaffected karyotype with its own sex as partner): prior 0, NaN
    assert np.isnan(ev["L_mix"]).any() and np.all(np.isneginf(ev["mix_lp"][np.isnan(ev["L_mix"])]))


def test_split_blocks_are_exact(g, case):
    """L[k, y] equals the marginal of an inference with the epsY grid reduced to that single
    value (its own pruning relative to its own best), for every karyotype, including blocks
    far (> _PRUNE_NATS) below the karyotype's best."""
    L = case["b"].evidence["L_epsY"]
    for y, val in enumerate(model.DEFAULT_GRIDS["epsY"]):
        c = _infer(g, case["n_sb"], case["disp"], {"epsY": [val]})
        assert np.abs(L[:, y] - c.marginal_loglik).max() < 1e-6, y


def test_far_blocks_present_in_some_case(g):
    """At least one test case has a block > _PRUNE_NATS below its karyotype's best (the
    per-block evaluation of the split is exercised)."""
    rng = np.random.RandomState(3000000 % 997 + 2)
    n_sb = TM.simulate(g, rng, g.D[g.idx["XY"]], 3000000, eps=1e-3, epsY=2e-4)
    L = _infer(g, n_sb, False, evidence="epsY").evidence["L_epsY"]
    assert (L.max(axis=1)[:, None] - L > model._PRUNE_NATS).any()


@pytest.mark.parametrize("w", [[1, 1, 1, 0.1], [1, 1, 1, 0], [1, 1, 0.3, 0.03], [4, 2, 1, 1]])
def test_reweighted_split_equals_inference_with_those_weights(g, case, w):
    ev = case["b"].evidence
    wn = np.asarray(w, float) / sum(w)
    with np.errstate(divide="ignore"):
        marg = logsumexp(np.where(wn > 0, ev["L_epsY"] + np.log(wn), -np.inf), axis=1)
    c = _infer(g, case["n_sb"], case["disp"], {"epsY_prior": w})
    assert np.abs(marg - c.marginal_loglik).max() < 1e-6
    lp = g.log_prior + marg
    np.testing.assert_allclose(np.exp(lp - logsumexp(lp)), c.post, rtol=0, atol=1e-9)


def test_evidence_with_zero_fragments(g):
    S = g.M.shape[0]
    for disp in (False, True):
        r = model.infer(np.zeros(S), np.zeros(g.B), g.M, g.D, g.log_prior, g.partner, g.is_Y,
                        dict(model.DISPERSION_GRIDS) if disp else None, ref_index=g.ref,
                        regions=TD._regions(g) if disp else None, evidence="epsY+mix")
        assert np.abs(r.evidence["L_epsY"]).max() < 1e-12


def test_evidence_mode_validated(g):
    n_sb = TM.simulate(g, np.random.RandomState(1), g.D[0], 1000)
    with pytest.raises(ValueError):
        _infer(g, n_sb, False, evidence="mix")


# ------------------------------------------------------------------------------------------------
# per-karyotype epsY prior weights (infer(..., epsY_prior_k=...), --epsY-prior-noY)
# ------------------------------------------------------------------------------------------------

def _noY_weights(g, w_noY, w_y=(1, 1, 1, 1)):
    """(K, Y) weights: w_noY for the karyotypes without a Y copy in their dosage, w_y else."""
    from marthelib import config
    hy = config.has_y(g.D, g.chrom)
    assert list(np.array(g.names)[~hy]) == ["XX", "T21_f", "T18_f", "T13_f", "X0", "XXX"]
    return np.array([w_y if h else w_noY for h in hy], dtype=float), hy


def test_equal_per_karyotype_weights_are_the_default_bit_for_bit(case, g):
    """epsY_prior_k with every row equal to the grid's (equal) weights: every result as
    without it, bit for bit (same arithmetic)."""
    W = np.ones((g.D.shape[0], len(model.DEFAULT_GRIDS["epsY"])))
    c = _infer(g, case["n_sb"], case["disp"], epsY_prior_k=W)
    a = case["a"]
    for f in FIELDS:
        assert np.array_equal(getattr(a, f), getattr(c, f)), f
    assert a.map_index == c.map_index and a.map_nuisance == c.map_nuisance
    assert a.nuisance_means == c.nuisance_means
    # every row = the grid's own (non-equal) epsY prior: as grids["epsY_prior"]
    w = [1, 1, 1, 0.1]
    d1 = _infer(g, case["n_sb"], case["disp"], {"epsY_prior": w})
    d2 = _infer(g, case["n_sb"], case["disp"], epsY_prior_k=np.tile(w, (g.D.shape[0], 1)))
    for f in FIELDS:
        assert np.array_equal(getattr(d1, f), getattr(d2, f)), f


@pytest.mark.parametrize("w", [[1, 1, 1, 0.1], [1, 1, 1, 0], [1, 1, 0.3, 0]])
def test_per_karyotype_weights_equal_the_reweighted_split(g, case, w):
    """Karyotypes without a Y at weights w, the others equal: the marginal of every karyotype
    equals the default evidence split re-weighted per karyotype (what rescore.py does for the
    wnoY policies), the posterior follows; with evidence, the split is relative to the
    per-karyotype weights (epsY_lp_k; epsY_lp NaN)."""
    ev = case["b"].evidence
    W, hy = _noY_weights(g, w)
    wn = np.asarray(w, float) / sum(w)
    with np.errstate(divide="ignore"):
        exp_noY = logsumexp(np.where(wn > 0, ev["L_epsY"] + np.log(wn), -np.inf), axis=1)
    expect = np.where(hy, case["a"].marginal_loglik, exp_noY)
    c = _infer(g, case["n_sb"], case["disp"], epsY_prior_k=W, evidence="epsY+mix")
    assert np.abs(expect - c.marginal_loglik).max() < 1e-6
    # karyotypes with a Y: their weights are unchanged (equal up to the pruned mass)
    assert np.abs(c.marginal_loglik[hy] - case["a"].marginal_loglik[hy]).max() < 1e-6
    lp = g.log_prior + expect
    np.testing.assert_allclose(np.exp(lp - logsumexp(lp)), c.post, rtol=0, atol=1e-9)
    e2 = c.evidence
    assert np.all(np.isnan(e2["epsY_lp"])) and e2["epsY_lp_k"].shape == W.shape
    with np.errstate(divide="ignore"):
        assert np.array_equal(e2["epsY_lp_k"], np.log(W / W.sum(axis=1, keepdims=True)))
    L = np.where(np.isnan(e2["L_epsY"]), -np.inf, e2["L_epsY"] + e2["epsY_lp_k"])
    assert np.abs(logsumexp(L, axis=1) - c.marginal_loglik).max() < 1e-6
    assert np.isnan(e2["L_epsY"][~hy][:, wn == 0]).all()
    ok = np.isfinite(e2["epsY_lp_k"])
    assert np.abs(e2["L_epsY"][ok] - ev["L_epsY"][ok]).max() < 1e-6


def test_per_karyotype_weights_validated(g):
    n_sb = TM.simulate(g, np.random.RandomState(1), g.D[0], 1000)
    K = g.D.shape[0]
    for bad in (np.ones((K, 3)), np.ones((K - 1, 4)), np.full((K, 4), np.nan),
                np.vstack([np.zeros((1, 4)), np.ones((K - 1, 4))]),
                np.vstack([-np.ones((1, 4)), np.ones((K - 1, 4))])):
        with pytest.raises(ValueError):
            _infer(g, n_sb, False, epsY_prior_k=bad)
