"""Output-only summary columns of ``marthe.py call``: the prior-free log10 BF of the call against
its best non-equivalent alternative (log10_bf_vs_second, bf_alternative) and the rule-out of
common aneuploidies for euploid calls (option --rule-out): the evidence columns not_excluded,
log10_bf_vs_ruleout, ruleout_alternative and the flag euploid_not_established (observed log10 BF
of the call against each checked karyotype below log10 20, or equivalent to the call), and the
power column n_needed_euploid (expected log BF).  Formulas, equivalent-karyotype handling,
underflow, ordering, the expected log BF against a euploid as a function of N and its root, the
default rule-out list on the shipped config, the CLI end to end, and that every existing
output is unchanged (against the unmodified code when it is available)."""
import math
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
import marthe  # noqa: E402
import pipeline_synth as S  # noqa: E402
import test_model as TM  # noqa: E402
from marthelib import config, genome, model, output  # noqa: E402
from test_cli import _args, _read_tsv, env, simulate  # noqa: E402,F401  (env: fixture)

LN20 = math.log(20.0)
L20 = math.log10(20.0)
# the unmodified code to compare with (as bench/tests/test_evidence_bench.py): the project's code
ORIG_CODE = os.environ.get("MARTHE_ORIG_CODE") or os.path.join(
    os.environ.get("MARTHE_PROJECT") or os.path.dirname(CODE), "code")
NEW_COLUMNS = ("log10_bf_vs_second", "bf_alternative", "not_excluded", "n_needed_euploid",
               "log10_bf_vs_ruleout", "ruleout_alternative")
RULEOUT_COLUMNS = ("not_excluded", "n_needed_euploid", "log10_bf_vs_ruleout",
                   "ruleout_alternative")


def summary_matches_old(old, new, flag="euploid_not_established"):
    """True if the summary.tsv text ``new`` (this code) equals ``old`` (a code without the
    rule-out columns) in every old column, the qc_flags compared without ``flag`` and the
    output-only unexplained_cnv flags (test_cnvflag.py); a summary that already has the new
    columns is compared whole."""
    a = old.rstrip("\n").split("\n")
    b = new.rstrip("\n").split("\n")
    ha, hb = a[0].split("\t"), b[0].split("\t")
    if ha == hb:
        return a == b
    if hb[:len(ha)] != ha or len(a) != len(b):
        return False
    q = ha.index("qc_flags") if "qc_flags" in ha else None
    for la, lb in zip(a[1:], b[1:]):
        fb = lb.split("\t")[:len(ha)]
        if q is not None and q < len(fb):
            fb[q] = ",".join(f for f in fb[q].split(",")
                             if f != flag and not f.startswith("unexplained_cnv:")) or "-"
        if la.split("\t") != fb:
            return False
    return True


# ------------------------------------------------------------------------------------------------
# log10_bf_vs_second
# ------------------------------------------------------------------------------------------------

def _res(log_prior, marg, k=None):
    log_post = log_prior + marg
    log_post = log_post - logsumexp(log_post)
    return NS(log_post=log_post, post=np.exp(log_post), marginal_loglik=marg,
              map_index=int(np.argmax(log_post)) if k is None else k)


def test_bf_vs_second_skips_equivalents_and_removes_the_prior():
    # karyotype 1 has the dosage of the call (0): it is skipped although its posterior is second
    D = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1.5], [1, 0.5, 1]], dtype=float)
    lp = np.log(np.array([0.6, 0.3, 0.05, 0.05]))
    m = np.array([-10.0, -10.0, -11.0, -16.0])
    r = _res(lp, m)
    assert r.map_index == 0 and np.argsort(-r.post)[1] == 1
    assert list(output.equivalents(D, 0)) == [1]
    alt = output.bf_alternative(r, D)
    assert alt == 2
    want = ((r.log_post[0] - r.log_post[2]) - (lp[0] - lp[2])) / math.log(10.0)
    assert output.log10_bf_between(r, 0, alt) == pytest.approx(want, rel=1e-12)
    assert output.log10_bf_between(r, 0, alt) == pytest.approx(1.0 / math.log(10.0))
    # the prior-free BF can be negative: the call rests on its prior
    m2 = np.array([-10.0, -10.0, -8.0, -16.0])
    lp2 = np.log(np.array([0.9, 0.0999, 1e-4, 1e-6]))
    r2 = _res(lp2, m2)
    assert r2.map_index == 0
    assert output.bf_alternative(r2, D) == 2
    assert output.log10_bf_between(r2, 0, 2) == pytest.approx(-2.0 / math.log(10.0))


def test_bf_vs_second_underflow_uses_log_scale():
    D = np.eye(4)
    lp = np.log(np.array([0.97, 0.01, 0.01, 0.01]))
    m = np.array([0.0, -1500.0, -900.0, -2000.0])       # posteriors of 1..3 underflow to 0
    r = _res(lp, m)
    assert np.all(r.post[1:] == 0.0) and np.all(np.isfinite(r.log_post))
    alt = output.bf_alternative(r, D)
    assert alt == 2                                     # the largest log posterior, not index 1
    assert output.log10_bf_between(r, 0, alt) == pytest.approx(900.0 / math.log(10.0))
    # equal (underflowed) posteriors and equal log posteriors: the marginal decides, then index
    r.log_post = np.array([0.0, -1e3, -1e3, -1e3])
    assert output.bf_alternative(r, D) == 2
    r.marginal_loglik = np.array([0.0, -5.0, -5.0, -5.0])
    assert output.bf_alternative(r, D) == 1
    # an impossible alternative (marginal -inf) gives +inf, never chosen before a possible one
    r = _res(lp, np.array([0.0, -np.inf, -3.0, -np.inf]))
    assert output.bf_alternative(r, D) == 2
    assert output.log10_bf_between(r, 0, 1) == np.inf


def test_bf_vs_second_none_when_everything_is_equivalent():
    D = np.ones((3, 4))
    r = _res(np.log(np.ones(3) / 3), np.zeros(3))
    assert output.bf_alternative(r, D) is None


# ------------------------------------------------------------------------------------------------
# rule-out list
# ------------------------------------------------------------------------------------------------

def _cond(name, sex, unaff=False, cls=None):
    return config.Condition(name, sex, 0.01, [], unaff, "config", cls=cls)


def _conds():
    return [_cond("unaffectedfemale", "F", True), _cond("unaffectedmale", "M", True),
            _cond("Down_m", "M", cls="a"), _cond("Down_f", "F", cls="a"),
            _cond("Edwards_m", "M", cls="a"), _cond("Edwards_f", "F", cls="a"),
            _cond("klinefelter", "M", cls="M"), _cond("Turner", "F", cls="F"),
            _cond("XXX", "F", cls="F"), _cond("Jacobs", "M", cls="M"),
            _cond("Other_m", "M", cls="a"), _cond("Other_f", "F", cls="a")]


def test_resolve_rule_out_names():
    cs = _conds()
    names = [cs[i].name for i in output.resolve_rule_out(cs)]
    assert names == ["Down_m", "Down_f", "Edwards_m", "Edwards_f", "klinefelter", "Turner",
                     "XXX", "Jacobs"]                     # Patau is not in this config: skipped
    assert [cs[i].name for i in output.resolve_rule_out(cs, ["Other", "Turner"])] == \
        ["Turner", "Other_m", "Other_f"]
    assert [cs[i].name for i in output.resolve_rule_out(cs, ["Down_f"])] == ["Down_f"]
    assert output.resolve_rule_out(cs, []).size == 0
    with pytest.raises(ValueError, match="Patau"):
        output.resolve_rule_out(cs, ["Patau"])
    with pytest.raises(ValueError, match="unaffected"):
        output.resolve_rule_out(cs, ["unaffectedmale"])
    # a base name expands only for autosomal conditions
    cs2 = cs + [_cond("Foo_m", "M", cls="M")]
    with pytest.raises(ValueError):
        output.resolve_rule_out(cs2, ["Foo"])


def test_default_rule_out_on_the_shipped_config():
    """The shipped config has every default karyotype; 45,X and 47,XXX are female, 47,XXY and
    47,XYY male, so each is compared with the euploid of its own sex (its reference)."""
    b = genome.load_build("GRCh37")
    cs = config.parse_config(os.path.join(CODE, "data", "homo_sapiens.cfg"), b)
    idx = output.resolve_rule_out(cs)
    got = {cs[i].name: cs[i].sex for i in idx}
    assert got == {"Down_m": "M", "Down_f": "F", "Edwards_m": "M", "Edwards_f": "F",
                   "Patau_m": "M", "Patau_f": "F", "klinefelter": "M", "Jacobs": "M",
                   "Turner": "F", "XXX": "F"}
    ref = config.reference_indices(cs)
    i_f, i_m = config.unaffected_indices(cs)
    assert all(ref[i] == (i_m if cs[i].sex == "M" else i_f) for i in idx)


# ------------------------------------------------------------------------------------------------
# expected log BF against a euploid, and n_needed
# ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def g():
    return TM.Genome()


def _run(g, d, N, seed, regions=False, log_prior=None):
    rng = np.random.RandomState(seed)
    Ns, n_b, M = TM.collapse(g, TM.simulate(g, rng, d, N, eps=1e-3))
    reg = np.array([TM.CHROMS.index(c) for c in g.chrom]) if regions else None
    grids = dict(model.DISPERSION_GRIDS) if regions else None
    lp = g.log_prior if log_prior is None else log_prior
    return model.infer(Ns, n_b, M, g.D, lp, g.partner, g.is_Y, grids, ref_index=g.ref,
                       regions=reg)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("truth,N", [("XY", 3000), ("XX", 800), ("XY", 100000)])
def test_elbf_vs_called_euploid_equals_expected_log_bf(g, regions, truth, N):
    """For the karyotypes whose reference is the called euploid, elbf_vs_euploid at the sample's
    N is the per-karyotype expected log BF of the karyotype table (same nuisance values)."""
    r = _run(g, g.D[g.idx[truth]], N, 5, regions)
    e = r.map_index
    assert g.names[e] == truth
    st = r.elbf_state
    assert st["mode"] == ("regions" if regions else "bins")
    assert sorted(st["euploids"]) == [0, 1]
    ks = np.flatnonzero((g.ref == e) & (np.arange(len(g.names)) > 1))
    v = model.elbf_vs_euploid(st, e, ks)
    np.testing.assert_allclose(v, r.expected_log_bf[ks], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(model.elbf_vs_euploid(st, e)[ks], v, rtol=1e-12)
    assert model.elbf_vs_euploid(st, e, [e])[0] == pytest.approx(0.0, abs=1e-12)
    # an array of N gives one row per value
    assert model.elbf_vs_euploid(st, e, ks, np.array([10.0, float(N)])).shape == (2, ks.size)


def test_elbf_vs_other_euploid_is_its_own_map(g):
    """The non-called euploid is evaluated at its own MAP nuisance values: what the expected log
    BF of the karyotype table would be if it were the call (a prior that makes it the call
    leaves its MAP point unchanged; bin model, no sigma_c)."""
    r = _run(g, g.D[g.idx["XY"]], 20000, 9)
    assert r.map_index == g.idx["XY"]
    lp = np.full(len(g.names), -np.inf)
    lp[g.idx["XX"]] = 0.0
    r2 = _run(g, g.D[g.idx["XY"]], 20000, 9, log_prior=lp)
    e = g.idx["XX"]
    assert r2.map_index == e
    ks = np.flatnonzero(g.ref == e)
    ks = ks[ks != g.idx["XY"]]
    np.testing.assert_allclose(model.elbf_vs_euploid(r.elbf_state, e, ks),
                               r2.expected_log_bf[ks], rtol=1e-9)


def _bins_state(kl, tau, N=1000.0):
    return dict(mode="bins", N=N, sigma=0.0, omega2=None,
                euploids={0: dict(tau=tau, kl=np.asarray(kl, dtype=float))})


@pytest.mark.parametrize("tau", [np.inf, 1e5, 3e3])
def test_n_needed_bins_closed_form(tau):
    kl = np.array([0.0, 1.2e-3, 4e-3, 8e-4])
    st = _bins_state(kl, tau)
    for ks in ([1], [1, 2], [1, 2, 3], [2]):
        n, b = model.n_needed_vs_euploid(st, 0, ks)
        c = LN20 / kl[ks].min()
        if np.isinf(tau):
            want = math.ceil(c)
        elif c < 1 + tau:                     # N (1+tau) / (N+tau) >= c
            want = math.ceil(c * tau / (1 + tau - c))
        else:
            want = math.inf
        if math.isinf(want):
            assert n == math.inf
        else:
            assert n == want, (ks, tau, n, want)
            assert model.elbf_vs_euploid(st, 0, ks, n).min() >= LN20
            assert model.elbf_vs_euploid(st, 0, ks, n - 1).min() < LN20
        assert b == ks[int(np.argmin(kl[ks]))]
    # untestable (identical shares): never
    assert model.n_needed_vs_euploid(st, 0, [0, 2]) == (math.inf, 0)
    assert math.isnan(model.n_needed_vs_euploid(st, 0, [])[0])


@pytest.mark.parametrize("truth,N", [("XY", 2000), ("XX", 5000), ("XY", 300000)])
def test_n_needed_regions_is_the_first_crossing(g, truth, N):
    r = _run(g, g.D[g.idx[truth]], N, 13, regions=True)
    e = r.map_index
    st = r.elbf_state
    ks = np.flatnonzero((g.ref == e) & (np.arange(len(g.names)) > 1))
    n, b = model.n_needed_vs_euploid(st, e, ks)
    assert b in ks
    if math.isinf(n):
        v = model.elbf_vs_euploid(st, e, ks, model.N_NEEDED_MAX)
        assert v.min() < LN20
        return
    h = lambda x: model.elbf_vs_euploid(st, e, ks, float(x)).min()   # noqa: E731
    assert h(n) >= LN20 and (n == 1 or h(n - 1) < LN20)
    # the binding karyotype is the one that crosses last
    assert model.elbf_vs_euploid(st, e, [b], n - 1)[0] < LN20
    # a dense scan finds no earlier crossing
    grid = np.unique(np.rint(np.logspace(0, math.log10(n), 400)))
    assert all(h(x) < LN20 for x in grid if x < n)
    # consistent with the sample: n <= N exactly when every karyotype is excluded at N
    assert (n <= r.N) == bool(model.elbf_vs_euploid(st, e, ks).min() >= LN20)


def test_n_needed_saturates_with_large_sigma():
    """Region model with sigma_c = 0.3: the expected log BF of a single-region trisomy is
    bounded (x^2 / (2 sigma^2) ~ 0.9 < ln 20): inf, while sigma_c = 0 reaches it."""
    pr_e = np.full(10, 0.1)
    pr_t = pr_e.copy()
    pr_t[3] *= 1.5
    pr_t /= pr_t.sum()
    st = dict(mode="regions", N=1000.0, sigma=0.3, omega2=np.zeros(10),
              euploids={0: dict(tau=np.inf, pr=np.vstack([pr_e, pr_t]))})
    n, b = model.n_needed_vs_euploid(st, 0, [1])
    assert n == math.inf and b == 1
    st["sigma"] = 0.0
    n, _ = model.n_needed_vs_euploid(st, 0, [1])
    assert math.isfinite(n) and n < 1000
    f = lambda x: model.elbf_vs_euploid(st, 0, [1], float(x))[0]      # noqa: E731
    assert f(n) >= LN20 > f(n - 1)
    # monotone in N here: the value grows
    v = model.elbf_vs_euploid(st, 0, [1], np.array([10.0, 100.0, 1e3, 1e4]))[:, 0]
    assert np.all(np.diff(v) > 0)


# ------------------------------------------------------------------------------------------------
# rule-out of a model result
# ------------------------------------------------------------------------------------------------

def _gconds(g):
    sex = ["F", "M", "F", "M", "F", "M", "F", "M", "M", "F", "F", "M"]
    names = ["unaffectedfemale", "unaffectedmale", "Down_f", "Down_m", "Edwards_f", "Edwards_m",
             "Patau_f", "Patau_m", "klinefelter", "Turner", "XXX", "Jacobs"]
    cls = [None, None, "a", "a", "a", "a", "a", "a", "M", "F", "F", "M"]
    return [_cond(n, s, i < 2, c) for i, (n, s, c) in enumerate(zip(names, sex, cls))]


def _independent_rule_out(res, cs, names=None):
    """not_excluded / min BF / its karyotype from the marginals, by hand (no equivalents)."""
    e = res.map_index
    sex = cs[e].sex
    want = [k for k, c in enumerate(cs) if not c.is_unaffected and c.sex == sex and
            (names is None or c.name in names)]
    bf = {k: (res.marginal_loglik[e] - res.marginal_loglik[k]) / math.log(10.0) for k in want}
    srt = sorted(want, key=lambda k: (bf[k], k))
    return ([cs[k].name for k in srt if not bf[k] >= L20], bf[srt[0]], cs[srt[0]].name)


@pytest.mark.parametrize("regions", [False, True])
def test_rule_out_flag_low_and_high_N(g, regions):
    """Low N: the data cannot tell the euploid from the trisomies, all of them are listed
    (weakest first) and flagged; high N: every one excluded by the evidence, no flag."""
    cs = _gconds(g)
    low = _run(g, g.D[g.idx["XY"]], 100, 21, regions)
    assert cs[low.map_index].name == "unaffectedmale"
    ro = output.rule_out(low, cs, D=g.D)
    assert ro["checked"] == ["Down_m", "Edwards_m", "Patau_m", "klinefelter", "Jacobs"]
    ne, bmin, kmin = _independent_rule_out(low, cs)
    assert ro["not_excluded"].split(",") == ne
    assert ro["flag"] and set(ne) == set(ro["checked"])                 # all listed
    assert ro["log10_bf_vs_ruleout"] == pytest.approx(bmin, rel=1e-12) and bmin < L20
    assert ro["ruleout_alternative"] == kmin == ne[0]
    assert ro["bf"][kmin] == ro["log10_bf_vs_ruleout"]
    assert ro["n_needed_euploid"] == "inf" or ro["n_needed_euploid"] > 100   # power: also low
    high = _run(g, g.D[g.idx["XY"]], 400000, 22, regions)
    ro = output.rule_out(high, cs, D=g.D)
    assert not ro["flag"] and ro["not_excluded"] == "-"
    ne, bmin, kmin = _independent_rule_out(high, cs)
    assert ne == [] and ro["log10_bf_vs_ruleout"] == pytest.approx(bmin) and bmin >= L20
    assert ro["ruleout_alternative"] == kmin
    assert isinstance(ro["n_needed_euploid"], int) and 1 <= ro["n_needed_euploid"] <= high.N
    assert ro["binding"] in ro["checked"]
    # a subset, and none
    ro = output.rule_out(low, cs, output.resolve_rule_out(cs, ["klinefelter", "Turner"]), g.D)
    assert ro["checked"] == ["klinefelter"]                  # Turner is female: not checked
    assert ro["ruleout_alternative"] == "klinefelter"
    none = output.rule_out(low, cs, output.resolve_rule_out(cs, []), g.D)
    assert all(none[c] == "-" for c in RULEOUT_COLUMNS) and not none["flag"]


@pytest.mark.parametrize("regions", [False, True])
def test_rule_out_powered_but_data_favor_the_trisomy(g, regions):
    """The YUN039 N3000 r1 case: a 47,XY,+21 sample at a depth where trisomy 21 is detectable
    in expectation (n_needed_euploid <= N, expected log BF >= ln 20), called euploid because
    of the prior (here a prior of 1e-12 on Down_m): the observed BF favors Down_m, so it is
    not excluded and the call is flagged, although the power criterion is met."""
    cs = _gconds(g)
    lp = g.log_prior.copy()
    lp[g.idx["T21_m"]] = math.log(1e-12)
    r = _run(g, g.D[g.idx["T21_m"]], 20000, 24, regions, log_prior=lp)
    assert cs[r.map_index].name == "unaffectedmale"
    sub = output.resolve_rule_out(cs, ["Down"])
    ro = output.rule_out(r, cs, sub, g.D)
    assert ro["checked"] == ["Down_m"]
    assert model.elbf_vs_euploid(r.elbf_state, r.map_index, [g.idx["T21_m"]])[0] >= LN20
    assert isinstance(ro["n_needed_euploid"], int) and ro["n_needed_euploid"] <= r.N
    bf = (r.marginal_loglik[r.map_index] - r.marginal_loglik[g.idx["T21_m"]]) / math.log(10.0)
    assert bf < -2
    assert (ro["not_excluded"], ro["ruleout_alternative"], ro["flag"]) == ("Down_m", "Down_m",
                                                                            True)
    assert ro["log10_bf_vs_ruleout"] == pytest.approx(bf, rel=1e-12)
    row = output.summary_row("s", "s.bam", "TEST", cs, dict_screen(r), g.D, {}, {},
                             rule_out_idx=sub)
    assert row["qc_flags"].split(",")[-1] == "euploid_not_established"
    assert row["not_excluded"] == "Down_m" and row["log10_bf_vs_ruleout"] == bf


def dict_screen(r):
    r.screen = None
    return r


def _ns_res(marg, e, N=1000.0, state=None, K=12):
    """A model-result stand-in for output.rule_out: reference of every karyotype the euploid of
    its sex (the _gconds order)."""
    ref = np.array([0, 1] + [0 if s == "F" else 1 for s in
                             ["F", "M", "F", "M", "F", "M", "M", "F", "F", "M"]])
    return NS(N=N, map_index=e, ref_index=ref, marginal_loglik=np.asarray(marg, dtype=float),
              elbf_state=state)


def test_rule_out_order_ties_and_columns(g):
    """not_excluded ordered by the observed BF ascending (ties: karyotype order), only those
    below log10 20 (1.30103); the min and its karyotype; n_needed '-' without the expected-BF
    state; +inf excluded, NaN not excluded."""
    cs = _gconds(g)
    ln10 = math.log(10.0)
    m = np.zeros(12)
    # male call (1): Down_m 3, Edwards_m 5, Patau_m 7, klinefelter 8, Jacobs 11
    m[[3, 5, 7, 8, 11]] = -np.array([0.5, 1.25, 0.5, 1.35, -1.0]) * ln10
    ro = output.rule_out(_ns_res(m, 1), cs, D=g.D)
    # -1 < 0.5 = 0.5 (ties: karyotype order) < 1.25 < log10 20 < 1.35
    assert ro["not_excluded"] == "Jacobs,Down_m,Patau_m,Edwards_m"
    assert ro["log10_bf_vs_ruleout"] == pytest.approx(-1.0)
    assert ro["ruleout_alternative"] == "Jacobs"
    assert ro["flag"] and ro["n_needed_euploid"] == "-" and ro["binding"] is None
    assert ro["bf"]["klinefelter"] == pytest.approx(1.35)
    m2 = m.copy()
    m2[[3, 5, 7, 11]] = -5.0 * ln10
    ro = output.rule_out(_ns_res(m2, 1), cs, D=g.D)
    assert (ro["not_excluded"], ro["flag"]) == ("-", False)
    assert ro["ruleout_alternative"] == "klinefelter"
    assert ro["log10_bf_vs_ruleout"] == pytest.approx(1.35)
    # an impossible karyotype (marginal -inf): +inf, excluded; NaN (both -inf): not excluded
    m3 = m2.copy()
    m3[3] = -np.inf
    assert output.rule_out(_ns_res(m3, 1), cs, D=g.D)["bf"]["Down_m"] == np.inf
    m4 = np.full(12, -np.inf)
    ro = output.rule_out(_ns_res(m4, 1), cs, D=g.D)
    assert ro["flag"] and ro["not_excluded"].split(",")[0] == "Down_m"
    # female call: the female karyotypes only
    ro = output.rule_out(_ns_res(np.zeros(12), 0), cs, D=g.D)
    assert ro["checked"] == ["Down_f", "Edwards_f", "Patau_f", "Turner", "XXX"]
    assert ro["not_excluded"] == ",".join(ro["checked"])       # all BF 0: karyotype order
    assert ro["log10_bf_vs_ruleout"] == 0.0 and ro["ruleout_alternative"] == "Down_f"


def test_rule_out_equivalent_karyotypes_are_never_excluded(g):
    """A rule-out karyotype with the dosage of the euploid call on every bin used (e.g. its
    chromosome excluded by the screen) is untestable: listed in not_excluded whatever its BF.
    Its BF from the marginals is 0 when the likelihoods are identical (as model.infer gives
    for identical dosage: checked here on a real inference), so it is also the min."""
    cs = _gconds(g)
    D = g.D.copy()
    D[g.idx["T21_m"]] = D[g.idx["XY"]]          # Down_m indistinguishable from XY on these bins
    ln10 = math.log(10.0)
    m = np.zeros(12)
    m[[3, 5, 7, 8, 11]] = -np.array([25.0, 30.0, 30.0, 30.0, 30.0]) * ln10
    ro = output.rule_out(_ns_res(m, 1), cs, D=D)
    assert ro["not_excluded"] == "Down_m" and ro["flag"]       # forced, although BF 25
    assert output.rule_out(_ns_res(m, 1), cs, D=g.D)["not_excluded"] == "-"
    # a real inference on such a dosage matrix: identical marginals, BF exactly 0
    rng = np.random.RandomState(25)
    Ns, n_b, M = TM.collapse(g, TM.simulate(g, rng, g.D[g.idx["XY"]], 50000, eps=1e-3))
    r = model.infer(Ns, n_b, M, D, g.log_prior, g.partner, g.is_Y, ref_index=g.ref)
    assert cs[r.map_index].name == "unaffectedmale"
    assert r.marginal_loglik[g.idx["T21_m"]] == r.marginal_loglik[g.idx["XY"]]
    ro = output.rule_out(r, cs, D=D)
    assert ro["not_excluded"] == "Down_m"
    assert (ro["log10_bf_vs_ruleout"], ro["ruleout_alternative"]) == (0.0, "Down_m")
    assert ro["n_needed_euploid"] == math.inf and ro["binding"] == "Down_m"   # never powered
    # bf_alternative still skips it
    assert output.bf_alternative(r, D) != g.idx["T21_m"]


def test_rule_out_not_for_aneuploid_calls(g):
    cs = _gconds(g)
    r = _run(g, g.D[g.idx["T21_m"]], 200000, 23)
    assert cs[r.map_index].name == "Down_m"
    ro = output.rule_out(r, cs, D=g.D)
    assert all(ro[c] == "-" for c in RULEOUT_COLUMNS) and not ro["flag"]
    row = output.summary_row("s", "s.bam", "TEST", cs, dict_screen(r), g.D, {}, {})
    assert all(row[c] == "-" for c in RULEOUT_COLUMNS)


def test_summary_row_new_columns_and_flag(g):
    cs = _gconds(g)
    r = _run(g, g.D[g.idx["XX"]], 500, 31)
    r.screen = None
    row = output.summary_row("s", "s.bam", "TEST", cs, r, g.D, {}, {})
    assert row["call"] == "unaffectedfemale"
    alt = output.bf_alternative(r, g.D)
    assert row["bf_alternative"] == cs[alt].name
    assert row["log10_bf_vs_second"] == pytest.approx(
        (r.marginal_loglik[r.map_index] - r.marginal_loglik[alt]) / math.log(10.0))
    ro = output.rule_out(r, cs, D=g.D)
    assert row["not_excluded"] == ro["not_excluded"] != "-"
    assert row["log10_bf_vs_ruleout"] == ro["log10_bf_vs_ruleout"]
    assert row["ruleout_alternative"] == ro["ruleout_alternative"]
    assert row["n_needed_euploid"] == ro["n_needed_euploid"]
    assert row["qc_flags"].split(",")[-1] == "euploid_not_established"
    row0 = output.summary_row("s", "s.bam", "TEST", cs, r, g.D, {}, {},
                              rule_out_idx=np.zeros(0, dtype=int))
    assert "euploid_not_established" not in row0["qc_flags"]
    assert all(row0[c] == "-" for c in RULEOUT_COLUMNS)
    old = [c for c in output.SUMMARY_COLUMNS if c not in NEW_COLUMNS + ("qc_flags",)]
    assert {c: row.get(c) for c in old} == {c: row0.get(c) for c in old}
    q = [f for f in row["qc_flags"].split(",") if f != "euploid_not_established"]
    assert (",".join(q) or "-") == row0["qc_flags"]
    # the rule-out columns, then unexplained_cnv_mb (tests/test_cnvflag.py) appended after them
    assert output.SUMMARY_COLUMNS[-len(NEW_COLUMNS) - 1:-1] == NEW_COLUMNS


# ------------------------------------------------------------------------------------------------
# CLI end to end (synthetic genome of test_cli)
# ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def low_bams(env):
    """A shallow male and female BAM (the trisomy 2 / klinefelter cannot be ruled out)."""
    out = []
    for name, cop, n, seed in (("low_m", {"1": 2, "2": 2, "X": 1, "Y": 1}, 150, 41),
                               ("low_f", {"1": 2, "2": 2, "X": 2, "Y": 0}, 150, 42)):
        out.append(S.make_bam(os.path.join(env["dir"], name + ".bam"),
                              simulate(env, cop, n, [45, 60, 75], seed)))
    return out


def _call(env, prefix, extra, bams):
    args = _args(env, prefix, extra)
    args.bams = list(bams)
    code = marthe.run_call(args, env["bundle"], env["build"], env["fa"], env["conds"],
                           list(range(len(bams))), {})
    assert code == 0
    return {r["sample"]: r for r in _read_tsv(prefix + ".summary.tsv")}


def test_cli_rule_out_columns(env, low_bams):
    bams = env["bams"] + low_bams
    d = os.path.join(env["dir"], "ruleout")
    summ = _call(env, os.path.join(d, "def"), [], bams)
    with open(os.path.join(d, "def.summary.tsv")) as fh:
        assert tuple(fh.readline().rstrip("\n").split("\t")) == output.SUMMARY_COLUMNS
    tri = summ["tri2_f"]
    assert tri["call"] == "Tri2_f"
    assert all(tri[c] == "-" for c in RULEOUT_COLUMNS)
    assert float(tri["log10_bf_vs_second"]) > 2 and tri["bf_alternative"] != "Tri2_f"
    male = summ["male"]
    assert male["call"] == "unaffectedmale" and male["not_excluded"] == "-"
    assert "euploid_not_established" not in male["qc_flags"]
    assert 1 <= int(male["n_needed_euploid"]) <= int(male["N"])
    assert float(male["log10_bf_vs_ruleout"]) >= L20
    # the evidence columns against the per-karyotype log10 BFs of PREFIX.marthe.tsv (6 digits):
    # the log10 BF of the call against k is log10_bf_vs_unaffected[call] - [k]
    kt = {}
    for r in _read_tsv(os.path.join(d, "def.marthe.tsv")):
        kt.setdefault(r["sample"], {})[r["karyotype"]] = (r["sex"],
                                                          float(r["log10_bf_vs_unaffected"]))
    checked = [env["conds"][i].name for i in output.resolve_rule_out(env["conds"])]
    flagged = 0
    for s in ("male", "low_m", "low_f"):
        r = summ[s]
        if r["call"] not in ("unaffectedmale", "unaffectedfemale"):
            continue
        flag = r["not_excluded"] != "-"
        flagged += flag
        assert flag == ("euploid_not_established" in r["qc_flags"].split(","))
        if flag:
            assert r["qc_flags"].split(",")[-1] == "euploid_not_established"
        sex, lc = kt[s][r["call"]]
        bf = {k: lc - kt[s][k][1] for k in checked if kt[s][k][0] == sex}
        assert set(bf) == ({"klinefelter", "Jacobs"} if sex == "M" else {"Turner"})
        assert all(abs(v - L20) > 1e-3 for v in bf.values())     # not borderline at 6 digits
        assert set(r["not_excluded"].split(",")) - {"-"} == {k for k, v in bf.items() if v < L20}
        assert float(r["log10_bf_vs_ruleout"]) == pytest.approx(min(bf.values()), abs=2e-4)
        assert bf[r["ruleout_alternative"]] == pytest.approx(min(bf.values()), abs=2e-4)
        if flag:
            assert r["not_excluded"].split(",")[0] == r["ruleout_alternative"]
            v = [bf[k] for k in r["not_excluded"].split(",")]
            assert all(a <= b + 2e-4 for a, b in zip(v, v[1:]))     # weakest first
    assert flagged >= 1 and summ["low_m"]["not_excluded"] != "-"
    # explicit list (base name of an autosomal condition = both sexes), and none
    s2 = _call(env, os.path.join(d, "tri"), ["--rule-out", "Tri2,Mono1"], bams)
    for s in ("low_m", "low_f"):
        if s2[s]["call"].startswith("unaffected"):
            assert set(s2[s]["not_excluded"].split(",")) <= \
                {"Tri2_m", "Mono1_m", "Tri2_f", "Mono1_f", "-"}
    s3 = _call(env, os.path.join(d, "none"), ["--rule-out", "none"], bams)
    keep = [c for c in output.SUMMARY_COLUMNS if c not in RULEOUT_COLUMNS + ("qc_flags",)]
    for s in summ:
        assert all(s3[s][c] == "-" for c in RULEOUT_COLUMNS)
        assert "euploid_not_established" not in s3[s]["qc_flags"]
        assert {c: summ[s][c] for c in keep} == {c: s3[s][c] for c in keep}
        q = [f for f in summ[s]["qc_flags"].split(",") if f != "euploid_not_established"]
        assert (",".join(q) or "-") == s3[s]["qc_flags"]
    assert open(os.path.join(d, "def.marthe.tsv")).read() == \
        open(os.path.join(d, "none.marthe.tsv")).read()


def test_cli_rule_out_errors(env):
    p = os.path.join(env["dir"], "ruleout", "bad")
    for bad in ("Nope", "unaffectedmale"):
        with pytest.raises(marthe.UserError, match="--rule-out"):
            marthe.run_call(_args(env, p, ["--rule-out", bad]), env["bundle"], env["build"],
                            env["fa"], env["conds"], [0], {})
    with pytest.raises(SystemExit):
        marthe.build_parser().parse_args(["call", "--rule-out", ",", "x.bam"])


@pytest.mark.skipif(not (os.path.exists(os.path.join(ORIG_CODE, "tests", "_synth_cli.py"))
                         and os.path.realpath(ORIG_CODE) != os.path.realpath(CODE)),
                    reason="no separate unmodified code ($MARTHE_ORIG_CODE)")
def test_existing_outputs_identical_to_unmodified_code(env, low_bams, tmp_path):
    """The unmodified code ($MARTHE_ORIG_CODE, default the production code) and this code on the
    same synthetic BAMs (default options, the forked-worker-free path): identical .marthe.tsv
    and .bins.tsv, and identical values in every column of the old summary.tsv, the qc_flags
    without euploid_not_established."""
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    outs = {}
    # an unmodified code from before the current default prior: the legacy prior options here
    with open(os.path.join(ORIG_CODE, "marthe.py")) as fh:
        legacy = [] if "DEFAULT_X_ANEUPLOIDY_SCALE" in fh.read() else \
            list(marthe.LEGACY_PRIOR_ARGS)
    for tag, code, extra in (("orig", ORIG_CODE, []), ("dev", CODE, legacy)):
        o = str(tmp_path / tag / "run")
        os.makedirs(os.path.dirname(o))
        r = subprocess.run([sys.executable, "-B", os.path.join(code, "tests", "_synth_cli.py"),
                            "call", "--bundle", os.path.join(env["dir"], "bun"), "--ref",
                            env["fa"], "--config", env["cfg"], "-o", o, "--dedup", "no", "-q",
                            "--bins"] + extra + env["bams"] + low_bams,
                           env=e, cwd=str(tmp_path), stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
        assert r.returncode == 0, r.stderr.decode()[-2000:]
        outs[tag] = {x: open(o + x).read() for x in (".marthe.tsv", ".bins.tsv")}
        outs[tag]["summary"] = _read_tsv(o + ".summary.tsv")
        with open(o + ".summary.tsv") as fh:
            outs[tag]["head"] = fh.readline().rstrip("\n").split("\t")
    a, b = outs["orig"], outs["dev"]
    assert a[".marthe.tsv"] == b[".marthe.tsv"] and a[".bins.tsv"] == b[".bins.tsv"]
    # the output-only columns appended since: the rule-out ones (unless the unmodified code
    # already has them) and unexplained_cnv_mb (tests/test_cnvflag.py)
    later = list(NEW_COLUMNS) + ["unexplained_cnv_mb"]
    extra = b["head"][len(a["head"]):]
    assert b["head"] == a["head"] + extra and extra == later[len(later) - len(extra):]
    assert "unexplained_cnv_mb" in extra
    has_ruleout = "not_excluded" in a["head"]
    assert len(a["summary"]) == len(b["summary"]) == 4
    flagged = 0
    for ra, rb in zip(a["summary"], b["summary"]):
        q = rb["qc_flags"].split(",")
        flagged += "euploid_not_established" in q
        q = [f for f in q if not f.startswith("unexplained_cnv:")
             and (has_ruleout or f != "euploid_not_established")]
        rb = dict(rb, qc_flags=",".join(q) or "-")
        assert {c: ra[c] for c in a["head"]} == {c: rb[c] for c in a["head"]}
    assert flagged >= 1
