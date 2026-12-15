"""Aberrant-bin / aberrant-region screen (marthelib/screen.py, design 7c, robust/SPEC.md section 5).

Synthetic genome with the real GRCh37 karyotype set: the shipped config plus the arm scan on
bins cut from the config's breakpoints (acen segments and acrocentric short arms left out, as
in real bundles), a few GC strata, Poisson counts with optional bin- and region-level noise.
The call goes through marthe.setup_model / marthe.infer_counts / marthe._infer_task /
marthe.write_call_outputs with a stand-in bundle, i.e. the CLI's code path."""

import math
import os
import sys

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import marthe  # noqa: E402
from marthelib import config, fragments, genome, model, output, screen  # noqa: E402

GC = np.array([0.33, 0.38, 0.42, 0.47, 0.53])
ACRO = ("13", "14", "15", "21", "22")
# small grids for speed (the screen uses the model's mixture grid, unchanged)
FAST = dict(eps=[1e-3], epsY=[0.0, 1e-4], tau=[1e3, 1e4, 1e5, np.inf])


# ------------------------------------------------------------------------------------------------
# synthetic genome and stand-in bundle
# ------------------------------------------------------------------------------------------------

class FakeBundle(object):
    """The parts of prepare.Bundle that setup_model / model_inputs use."""

    def __init__(self, bins, M, arm_mappable):
        self.bins = bins
        self.n_bins = bins["chrom"].size
        self._M = M
        self.n_complete = M.shape[0]
        self.arm_mappable = arm_mappable
        self.path = "/nonexistent/fake_bundle.npz"
        self.build = "GRCh37"
        self.header = {}

    def M(self, level):
        return self._M


def make_genome(chroms=None, seed=0, binsize=10e6):
    """(build, conds, FakeBundle) for chromosomes ``chroms`` (default all)."""
    build = genome.load_build("GRCh37")
    conds = marthe.load_conditions(marthe.DEFAULT_CONFIG, build)
    bps = config.breakpoints(conds, build)
    masks = [(c, s, e) for c, s, e, _ in build.masks]
    rng = np.random.RandomState(seed)
    rows, seg = [], 0
    for c in (chroms or genome.CANON):
        pts = bps[c]
        p_end, q_start = build.arms[c]["p"][1], build.arms[c]["q"][0]
        for a, b in zip(pts[:-1], pts[1:]):
            if a >= p_end and b <= q_start:                      # acen span
                continue
            if c in ACRO and b <= p_end:                         # acrocentric short arm
                continue
            if any(mc == c and a >= ms and b <= me for mc, ms, me in masks):
                continue                                         # PAR / XTR
            n = max(1, int(math.ceil((b - a) / binsize)))
            if 2e6 <= b - a < binsize:
                n = 2
            edges = np.linspace(a, b, n + 1).astype(np.int64)
            for s, e in zip(edges[:-1], edges[1:]):
                rows.append((c, int(s), int(e), seg))
            seg += 1
    chrom = np.array([r[0] for r in rows])
    bins = dict(chrom=chrom, start=np.array([r[1] for r in rows]),
                end=np.array([r[2] for r in rows]), segment=np.array([r[3] for r in rows]))
    size = (bins["end"] - bins["start"]).astype(float) * 0.85
    bins["mappable"] = size.astype(np.int64)
    gc = 0.41 + rng.normal(0, 0.02, chrom.size)
    dens = np.exp(-0.5 * ((GC[:, None] - gc[None, :]) / 0.05) ** 2)
    dens /= dens.sum(axis=0, keepdims=True)
    M = np.concatenate([f * dens * size[None, :] for f in (0.8, 1.0)], axis=0)    # 10 strata
    arm_m = {}
    for c in build.arms:
        for arm, (s, e) in build.arms[c].items():
            on = (chrom == c) & (bins["start"] >= s) & (bins["end"] <= e)
            arm_m[(c, arm)] = int(size[on].sum())
    return build, conds, FakeBundle(bins, M, arm_m)


def call_args(extra=()):
    return marthe.build_parser().parse_args(
        ["call", "--bundle", "x", "--no-baseline", "--keep-centromeres", "-q"] + list(extra)
        + ["x.bam"])


def make_setup(env, extra=(), fast=True):
    build, conds, bundle = env
    S = marthe.setup_model(bundle, build, conds, call_args(extra))
    if fast:
        S.grids = dict(S.grids or {}, **FAST)
        if S.epsY_prior_k is not None:      # per-karyotype epsY weights (default --epsY-prior-noY)
            cols = [list(model.DEFAULT_GRIDS["epsY"]).index(y) for y in FAST["epsY"]]
            S.epsY_prior_k = S.epsY_prior_k[:, cols]
    return S


def simulate(S, bundle, name, N, seed, factor=None, bin_sd=0.0, region_sd=0.0):
    """SampleCounts of karyotype ``name`` (D row), N expected fragments, per-bin multiplicative
    ``factor`` (B,) (artefacts), log-normal bin (bin_sd) and segment (region_sd) noise."""
    rng = np.random.RandomState(seed)
    k = [c.name for c in S.conds].index(name)
    d = S.D[k].copy()
    if factor is not None:
        d = d * factor
    if bin_sd:
        d = d * np.exp(rng.normal(0, bin_sd, d.size))
    if region_sd:
        lab = S.screen_labels
        u = rng.normal(0, region_sd, lab.max() + 1)
        auto = screen.autosomal_mask(S.bins["chrom"])
        d = d * np.where(auto, np.exp(u[lab]), 1.0)
    lam = bundle._M * d[None, :]
    lam *= N / lam.sum()
    n_sb = rng.poisson(lam)
    S_ = n_sb.shape[0]
    return fragments.SampleCounts(strata=np.arange(S_), n_sb=n_sb, Ns=n_sb.sum(axis=1),
                                  n_b=n_sb.sum(axis=0), level=0, trunc_R=None,
                                  stats=dict(level=0))


def run(S, bundle, sc):
    return marthe.infer_counts(sc, S, bundle, None)


def bins_of(S, chrom, start=None, end=None):
    b = S.bins
    on = np.asarray(b["chrom"]) == chrom
    if start is not None:
        on &= (b["start"] >= start) & (b["end"] <= end)
    return np.flatnonzero(on)


def seg_bins(S, lab):
    return np.flatnonzero(S.screen_labels == lab)


def big_segments(S, chrom=None, min_bins=6):
    """Autosomal segment labels with >= min_bins bins (largest first)."""
    lab = S.screen_labels
    auto = screen.autosomal_mask(S.bins["chrom"])
    out = []
    for g in np.unique(lab[auto]):
        idx = seg_bins(S, g)
        if idx.size >= min_bins and (chrom is None or S.bins["chrom"][idx[0]] == chrom):
            out.append((idx.size, g))
    return [g for _, g in sorted(out, key=lambda t: (-t[0], t[1]))]


def name_of(S, res):
    return S.conds[int(res.map_index)].name


@pytest.fixture(scope="module")
def env():
    return make_genome()


@pytest.fixture(scope="module")
def S(env):
    return make_setup(env)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def test_wmedian_and_robust_scale():
    rng = np.random.RandomState(0)
    for _ in range(20):
        x = rng.normal(size=11)
        w = rng.uniform(0.1, 1, 11)
        o = np.argsort(x)
        cw = np.cumsum(w[o])
        brute = x[o][np.flatnonzero(cw >= 0.5 * cw[-1])[0]]
        assert screen._wmedian(x[None, :], w)[0] == brute
    v0 = rng.uniform(0.001, 0.01, 200)
    e = rng.normal(0, np.sqrt(v0 + 0.03 ** 2))
    s2 = screen._robust_scale(e ** 2, v0)
    assert abs(np.median(e ** 2 / (v0 + s2)) - screen.CHI2_MED) < 1e-6
    assert 0.02 < math.sqrt(s2) < 0.04
    assert screen._robust_scale(np.zeros(5), np.ones(5)) == 0.0


# ------------------------------------------------------------------------------------------------
# 1. clean data: identity
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["unaffectedfemale", "Down_m"])
def test_clean_is_identity(env, S, name):
    bundle = env[2]
    sc = simulate(S, bundle, name, 3e5, seed=1)
    res, _ = run(S, bundle, sc)
    assert res.screen is not None and not res.screen.any_excluded
    assert not res.screen.overflow_bins and not res.screen.overflow_regions
    S0 = make_setup(env, ["--no-screen"])
    assert S0.screen is None
    r0, _ = run(S0, bundle, sc)
    assert r0.screen is None
    assert np.array_equal(res.post, r0.post)
    assert np.array_equal(res.log10_bf_vs_unaffected, r0.log10_bf_vs_unaffected)
    assert res.nuisance_means == r0.nuisance_means
    assert name_of(S, res) == name


# ------------------------------------------------------------------------------------------------
# 2. gross region artefacts
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["unaffectedmale", "Down_m"])
def test_gross_region_artefacts(env, S, name):
    bundle = env[2]
    segs = [g for g in big_segments(S, min_bins=2)
            if S.bins["chrom"][seg_bins(S, g)[0]] not in ("21",)]
    picked = [segs[3], segs[8], segs[14]]
    f = np.ones(S.D.shape[1])
    for g, x in zip(picked, (0.02, 0.3, 2.5)):
        f[seg_bins(S, g)] = x
    sc = simulate(S, bundle, name, 3e5, seed=2, factor=f)
    res, _ = run(S, bundle, sc)
    scr = res.screen
    excl = set(scr.region_labels[scr.region_excluded].tolist())
    assert excl == set(int(g) for g in picked)
    assert not scr.bin_excluded.any()
    assert not np.any(scr.keep_bins[f != 1]) and np.all(scr.keep_bins[f == 1])
    assert name_of(S, res) == name
    assert res.post[int(res.map_index)] > 0.99
    if name == "Down_m":       # without the screen the artefacts cost the trisomy evidence
        r0, _ = run(make_setup(env, ["--no-screen"]), bundle, sc)
        k = int(res.map_index)
        assert r0.map_index != k or \
            r0.log10_bf_vs_unaffected[k] < res.log10_bf_vs_unaffected[k] - 1


# ------------------------------------------------------------------------------------------------
# 3. bin artefacts (stage A)
# ------------------------------------------------------------------------------------------------

def test_bin_artefacts(env, S):
    bundle = env[2]
    g1, g2 = big_segments(S, min_bins=8)[:2]
    b1, b2 = seg_bins(S, g1)[3], seg_bins(S, g2)[5]
    f = np.ones(S.D.shape[1])
    f[b1], f[b2] = 5.0, 0.02
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=3, factor=f)
    res, _ = run(S, bundle, sc)
    scr = res.screen
    assert set(np.flatnonzero(scr.bin_excluded)) == {b1, b2}
    assert not scr.region_excluded.any()
    assert set(np.flatnonzero(~scr.keep_bins)) == {b1, b2}
    assert name_of(S, res) == "unaffectedfemale"
    assert abs(scr.bin_ratio[b1] - 5) < 0.5 and scr.bin_ratio[b2] < 0.1
    flags = output.qc_flags(res, {}, {}, True, None, S.conds)
    assert sum(f.startswith("bin_excluded:") for f in flags) == 2
    # a x5 bin alone lifts a short arm into the explainable arm-gain band: the region
    # screen alone (stage A off) does not remove it
    S1 = make_setup(env, ["--no-bin-screen"])
    r1, _ = run(S1, bundle, sc)
    assert not r1.screen.bin_excluded.any()


# ------------------------------------------------------------------------------------------------
# 4. coherence
# ------------------------------------------------------------------------------------------------

def _minor_segment(S):
    """An autosomal segment with >= 2 bins holding < 1/2 of the changed mass of every
    condition that changes it (so no condition can explain it alone)."""
    lab = S.screen_labels
    auto = screen.autosomal_mask(S.bins["chrom"])
    mass = np.asarray(S.bins["mappable"], float)
    ref = S.partner_D[0]
    ch = S.D != ref[None, :]
    for g in big_segments(S, min_bins=2)[::-1]:
        idx = seg_bins(S, g)
        ks = np.flatnonzero(ch[:, idx].any(axis=1))
        if ks.size and all(mass[idx].sum() < 0.5 * mass[ch[k] & auto].sum() for k in ks):
            return g
    raise AssertionError("no minor segment")


def test_coherence_sub_arm_and_whole_arm(env, S):
    bundle = env[2]
    g = _minor_segment(S)
    f = np.ones(S.D.shape[1])
    f[seg_bins(S, g)] = 0.5
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=4, factor=f)
    res, _ = run(S, bundle, sc)
    assert set(res.screen.region_labels[res.screen.region_excluded].tolist()) == {int(g)}
    assert name_of(S, res) == "unaffectedfemale"
    # the whole arm at 0.5 is an arm loss: kept and called
    sc = simulate(S, bundle, "arm_2q_loss_f", 3e5, seed=5)
    res, _ = run(S, bundle, sc)
    assert not res.screen.any_excluded
    assert name_of(S, res) == "arm_2q_loss_f"
    assert any(S.conds[k].name.startswith("arm_2q_loss") for k, _ in res.screen.accepted)


# ------------------------------------------------------------------------------------------------
# 5. majority rule
# ------------------------------------------------------------------------------------------------

def test_majority_rule_edwards(env, S):
    bundle = env[2]
    p = bins_of(S, "18", *S_arm("18", "p"))
    q = bins_of(S, "18", *S_arm("18", "q"))
    f = np.ones(S.D.shape[1])
    f[p] = 0.02
    sc = simulate(S, bundle, "Edwards_f", 3e5, seed=6, factor=f)
    res, _ = run(S, bundle, sc)
    ex = np.flatnonzero(~res.screen.keep_bins)
    assert set(ex) == set(p)
    assert name_of(S, res) == "Edwards_f"
    f = np.ones(S.D.shape[1])
    f[q] = 0.25
    sc = simulate(S, bundle, "Edwards_f", 3e5, seed=7, factor=f)
    res, _ = run(S, bundle, sc)
    assert set(np.flatnonzero(~res.screen.keep_bins)) == set(q)
    call = name_of(S, res)
    assert call in ("Edwards_f", "arm_18p_gain_f")
    keep = res.screen.keep_bins
    row = output.summary_row("s", "b", "GRCh37", S.conds, res, S.D[:, keep], {}, {})
    other = "arm_18p_gain_f" if call == "Edwards_f" else "Edwards_f"
    assert other in row["equivalent_to_call"].split(",")


def S_arm(c, arm):
    s, e = genome.load_build("GRCh37").arms[c][arm]
    return s, e


# ------------------------------------------------------------------------------------------------
# 6. hypothesis independence
# ------------------------------------------------------------------------------------------------

def test_hypothesis_independence(env, S):
    bundle = env[2]
    segs = big_segments(S, min_bins=2)
    f = np.ones(S.D.shape[1])
    f[seg_bins(S, segs[2])] = 0.3
    f[seg_bins(S, segs[9])[1]] = 4.0
    sc = simulate(S, bundle, "Patau_m", 3e5, seed=8, factor=f)
    mi = marthe.apply_baseline(fragments.model_inputs(sc, bundle, None, None, keep=S.keep), S)
    o = S.screen

    def scr(D):
        return screen.screen_sample(mi["n_sb"], mi["Ns"], mi["M"], D, S.partner_D, S.is_Y,
                                    S.screen_labels, S.bins["chrom"], o["mix_c"])
    a = scr(S.D)
    perm = np.random.RandomState(0).permutation(S.D.shape[0])
    b = scr(S.D[perm])
    assert a.any_excluded
    assert np.array_equal(a.keep_bins, b.keep_bins)
    assert np.array_equal(a.region_excluded, b.region_excluded)
    assert np.array_equal(a.bin_excluded, b.bin_excluded)
    # priors are not an input of the screen: the same exclusions in infer_counts
    S2 = make_setup(env)
    S2.log_prior = np.log(np.random.RandomState(1).dirichlet(np.ones(len(S2.conds))))
    r2, _ = run(S2, bundle, sc)
    assert np.array_equal(r2.screen.keep_bins, a.keep_bins)


# ------------------------------------------------------------------------------------------------
# 7. overflow
# ------------------------------------------------------------------------------------------------

def test_region_overflow(env, S):
    bundle = env[2]
    rng = np.random.RandomState(9)
    labs = np.unique(S.screen_labels[screen.autosomal_mask(S.bins["chrom"])])
    pick = rng.choice(labs, size=int(labs.size * 0.45), replace=False)
    f = np.ones(S.D.shape[1])
    for g in pick:
        f[seg_bins(S, g)] = rng.choice([0.2, 3.0])
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=10, factor=f)
    res, _ = run(S, bundle, sc)
    assert res.screen.overflow_regions and not res.screen.region_excluded.any()
    assert "dosage_screen_overflow" in output.screen_flags(res.screen)


def test_bin_overflow(env, S):
    bundle = env[2]
    f = np.ones(S.D.shape[1])
    cand = 0
    for g in big_segments(S, min_bins=4):
        idx = seg_bins(S, g)
        cand += idx.size
        nb = (idx.size - 1) // 2               # below half of every segment: not heterogeneous
        f[idx[1:1 + nb]] = 5.0
    assert (f != 1).sum() > screen.BIN_MAX_FRAC * cand
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=11, factor=f)
    res, _ = run(S, bundle, sc)
    assert res.screen.overflow_bins and not res.screen.bin_excluded.any()
    assert "bin_screen_overflow" in output.screen_flags(res.screen)


# ------------------------------------------------------------------------------------------------
# 8. sex chromosomes are never screened
# ------------------------------------------------------------------------------------------------

def test_sex_chromosomes_never_excluded(env, S):
    bundle = env[2]
    f = np.ones(S.D.shape[1])
    f[bins_of(S, "X")] = 0.02
    f[bins_of(S, "Y")] = 5.0
    sc = simulate(S, bundle, "unaffectedmale", 3e5, seed=12, factor=f)
    res, _ = run(S, bundle, sc)
    xy = np.isin(S.bins["chrom"], ["X", "Y"])
    assert np.all(res.screen.keep_bins[xy])
    assert not res.screen.any_excluded


# ------------------------------------------------------------------------------------------------
# 9. small segments, heterogeneous segment
# ------------------------------------------------------------------------------------------------

def test_small_segment_not_bin_screened(env, S):
    bundle = env[2]
    lab = S.screen_labels
    auto = screen.autosomal_mask(S.bins["chrom"])
    small = [g for g in np.unique(lab[auto]) if seg_bins(S, g).size == 2]
    assert small
    b = seg_bins(S, small[0])[0]
    f = np.ones(S.D.shape[1])
    f[b] = 0.02
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=13, factor=f)
    res, _ = run(S, bundle, sc)
    assert not res.screen.bin_excluded.any()
    assert np.isnan(res.screen.bin_ratio[b])


def test_heterogeneous_segment(env, S):
    """Stage A on a segment with gross artefacts on a fraction of its bins (robust/fix:
    stats-review MAJOR 2, adversarial F2/F3).  Flagged share < 1/2: only the flagged bins go
    (the median is still the clean level); >= 1/2: the segment has no reliable level and is
    excluded whole (no karyotype changes dosage inside a segment), never handed to stage B
    where its total could pass for an arm event."""
    bundle = env[2]
    g = big_segments(S, min_bins=10)[0]
    idx = seg_bins(S, g)
    r = int(np.searchsorted(S_regions(S), g))
    # 40 % of the bins at x0.3: those bins only
    nb = int(round(0.4 * idx.size))
    f = np.ones(S.D.shape[1])
    f[idx[:nb]] = 0.3
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=14, factor=f)
    res, _ = run(S, bundle, sc)
    scr = res.screen
    assert scr.bin_excluded[idx[:nb]].all() and not scr.bin_excluded[idx[nb:]].any()
    assert scr.heterogeneous == [] and not scr.region_excluded[r]
    assert name_of(S, res).startswith("unaffected")
    # 45 % at x2.5 (region total x1.67: v1 handed it to stage B, which made a confident arm gain)
    n45 = int(0.45 * idx.size)
    f = np.ones(S.D.shape[1])
    f[idx[:n45]] = 2.5
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=15, factor=f)
    res, _ = run(S, bundle, sc)
    assert res.screen.bin_excluded[idx[:n45]].all() and res.screen.heterogeneous == []
    assert name_of(S, res) == "unaffectedfemale"
    # 30 % at x0.3 and 30 % at x2.5 (total 0.97 x: an arm event could not be told from it at
    # region level): the whole segment is excluded
    n3 = int(round(0.3 * idx.size))
    f = np.ones(S.D.shape[1])
    f[idx[:n3]] = 0.3
    f[idx[n3:2 * n3]] = 2.5
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=14, factor=f)
    res, _ = run(S, bundle, sc)
    scr = res.screen
    assert scr.heterogeneous == [r] and scr.region_excluded[r]
    assert not scr.keep_bins[idx].any() and not scr.bin_excluded[idx].any()
    fl = output.screen_flags(scr)
    assert any(x.startswith("segment_heterogeneous:") for x in fl)
    assert any(x.startswith("region_excluded:") for x in fl)
    assert name_of(S, res).startswith("unaffected")
    st = output.screen_status(scr, S.screen_labels)
    assert set(st[idx]) == {"region"}


def S_regions(S):
    return np.unique(S.screen_labels)


def test_partial_block_on_the_trisomic_chromosome(env, S):
    """A trisomy with a block of artefact bins (40 % of the segment at x0.3) on the trisomic
    chromosome itself: the robust segment level is the trisomic one, the block is excluded
    and the trisomy is called (the 1/3 cap made this a cliff: adversarial F2)."""
    bundle = env[2]
    g = big_segments(S, chrom="13", min_bins=8)[0]
    idx = seg_bins(S, g)
    nb = int(0.45 * idx.size)
    assert nb > idx.size / 3.0
    f = np.ones(S.D.shape[1])
    f[idx[:nb]] = 0.3
    sc = simulate(S, bundle, "Patau_f", 3e5, seed=31, factor=f)
    res, _ = run(S, bundle, sc)
    assert res.screen.bin_excluded[idx[:nb]].all() and not res.screen.region_excluded.any()
    assert name_of(S, res) == "Patau_f"


# ------------------------------------------------------------------------------------------------
# 10. omega alignment, 11. Ns conservation
# ------------------------------------------------------------------------------------------------

def test_region_var_alignment(env, S, monkeypatch):
    bundle = env[2]
    S2 = make_setup(env)
    full = model.full_regions(S2.regions)
    ulab = np.unique(full)
    S2.region_var = (np.arange(ulab.size) + 1) * 1e-4
    g = big_segments(S2, min_bins=2)[5]
    f = np.ones(S2.D.shape[1])
    f[seg_bins(S2, g)] = 0.02
    sc = simulate(S2, bundle, "unaffectedfemale", 3e5, seed=15, factor=f)
    seen = {}
    orig = model.infer

    def spy(*a, **k):
        seen.update(k)
        seen["D"] = a[3]
        return orig(*a, **k)
    monkeypatch.setattr(model, "infer", spy)
    res, _ = run(S2, bundle, sc)
    keep = res.screen.keep_bins
    assert not keep.all()
    kept = np.isin(ulab, full[keep])
    np.testing.assert_array_equal(seen["region_var"], S2.region_var[kept])
    np.testing.assert_array_equal(seen["regions"], full[keep])
    assert seen["D"].shape[1] == keep.sum()
    z = res.region_z
    assert z.shape == (ulab.size,) and np.all(np.isnan(z[~kept])) and np.all(np.isfinite(z[kept]))


def test_subset_inputs_and_N(env, S):
    bundle = env[2]
    sc = simulate(S, bundle, "unaffectedfemale", 1e5, seed=16)
    keep = np.ones(S.D.shape[1], bool)
    keep[[3, 50, 51, 200]] = False
    mi = fragments.model_inputs(sc, bundle, None, None)
    a = fragments.subset_inputs(mi["n_sb"], mi["M"], keep)
    b = fragments.model_inputs(sc, bundle, None, None, keep=np.flatnonzero(keep))
    for x, k in zip(a, ("n_sb", "Ns", "n_b", "M")):
        np.testing.assert_array_equal(x, b[k])
    assert a[1].sum() == mi["n_b"][keep].sum()
    # fragments of excluded bins are not counted in N
    f = np.ones(S.D.shape[1])
    g = big_segments(S, min_bins=2)[4]
    f[seg_bins(S, g)] = 0.02
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=17, factor=f)
    res, mi = run(S, bundle, sc)
    assert res.N == mi["n_b"][res.screen.keep_bins].sum() < mi["n_b"].sum()


# ------------------------------------------------------------------------------------------------
# 12. robust scales
# ------------------------------------------------------------------------------------------------

def test_robust_scales_resist_single_outliers(env, S):
    """The region scale sigma_hat and the bin scale have bounded influence: one region at
    x1.5 or x5, or one bin at x5, moves them by about one order statistic of the median (53
    autosomal regions here: ~10-20 %), whatever the size of the outlier, while a mean-square
    scale would grow with it."""
    bundle = env[2]
    kw = dict(bin_sd=0.05, region_sd=0.03)
    g = big_segments(S, min_bins=2)[6]

    def bin_scale(scr):            # robust sd of a typical bin's log ratio to its segment
        m = np.median(scr.bin_mu[scr.auto_bins])
        return math.sqrt(scr.phi_bin / m + scr.sigma_bin ** 2)

    sc0 = simulate(S, bundle, "unaffectedfemale", 1e6, seed=18, **kw)

    def scr_of(f):                 # the same counts on every other bin, whatever the outlier
        if f is None:
            return run(S, bundle, sc0)[0].screen
        n_sb = np.rint(sc0.n_sb * f[None, :]).astype(sc0.n_sb.dtype)
        sc = fragments.SampleCounts(strata=sc0.strata, n_sb=n_sb, Ns=n_sb.sum(axis=1),
                                    n_b=n_sb.sum(axis=0), level=0, trunc_R=None,
                                    stats=dict(level=0))
        return run(S, bundle, sc)[0].screen
    s0 = scr_of(None)
    assert s0.sigma_region > 0.01 and bin_scale(s0) > 0.04
    out = {}
    for x in (1.5, 5.0, 50.0):
        f = np.ones(S.D.shape[1])
        f[seg_bins(S, g)] = x
        out[x] = scr_of(f)
        assert abs(out[x].sigma_region / s0.sigma_region - 1) < 0.25
    assert abs(out[50.0].sigma_region / out[5.0].sigma_region - 1) < 0.1     # bounded
    e0 = np.log(out[50.0].region_ratio[np.isfinite(out[50.0].region_ratio)])
    assert math.sqrt(np.mean(e0 ** 2)) > 5 * s0.sigma_region                  # non-robust
    f = np.ones(S.D.shape[1])
    f[seg_bins(S, big_segments(S, min_bins=8)[0])[2]] = 5.0
    r2 = scr_of(f)
    assert r2.n_excluded_bins == 1
    assert abs(r2.sigma_region / s0.sigma_region - 1) < 0.1
    assert abs(bin_scale(r2) / bin_scale(s0) - 1) < 0.1


# ------------------------------------------------------------------------------------------------
# 13. few regions
# ------------------------------------------------------------------------------------------------

def test_few_regions_turns_screen_off(capsys):
    env = make_genome(chroms=["1", "2", "3", "4", "X", "Y"])
    marthe._QUIET[0] = False
    try:
        S = marthe.setup_model(env[2], env[0], env[1], call_args())
    finally:
        marthe._QUIET[0] = False
    assert S.screen is None
    assert "screen off: only" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------
# 14. outputs, 15. CLI
# ------------------------------------------------------------------------------------------------

def _write(env, S, scs, tmp_path, prefix, extra=()):
    bundle = env[2]
    args = call_args(["-o", str(tmp_path / prefix), "--bins"] + list(extra))
    args.bams = ["s%d.bam" % i for i in range(len(scs))]
    args._counts_meta = {}
    counts = dict(enumerate(scs))
    marthe._G.update(counts=counts, setup=S, bundle=bundle, ref=None, cache=None, bams=args.bams)
    results = {}
    for i in counts:
        _, r, err = marthe._infer_task(i)
        assert err is None, err
        results[i] = r
    marthe.write_call_outputs(args, bundle, S, counts, results, {})
    return results, {ext: _read(str(tmp_path / prefix) + ext)
                     for ext in (".summary.tsv", ".marthe.tsv", ".bins.tsv")}


def _read(path):
    with open(path) as fh:
        lines = [ln.rstrip("\n").split("\t") for ln in fh]
    return [dict(zip(lines[0], ln)) for ln in lines[1:]]


def test_outputs(env, S, tmp_path, capsys):
    bundle = env[2]
    g = [x for x in big_segments(S, min_bins=2) if S.bins["chrom"][seg_bins(S, x)[0]] != "21"][3]
    b = seg_bins(S, big_segments(S, min_bins=8)[1])[4]
    f = np.ones(S.D.shape[1])
    f[seg_bins(S, g)] = 0.02
    f[b] = 5.0
    sc_art = simulate(S, bundle, "Down_m", 3e5, seed=19, factor=f)
    q = bins_of(S, "2", *S_arm("2", "q"))
    f = np.ones(S.D.shape[1])
    f[q] = 0.7
    sc_mos = simulate(S, bundle, "unaffectedfemale", 1e6, seed=20, factor=f)
    results, out = _write(env, S, [sc_art, sc_mos], tmp_path, "o")
    s0, s1 = out[".summary.tsv"]
    assert s0["call"] == "Down_m"
    assert s0["screen_excluded_bins"] == "1" and s0["screen_excluded_regions"] == "1"
    assert 0 < float(s0["screen_excluded_frac"]) < 0.05
    assert int(s0["N_excluded_screen"]) == results[0]["mi"]["screen_excluded_fragments"] > 0
    assert int(s0["N"]) + int(s0["N_excluded_screen"]) == int(results[0]["n_b"].sum())
    fl = s0["qc_flags"].split(",")
    assert sum(x.startswith("region_excluded:") for x in fl) == 1
    assert sum(x.startswith("bin_excluded:") for x in fl) == 1
    assert "mosaic_level_call" not in fl
    bins0 = [r for r in out[".bins.tsv"] if r["sample"] == "s0"]
    st = [r["screen_excluded"] for r in bins0]
    assert st.count("bin") == 1 and st.count("region") == seg_bins(S, g).size
    assert bins0[b]["screen_excluded"] == "bin" and bins0[b]["z_call"] == "NA"
    exp_b = float(bins0[b]["expected_call"])
    assert 4 < int(bins0[b]["observed"]) / exp_b < 6
    z = results[0]["res"].region_z
    r = int(np.searchsorted(results[0]["res"].screen.region_labels, g))
    assert np.isnan(z[r]) and np.isfinite(np.delete(z, r)).all()
    # whole arm at 0.7: an arm loss at mosaic level, flagged
    assert s1["call"].startswith("arm_2q_loss")
    assert "mosaic_level_call" in s1["qc_flags"].split(",")
    assert s1["screen_excluded_bins"] == "0" and s1["screen_excluded_regions"] == "0"
    # marthe.tsv: karyotypes testable on the kept bins only
    assert {r["testable"] for r in out[".marthe.tsv"]} >= {"yes"}
    # screen off: "-" columns
    S0 = make_setup(env, ["--no-screen"])
    _, out0 = _write(env, S0, [sc_art], tmp_path, "o0", ["--no-screen"])
    assert out0[".summary.tsv"][0]["screen_excluded_bins"] == "-"
    assert {r["screen_excluded"] for r in out0[".bins.tsv"]} == {"0"}


def test_excluded_chromosome_scale_and_not_testable(env, S):
    bundle = env[2]
    f = np.ones(S.D.shape[1])
    f[bins_of(S, "13")] = 0.3
    sc = simulate(S, bundle, "unaffectedfemale", 3e5, seed=21, factor=f)
    res, _ = run(S, bundle, sc)
    fl = output.screen_flags(res.screen)
    assert any(x.startswith("excluded_chromosome_scale:13(") for x in fl)
    keep = res.screen.keep_bins
    t = output.testable(S.D[:, keep], S.ref_index)
    k = [c.name for c in S.conds].index("Patau_f")
    assert not t[k] and S.testable[k]
    # its posterior is its prior share among its equivalents (the unaffected female)
    ku = [c.name for c in S.conds].index("unaffectedfemale")
    np.testing.assert_allclose(res.post[k] / res.post[ku],
                               math.exp(S.log_prior[k] - S.log_prior[ku]), rtol=1e-9)


def test_cli_no_screen_and_validation(env, S, tmp_path):
    bundle = env[2]
    sc = simulate(S, bundle, "Down_f", 3e5, seed=22)
    S0 = make_setup(env, ["--no-screen"])
    _, a = _write(env, S, [sc], tmp_path, "a")
    _, b = _write(env, S0, [sc], tmp_path, "b", ["--no-screen"])
    assert a[".marthe.tsv"] == b[".marthe.tsv"]
    skip = {"screen_excluded_bins", "screen_excluded_regions", "screen_excluded_frac",
            "screen_sigma", "screen_phi", "N_excluded_screen",
            "unexplained_cnv_mb"}       # screen columns ('-' with --no-screen)
    assert {k: v for k, v in a[".summary.tsv"][0].items() if k not in skip} == \
        {k: v for k, v in b[".summary.tsv"][0].items() if k not in skip}
    # --no-screen with an artefact: exactly model.infer on every bin (the pre-screen path)
    f = np.ones(S.D.shape[1])
    f[seg_bins(S, big_segments(S, min_bins=2)[2])] = 0.02
    sc = simulate(S, bundle, "Down_f", 3e5, seed=23, factor=f)
    r0, mi = run(S0, bundle, sc)
    ref = model.infer(mi["Ns"], mi["n_b"], mi["M"], S0.D, S0.log_prior, S0.partner_D, S0.is_Y,
                      S0.grids, S0.ref_index, S0.is_unaff, regions=S0.regions,
                      epsY_prior_k=S0.epsY_prior_k)
    assert np.array_equal(r0.post, ref.post)
    for bad, msg in ((["--screen-z", "1.5"], "--screen-z"), (["--screen-delta", "-1"],
                                                            "--screen-delta"),
                     (["--bin-screen-delta", "-0.1"], "--bin-screen-delta"),
                     (["--screen-z", "inf"], "--screen-z"), (["--screen-z", "nan"], "--screen-z"),
                     (["--screen-delta", "1e9"], "--screen-delta"),
                     (["--bin-screen-delta", "inf"], "--bin-screen-delta")):
        a = call_args(["-o", str(tmp_path / "v")] + bad)
        with pytest.raises(marthe.UserError, match=msg):
            marthe.validate_args(a)
    a = call_args(["-o", str(tmp_path / "v"), "--screen-z", "6", "--screen-delta", "0.15",
                   "--bin-screen-delta", "0.5", "--no-bin-screen"])
    marthe.validate_args(a)
    S3 = marthe.setup_model(bundle, env[0], env[1], a)
    assert S3.screen["z"] == 6 and S3.screen["delta"] == 0.15
    assert S3.screen["delta_bin"] == 0.5 and S3.screen["bin_stage"] is False


def test_dispersion_off_after_screen(env):
    """Few autosomal regions left after exclusions: no sigma_c for this sample (flag)."""
    sub = make_genome(chroms=[str(i) for i in range(1, 13)] + ["X", "Y"])
    S = make_setup(sub)
    n = screen.autosomal_region_count(S.screen_labels, S.bins["chrom"])
    assert n >= marthe.MIN_DISPERSION_REGIONS
    labs = np.unique(S.screen_labels[screen.autosomal_mask(S.bins["chrom"])])
    drop = labs[:n - marthe.MIN_DISPERSION_REGIONS + 1]
    keep = ~np.isin(S.screen_labels, drop)
    scr = screen.ScreenResult(
        keep_bins=keep, bin_excluded=np.zeros(keep.size, bool),
        region_labels=np.unique(S.screen_labels),
        region_excluded=np.isin(np.unique(S.screen_labels), drop),
        region_ratio=np.ones(np.unique(S.screen_labels).size),
        bin_ratio=np.ones(keep.size), region_mu=np.ones(np.unique(S.screen_labels).size),
        bin_mu=np.ones(keep.size), auto_bins=screen.autosomal_mask(S.bins["chrom"]))
    sc = simulate(S, sub[2], "unaffectedmale", 2e5, seed=24)
    mi = marthe.apply_baseline(fragments.model_inputs(sc, sub[2], None, None), S)
    res = marthe._infer_kept(mi, S, scr)
    assert "dispersion_off_after_screen" in scr.flags
    assert res.region_z is None and res.nuisance_means["sigma"] == 0.0


# ------------------------------------------------------------------------------------------------
# the screen as the hard-assignment limit of the artefact mixture model (design 7c): brute force
# on a region-total model
# ------------------------------------------------------------------------------------------------

LOG_EXPL = (math.log(0.45), math.log(1.66))     # dosages the karyotype set explains (c <= 0.5)


def _logbf_mixture(n, mu, d_alt, pi, tol, a_grid):
    """log BF (alt vs euploid) of the explicit mixture model of design 7c by quadrature over
    the intercept a (flat prior on a_grid): region r is clean, n_r ~ Poisson(mu_r d_r e^a), or
    with prior pi an artefact whose observed log ratio x_r = log((n_r + 1/2) / (mu_r + 1/2)) - a
    has a uniform density on [-6, 3] outside the explainable band LOG_EXPL widened by tol (and
    density 0 inside it)."""
    lo, hi = LOG_EXPL[0] - tol, LOG_EXPL[1] + tol
    width = 9.0 - (hi - lo)

    def loglik(d):
        out = []
        for a in a_grid:
            lam = mu * d * math.exp(a)
            lc = n * np.log(lam) - lam - gammaln(n + 1)
            x = np.log((n + 0.5) / (mu + 0.5)) - a
            with np.errstate(divide="ignore"):
                la = np.where((x > lo) & (x < hi), -np.inf, -math.log(width) - np.log(n + 0.5))
            out.append(np.logaddexp(math.log(1 - pi) + lc, math.log(pi) + la).sum())
        return logsumexp(out)
    return loglik(d_alt) - loglik(np.ones_like(mu))


def _logbf_plain(n, mu, d_alt, a_grid):
    def loglik(d):
        return logsumexp([(n * np.log(mu * d * math.exp(a)) - mu * d * math.exp(a)).sum()
                          for a in a_grid])
    return loglik(d_alt) - loglik(np.ones_like(mu))


@pytest.mark.parametrize("art", [0.02, 0.3, 2.5, 5.0])
@pytest.mark.parametrize("depth", [300.0, 3000.0])
def test_screen_is_the_limit_of_the_artefact_mixture(art, depth):
    """Brute-force check of design 7c.  (i) An artefact region far from every explainable
    dosage: the exact mixture-model Bayes factor of a trisomy equals the plain one with that
    region dropped, which is what the screen computes.  (ii) The trisomic region lies inside the
    explainable band, so the artefact component cannot explain it under the null: its evidence
    is the full, uncapped one, growing with depth.  (iii) region_stage excludes exactly the
    artefact region."""
    rng = np.random.RandomState(int(depth) + int(art * 100))
    R = 30
    mu = rng.uniform(0.5, 1.5, R) * depth
    d_alt = np.ones(R)
    d_alt[0] = 1.5                                                # the trisomy
    fac = d_alt.copy()
    fac[5] = art                                                  # the artefact
    n = rng.poisson(mu * fac).astype(float)
    a_grid = np.linspace(-0.08, 0.08, 321)
    mix = _logbf_mixture(n, mu, d_alt, 0.01, 0.1, a_grid)
    keep = np.arange(R) != 5
    drop = _logbf_plain(n[keep], mu[keep], d_alt[keep], a_grid)
    assert abs(mix - drop) < 1e-6 * max(1.0, abs(drop))
    assert drop > 0.02 * depth                                    # grows with depth: no cap
    D = np.vstack([np.ones(R), d_alt])
    rs = screen.region_stage(n, mu, D, np.ones(R), np.arange(R), np.ones(R, bool),
                             [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5], min_regions=20)
    assert set(np.flatnonzero(rs["excluded"])) == {5}


# ------------------------------------------------------------------------------------------------
# robust/fix: calibration of the exclusion rules in the lower tail (stats-review MAJOR 1)
# ------------------------------------------------------------------------------------------------

def _toy_regions(nsmall, n_other=59, per=12):
    """Region 0 of ``nsmall`` bins (a syndrome segment) and ``n_other`` regions of ``per`` bins;
    karyotypes: reference, region-0 deletion/duplication, and arm-like events on regions 1-9."""
    labels = np.r_[np.zeros(nsmall, int), np.repeat(np.arange(1, n_other + 1), per)]
    ref = np.ones(labels.size)
    D = [ref.copy()]
    for g in range(0, 10):
        for d in (0.5, 1.5):
            r = ref.copy()
            r[labels == g] = d
            D.append(r)
    return labels, np.array(D), ref


@pytest.mark.parametrize("mu_bin,nsmall,bound", [(40.0, 1, 1e-5), (130.0, 1, 1e-5),
                                                 (40.0, 4, 1e-5), (660.0, 2, 1e-5)])
def test_genuine_deletion_exclusion_rate(mu_bin, nsmall, bound):
    """P(region stage excludes a genuine dosage-0.5 syndrome region), exactly over the Poisson
    law of its count (the other regions at one Poisson draw): below 1e-5 (the reference-variance
    log-ratio rule gave 2e-3 at 40 expected fragments per bin, 3.6e-4 at 660)."""
    from scipy.stats import poisson
    labels, D, ref = _toy_regions(nsmall)
    rng = np.random.RandomState(5)
    mu = np.full(labels.size, mu_bin)
    n = rng.poisson(mu).astype(float)
    lam0 = mu_bin * nsmall * 0.5
    lo, hi = int(poisson.ppf(1e-12, lam0)), int(poisson.isf(1e-12, lam0)) + 1
    cv = [0, .02, .05, .1, .2, .3, .5]
    p_ex = 0.0
    for n0 in range(lo, hi + 1):
        n[labels == 0] = n0 / nsmall
        out = screen.region_stage(n, mu * n.sum() / (mu.sum() - lam0), D, ref, labels,
                                  np.ones(labels.size, bool), cv)
        assert not out["overflow"]
        if out["excluded"][0]:
            p_ex += poisson.pmf(n0, lam0)
    assert p_ex < bound
    # a gross artefact on the same region is still excluded
    n[labels == 0] = mu_bin * 0.02
    out = screen.region_stage(n, mu, D, ref, labels, np.ones(labels.size, bool), cv)
    assert out["excluded"][0]


@pytest.mark.parametrize("m", [21.0, 27.0, 40.0, 100.0])
def test_bin_stage_false_flag_rate(m):
    """P(stage A flags a clean bin), exactly over its Poisson count: below 1e-5 in both tails
    at 20-100 expected fragments (the log-ratio rule: 2.6e-4 at 20, 1.6e-4 at 27, all in the
    lower tail; this is what removed clean bins at 3e4-1e5 fragments in TB3)."""
    from scipy.stats import poisson
    labels = np.repeat(np.arange(30), 8)
    mu = np.full(labels.size, m)
    auto = np.ones(labels.size, bool)
    n = mu.copy()
    hi = int(poisson.isf(1e-13, m)) + 1
    p = 0.0
    for k in range(0, hi + 1):
        n[0] = k
        bad, info = screen.bin_stage(n, mu, labels, auto)
        assert np.isfinite(info["phi"])
        if bad[0]:
            p += poisson.pmf(k, m)
    assert p < 1e-5
    n[0] = 0.02 * m if m >= 40 else 0                     # gross artefacts still flagged
    assert screen.bin_stage(n, mu, labels, auto)[0][0]
    n[0] = 5 * m
    assert screen.bin_stage(n, mu, labels, auto)[0][0]


def test_adev_matches_log_ratio_to_first_order():
    n = np.array([90.0, 100.0, 110.0, 1e5 * 1.02])
    m = np.array([100.0, 100.0, 100.0, 1e5])
    np.testing.assert_allclose(screen.adev(n, m), np.log(n / m), atol=6e-3)
    assert screen.adev(100.0, 100.0) == 0.0


# ------------------------------------------------------------------------------------------------
# robust/fix: QC flags multiple_dosage_changes (adversarial F5) and small_event_without_baseline
# (adversarial F1)
# ------------------------------------------------------------------------------------------------

def test_multiple_dosage_changes_flag(env, S):
    """A trisomy plus a whole arm at x0.5 elsewhere: each is explained by a different single
    condition, no karyotype of the set has both, so at least one is an artefact; neither can be
    excluded (non-identifiable) but the sample is flagged.  A plain trisomy is not."""
    bundle = env[2]
    sc = simulate(S, bundle, "Down_m", 3e5, seed=32)
    res, _ = run(S, bundle, sc)
    assert not any(x.startswith("multiple_dosage_changes") for x in output.screen_flags(res.screen))
    f = np.ones(S.D.shape[1])
    f[bins_of(S, "3", *S_arm("3", "p"))] = 0.5
    sc = simulate(S, bundle, "Down_m", 3e5, seed=32, factor=f)
    res, _ = run(S, bundle, sc)
    fl = [x for x in output.screen_flags(res.screen) if x.startswith("multiple_dosage_changes:")]
    assert len(fl) == 1 and "21:" in fl[0] and "3:" in fl[0]
    assert not res.screen.region_excluded.any()


def test_small_event_without_baseline_flag(env, S, tmp_path):
    """Without a baseline, a call confined to < 1 % of the autosomal mass gets
    small_event_without_baseline (hs37d5 1q21.1 reads x1.17-1.85 in 16 of 17 real libraries
    without a baseline); a trisomy does not, nor does anything when a baseline is used."""
    bundle = env[2]
    names = [c.name for c in S.conds]
    k = names.index("1q21_1_duplication_m")
    ku = names.index("unaffectedmale")
    ch = np.abs(S.D[k] - S.D[ku]) > 0
    mass = bundle._M.sum(axis=0)
    assert 0 < mass[ch].sum() < output.SMALL_EVENT_FRAC * mass.sum()
    sc_dup = simulate(S, bundle, "1q21_1_duplication_m", 1e6, seed=33)
    sc_down = simulate(S, bundle, "Down_m", 3e5, seed=34)
    _, out = _write(env, S, [sc_dup, sc_down], tmp_path, "sm")
    s0, s1 = out[".summary.tsv"]
    assert s0["call"] == "1q21_1_duplication_m" and s0["baseline"] == "-"
    assert "small_event_without_baseline" in s0["qc_flags"].split(",")
    assert s1["call"] == "Down_m" and "small_event_without_baseline" not in s1["qc_flags"]
    res = marthe.infer_counts(sc_dup, S, bundle, None)[0]
    auto = screen.autosomal_mask(S.bins["chrom"])
    assert output.small_event_without_baseline(res, S.conds, S.D, mass, auto, None)
    assert not output.small_event_without_baseline(res, S.conds, S.D, mass, auto, "b.npz")


# ------------------------------------------------------------------------------------------------
# robust/fix: chi2 QC under the region-dispersion model (stats-review MINOR 4)
# ------------------------------------------------------------------------------------------------

def test_chi2_accounts_for_region_dispersion():
    """Counts with region effects at sigma_c = 0.03 and Poisson bin noise: the plain bin-level
    Pearson chi2 flags them (it has no region term), the region-aware chi2 with the fitted
    sigma_c does not, and it still flags a gross single-bin outlier."""
    rng = np.random.RandomState(3)
    R, per = 60, 10
    labels = np.repeat(np.arange(R), per)
    B = labels.size
    p = rng.uniform(0.5, 1.5, B)
    p /= p.sum()
    N = 2e6
    G = model.make_grids(None)
    rd = model._RegionDispersion(labels, np.zeros(B), G)
    pvals_plain, pvals = [], []
    for rep in range(20):
        u = np.exp(rng.normal(0, 0.03, R))[labels]
        lam = N * p * u
        n = rng.poisson(lam * N / lam.sum()).astype(float)
        rd.n_r = rd.Rm @ n
        pvals_plain.append(model._pearson(n, p, n.sum(), np.inf)["pvalue"])
        c = model._pearson_regions(n, p, n.sum(), np.inf, rd, 0.03)
        assert c["df"] == B - 1
        pvals.append(c["pvalue"])
    assert max(pvals_plain) < 1e-3
    assert min(pvals) > 1e-3 and 0.1 < np.median(pvals) < 0.9
    n[5] *= 1.5
    rd.n_r = rd.Rm @ n
    assert model._pearson_regions(n, p, n.sum(), np.inf, rd, 0.03)["flag"]
