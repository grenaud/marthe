"""Baseline correction (marthelib.baseline, ``marthe.py baseline``) and the counts cache
(``call --save-counts`` / ``--from-counts``)."""

import glob
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import marthe  # noqa: E402
from marthelib import baseline, fragments  # noqa: E402
from test_cli import _args, _read_tsv, env  # noqa: E402,F401  (env: module fixture)


# ------------------------------------------------------------------------------------------
# learner on synthetic per-bin counts
# ------------------------------------------------------------------------------------------

B_AUTO, B_X, B_Y = 60, 10, 5


def _bins():
    chrom = np.array(["1"] * 30 + ["2"] * 30 + ["X"] * B_X + ["Y"] * B_Y)
    seg = np.repeat(np.arange((B_AUTO + B_X + B_Y) // 5), 5)
    return {"chrom": chrom, "segment": seg}


def _libs(rng, b_true, n_libs=12, N=2e6, region_sd=None, few=None):
    """Libraries with expected counts E (sex-appropriate) and observed n ~ Poisson(E b).
    ``region_sd``: {segment: sd} of an extra per-library log-normal effect of a whole
    segment; ``few``: (bin, k) -> the bin is only observed (E > 0) in the first k libraries."""
    bins = _bins()
    chrom, seg = bins["chrom"], bins["segment"]
    B = chrom.size
    share = rng.uniform(0.5, 1.5, B)
    libs = []
    for i in range(n_libs):
        sex = "M" if i % 2 else "F"
        d = np.ones(B)
        d[chrom == "X"] = 0.5 if sex == "M" else 1.0
        d[chrom == "Y"] = 0.5 if sex == "M" else 1e-4
        E = share * d
        E = E / E.sum() * N
        eff = np.exp(rng.normal(0, 0.01, B))                    # library noise
        for s, sd in (region_sd or {}).items():
            eff[seg == s] *= np.exp(rng.normal(0, sd))
        lam = E * b_true * eff
        n = rng.poisson(lam / lam.sum() * N).astype(float)
        if sex == "F":
            n[chrom == "Y"] = rng.poisson(50, (chrom == "Y").sum())   # junk: must be ignored
        if few is not None and i >= few[1]:
            E = E.copy()
            E[few[0]] = 0.0
        libs.append(dict(name="lib%d" % i, sex=sex, n_b=n, E_b=E))
    return libs, bins


def test_baseline_recovers_injected_offsets():
    rng = np.random.RandomState(1)
    B = B_AUTO + B_X + B_Y
    b_true = np.ones(B)
    b_true[3], b_true[12], b_true[B_AUTO + 2], b_true[B_AUTO + B_X + 1] = 1.3, 0.8, 1.15, 1.2
    libs, bins = _libs(rng, b_true)
    L = baseline.learn(libs, bins, bins["segment"])
    lb = L["log_b"]
    assert abs(lb[3] - np.log(1.3)) < 0.03 and abs(lb[12] - np.log(0.8)) < 0.03
    assert abs(lb[B_AUTO + 2] - np.log(1.15)) < 0.03          # X: learned from both sexes
    assert abs(lb[B_AUTO + B_X + 1] - np.log(1.2)) < 0.05     # Y: male libraries only
    assert L["n_libs"][B_AUTO + B_X + 1] == 6 and L["n_libs"][0] == 12
    other = np.ones(B, bool)
    other[[3, 12, B_AUTO + 2, B_AUTO + B_X + 1]] = False
    assert np.max(np.abs(lb[other])) < 0.02


def test_baseline_shrinks_poorly_informed_bins():
    """The same raw offset is kept where many libraries see it and shrunk where only two
    shallow ones do; below min_libs the bin keeps b = 1."""
    rng = np.random.RandomState(2)
    b_true = np.ones(B_AUTO + B_X + B_Y)
    b_true[5] = b_true[20] = 1.08
    libs, bins = _libs(rng, b_true, N=2e5, few=(20, 2))
    L = baseline.learn(libs, bins, bins["segment"])
    assert L["n_libs"][20] == 2 and L["se2"][20] > 3 * L["se2"][5]
    shrink5 = L["log_b"][5] / L["raw_mean"][5]
    shrink20 = L["log_b"][20] / L["raw_mean"][20]
    assert shrink20 < shrink5 and shrink5 > 0.5
    L3 = baseline.learn(libs, bins, bins["segment"], min_libs=3)
    assert L3["log_b"][20] == 0.0


def test_baseline_region_variance():
    """omega_r: a segment whose total varies between libraries by ~20 % gets omega ~ 0.2;
    segments without such variation get ~0 (the libraries' own noise is not omega)."""
    rng = np.random.RandomState(3)
    libs, bins = _libs(rng, np.ones(B_AUTO + B_X + B_Y), n_libs=16, region_sd={2: 0.2})
    L = baseline.learn(libs, bins, bins["segment"])
    om = np.sqrt(L["omega2"])
    labels = list(L["region_labels"])
    assert 0.1 < om[labels.index(2)] < 0.35
    rest = [i for i, s in enumerate(labels) if s != 2]
    assert np.median(om[rest]) < 0.02 and np.max(om[rest]) < 0.06


def _libs_dm(rng, f, n_libs=16, N=1e6):
    """Libraries with segments of very different size and Dirichlet-multinomial-like
    counting noise (gamma-Poisson, variance f E) of known inflation f."""
    bins = _bins()
    chrom, seg = bins["chrom"], bins["segment"]
    B = chrom.size
    scale = 10 ** rng.uniform(-2, 0.5, seg.max() + 1)
    share = scale[seg] * rng.uniform(0.8, 1.2, B)
    libs = []
    for i in range(n_libs):
        sex = "M" if i % 2 else "F"
        d = np.ones(B)
        d[chrom == "X"] = 0.5 if sex == "M" else 1.0
        d[chrom == "Y"] = 0.5 if sex == "M" else 1e-4
        E = share * d
        E = E / E.sum() * N
        n = rng.poisson(E * rng.gamma(E / (f - 1), (f - 1) / E)).astype(float)
        if sex == "F":
            n[chrom == "Y"] = rng.poisson(50, (chrom == "Y").sum())
        libs.append(dict(name="lib%d" % i, sex=sex, n_b=n, E_b=E, f=f))
    return libs, bins


@pytest.mark.parametrize("seed", [1, 2])
def test_region_variance_uses_dm_inflation(seed):
    """Review 1 finding 2 (regression): the counting variance of a region total is
    f / E, not 1 / E.  With f given, overdispersed but otherwise clean libraries give
    omega ~ 0; with f ignored (= 1) the small segments get spurious omega."""
    libs, bins = _libs_dm(np.random.RandomState(seed), 20.0)
    L = baseline.learn(libs, bins, bins["segment"])
    np.testing.assert_allclose(L["lib_f"], 20.0)
    for lib in libs:
        lib["f"] = 1.0
    L1 = baseline.learn(libs, bins, bins["segment"])
    om, om1 = np.sqrt(L["omega2"]), np.sqrt(L1["omega2"])
    assert np.median(om) < 0.006 and np.median(om1) > 0.012
    assert om.max() < om1.max()


def test_learn_rejects_bad_inflation():
    libs, bins = _libs(np.random.RandomState(0), np.ones(B_AUTO + B_X + B_Y), n_libs=2)
    libs[0]["f"] = 0.5
    with pytest.raises(ValueError):
        baseline.learn(libs, bins, bins["segment"])


def test_random_effects_mean_is_robust():
    y = np.array([0.30, 0.31, 0.29, 0.30, 0.32, 0.28, 3.0])
    m, se2, t2 = baseline.random_effects_mean(y, np.full(7, 1e-4))
    assert abs(m - 0.30) < 0.03


class _FakeBundle:
    def __init__(self, fp, segments):
        self.fingerprint, self.build = fp, "TEST"
        self.bins = {"segment": np.asarray(segments)}
        self.n_bins = len(segments)
        self.path = "fake.npz"


def test_baseline_file_roundtrip_and_fingerprint_check(tmp_path):
    rng = np.random.RandomState(4)
    libs, bins = _libs(rng, np.ones(B_AUTO + B_X + B_Y), n_libs=4)
    L = baseline.learn(libs, bins, bins["segment"])
    good = _FakeBundle("abc123", bins["segment"])
    p = str(tmp_path / "x.baseline.npz")
    baseline.save(p, L, good)
    got = baseline.load(p, good)
    np.testing.assert_array_equal(got["log_b"], L["log_b"])
    np.testing.assert_array_equal(got["omega2"], L["omega2"])
    assert got["meta"]["libraries"] == ["lib0", "lib1", "lib2", "lib3"]
    with pytest.raises(baseline.BaselineError, match="another bundle"):
        baseline.load(p, _FakeBundle("zzz999", bins["segment"]))
    other_segments = bins["segment"].copy()
    other_segments[-1] = 99
    with pytest.raises(baseline.BaselineError, match="segments"):
        baseline.load(p, _FakeBundle("abc123", other_segments))
    assert baseline.default_path("/a/b/bun.npz") == "/a/b/bun.baseline.npz"
    assert baseline.default_path("/a/b/bun") == "/a/b/bun.baseline.npz"


# ------------------------------------------------------------------------------------------
# counts cache and baseline through the CLI code path (synthetic genome of test_cli)
# ------------------------------------------------------------------------------------------

def _files(prefix):
    return {ext: open(prefix + ext).read() for ext in (".summary.tsv", ".marthe.tsv", ".bins.tsv")}


def test_counts_cache_roundtrip_is_bit_identical(env, tmp_path):
    cdir = str(tmp_path / "counts")
    p1, p2 = str(tmp_path / "bam"), str(tmp_path / "cnt")
    a1 = _args(env, p1, ["--bins", "--save-counts", cdir])
    assert marthe.run_call(a1, env["bundle"], env["build"], env["fa"], env["conds"], [0, 1], {}) == 0
    files = sorted(glob.glob(os.path.join(cdir, "*" + fragments.COUNTS_SUFFIX)))
    assert [os.path.basename(f) for f in files] == ["male.counts.npz", "tri2_f.counts.npz"]
    sc, meta = fragments.load_counts(files[0], env["bundle"])
    assert meta["sample"] == "male" and meta["bam"] == os.path.abspath(env["bams"][1])
    assert sc.trunc_R == 50 and sc.stats["dedup_applied"] is False
    a2 = _args(env, p2, ["--bins", "--from-counts"] + files[::-1])
    a2.bams = files[::-1]
    assert marthe.run_call(a2, env["bundle"], env["build"], env["fa"], env["conds"], [0, 1], {}) == 0
    assert _files(p1) == _files(p2)


def test_counts_from_another_bundle_refused(env, tmp_path):
    cdir = str(tmp_path / "c")
    a1 = _args(env, str(tmp_path / "a"), ["--no-arms", "--save-counts", cdir])
    a1.bams = env["bams"][:1]
    marthe.run_call(a1, env["bundle"], env["build"], env["fa"], env["conds"], [0], {})
    f = glob.glob(os.path.join(cdir, "*.npz"))[0]
    with pytest.raises(ValueError, match="another bundle"):
        fragments.load_counts(f, _FakeBundle("nope", env["bundle"].bins["segment"]))


def _write_baseline(env, path, log_b, fp=None):
    seg = env["bundle"].bins["segment"]
    labels = np.unique(seg)
    L = dict(log_b=log_b, omega2=np.zeros(labels.size), region_labels=labels,
             raw_mean=log_b, se2=np.zeros_like(log_b), tau2=np.zeros_like(log_b),
             n_libs=np.full(log_b.size, 5), lib_kappa=np.zeros(1), lib_sigma2=np.zeros(1),
             prior_weights=np.ones(1), prior_var=0.0, lib_names=["a"], lib_sexes=["F"])
    b = env["bundle"] if fp is None else _FakeBundle(fp, seg)
    return baseline.save(path, L, b)


def test_baseline_applied_by_call(env, tmp_path):
    """--baseline scales the expected share of its bins; the sidecar <bundle>.baseline.npz is
    used automatically, --no-baseline switches it off; a baseline of another bundle is a
    user error."""
    B = env["bundle"].n_bins
    log_b = np.zeros(B)
    log_b[0] = np.log(2.0)
    path = _write_baseline(env, str(tmp_path / "b.baseline.npz"), log_b)
    p0, p1 = str(tmp_path / "plain"), str(tmp_path / "corr")
    for p, extra in ((p0, ["--no-baseline"]), (p1, ["--baseline", path])):
        a = _args(env, p, ["--no-arms", "--bins"] + extra)
        a.bams = env["bams"][:1]
        marthe.run_call(a, env["bundle"], env["build"], env["fa"], env["conds"], [0], {})
    e0 = [float(r["expected_unaffected"]) for r in _read_tsv(p0 + ".bins.tsv")]
    e1 = [float(r["expected_unaffected"]) for r in _read_tsv(p1 + ".bins.tsv")]
    assert 1.8 < (e1[0] / e1[1]) / (e0[0] / e0[1]) < 2.2
    assert _read_tsv(p1 + ".summary.tsv")[0]["baseline"] == "b.baseline.npz"
    assert _read_tsv(p0 + ".summary.tsv")[0]["baseline"] == "-"
    side = baseline.default_path(env["bundle"].path)
    try:
        _write_baseline(env, side, log_b)
        S = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                               _args(env, str(tmp_path / "x"), ["--no-arms"]))
        assert S.baseline_path == side and S.log_b[0] == log_b[0]
        S = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                               _args(env, str(tmp_path / "x"), ["--no-arms", "--no-baseline"]))
        assert S.log_b is None
    finally:
        os.remove(side)
    bad = _write_baseline(env, str(tmp_path / "bad.baseline.npz"), log_b, fp="other")
    with pytest.raises(marthe.UserError, match="another bundle"):
        marthe.setup_model(env["bundle"], env["build"], env["conds"],
                           _args(env, str(tmp_path / "x"), ["--no-arms", "--baseline", bad]))


def test_baseline_subcommand(env, tmp_path, monkeypatch, capsys):
    """marthe.py baseline from saved counts: sexes from --sex or from the libraries' own
    euploid calls; non-euploid calls are skipped with a warning."""
    cdir = str(tmp_path / "c")
    a = _args(env, str(tmp_path / "a"), ["--no-arms", "--save-counts", cdir])
    marthe.run_call(a, env["bundle"], env["build"], env["fa"], env["conds"], [0, 1], {})
    files = sorted(glob.glob(os.path.join(cdir, "*.npz")))
    monkeypatch.setattr(marthe.genome, "load_build", lambda name: env["build"])
    monkeypatch.setattr(marthe, "load_conditions", lambda path, build: env["conds"])
    out = str(tmp_path / "learned.baseline.npz")
    bun = os.path.join(env["dir"], "bun")
    code = marthe.main(["baseline", "--bundle", bun, "--ref", env["fa"], "-o", out, "-q",
                        "--min-libs", "1"] + files)
    assert code == 0                         # male (own call) used, tri2_f skipped
    err = capsys.readouterr().err
    assert "tri2_f: called Tri2_f, not euploid; skipped" in err
    bl = baseline.load(out, env["bundle"])
    assert bl["meta"]["libraries"] == ["male"] and bl["meta"]["sexes"] == ["M"]
    code = marthe.main(["baseline", "--bundle", bun, "--ref", env["fa"], "-o", out, "-q",
                        "--sex", "tri2_f=F"] + files)
    assert code == 0
    bl = baseline.load(out, env["bundle"])
    assert sorted(bl["meta"]["libraries"]) == ["male", "tri2_f"]
    assert np.all(np.isfinite(bl["log_b"])) and np.all(bl["omega2"] >= 0)
    assert marthe.main(["baseline", "--bundle", bun, "--ref", env["fa"], "-o", out, "-q",
                        "--sex", "x=Q"] + files) == 2
