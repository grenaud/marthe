"""Exclusion of the bins inside centromere (acen) bands (default of ``call`` and ``baseline``;
``--keep-centromeres`` restores the old bin set): bins removed from the model and the outputs,
the flag restores them bit for bit, counts caches stay full-bundle and still load, and a
baseline learned on another bin set is refused."""

import glob
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import marthe  # noqa: E402
from marthelib import baseline, fragments, genome  # noqa: E402
from test_cli import _args, _read_tsv, env  # noqa: E402,F401  (env: module fixture)


class CenBuild(object):
    """The synthetic stub build with centromere spans ``spans`` {chrom: (start, end)}."""

    def __init__(self, base, spans):
        self.__dict__.update(base.__dict__)
        self._spans = dict(spans)

    def centromere(self, canon):
        if canon not in self._spans:
            raise genome.GenomeError("no acen band for chromosome %s" % canon)
        return self._spans[canon]


def _cen_env(env):
    """(CenBuild, excluded bundle bin indices): the middle bin of chromosome 1 and the first
    bin of chromosome 2 (the spans are exactly their coordinates)."""
    b = env["bundle"].bins
    i1 = np.flatnonzero(b["chrom"] == "1")
    i2 = np.flatnonzero(b["chrom"] == "2")
    assert i1.size >= 3 and i2.size >= 2
    a, c = i1[1], i2[0]
    spans = {"1": (int(b["start"][a]), int(b["end"][a])),
             "2": (int(b["start"][c]), int(b["end"][c]))}
    return CenBuild(env["build"], spans), np.array([a, c])


def _run(env, build, prefix, extra, bams=None):
    a = _args(env, prefix, ["--no-arms", "--bins"] + list(extra))
    if bams is not None:
        a.bams = list(bams)
    ok = list(range(len(a.bams)))
    assert marthe.run_call(a, env["bundle"], build, env["fa"], env["conds"], ok, {}) == 0
    return a


def _files(prefix):
    return {ext: open(prefix + ext).read() for ext in (".summary.tsv", ".marthe.tsv", ".bins.tsv")}


def test_centromere_bins_real_build():
    b = genome.load_build("GRCh38")
    cs, ce = b.centromere("20")
    chrom = ["20", "20", "20", "20", "21"]
    start = [cs, cs - 1000, ce, cs + 10, 0]
    end = [ce, cs + 1000, ce + 5000, ce - 10, 100]
    got = genome.centromere_bins(b, chrom, start, end)
    assert got.tolist() == [True, False, False, True, False]
    assert not genome.centromere_bins(object(), ["1"], [0], [10]).any()     # stub: none


def test_model_inputs_keep_subsets_counts_and_strata(env):
    sc = fragments.count(env["bams"][0], env["fa"], env["bundle"], dict(dedup=False))
    B = env["bundle"].n_bins
    keep = np.arange(B)[np.arange(B) % 3 != 0]
    full = fragments.model_inputs(sc, env["bundle"], env["fa"])
    sub = fragments.model_inputs(sc, env["bundle"], env["fa"], keep=keep)
    assert sub["M"].shape[1] == keep.size and sub["n_b"].shape == (keep.size,)
    assert full["excluded_fragments"] == 0
    assert sub["excluded_fragments"] == int(sc.n_sb[:, np.arange(B) % 3 == 0].sum()) > 0
    np.testing.assert_array_equal(sub["Ns"], sub["n_sb"].sum(axis=1))
    assert sub["Ns"].sum() + sub["excluded_fragments"] + sub["dropped_fragments"] == sc.N
    rows = np.isin(sc.strata, sub["strata"])
    np.testing.assert_array_equal(sub["n_b"], sc.n_sb[rows][:, keep].sum(axis=0))
    assert sub["M"].shape == (rows.sum(), keep.size)


def test_call_leaves_out_acen_bins_and_flag_restores_them(env, tmp_path):
    cb, excl = _cen_env(env)
    B = env["bundle"].n_bins
    p_old, p_def, p_keep = (str(tmp_path / x) for x in ("old", "def", "keep"))
    _run(env, env["build"], p_old, [])                     # stub build: no acen, old bin set
    _run(env, cb, p_def, [])
    _run(env, cb, p_keep, ["--keep-centromeres"])
    assert _files(p_keep) == _files(p_old)                 # the flag restores the old behaviour
    bins = _read_tsv(p_def + ".bins.tsv")
    n_s = len({r["sample"] for r in bins})
    assert len(bins) == n_s * (B - excl.size)
    b = env["bundle"].bins
    gone = {(str(b["chrom"][i]), int(b["start"][i])) for i in excl}
    assert not gone & {(r["chrom"], int(r["start"])) for r in bins}
    # the fragments of the excluded bins are not in the model's N
    old = {r["sample"]: r for r in _read_tsv(p_old + ".summary.tsv")}
    new = {r["sample"]: r for r in _read_tsv(p_def + ".summary.tsv")}
    old_bins = _read_tsv(p_old + ".bins.tsv")
    for s in old:
        lost = sum(int(r["observed"]) for r in old_bins
                   if r["sample"] == s and (r["chrom"], int(r["start"])) in gone)
        assert lost > 0 and int(new[s]["N"]) == int(old[s]["N"]) - lost
        assert new[s]["call"] == old[s]["call"]


def test_counts_cache_full_bundle_and_reusable(env, tmp_path):
    """Saved counts are over all bundle bins whatever the bin set, so a cache made before the
    exclusion (or with --keep-centromeres) still loads and gives the BAM call bit for bit."""
    cb, excl = _cen_env(env)
    cdir = str(tmp_path / "counts")
    p_bam, p_cnt, p_keep = (str(tmp_path / x) for x in ("bam", "cnt", "keep"))
    _run(env, cb, p_bam, ["--save-counts", cdir])
    files = sorted(glob.glob(os.path.join(cdir, "*" + fragments.COUNTS_SUFFIX)))
    assert len(files) == 2
    for f in files:
        sc, meta = fragments.load_counts(f, env["bundle"])
        assert meta["n_bins"] == env["bundle"].n_bins == sc.n_sb.shape[1]
    files = files[::-1]                                  # input order of the BAM run
    _run(env, cb, p_cnt, ["--from-counts"] + files, bams=files)
    assert _files(p_cnt) == _files(p_bam)
    _run(env, cb, p_keep, ["--keep-centromeres", "--from-counts"] + files, bams=files)
    assert len(_read_tsv(p_keep + ".bins.tsv")) == 2 * env["bundle"].n_bins


def _learned(labels, nb):
    return dict(log_b=np.zeros(nb), omega2=np.zeros(labels.size), region_labels=labels,
                raw_mean=np.zeros(nb), se2=np.zeros(nb), tau2=np.zeros(nb),
                n_libs=np.full(nb, 5), lib_kappa=np.zeros(1), lib_sigma2=np.zeros(1),
                prior_weights=np.ones(1), prior_var=0.0, lib_names=["a"], lib_sexes=["F"])


def test_baseline_bin_set_mismatch_refused(env, tmp_path):
    cb, excl = _cen_env(env)
    bun = env["bundle"]
    seg = np.asarray(bun.bins["segment"])
    keep = np.setdiff1d(np.arange(bun.n_bins), excl)
    full = baseline.save(str(tmp_path / "full.baseline.npz"),
                         _learned(np.unique(seg), bun.n_bins), bun)
    sub = baseline.save(str(tmp_path / "sub.baseline.npz"),
                        _learned(np.unique(seg[keep]), keep.size), bun, keep=keep)
    assert baseline.load(sub, bun, keep)["meta"]["centromeres"] == "excluded"
    assert baseline.load(full, bun)["meta"]["centromeres"] == "kept"
    with pytest.raises(ValueError, match="bins"):
        baseline.save(str(tmp_path / "bad.npz"), _learned(np.unique(seg), bun.n_bins), bun,
                      keep=keep)

    def setup(extra):
        return marthe.setup_model(bun, cb, env["conds"],
                                  _args(env, str(tmp_path / "x"), ["--no-arms"] + extra))
    S = setup(["--baseline", sub])
    assert S.log_b.shape == (keep.size,) and S.D.shape[1] == keep.size
    np.testing.assert_array_equal(S.keep, keep)
    np.testing.assert_array_equal(S.bins["segment"], seg[keep])
    S = setup(["--keep-centromeres", "--baseline", full])
    assert S.keep is None and S.log_b.shape == (bun.n_bins,)
    with pytest.raises(marthe.UserError, match="with the bins inside the centromere"):
        setup(["--baseline", full])
    with pytest.raises(marthe.UserError, match="without the bins inside the centromere"):
        setup(["--keep-centromeres", "--baseline", sub])
    # a file written before model_bins existed covers all bins
    with np.load(full) as z:
        old = {k: z[k] for k in z.files if k != "model_bins"}
    p_old = str(tmp_path / "old.baseline.npz")
    np.savez_compressed(p_old, **old)
    assert baseline.load(p_old, bun)["log_b"].shape == (bun.n_bins,)
    with pytest.raises(baseline.BaselineError, match="centromere"):
        baseline.load(p_old, bun, keep)


def test_baseline_subcommand_uses_the_call_bin_set(env, tmp_path, monkeypatch):
    cb, excl = _cen_env(env)
    cdir = str(tmp_path / "c")
    _run(env, env["build"], str(tmp_path / "a"), ["--save-counts", cdir])
    files = sorted(glob.glob(os.path.join(cdir, "*.npz")))
    monkeypatch.setattr(marthe.genome, "load_build", lambda name: cb)
    monkeypatch.setattr(marthe, "load_conditions", lambda path, build: env["conds"])
    bun = os.path.join(env["dir"], "bun")
    B = env["bundle"].n_bins
    for extra, nb in (([], B - excl.size), (["--keep-centromeres"], B)):
        out = str(tmp_path / ("bl%d.baseline.npz" % nb))
        assert marthe.main(["baseline", "--bundle", bun, "--ref", env["fa"], "-o", out, "-q",
                            "--sex", "tri2_f=F"] + extra + files) == 0
        with np.load(out) as z:
            assert z["log_b"].shape == (nb,) and z["model_bins"].shape == (nb,)
        p = str(tmp_path / ("call%d" % nb))
        _run(env, cb, p, ["--baseline", out] + extra)
        assert len(_read_tsv(p + ".bins.tsv")) == 2 * nb
        other = [] if extra else ["--keep-centromeres"]
        a = _args(env, str(tmp_path / "y"), ["--no-arms", "--baseline", out] + other)
        with pytest.raises(marthe.UserError, match="centromere"):
            marthe.setup_model(env["bundle"], cb, env["conds"], a)
