"""Output-only flag unexplained_cnv and summary column unexplained_cnv_mb (screen.excluded_segments,
screen.unexplained_cnv, output.unexplained_cnv, call --cnv-flag-mb).

A large copy-number change that no karyotype of the set fits (an interstitial 5p deletion when the
catalogue's cri du chat karyotypes are terminal: NA16595, 46,XX,del(5)(p15.2p14.2), called
unaffectedfemale with posterior ~1) is removed by the aberrant-bin/region screen like an artefact.
The stretches of contiguous excluded bins are reported when they hold >= --cnv-flag-mb Mb of
mappable sequence at a coverage ratio <= 0.75 or >= 1.25.  Checked: the stretch logic on a
hand-made screen result (adjacency, sides, chromosomes, bridging, ratios, mappable span), the
CLI code path on synthetic samples (interstitial loss / gain / sub-arm segment -> flag; euploid,
trisomy with a single-bin artefact -> no flag; threshold and 0 = off; no_fragments -> NA), and
that every pre-existing output is unchanged against the unmodified code."""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)

import marthe  # noqa: E402
import test_screen as T  # noqa: E402
from marthelib import output, screen  # noqa: E402

ORIG_CODE = os.environ.get("MARTHE_ORIG_CODE") or os.path.join(
    os.environ.get("MARTHE_PROJECT") or os.path.dirname(CODE), "code")


# ------------------------------------------------------------------------------------------------
# stretches on a hand-made screen result
# ------------------------------------------------------------------------------------------------

def _toy():
    """12 model bins: chr1 0-5 (3 Mb each, 2.5 Mb mappable), chr2 6-9, chrX 10-11; regions:
    one per chromosome plus region 9 = chr1 bins 4-5."""
    chrom = np.array(["1"] * 6 + ["2"] * 4 + ["X"] * 2)
    start = np.array([0, 3, 6, 9, 20, 23, 0, 3, 6, 9, 0, 3]) * 1000000
    end = start + 3000000
    mapp = np.full(12, 2500000)
    labels = np.array([1, 1, 1, 1, 9, 9, 2, 2, 2, 2, 3, 3])
    labs = np.unique(labels)
    scr = screen.ScreenResult(
        keep_bins=np.ones(12, bool), bin_excluded=np.zeros(12, bool), region_labels=labs,
        region_excluded=np.zeros(labs.size, bool), region_ratio=np.full(labs.size, np.nan),
        bin_ratio=np.full(12, np.nan), region_mu=np.ones(labs.size), bin_mu=np.full(12, 100.0),
        auto_bins=chrom != "X")
    return scr, labels, chrom, start, end, mapp


def _excl(scr, labels, bins=(), regions=()):
    for b, r in bins:
        scr.bin_excluded[b] = True
        scr.bin_ratio[b] = r
    for lab, r in regions:
        i = int(np.searchsorted(scr.region_labels, lab))
        scr.region_excluded[i] = True
        scr.region_ratio[i] = r
    scr.keep_bins = ~scr.bin_excluded & ~np.isin(labels, scr.region_labels[scr.region_excluded])


def test_excluded_segments_logic():
    scr, labels, chrom, start, end, mapp = _toy()
    assert screen.excluded_segments(scr, labels, chrom, start, end, mapp) == []
    assert screen.excluded_segments(None, labels, chrom, start, end) == []
    # bins 2, 3 (stage A, x0.5 / x0.6) next to region 9 (bins 4, 5, x0.4): one stretch across
    # the 11 Mb gap between bins 3 and 4 (no model bin there), weighted ratio, mappable span
    scr.bin_mu[2] = 300.0
    _excl(scr, labels, bins=[(2, 0.5), (3, 0.6)], regions=[(9, 0.4)])
    s = screen.excluded_segments(scr, labels, chrom, start, end, mapp)
    assert len(s) == 1
    s = s[0]
    assert (s["chrom"], s["start"], s["end"], s["n_bins"]) == ("1", 6000000, 26000000, 4)
    assert s["span"] == 4 * 2500000 and s["length"] == 4 * 3000000
    assert s["ratio"] == pytest.approx((300 * 0.5 + 100 * 0.6 + 200 * 0.4) / 600)
    assert s["mu"] == 600.0
    # without mappable: the bins' length
    assert screen.excluded_segments(scr, labels, chrom, start, end)[0]["span"] == 12000000
    # a gain next to the loss: two stretches; chromosome boundary breaks; largest first
    scr, labels, chrom, start, end, mapp = _toy()
    _excl(scr, labels, bins=[(1, 0.5), (2, 0.5), (3, 1.6), (5, 0.5), (6, 0.5), (7, 0.5)])
    s = screen.excluded_segments(scr, labels, chrom, start, end, mapp)
    got = [(g["chrom"], g["start"], g["n_bins"], g["ratio"]) for g in s]
    assert got == [("1", 3000000, 2, 0.5), ("2", 0, 2, 0.5), ("1", 9000000, 1, 1.6),
                   ("1", 23000000, 1, 0.5)]
    # a non-excluded bin with no expected fragments is bridged (not counted); one with
    # expected fragments breaks the stretch; X is never part of a stretch
    scr, labels, chrom, start, end, mapp = _toy()
    scr.bin_mu[7] = 0.0
    _excl(scr, labels, bins=[(6, 0.5), (8, 0.5), (10, 0.5), (11, 0.5)])
    s = screen.excluded_segments(scr, labels, chrom, start, end, mapp)
    assert [(g["start"], g["end"], g["n_bins"]) for g in s] == [(0, 9000000, 2)]
    scr.bin_mu[7] = 1.0
    s = screen.excluded_segments(scr, labels, chrom, start, end, mapp)
    assert sorted((g["start"], g["n_bins"]) for g in s) == [(0, 1), (6000000, 1)]
    # a stage-A bin inside an excluded region keeps its own ratio (screen_status: 'bin');
    # a region without a finite ratio belongs to no stretch
    scr, labels, chrom, start, end, mapp = _toy()
    _excl(scr, labels, bins=[(4, 0.3)], regions=[(9, 0.5), (2, np.nan)])
    s = screen.excluded_segments(scr, labels, chrom, start, end, mapp)
    assert len(s) == 1 and s[0]["n_bins"] == 2
    assert s[0]["ratio"] == pytest.approx(0.4)


def test_unexplained_cnv_thresholds():
    def seg(span_mb, ratio):
        return dict(chrom="1", start=0, end=int(span_mb * 1e6), span=int(span_mb * 1e6),
                    length=int(span_mb * 1.2e6), ratio=ratio, mu=1.0, n_bins=3)
    segs = [seg(20, 0.5), seg(12, 1.5), seg(9, 0.76), seg(9, 1.24), seg(8, 0.75), seg(8, 1.25),
            seg(7.99, 0.4), seg(30, 0.9), seg(30, 1.15)]
    hit = screen.unexplained_cnv(segs)
    assert [(s["span"], s["ratio"]) for s in hit] == [(20e6, 0.5), (12e6, 1.5), (8e6, 0.75),
                                                      (8e6, 1.25)]
    assert screen.unexplained_cnv(segs, 0) == [] and screen.unexplained_cnv(segs, -1) == []
    assert len(screen.unexplained_cnv(segs, 12)) == 2
    assert len(screen.unexplained_cnv(segs, 7)) == 5
    assert len(screen.unexplained_cnv(segs, 8, loss=0.8, gain=1.2)) == 6
    fl = output.unexplained_cnv_flags(hit)
    assert len(fl) == output.CNV_FLAG_MAX == 3
    assert fl[0] == "unexplained_cnv:1:0-20000000(0.5)"
    assert screen.CNV_FLAG_MB == 8.0
    assert (screen.CNV_FLAG_LOSS, screen.CNV_FLAG_GAIN) == (0.75, 1.25)


def test_summary_column_last():
    assert output.SUMMARY_COLUMNS[-1] == "unexplained_cnv_mb"
    assert "unexplained_cnv_mb" not in output.SUMMARY_COLUMNS[:-1]


# ------------------------------------------------------------------------------------------------
# CLI code path (synthetic genome of test_screen)
# ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def env():
    return T.make_genome()


@pytest.fixture(scope="module")
def S(env):
    return T.make_setup(env)


def _summary(env, S, scs, tmp_path, prefix, extra=()):
    S1 = T.make_setup(env, list(extra)) if extra else S
    return T._write(env, S1, scs, tmp_path, prefix, extra)


def test_interstitial_loss_gain_and_euploid(env, S, tmp_path, capsys):
    bundle = env[2]
    g = T.big_segments(S, min_bins=8)[0]
    idx = T.seg_bins(S, g)
    f = np.ones(S.D.shape[1])
    f[idx[3:5]] = 0.5                                  # two bins inside a segment: stage A
    sc_del = T.simulate(S, bundle, "unaffectedfemale", 3e5, seed=201, factor=f)
    g2 = T.big_segments(S, min_bins=8)[1]
    i2 = T.seg_bins(S, g2)
    f = np.ones(S.D.shape[1])
    f[i2[2:4]] = 1.5
    sc_dup = T.simulate(S, bundle, "unaffectedmale", 3e5, seed=202, factor=f)
    sc_eu = T.simulate(S, bundle, "unaffectedfemale", 3e5, seed=203)
    f = np.ones(S.D.shape[1])
    f[T.seg_bins(S, T.big_segments(S, min_bins=8)[2])[4]] = 5.0    # one bin: below 8 Mb
    sc_tri = T.simulate(S, bundle, "Down_m", 3e5, seed=204, factor=f)
    capsys.readouterr()
    results, out = _summary(env, S, [sc_del, sc_dup, sc_eu, sc_tri], tmp_path, "a")
    err = capsys.readouterr().err
    s_del, s_dup, s_eu, s_tri = out[".summary.tsv"]
    mapp = np.asarray(S.bins["mappable"])
    b = S.bins
    # the loss: excluded by the screen, the call ignores it; flag + column + warning
    assert s_del["call"] == "unaffectedfemale"
    fl = s_del["qc_flags"].split(",")
    want = "unexplained_cnv:%s:%d-%d(" % (b["chrom"][idx[3]], b["start"][idx[3]], b["end"][idx[4]])
    cnv = [x for x in fl if x.startswith("unexplained_cnv:")]
    assert len(cnv) == 1 and cnv[0].startswith(want) and fl[-1] == cnv[0]
    assert 0.4 < float(cnv[0].split("(")[1].rstrip(")")) < 0.6
    assert float(s_del["unexplained_cnv_mb"]) == pytest.approx(mapp[idx[3:5]].sum() / 1e6,
                                                               abs=0.006)
    assert "s0: the screen removed" in err and "unexplained_cnv" in err
    # the gain
    assert s_dup["call"] == "unaffectedmale"
    cnv = [x for x in s_dup["qc_flags"].split(",") if x.startswith("unexplained_cnv:")]
    assert len(cnv) == 1 and 1.35 < float(cnv[0].split("(")[1].rstrip(")")) < 1.65
    # euploid: nothing; trisomy with a single x5 bin (< 8 Mb mappable): nothing
    assert "unexplained_cnv" not in s_eu["qc_flags"] and s_eu["unexplained_cnv_mb"] == "0"
    assert s_eu["screen_excluded_bins"] == s_eu["screen_excluded_regions"] == "0"
    assert s_tri["call"] == "Down_m" and "unexplained_cnv" not in s_tri["qc_flags"]
    assert s_tri["unexplained_cnv_mb"] == "0" and int(s_tri["screen_excluded_bins"]) == 1
    assert "s2:" not in err and "s3:" not in err
    # threshold above the stretch: no flag, column 0; 0: off ('-'); every other column equal
    _, o2 = _summary(env, S, [sc_del], tmp_path, "b", ["--cnv-flag-mb", "40"])
    _, o0 = _summary(env, S, [sc_del], tmp_path, "c", ["--cnv-flag-mb", "0"])
    r2, r0 = o2[".summary.tsv"][0], o0[".summary.tsv"][0]
    assert r2["unexplained_cnv_mb"] == "0" and r0["unexplained_cnv_mb"] == "-"
    base = ",".join(x for x in fl if not x.startswith("unexplained_cnv:")) or "-"
    assert r2["qc_flags"] == r0["qc_flags"] == base
    old = [c for c in output.SUMMARY_COLUMNS if c not in ("qc_flags", "unexplained_cnv_mb")]
    assert {c: r2[c] for c in old} == {c: r0[c] for c in old} == {c: s_del[c] for c in old}
    assert o2[".marthe.tsv"] == o0[".marthe.tsv"] == [r for r in out[".marthe.tsv"]
                                                       if r["sample"] == "s0"]
    # screen off: '-'
    _, on = _summary(env, S, [sc_del], tmp_path, "d", ["--no-screen"])
    assert on[".summary.tsv"][0]["unexplained_cnv_mb"] == "-"
    assert "unexplained_cnv" not in on[".summary.tsv"][0]["qc_flags"]


def test_sub_arm_segment_region_stage(env, S, tmp_path):
    """A whole segment at x0.5 that no condition explains (region stage): one stretch with
    the region's ratio; flagged once its mappable span reaches the threshold."""
    bundle = env[2]
    g = T._minor_segment(S)
    idx = T.seg_bins(S, g)
    f = np.ones(S.D.shape[1])
    f[idx] = 0.5
    sc = T.simulate(S, bundle, "unaffectedfemale", 3e5, seed=205, factor=f)
    res, _ = T.run(S, bundle, sc)
    scr = res.screen
    segs = screen.excluded_segments(scr, S.screen_labels, S.bins["chrom"], S.bins["start"],
                                    S.bins["end"], S.bins["mappable"])
    assert len(segs) == 1 and segs[0]["n_bins"] == idx.size
    r = int(np.searchsorted(scr.region_labels, g))
    assert segs[0]["ratio"] == pytest.approx(scr.region_ratio[r])
    mb = segs[0]["span"] / 1e6
    fl, col, hit = output.unexplained_cnv(scr, S.screen_labels, S.bins, mb)
    assert len(fl) == 1 and col == pytest.approx(round(mb, 2)) and hit == segs
    assert output.unexplained_cnv(scr, S.screen_labels, S.bins, mb + 0.01)[:2] == ([], 0.0)
    assert output.unexplained_cnv(None, S.screen_labels, S.bins)[:2] == ([], "-")


def test_no_fragments_and_validation(env, S, tmp_path):
    bundle = env[2]
    sc = T.simulate(S, bundle, "unaffectedfemale", 3e5, seed=206)
    sc0 = T.fragments.SampleCounts(strata=sc.strata, n_sb=np.zeros_like(sc.n_sb),
                                   Ns=np.zeros_like(sc.Ns), n_b=np.zeros_like(sc.n_b),
                                   level=0, trunc_R=None, stats=dict(level=0))
    _, out = _summary(env, S, [sc0, sc], tmp_path, "nf")
    s0, s1 = out[".summary.tsv"]
    assert s0["status"] == "no_fragments" and s0["unexplained_cnv_mb"] == "NA"
    assert s1["unexplained_cnv_mb"] == "0"
    for bad in ("-1", "nan", "inf"):
        a = T.call_args(["-o", str(tmp_path / "v"), "--cnv-flag-mb", bad])
        with pytest.raises(marthe.UserError, match="--cnv-flag-mb"):
            marthe.validate_args(a)
    a = T.call_args(["-o", str(tmp_path / "v"), "--cnv-flag-mb", "0"])
    marthe.validate_args(a)
    assert T.call_args([]).cnv_flag_mb == screen.CNV_FLAG_MB


# ------------------------------------------------------------------------------------------------
# every pre-existing output unchanged against the unmodified code
# ------------------------------------------------------------------------------------------------

def _run_driver(code, prefix, extra=()):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "_cnv_identity.py"), code,
                        prefix] + list(extra), env=e, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    out = {x: open(prefix + x).read() for x in (".marthe.tsv", ".bins.tsv", ".summary.tsv")}
    return out, r.stdout.decode()


@pytest.mark.skipif(not (os.path.exists(os.path.join(ORIG_CODE, "tests", "test_screen.py"))
                         and os.path.realpath(ORIG_CODE) != os.path.realpath(CODE)),
                    reason="no separate unmodified code ($MARTHE_ORIG_CODE)")
def test_existing_outputs_identical_to_unmodified_code(tmp_path):
    """The unmodified code ($MARTHE_ORIG_CODE, default the production code) and this code on
    the same synthetic samples (three of which fire the flag): byte-identical .marthe.tsv and
    .bins.tsv; summary.tsv: the same header plus unexplained_cnv_mb at the end, every old
    column identical, the qc_flags once the unexplained_cnv flags (appended last) are removed.
    An unmodified code from before the current default prior / the rule-out columns (as
    test_ruleout): this code with the legacy prior options, and its rule-out columns and flag
    euploid_not_established set aside as well."""
    with open(os.path.join(ORIG_CODE, "marthe.py")) as fh:
        legacy = [] if "DEFAULT_X_ANEUPLOIDY_SCALE" in fh.read() else \
            list(marthe.LEGACY_PRIOR_ARGS)
    a, _ = _run_driver(ORIG_CODE, str(tmp_path / "orig"))
    b, _ = _run_driver(CODE, str(tmp_path / "dev"), legacy)
    assert a[".marthe.tsv"] == b[".marthe.tsv"]
    assert a[".bins.tsv"] == b[".bins.tsv"]
    la = [ln.split("\t") for ln in a[".summary.tsv"].rstrip("\n").split("\n")]
    lb = [ln.split("\t") for ln in b[".summary.tsv"].rstrip("\n").split("\n")]
    ha, hb = la[0], lb[0]
    later = [c for c in output.SUMMARY_COLUMNS if c not in ha]
    assert hb == ha + later and later[-1] == "unexplained_cnv_mb"
    assert len(later) == 1 or "not_excluded" not in ha
    assert len(la) == len(lb) == 6
    q = ha.index("qc_flags")
    fired = 0
    for ra, rb in zip(la[1:], lb[1:]):
        fl = rb[q].split(",")
        new = [x for x in fl if x.startswith("unexplained_cnv:")]
        fired += bool(new)
        assert fl[len(fl) - len(new):] == new                # appended last
        fl = fl[:len(fl) - len(new)]
        if "not_excluded" not in ha:
            fl = [x for x in fl if x != "euploid_not_established"]
        rb = list(rb[:len(ha)])
        rb[q] = ",".join(fl) or "-"
        assert ra == rb
    assert fired == 3
