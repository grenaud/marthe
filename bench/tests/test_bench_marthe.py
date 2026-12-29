"""make_source + the marthe adapter against ``marthe.py call`` on real data (mini bundle hs37d5
21/22/X/Y of tests/test_e2e.py; skipped when missing).  The adapter on a draw holding every
read of the source must reproduce the CLI's call on the source BAM exactly.

Inputs: $MARTHE_E2E_DIR (default <PROJECT>/work/e2e, see common.py) holds the mini bundle;
$MARTHE_SIM_DIR holds the simKaryo BAM Down_0_01.bam (no default: unset, the tests are
skipped); $MARTHE_REF_GRCH37 is the whole-genome hs37d5 FASTA for the GC columns (optional:
unset, the source is made without --gc-ref and the GC checks are left out)."""
import os


import numpy as np
import pytest

import common as C
import methods as Me
import transforms as T

E2E = os.environ.get("MARTHE_E2E_DIR", os.path.join(C.PROJECT, "work", "e2e"))
BUNDLE = os.path.join(E2E, "genmap", "marthe_bundle.GRCh37.755d1332f1f1")
SIM = os.environ.get("MARTHE_SIM_DIR", "")
BAM = os.path.join(SIM, "Down_0_01.bam")
FULL = os.environ.get("MARTHE_REF_GRCH37", "")

pytestmark = pytest.mark.skipif(
    not SIM or not all(os.path.exists(p) for p in (BUNDLE + ".npz", BUNDLE + ".json", BAM)),
    reason="mini bundle or simKaryo BAM missing ($MARTHE_E2E_DIR, $MARTHE_SIM_DIR)")


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    import make_source
    d = str(tmp_path_factory.mktemp("src"))
    gc_ref = FULL if FULL and os.path.exists(FULL) else None
    npz, meta = make_source.make_source(BAM, BUNDLE, gc_ref=gc_ref,
                                        frac=0.02, seed=3, name="down_tiny", out_dir=d)
    return npz, meta


def test_source_table(source):
    npz, meta = source
    s = C.Source(npz)
    assert meta["truth"] == "XY+T21" and meta["inferred_sex"] == "XY"
    assert meta["trunc_R"] == 75 and meta["marthe_dedup_auto"]
    c = s.cols
    assert s.n == meta["n_reads"] and 5000 < s.n < 15000
    assert set(np.unique(c["canon"])) <= set(range(25)) and (c["canon"] < 20).mean() > 0.8
    # marthe's verdict only on bundle chromosomes, at MAPQ >= 30, with bins and strata
    bund = c["chrom"] != 255
    assert not c["passes"][~bund].any() and np.all(c["mapq"][c["passes"]] >= 30)
    assert np.all(c["bin"][c["passes"]] >= 0) and np.all(c["stratum"][c["passes"]] >= 0)
    assert np.all(c["stratum"][~c["passes"]] == -1)
    if meta["gc_ref"]:
        assert np.isfinite(c["gc"]).mean() > 0.999
        assert np.isfinite(c["gc_ext"]).mean() > 0.999
        ok = np.isfinite(c["gc"]) & np.isfinite(c["gc_ext"])
        # the extended window's GC is related to, but not the same as, the window's
        assert 0.3 < np.corrcoef(c["gc"][ok], c["gc_ext"][ok])[0, 1] < 0.99
    assert not c["paired"].any() and meta["n_paired_reads"] == 0
    assert sum(meta["pool_per_chrom"].values()) == meta["n_pool"]


def test_adapter_equals_cli(source, tmp_path):
    import marthe
    npz, meta = source
    s = C.Source(npz)
    out = str(tmp_path / "cli")
    assert marthe.main(["call", "--bundle", BUNDLE, "-q", "-o", out, meta["bam"]]) == 0
    with open(out + ".summary.tsv") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        row = dict(zip(head, fh.readline().rstrip("\n").split("\t")))
    m = Me.Marthe(BUNDLE)
    m.prepare_truncated(meta["trunc_R"])
    r = m.run(s, s.pool, "XY+T21")
    assert int(row["N"]) == r["n_used"]
    assert r["raw_call"] == row["call"]
    assert abs(float(row["posterior"]) - float(r["flags"].split("p_map=")[1].split(";")[0])) < 1e-3
    assert r["call"] == C.marthe_label(row["call"])


def test_adapter_on_draws(source):
    npz, meta = source
    s = C.Source(npz)
    m = Me.Marthe(BUNDLE)
    m.prepare_truncated(meta["trunc_R"])
    idx, _ = T.draw(s, "identity", "none", 3000, 1)
    r = m.run(s, idx, "XY+T21")
    assert r["method"] == "marthe" and 0 < r["n_used"] <= int(s.cols["passes"][idx].sum())
    assert 0 <= r["posterior_truth"] <= 1 and 0 < r["posterior_of_call"] <= 1
    assert r["confident"] == (r["posterior_of_call"] >= 0.9)


def test_adapter_y_mismap(source):
    """y_mismap reads reach marthe as fragments in chromosome-Y bins (strata of the draw)."""
    npz, meta = source
    s = C.Source(npz)
    m = Me.Marthe(BUNDLE)
    m.prepare_truncated(meta["trunc_R"])
    idx, _ = T.draw(s, "identity", "none", 3000, 1)
    a = m.counts(s, idx)
    b = m.counts(s, idx, extra_y=40, seed=5)
    yb = m.bundle.chrom_bins("Y")[0]
    assert b.N == a.N + 40 and b.n_b[yb].sum() == a.n_b[yb].sum() + 40
    assert set(b.strata) == set(a.strata) and b.stats["y_mismap_added"] == 40
    r = m.run(s, idx, "XY+T21", extra_y=40, seed=5)
    assert r["n_used"] == a.N + 40


def _mini_baseline(path):
    """A synthetic baseline of the mini bundle (log b = +-0.3 on alternate chr21 / chr22 bins),
    on the bins the CLI's model uses (acen excluded)."""
    import marthe
    from marthelib import baseline, genome, prepare
    b = prepare.load_bundle(BUNDLE)
    args = marthe.build_parser().parse_args(["call", "--bundle", BUNDLE, "x.bam"])
    keep = marthe.model_bin_set(b, genome.load_build(b.build), args)
    nb = b.n_bins if keep is None else keep.size
    seg = np.asarray(b.bins["segment"]) if keep is None else np.asarray(b.bins["segment"])[keep]
    log_b = np.where(np.arange(nb) % 2 == 0, 0.3, -0.3)
    labels = np.unique(seg)
    L = dict(log_b=log_b, omega2=np.full(labels.size, 1e-3), region_labels=labels,
             raw_mean=log_b, se2=np.zeros(nb), tau2=np.zeros(nb), n_libs=np.full(nb, 5),
             lib_kappa=np.zeros(1), lib_sigma2=np.zeros(1), prior_weights=np.ones(1),
             prior_var=0.0, lib_names=["a"], lib_sexes=["F"])
    return baseline.save(path, L, b, keep=keep)


def test_adapter_per_source_baseline_equals_cli(source, tmp_path):
    """The adapter with a draw's own options (a dataset / source baseline, run_bench
    marthe_args_of) reproduces 'marthe.py call --baseline FILE' and '--no-baseline'; the row
    names the baseline used."""
    import marthe
    npz, meta = source
    s = C.Source(npz)
    bl = _mini_baseline(str(tmp_path / "mini.baseline.npz"))
    m = Me.Marthe(BUNDLE)
    m.prepare_truncated(meta["trunc_R"])
    res = {}
    for key, extra in (("bl", ["--baseline", bl]), ("nobl", ["--no-baseline"])):
        out = str(tmp_path / key)
        assert marthe.main(["call", "--bundle", BUNDLE, "-q", "-o", out] + extra + [meta["bam"]]) == 0
        with open(out + ".summary.tsv") as fh:
            head = fh.readline().rstrip("\n").split("\t")
            row = dict(zip(head, fh.readline().rstrip("\n").split("\t")))
        r = m.run(s, s.pool, "XY+T21", extra_args=tuple(extra), method="marthe_" + key)
        assert r["method"] == "marthe_" + key and r["raw_call"] == row["call"]
        assert int(row["N"]) == r["n_used"]
        p = float(r["flags"].split("p_map=")[1].split(";")[0])
        assert abs(float(row["posterior"]) - p) < 1e-3
        lb = float(r["flags"].split("log10bf=")[1].split(";")[0])
        assert abs(float(row["log10_bf_call"]) - lb) < 1e-2 * max(1.0, abs(lb))
        assert ("baseline=mini.baseline.npz" if key == "bl" else "baseline=none") in r["flags"]
        res[key] = (p, lb, float(row["log10_bf_call"]))
    # the baseline changes the inference (otherwise this test would not test anything)
    assert abs(res["bl"][0] - res["nobl"][0]) > 1e-3


def test_random_subsample_uniform_on_structured_names(tmp_path):
    """make_source --subsample-method random keeps each read with probability frac whatever
    its name (simKaryo names begin with the contig and position): per-chromosome shares of the
    subsample match the input."""
    import pysam
    import make_source
    out = make_source.subsample_random(BAM, str(tmp_path / "sub.bam"), 0.3, 7)
    def per_chrom(p):
        with pysam.AlignmentFile(p) as f:
            return {s.contig: s.mapped for s in f.get_index_statistics()}
    a, b = per_chrom(BAM), per_chrom(out)
    tot_a, tot_b = sum(a.values()), sum(b.values())
    assert abs(tot_b / tot_a - 0.3) < 0.01
    for c in [str(i) for i in range(1, 23)] + ["X", "Y"]:
        if a.get(c, 0) > 5000:
            e = a[c] * tot_b / tot_a
            assert abs(b[c] - e) < 5 * np.sqrt(e), (c, a[c], b[c])
    # deterministic and mate-consistent (the decision depends on the name only)
    assert make_source.name_keep("r1", 0.5, 3) == make_source.name_keep(b"r1", 0.5, 3)
    keep = [make_source.name_keep("1:+:%d:%d:35e-1" % (i, i + 35), 0.25, 1) for i in range(40000)]
    assert abs(np.mean(keep) - 0.25) < 0.01


WG_BUNDLE = os.path.join(C.PROJECT, "work", "bundles", "hs37d5_E1")
WG_SOURCE = os.path.join(C.WORK, "sources", "wg_sim_Down.npz")


@pytest.mark.skipif(not all(os.path.exists(p) for p in (WG_BUNDLE + ".npz", WG_SOURCE)),
                    reason="whole-genome bundle or wg_sim_Down source missing")
def test_adapter_equals_cli_with_screen_exclusions(tmp_path):
    """Whole-genome bundle (the aberrant-bin/region screen is on; the mini bundle has too few
    regions for it): a draw with an injected coverage artefact (reads of a chr3 stretch
    repeated 4x, i.e. ~4x coverage there) gives screen exclusions, and the adapter reproduces
    'marthe.py call --from-counts' on the same counts: call, posterior, N, screen columns."""
    import marthe
    from marthelib import fragments
    s = C.Source(WG_SOURCE)
    m = Me.Marthe(WG_BUNDLE)
    m.prepare_truncated(s.meta["trunc_R"])
    idx, _ = T.draw(s, "identity", "none", 300000, 3)
    c = s.cols
    i3 = idx[(c["canon"][idx] == 2) & (c["pos"][idx] > 60000000) & (c["pos"][idx] < 64000000)]
    idx2 = np.sort(np.r_[idx, i3, i3, i3])
    rows = {}
    for key, extra in (("screen", ["--no-baseline"]), ("noscreen", ["--no-baseline", "--no-screen"])):
        r = m.run(s, idx2, "XY+T21", extra_args=tuple(extra), dedup=False)
        sc = m.counts(s, idx2, dedup=False)
        cnt = str(tmp_path / ("draw_%s%s" % (key, fragments.COUNTS_SUFFIX)))
        fragments.save_counts(cnt, sc, m.bundle, "draw", "draw.bam")
        out = str(tmp_path / key)
        assert marthe.main(["call", "--bundle", WG_BUNDLE, "-q", "-o", out] + extra +
                           ["--from-counts", cnt]) == 0
        with open(out + ".summary.tsv") as fh:
            head = fh.readline().rstrip("\n").split("\t")
            row = dict(zip(head, fh.readline().rstrip("\n").split("\t")))
        assert r["raw_call"] == row["call"] and int(row["N"]) == r["n_used"]
        p = float(r["flags"].split("p_map=")[1].split(";")[0])
        assert abs(float(row["posterior"]) - p) < 1e-3
        scr = [f for f in r["flags"].split(";") if f.startswith("screen=")][0]
        if key == "screen":
            assert scr == "screen=bins:%s,regions:%s,N_excl:%s" % (
                row["screen_excluded_bins"], row["screen_excluded_regions"], row["N_excluded_screen"])
            assert int(row["screen_excluded_bins"]) + int(row["screen_excluded_regions"]) > 0, row
        else:
            assert scr == "screen=off"
        rows[key] = r
    assert rows["screen"]["n_used"] < rows["noscreen"]["n_used"]
