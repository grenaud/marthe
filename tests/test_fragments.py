"""Tests for marthelib.fragments on tiny synthetic BAMs: SE/PE filters, duplicates, MAPQ, N, PAR,
truncated reads, subset-level invariance, unindexed input, contig renaming, dump, model inputs."""
import os
import random
import shutil
import sys
import warnings
from collections import OrderedDict

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_synth as S  # noqa: E402
from marthelib import fragments, genmap, prepare  # noqa: E402

NO_TRUNC = dict(trunc_min_frac=2.0)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("fragments"))
    fa, seqs = S.make_genome(d)
    uniq = S.make_unique_masks(seqs)
    paths = S.write_freq8(d, uniq, seqs)
    tracks = genmap.load_tracks(list(paths.values()), fa + ".fai")
    bun = prepare.build_bundle(fa, tracks, S.StubBuild(), {"1": [25_000]}, os.path.join(d, "bun"),
                               binsize=15_000, name_map={c: c for c in S.CHROMS},
                               lgrid_base=S.LGRID_BASE)
    return dict(dir=d, fa=fa, seqs=seqs, uniq=uniq, bundle=bun)


def _nonunique_pos(env, c, L):
    u = env["uniq"][S.k_for(L)][c]
    s = env["seqs"][c].upper()
    for p in range(3_000, len(s) - L):
        if u[p] == 2 and all(ch in "ACGT" for ch in s[p:p + L]) and not S.in_mask(c, p):
            return p
    raise AssertionError


def _as_dict(sc):
    out = {}
    for i, s in enumerate(sc.strata):
        for b in np.flatnonzero(sc.n_sb[i]):
            out[(int(s), int(b))] = int(sc.n_sb[i, b])
    return out


def test_single_end_filters(env):
    rng = random.Random(1)
    seqs, uniq, bun = env["seqs"], env["uniq"], env["bundle"]
    good = [("g%d" % i, "1", p, 45, 16 * (i % 2)) for i, p in
            enumerate(S.valid_positions(seqs, uniq, "1", 45, rng, 4))]
    good += [("h0", "X", S.valid_positions(seqs, uniq, "X", 80, rng, 1)[0], 80, 0)]
    vp = S.valid_positions(seqs, uniq, "2", 45, rng, 8)
    reads = [S.read(n, c, p, L, flag=f) for n, c, p, L, f in good]
    reads += [
        S.read("lowq", "2", vp[0], 45, mapq=10),
        S.read("dup", "2", vp[1], 45, flag=0x400),
        S.read("sec", "2", vp[2], 45, flag=0x100),
        S.read("supp", "2", vp[3], 45, flag=0x800),
        S.read("qcf", "2", vp[4], 45, flag=0x200),
        S.read("short", "2", vp[5], 25),
        S.read("onN", "1", 4_980, 45),
        S.read("par", "X", 1_000, 45),
        S.read("xtr", "Y", 11_000, 45, flag=16),
        S.read("nonuniq", "1", _nonunique_pos(env, "1", 45), 45),
        S.read("iupac", "1", 39_990, 45),
    ]
    bam = S.make_bam(os.path.join(env["dir"], "se.bam"), reads)
    sc = fragments.count(bam, env["fa"], bun, NO_TRUNC)
    exp = {}
    for n, c, p, L, f in good:
        k = S.expected_complete(seqs, bun, c, p, L)
        exp[k] = exp.get(k, 0) + 1
    assert _as_dict(sc) == exp
    assert sc.N == 5 and sc.level == 0 and sc.n_b.sum() == 5
    rf, ff = sc.stats["read_filters"], sc.stats["fragment_filters"]
    assert rf["low_mapq"] == 1 and rf["duplicate_flag"] == 1 and rf["secondary"] == 1
    assert rf["supplementary"] == 1 and rf["qcfail"] == 1
    assert ff["too_short"] == 1 and ff["overlaps_N"] == 2 and ff["masked_region"] == 2
    assert ff["not_unique"] == 1 and ff["kept"] == 5
    assert sc.stats["dedup_applied"] is False and sc.stats["has_dup_flag"]


def test_paired_end(env):
    rng = random.Random(2)
    seqs, uniq, bun = env["seqs"], env["uniq"], env["bundle"]
    p = S.valid_positions(seqs, uniq, "1", 150, rng, 5)
    reads = []
    # proper pair, fragment 150: read1 forward leftmost, read2 reverse
    reads += [S.read("a", "1", p[0], 50, flag=1 | 2 | 0x40 | 0x20, tlen=150, mpos=p[0] + 100),
              S.read("a", "1", p[0] + 100, 50, flag=1 | 2 | 0x80 | 0x10, tlen=-150, mpos=p[0])]
    # proper pair where read2 is leftmost
    reads += [S.read("b", "1", p[1], 60, flag=1 | 2 | 0x80 | 0x20, tlen=120, mpos=p[1] + 60),
              S.read("b", "1", p[1] + 60, 60, flag=1 | 2 | 0x40 | 0x10, tlen=-120, mpos=p[1])]
    # same start (fully overlapping, fragment = read length 70): count read1 only
    reads += [S.read("c", "1", p[2], 70, flag=1 | 2 | 0x40 | 0x20, tlen=-70, mpos=p[2]),
              S.read("c", "1", p[2], 70, flag=1 | 2 | 0x80 | 0x10, tlen=70, mpos=p[2])]
    # improper pair and mate unmapped
    reads += [S.read("d", "1", p[3], 50, flag=1 | 0x40, tlen=150, mpos=p[3] + 100),
              S.read("e", "1", p[4], 50, flag=1 | 2 | 8 | 0x40, tlen=0, mpos=p[4])]
    bam = S.make_bam(os.path.join(env["dir"], "pe.bam"), reads)
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # paired library: no auto-dedup warning
        sc = fragments.count(bam, env["fa"], bun)
    exp = {}
    for pos, L in ((p[0], 150), (p[1], 120), (p[2], 70)):
        k = S.expected_complete(seqs, bun, "1", pos, L)
        exp[k] = exp.get(k, 0) + 1
    assert _as_dict(sc) == exp
    rf = sc.stats["read_filters"]
    assert rf["mate_counted"] == 3 and rf["not_proper_pair"] == 1 and rf["mate_unmapped"] == 1
    assert sc.stats["truncated_R"] is None and sc.stats["dedup_applied"] is False


def test_truncated_reads(env):
    rng = random.Random(3)
    seqs, uniq, bun = env["seqs"], env["uniq"], env["bundle"]
    R = 60
    reads, exp = [], {}
    for i, p in enumerate(S.valid_positions(seqs, uniq, "2", R, rng, 30)):
        minus = bool(i % 2)
        reads.append(S.read("t%d" % i, "2", p, R, flag=16 if minus else 0))
        k = (S.expected_truncated(seqs, bun, "2", p, R, minus),
             S.expected_complete(seqs, bun, "2", p, R)[1])
        exp[k] = exp.get(k, 0) + 1
    for i, p in enumerate(S.valid_positions(seqs, uniq, "1", 40, rng, 20)):
        reads.append(S.read("c%d" % i, "1", p, 40, flag=16 * (i % 2)))
        k = S.expected_complete(seqs, bun, "1", p, 40)
        exp[k] = exp.get(k, 0) + 1
    bam = S.make_bam(os.path.join(env["dir"], "trunc.bam"), reads)
    sc = fragments.count(bam, env["fa"], bun, dict(dedup=False))
    assert sc.trunc_R == R and sc.stats["truncated_fraction"] == 0.6
    assert _as_dict(sc) == exp and sc.stats["kept_truncated"] == 30
    mi = fragments.model_inputs(sc, bun, env["fa"])
    assert mi["M"].shape == (mi["strata"].size, bun.n_bins)
    t = mi["strata"] >= bun.n_complete
    Mt = bun.truncated_M(R, 0)
    assert np.array_equal(mi["M"][t], Mt[mi["strata"][t] - bun.n_complete])
    assert mi["dropped_fragments"] == 0 and np.all(mi["M"].sum(axis=1) > 0)


def test_off_grid_lengths_and_gc_span(env):
    """L=41 maps to grid 40; with true-span GC some fragments fall in GC bins unreachable by
    40-mers (M = 0): model_inputs drops and reports them.  gc_span="grid" avoids that."""
    rng = random.Random(9)
    seqs, uniq, bun = env["seqs"], env["uniq"], env["bundle"]
    pos = S.valid_positions(seqs, uniq, "1", 41, rng, 200)
    bam = S.make_bam(os.path.join(env["dir"], "off.bam"),
                     [S.read("o%d" % i, "1", p, 41) for i, p in enumerate(pos)])
    o = dict(NO_TRUNC, dedup=False)
    sc = fragments.count(bam, env["fa"], bun, o)
    exp = {}
    for p in pos:
        k = S.expected_complete(seqs, bun, "1", p, 41)
        exp[k] = exp.get(k, 0) + 1
    assert _as_dict(sc) == exp
    mi = fragments.model_inputs(sc, bun)
    assert mi["dropped_fragments"] > 0 and mi["n_sb"].sum() == sc.N - mi["dropped_fragments"]
    sc2 = fragments.count(bam, env["fa"], bun, dict(o, gc_span="grid"))
    exp2 = {}
    for p in pos:
        k = S.expected_complete(seqs, bun, "1", p, 40)
        exp2[k] = exp2.get(k, 0) + 1
    assert _as_dict(sc2) == exp2
    assert fragments.model_inputs(sc2, bun)["dropped_fragments"] == 0


def test_auto_dedup_single_end(env):
    rng = random.Random(4)
    seqs, uniq, bun = env["seqs"], env["uniq"], env["bundle"]
    p = [q for q in S.valid_positions(seqs, uniq, "1", 50, rng, 40)
         if all(S.window_valid(seqs, uniq, "1", q, L, S.k_for(L)) for L in (48, 49))][:3]
    reads = [S.read("a1", "1", p[0], 50), S.read("a2", "1", p[0], 50),      # duplicate
             S.read("b1", "1", p[0], 50, flag=16),                           # other strand
             S.read("c1", "1", p[1], 50), S.read("c2", "1", p[1], 49),       # other length
             S.read("d1", "1", p[2], 48, flag=16), S.read("d2", "1", p[2], 48, flag=16)]
    bam = S.make_bam(os.path.join(env["dir"], "dd.bam"), reads)
    with pytest.warns(UserWarning, match="deduplication"):
        sc = fragments.count(bam, env["fa"], bun, NO_TRUNC)
    assert sc.stats["dedup_applied"] and sc.stats["dedup_removed"] == 2 and sc.N == 5
    sc2 = fragments.count(bam, env["fa"], bun, dict(NO_TRUNC, dedup=False))
    assert sc2.N == 7


def _random_library(env, n, seed):
    rng = random.Random(seed)
    seqs = env["seqs"]
    reads = []
    for i in range(n):
        c = rng.choice(list(S.CHROMS))
        L = rng.randint(25, 140)
        p = rng.randint(0, len(seqs[c]) - L)
        reads.append(S.read("r%d" % i, c, p, L, flag=16 * rng.randint(0, 1),
                            mapq=rng.choice([37, 37, 37, 20])))
    return reads


def test_subset_level_invariance(env):
    bun = env["bundle"]
    bam = S.make_bam(os.path.join(env["dir"], "lib.bam"), _random_library(env, 6000, 5))
    o = dict(dedup=False, trunc_min_frac=2.0)
    full = fragments.dump(bam, env["fa"], bun, dict(o, min_mapq=30))
    kept0 = full["reason"] == 0
    for j in bun.levels:
        sc = fragments.count(bam, env["fa"], bun, dict(o, level=j))
        assert sc.level == j
        sel = kept0 & (full["tile_level"] >= j)
        exp = {}
        for s, b in zip(full["stratum"][sel], full["bin"][sel]):
            exp[(int(s), int(b))] = exp.get((int(s), int(b)), 0) + 1
        assert _as_dict(sc) == exp, "level %d" % j
        if j == 2:
            assert 0 < sc.N < kept0.sum()


def test_unindexed_and_renamed_contigs(env):
    bun = env["bundle"]
    reads = _random_library(env, 1500, 6)
    bam = S.make_bam(os.path.join(env["dir"], "ren.bam"), reads,
                     rename={c: "chr" + c for c in S.CHROMS})
    ref = fragments.count(bam, env["fa"], bun, NO_TRUNC)
    noidx = os.path.join(env["dir"], "noidx.bam")
    shutil.copy(bam, noidx)
    sc = fragments.count(noidx, env["fa"], bun, NO_TRUNC)
    assert _as_dict(sc) == _as_dict(ref) and sc.N > 100
    # forced subset level on an unindexed BAM: thinned on the fly, same result as indexed
    sc2 = fragments.count(noidx, env["fa"], bun, dict(NO_TRUNC, level=2))
    assert sc2.level == 2 and _as_dict(sc2) == _as_dict(fragments.count(bam, env["fa"], bun,
                                                                         dict(NO_TRUNC, level=2)))
    wrong = S.make_bam(os.path.join(env["dir"], "wrong.bam"), reads[:5],
                       contigs=dict(S.CHROMS, **{"2": 41_000}))
    with pytest.raises(ValueError):
        fragments.count(wrong, env["fa"], bun)


def test_choose_level_from_index(env):
    bun = env["bundle"]
    bam = S.make_bam(os.path.join(env["dir"], "lv.bam"), _random_library(env, 2000, 7))
    sc = fragments.count(bam, env["fa"], bun, dict(NO_TRUNC, target=10))
    assert sc.level == 6 and sc.stats["mapped_reads_index"] == 2000
    sc = fragments.count(bam, env["fa"], bun, dict(NO_TRUNC, target=1e9))
    assert sc.level == 0


def test_dump_columns(env):
    bun = env["bundle"]
    bam = S.make_bam(os.path.join(env["dir"], "dump.bam"), _random_library(env, 800, 8))
    d = fragments.dump(bam, env["fa"], bun, dict(NO_TRUNC, dedup=False))
    n = d["start"].size
    assert n == 800
    for k in ("chrom", "length", "mapq", "bin", "stratum", "passes_mask", "reason", "name_hash",
              "tile_level", "truncated", "minus"):
        assert d[k].shape == (n,), k
    assert set(np.unique(d["mapq"])) == {20, 37}
    ok = d["reason"] == 0
    assert np.all(d["passes_mask"][ok]) and np.all(d["bin"][ok] >= 0) and np.all(d["stratum"][ok] >= 0)
    par = (np.array(bun.chroms)[d["chrom"]] == "X") & (d["start"] < 2_500)
    assert not np.any(d["passes_mask"][par])
    sc = fragments.count(bam, env["fa"], bun, dict(NO_TRUNC, dedup=False))
    assert sc.N == int((ok & (d["mapq"] >= 30)).sum())


def test_range_sums():
    rng = np.random.RandomState(0)
    x = rng.rand(1000) < 0.4
    a = rng.randint(0, 1000, 300)
    b = np.minimum(1000, a + rng.randint(0, 200, 300))
    exp = np.array([x[i:j].sum() for i, j in zip(a, b)])
    assert np.array_equal(fragments.range_sums(x, a, b), exp)
    assert np.array_equal(fragments.range_sums(x, [0, 1000], [1000, 1000]), [x.sum(), 0])


def test_sparse_and_full_reference_paths_agree(env):
    bun = env["bundle"]
    reads = _random_library(env, 3000, 10)
    rng = random.Random(10)
    for i, p in enumerate(S.valid_positions(env["seqs"], env["uniq"], "2", 150, rng, 300)):
        reads.append(S.read("t%d" % i, "2", p, 150, flag=16 * (i % 2)))
    bam = S.make_bam(os.path.join(env["dir"], "paths.bam"), reads)
    o = dict(dedup=False)
    d_sparse = fragments.dump(bam, env["fa"], bun, dict(o, sparse_frac=10.0))
    d_full = fragments.dump(bam, env["fa"], bun, dict(o, sparse_frac=0.0))
    assert d_full["stats"]["truncated_R"] == 150 and (d_full["truncated"] & (d_full["reason"] == 0)).any()
    for k in ("reason", "stratum", "bin", "passes_mask"):
        assert np.array_equal(d_sparse[k], d_full[k]), k
    sc1 = fragments.count(bam, env["fa"], bun, dict(o, sparse_frac=10.0))
    sc2 = fragments.count(bam, env["fa"], bun, dict(o, sparse_frac=0.0))
    assert _as_dict(sc1) == _as_dict(sc2) and sc1.N > 0


def test_range_sums_sparse_branch():
    rng = np.random.RandomState(1)
    x = (rng.rand(100_000) < 0.4).view(np.uint8)
    a = rng.randint(0, 99_000, 50)
    b = a + rng.randint(0, 300, 50)
    exp = np.array([int(x[i:j].sum()) for i, j in zip(a, b)])
    assert np.array_equal(fragments.range_sums(x, a, b), exp)


def test_subset_tile_rule_on_shifted_truncated_window(env):
    """Regression: a truncated minus read with a deletion has p = start + span - R; when its
    start lies in an unselected tile and p in a selected one it must be counted at that level
    (M counts position p)."""
    seqs, uniq, bun = env["seqs"], env["uniq"], env["bundle"]
    R, d = 75, 30
    found = None
    for c in ("1", "2"):
        lev = prepare.tile_levels(bun.build, c, len(seqs[c]))
        for t in range(1, len(lev)):
            if lev[t - 1] < 2 <= lev[t]:
                for q in range(t * prepare.TILE, t * prepare.TILE + 30):
                    if S.window_valid(seqs, uniq, c, q, R, S.k_for(R)) and not S.in_mask(c, q):
                        found = (c, q)
                        break
            if found:
                break
        if found:
            break
    assert found
    c, q = found
    reads = [S.read("del_minus", c, q - d, R, flag=16, cigar=[(0, 35), (2, d), (0, 40)])]
    rng = random.Random(4)
    oc = "2" if c != "2" else "X"
    reads += [S.read("pad%d" % i, oc, p, R) for i, p in
              enumerate(S.valid_positions(seqs, uniq, oc, R, rng, 40))]
    bam = S.make_bam(os.path.join(env["dir"], "deltile.bam"), reads)
    import zlib
    h = zlib.crc32(b"del_minus")
    for j in (0, 2):
        a = fragments.dump(bam, env["fa"], bun, dict(level=j, dedup=False, min_mapq=0))
        sel = a["name_hash"] == h
        assert sel.sum() == 1, "level %d" % j
        assert a["start"][sel][0] == q and a["truncated"][sel][0] and a["reason"][sel][0] == 0


def test_padded_runs():
    assert fragments.padded_runs([(0, 10), (30, 40), (100, 110)], 10, 115) == \
        [(0, 50), (90, 115)]


def test_unindexed_adaptive_level_bounds_memory(env):
    """Regression: an unindexed BAM is subset on the fly (levels raised while streaming) so the
    stored reads stay bounded; the result equals the indexed BAM at the chosen level."""
    bun = env["bundle"]
    bam = S.make_bam(os.path.join(env["dir"], "deep.bam"), _random_library(env, 4000, 9))
    noidx = os.path.join(env["dir"], "deep_noidx.bam")
    shutil.copy(bam, noidx)
    o = dict(NO_TRUNC, dedup=False, target=400, keep_guess=1.0)     # cap = 1600 stored reads
    import marthelib.fragments as F
    orig = F._scan_unindexed
    peak = [0]

    def spy(af, b2c, accs, *a, **k):
        k["batch"] = 50
        orig_scan = F._scan

        def scan(*x):
            r = orig_scan(*x)
            peak[0] = max(peak[0], sum(map(len, accs.values())))
            return r
        F._scan = scan
        try:
            return orig(af, b2c, accs, *a, **k)
        finally:
            F._scan = orig_scan
    F._scan_unindexed = spy
    try:
        sc = fragments.count(noidx, env["fa"], bun, o)
    finally:
        F._scan_unindexed = orig
    assert sc.level > 0 and peak[0] <= 1600 + 50
    ref = fragments.count(bam, env["fa"], bun, dict(o, level=sc.level))
    assert _as_dict(sc) == _as_dict(ref) and sc.N > 0


def test_maxlen_applies_to_truncated_reads(env):
    """Regression: a truncated read's fragment is at least R long, so max_len < R drops it."""
    rng = random.Random(13)
    seqs, uniq, bun = env["seqs"], env["uniq"], env["bundle"]
    reads = [S.read("t%d" % i, "2", p, 60, flag=16 * (i % 2))
             for i, p in enumerate(S.valid_positions(seqs, uniq, "2", 60, rng, 20))]
    bam = S.make_bam(os.path.join(env["dir"], "trunc_maxlen.bam"), reads)
    sc = fragments.count(bam, env["fa"], bun, dict(dedup=False))
    assert sc.trunc_R == 60 and sc.stats["kept_truncated"] == 20
    sc = fragments.count(bam, env["fa"], bun, dict(dedup=False, max_len=55))
    assert sc.N == 0 and sc.stats["fragment_filters"]["too_long"] == 20


def test_dump_all_reads(env):
    """dump(all_reads=True): every primary mapped read, marthe's verdict identical to count(),
    reference GC for every read, non-bundle contigs from gc_ref."""
    import pysam
    bun, seqs = env["bundle"], env["seqs"]
    rng = random.Random(11)
    mt = "".join(rng.choice("ACGT") for _ in range(900))
    gref = os.path.join(env["dir"], "mt.fa")
    with open(gref, "w") as fh:
        fh.write(">MT\n%s\n" % mt)
    pysam.faidx(gref)
    reads = _random_library(env, 1500, 21)
    reads += [S.read("d%d" % i, "1", 10_000 + 7 * i, 60, flag=0x400) for i in range(20)]
    reads += [S.read("q%d" % i, "2", 9_000 + 5 * i, 50, flag=0x200) for i in range(5)]
    reads += [S.read("s%d" % i, "2", 9_000 + 5 * i, 50, flag=0x100) for i in range(5)]
    reads += [S.read("u%d" % i, "X", 12_000 + 5 * i, 50, flag=0x4) for i in range(5)]
    reads += [S.read("m%d" % i, "MT", 10 * i, 40, flag=16 * (i % 2), mapq=20 + i)
              for i in range(30)]
    contigs = OrderedDict(list(S.CHROMS.items()) + [("MT", 900)])
    bam = S.make_bam(os.path.join(env["dir"], "all.bam"), reads, contigs=contigs)
    d = fragments.dump(bam, env["fa"], bun, dict(NO_TRUNC, dedup=False, all_reads=True,
                                                 gc_ref=gref))
    assert d["start"].size == 1500 + 20 + 5 + 30          # no secondary / unmapped
    other = d["chrom"] == 255
    assert other.sum() == 30 and np.all(d["reason"][other] == fragments.REASONS.index("not_in_bundle"))
    assert np.all(d["read_reason"][(d["flag"] & 0x400) > 0] ==
                  fragments.READ_REASONS.index("duplicate_flag"))
    assert np.all(~d["passes"][(d["mapq"] < 30) | (d["flag"] & 0x600 > 0)])
    sc = fragments.count(bam, env["fa"], bun, dict(NO_TRUNC, dedup=False))
    ok = d["passes"]
    assert sc.N == int(ok.sum())
    exp = {}
    for s, b in zip(d["stratum"][ok], d["bin"][ok]):
        exp[(int(s), int(b))] = exp.get((int(s), int(b)), 0) + 1
    assert _as_dict(sc) == exp
    assert np.all(d["stratum"][~ok] == -1)
    # GC fraction of the window, brute force
    names = [n for n, _ in d["stats"]["bam_contigs"]]
    for i in rng.sample(range(d["start"].size), 200):
        c = names[d["contig"][i]]
        s = (seqs[c] if c != "MT" else mt).upper()[d["start"][i]:d["start"][i] + d["length"][i]]
        acgt = sum(s.count(ch) for ch in "ACGT")
        if acgt == 0:
            assert np.isnan(d["gc"][i])
        else:
            assert abs(d["gc"][i] - (s.count("G") + s.count("C")) / acgt) < 1e-6
    # the plain dump is unchanged by the option's existence
    d0 = fragments.dump(bam, env["fa"], bun, dict(NO_TRUNC, dedup=False))
    assert d0["start"].size == 1500 and "gc" not in d0


def test_dump_all_reads_paired(env):
    """all_reads on a paired library: both mates recorded, only the counted mate passes, the
    other carries its read-level verdict; passes agree with count()."""
    rng = random.Random(4)
    seqs, uniq, bun = env["seqs"], env["uniq"], env["bundle"]
    p = S.valid_positions(seqs, uniq, "1", 150, rng, 3)
    reads = [S.read("a", "1", p[0], 50, flag=1 | 2 | 0x40 | 0x20, tlen=150, mpos=p[0] + 100),
             S.read("a", "1", p[0] + 100, 50, flag=1 | 2 | 0x80 | 0x10, tlen=-150, mpos=p[0]),
             S.read("d", "1", p[1], 50, flag=1 | 0x40, tlen=150, mpos=p[1] + 100),
             S.read("e", "1", p[2], 50, flag=1 | 2 | 0x40 | 0x400, tlen=120, mpos=p[2] + 70)]
    bam = S.make_bam(os.path.join(env["dir"], "pe_all.bam"), reads)
    d = fragments.dump(bam, env["fa"], bun, dict(all_reads=True))
    rr = [fragments.READ_REASONS[i] for i in d["read_reason"]]
    assert d["start"].size == 4 and int(d["passes"].sum()) == 1
    assert sorted(rr) == sorted(["ok", "mate_counted", "not_proper_pair", "duplicate_flag"])
    i = int(np.flatnonzero(d["passes"])[0])
    assert d["ref_start"][i] == p[0] and d["ref_len"][i] == 150 and d["length"][i] == 150
    assert fragments.count(bam, env["fa"], bun).N == 1
