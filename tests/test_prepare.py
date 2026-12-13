"""Tests for marthelib.prepare: M tables vs brute force (all subset levels), bins/segments,
stored masks, hashing of tiles, truncated-class M, worker path, reference checks."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_synth as S  # noqa: E402
from marthelib import genmap, prepare  # noqa: E402

BREAKS = {"1": [25_000], "2": [41_000]}      # 41_000..41_337 is a tiny segment -> dropped


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("prepare"))
    fa, seqs = S.make_genome(d)
    uniq = S.make_unique_masks(seqs)
    paths = S.write_freq8(d, uniq, seqs)
    tracks = genmap.load_tracks(list(paths.values()), fa + ".fai")
    build = S.StubBuild()
    bun = prepare.build_bundle(fa, tracks, build, BREAKS, os.path.join(d, "bun"), threads=1,
                               binsize=15_000, name_map={c: c for c in S.CHROMS},
                               lgrid_base=S.LGRID_BASE)
    return dict(dir=d, fa=fa, seqs=seqs, uniq=uniq, tracks=tracks, build=build, bundle=bun,
                paths=paths)


def test_M_equals_bruteforce_all_levels(env):
    bun = env["bundle"]
    ref = S.brute_M(env["seqs"], env["uniq"], bun, levels=tuple(bun.levels))
    for j in bun.levels:
        M = bun.M(j)
        assert M.dtype == np.float32 and M.shape == (len(bun.lgrid) * 101, bun.n_bins)
        D = np.zeros_like(M)
        for (s, b), v in ref[j].items():
            D[s, b] = v
        assert np.array_equal(D, M), "level %d" % j
    assert bun.M(2).sum() < bun.M(0).sum()
    assert np.all(bun.M(4) <= bun.M(2)) and np.all(bun.M(2) <= bun.M(0))


def test_bins_respect_breakpoints_and_masks(env):
    bun, build = env["bundle"], env["build"]
    b = bun.bins
    for c in bun.chroms:
        idx = np.flatnonzero(b["chrom"] == c)
        s, e = b["start"][idx], b["end"][idx]
        assert np.all(e > s) and np.all(s[1:] >= e[:-1])
        bps = set(BREAKS.get(c, []))
        for arm in build.arms[c].values():
            bps.update(arm)
        for mc, ms, me, _ in build.masks:
            if mc == c:
                bps.update((ms, me))
                assert not np.any((s < me) & (e > ms)), "bin overlaps mask"
        for x in bps:
            assert not np.any((s < x) & (e > x)), "bin straddles breakpoint %s:%d" % (c, x)
    dropped = bun.header["dropped_segments"]
    assert any(g["chrom"] == "2" and g["start"] == 41_000 for g in dropped)


def test_bin_mappable_counts(env):
    bun, seqs, uniq = env["bundle"], env["seqs"], env["uniq"]
    kb = bun.header["k_bin"]
    assert kb == 35
    for b in range(bun.n_bins):
        c = str(bun.bins["chrom"][b])
        n = sum(S.window_valid(seqs, uniq, c, p, kb, kb)
                for p in range(int(bun.bins["start"][b]), int(bun.bins["end"][b])))
        assert n == bun.bins["mappable"][b]
    seg_total = sum(g["mappable"] for g in bun.header["segments"] if g["kept"])
    assert seg_total == bun.bins["mappable"].sum()
    assert bun.arm_mappable[("1", "p")] > 0


def test_stored_masks(env):
    bun, uniq = env["bundle"], env["uniq"]
    for c in bun.chroms:
        n = bun.lengths[c]
        mk = np.array([S.in_mask(c, p) for p in range(n)])
        for K in bun.ks:
            bits = np.unpackbits(bun.mask_bits(c, K))[:n].astype(bool)
            assert np.array_equal(bits, (uniq[K][c] == 1) & ~mk)


def test_tile_hash_and_levels():
    t = np.arange(5000)
    lev = prepare.tile_levels("GRCh37", "21", 5000 * prepare.TILE)
    assert all(lev[i] == S.tile_level_py("GRCh37", "21", i) for i in range(0, 5000, 7))
    h = prepare.hash32("GRCh37", "21", t)
    assert h.dtype == np.uint32 and len(np.unique(h)) > 4990
    for j in (2, 4, 6):
        frac = (lev >= j).mean()
        assert abs(frac - 2.0 ** -j) < 4 * np.sqrt(2.0 ** -j / 5000)
    assert not np.array_equal(lev, prepare.tile_levels("GRCh38", "21", 5000 * prepare.TILE))
    runs = prepare.level_runs("GRCh37", "21", 5000 * prepare.TILE - 3, 2)
    covered = sum(e - s for s, e in runs)
    assert covered == (lev >= 2).sum() * prepare.TILE - (3 if lev[-1] >= 2 else 0)


def test_lgrid_and_gc_bins():
    g = prepare.make_lgrid([35, 50, 75, 150])
    assert g[0] == 35 and g[-1] == 1000 and 75 in g and 150 in g and 74 in g
    assert prepare.lgrid_index([34, 35, 36, 75, 76, 1000, 1001], g).tolist() == \
        [-1, 0, 1, int(np.flatnonzero(g == 75)[0]), int(np.flatnonzero(g == 76)[0]),
         len(g) - 1, len(g) - 1]
    # floor assignment keeps the mappability track: K(L) == K(floor-grid(L)) for all L
    L = np.arange(35, 1001)
    assert np.array_equal(prepare.k_for_lengths(L, [35, 50, 75, 150]),
                          prepare.k_for_lengths(g[prepare.lgrid_index(L, g)], [35, 50, 75, 150]))
    assert prepare.gc_bin([0, 1, 15, 30], [30, 200, 30, 30]).tolist() == [0, 1, 50, 100]
    assert prepare.gc_bin([1], [200]).tolist() == [1]      # 0.5 % rounds up


def test_truncated_M_bruteforce(env):
    bun, seqs, uniq = env["bundle"], env["seqs"], env["uniq"]
    R = 40
    Mt = bun.truncated_M(R, 0, env["fa"])
    assert Mt.shape == (prepare.N_TRUNC, bun.n_bins)
    D = np.zeros_like(Mt)
    K = S.k_for(R)
    for b in range(bun.n_bins):
        c = str(bun.bins["chrom"][b])
        if c not in ("2", "Y"):
            continue
        for p in range(int(bun.bins["start"][b]), int(bun.bins["end"][b])):
            if S.window_valid(seqs, uniq, c, p, R, K):
                for minus in (False, True):
                    D[S.expected_truncated(seqs, bun, c, p, R, minus) - bun.n_complete, b] += 1
    cols = np.isin(bun.bins["chrom"], ["2", "Y"])
    assert np.array_equal(D[:, cols], Mt[:, cols])
    cache = [f for f in os.listdir(env["dir"]) if ".trunc_R40." in f]
    assert cache
    assert np.array_equal(prepare.load_bundle(bun.path).truncated_M(R, 0), Mt)
    assert np.all(bun.truncated_M(R, 2) <= Mt)


def test_pool_worker_path_matches(env):
    """The multiprocessing path (one worker, forced) gives identical results."""
    d = os.path.join(env["dir"], "pool")
    os.makedirs(d, exist_ok=True)
    import marthelib.prepare as P
    orig = P._run_jobs
    P._run_jobs = lambda jobs, tracks, threads: orig(jobs, tracks, 1, force_pool=True)
    try:
        b2 = prepare.build_bundle(env["fa"], env["tracks"], env["build"], BREAKS,
                                  os.path.join(d, "bun"), threads=1, binsize=15_000,
                                  name_map={c: c for c in S.CHROMS}, lgrid_base=S.LGRID_BASE)
    finally:
        P._run_jobs = orig
    for j in b2.levels:
        assert np.array_equal(b2.M(j), env["bundle"].M(j))
    assert np.array_equal(b2.bins["start"], env["bundle"].bins["start"])


def test_reference_checks(env, tmp_path):
    bun = env["bundle"]
    assert prepare.check_reference(bun, env["fa"]) is True
    bad = tmp_path / "bad.fa"
    with open(str(bad), "w") as fh:
        for c, s in env["seqs"].items():
            fh.write(">%s\n%s\n" % (c, s[:-1] if c == "2" else s))
    import pysam
    pysam.faidx(str(bad))
    with pytest.raises(ValueError):
        prepare.check_reference(bun, str(bad))
    build = S.StubBuild(lengths=dict(S.CHROMS, **{"2": 41_000}))
    with pytest.raises(ValueError):
        prepare.build_bundle(env["fa"], env["tracks"], build, None, str(tmp_path / "x"),
                             name_map={c: c for c in S.CHROMS}, lgrid_base=S.LGRID_BASE)


def test_restrict_chroms_and_header(env, tmp_path):
    b = prepare.build_bundle(env["fa"], env["tracks"], env["build"], None, str(tmp_path / "y.npz"),
                             chroms=["2"], binsize=15_000, name_map={c: c for c in S.CHROMS},
                             lgrid_base=S.LGRID_BASE)
    assert b.chroms == ["2"] and set(b.bins["chrom"]) == {"2"}
    h = b.header
    for key in ("build", "fai_md5", "fai_lengths", "ks", "lgrid", "levels", "tile_size", "hash",
                "segments", "masks", "k_bin", "tracks"):
        assert key in h
    assert os.path.exists(str(tmp_path / "y.json"))


def test_truncated_cache_tied_to_bundle_contents(env, tmp_path):
    """Regression: a bundle rebuilt at the same path (other bins) must not reuse the old
    truncated-read cache; stale/corrupt caches are recomputed; unwritable cache dirs warn."""
    import shutil
    import warnings
    out = str(tmp_path / "bun")
    kw = dict(threads=1, name_map={c: c for c in S.CHROMS}, lgrid_base=S.LGRID_BASE)
    b1 = prepare.build_bundle(env["fa"], env["tracks"], env["build"], BREAKS, out,
                              binsize=15_000, **kw)
    M1 = b1.truncated_M(40, 0, env["fa"])
    cpath = out + ".trunc_R40.npz"
    assert os.path.exists(cpath)
    old = str(tmp_path / "old_cache.npz")
    shutil.copy(cpath, old)
    b2 = prepare.build_bundle(env["fa"], env["tracks"], env["build"], BREAKS, out,
                              binsize=8_000, **kw)
    assert b2.n_bins != b1.n_bins
    assert not os.path.exists(cpath), "rebuilding a bundle must remove its stale caches"
    shutil.copy(old, cpath)                         # stale cache from elsewhere (e.g. --cache)
    M2 = b2.truncated_M(40, 0, env["fa"])
    assert M2.shape == (prepare.N_TRUNC, b2.n_bins)
    assert M2.sum() == M1.sum()                     # same positions, other bins
    with open(cpath, "wb") as fh:                   # corrupt cache: warn + recompute
        fh.write(b"garbage")
    with pytest.warns(UserWarning, match="unreadable"):
        M3 = prepare.load_bundle(out).truncated_M(40, 0, env["fa"])
    assert np.array_equal(M3, M2)
    ro = tmp_path / "ro"
    ro.mkdir()
    os.chmod(str(ro), 0o555)
    try:
        with pytest.warns(UserWarning, match="recomputed on every run"):
            prepare.load_bundle(out).truncated_M(40, 0, env["fa"], str(ro / "sub"))
    finally:
        os.chmod(str(ro), 0o755)
    newdir = str(tmp_path / "newcache")             # --cache DIR is created
    prepare.load_bundle(out).truncated_M(40, 0, env["fa"], newdir)
    assert os.path.exists(os.path.join(newdir, "bun.trunc_R40.npz"))
    assert not [f for f in os.listdir(str(tmp_path)) if ".tmp" in f]
