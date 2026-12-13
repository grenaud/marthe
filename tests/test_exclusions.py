"""Per-build exclusion tables (data/exclude/<build>.tsv) and their use at prepare time:
positions are removed from the valid starts, segment breakpoints are unchanged, wholly excluded
segments disappear, the table is recorded in the bundle header and can be switched off."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_synth as S  # noqa: E402
from marthelib import genmap, genome, prepare  # noqa: E402

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BREAKS = {"1": [25_000], "2": [41_000]}
# chr2 p arm of the stub build is [0, 13779): wholly excluded -> its segment disappears
EXCL = [("1", 8_000, 12_345, "sat"), ("1", 11_000, 13_000, "acro_p"),
        ("1", 40_000, 47_000, "sat"), ("2", 0, 41_337 // 3, "acro_p"),
        ("X", 1_000, 3_000, "sat")]
KW = dict(threads=1, binsize=5_000, name_map={c: c for c in S.CHROMS}, lgrid_base=S.LGRID_BASE)


# ------------------------------------------------------------------ shipped tables

def test_shipped_tables_structure():
    b37, b38, t2t = (genome.load_build(n) for n in ("GRCh37", "GRCh38", "CHM13"))
    # GRCh37 is intentionally empty (hs37d5 bundle must stay bit-identical)
    assert b37.exclusions == []
    for b in (b38, t2t):
        acro = [r for r in b.exclusions if r[3] == "acro_p"]
        assert sorted(r[0] for r in acro) == ["13", "14", "15", "21", "22"]
        for c, s, e, _ in acro:
            assert s == 0 and e == b.centromere(c)[0]
        for c, s, e, _ in b.exclusions:
            assert 0 <= s < e <= b.lengths[c]
        assert b.exclusions_source["path"] == "data/exclude/%s.tsv" % b.name
        assert len(b.exclusions_source["md5"]) == 32
    assert {r[3] for r in b38.exclusions} == {"acro_p"}
    sat = [r for r in t2t.exclusions if r[3] == "satellite"]
    assert len(sat) > 100
    # large known HSat arrays are covered: 1q12 (HSat2/3), 9q12 (HSat3), 16q11.2 (HSat2)
    for c, pos in (("1", 130_000_000), ("9", 60_000_000), ("16", 45_000_000)):
        assert any(r[0] == c and r[1] <= pos < r[2] for r in sat), (c, pos)
    tot = sum(e - s for c in genome.CANON
              for s, e in genome.merge_intervals([(r[1], r[2]) for r in t2t.exclusions if r[0] == c]))
    assert 200e6 < tot < 300e6
    # 'ct' transition regions are kept: chr1 p-arm ct block 116.8-121.4 Mb is not excluded
    assert not any(r[0] == "1" and r[1] < 121_000_000 and r[2] > 117_000_000 for r in sat)


def test_shipped_tables_have_provenance_header():
    with open(os.path.join(CODE, "data", "exclude", "CHM13.tsv")) as fh:
        head = "".join(l for l in fh if l.startswith("#"))
    assert "chm13v2.0_censat_v2.1.bed" in head and "md5" in head and "ct" in head


def test_read_exclusions_and_errors(tmp_path):
    p = tmp_path / "x.tsv"
    p.write_text("#c\ts\te\tk\nchr2\t5\t10\tsat\textra\n1\t0\t3\tacro_p\n")
    rows = genome.read_exclusions(str(p), {"1": 100, "2": 100})
    assert rows == [("1", 0, 3, "acro_p"), ("2", 5, 10, "sat")]
    for bad in ("1\t5\t5\tk\n", "1\t-1\t5\tk\n", "1\t0\t101\tk\n", "chrZ\t0\t5\tk\n",
                "1\t0\t5\n", "1\ta\t5\tk\n"):
        p.write_text(bad)
        with pytest.raises(genome.GenomeError):
            genome.read_exclusions(str(p), {"1": 100})
    with pytest.raises(genome.GenomeError):
        genome.read_exclusions(str(tmp_path / "missing.tsv"))


def test_merge_intervals():
    assert genome.merge_intervals([(5, 8), (0, 3), (3, 4), (7, 10), (20, 21)]) == \
        [(0, 4), (5, 10), (20, 21)]
    assert genome.merge_intervals([]) == []


# ------------------------------------------------------------------ prepare

@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("excl"))
    fa, seqs = S.make_genome(d)
    uniq = S.make_unique_masks(seqs)
    paths = S.write_freq8(d, uniq, seqs)
    tracks = genmap.load_tracks(list(paths.values()), fa + ".fai")
    build = S.StubBuild()
    plain = prepare.build_bundle(fa, tracks, build, BREAKS, os.path.join(d, "plain"), **KW)
    excl = prepare.build_bundle(fa, tracks, build, BREAKS, os.path.join(d, "excl"),
                                exclusions=EXCL, exclusions_source=dict(path="test", md5="0"),
                                **KW)
    off = prepare.build_bundle(fa, tracks, build, BREAKS, os.path.join(d, "off"),
                               exclusions=EXCL, exclude=False, **KW)
    return dict(dir=d, fa=fa, seqs=seqs, uniq=uniq, tracks=tracks, build=build, plain=plain,
                excl=excl, off=off)


def _in_excl(c, p):
    return any(ec == c and s <= p < e for ec, s, e, _ in EXCL)


def test_stub_build_without_table_keeps_header(env):
    h = env["plain"].header
    assert "exclusions" not in h and env["plain"].exclusions is None
    assert not any("excluded_bp" in s or "excluded" in s for s in h["segments"])


def test_mask_bits_cleared_inside_exclusions(env):
    bun, uniq = env["excl"], env["uniq"]
    for c in bun.chroms:
        n = bun.lengths[c]
        off = np.array([S.in_mask(c, p) or _in_excl(c, p) for p in range(n)])
        for K in bun.ks:
            bits = np.unpackbits(bun.mask_bits(c, K))[:n].astype(bool)
            assert np.array_equal(bits, (uniq[K][c] == 1) & ~off)


def test_no_new_breakpoints(env):
    seg = lambda b: [(s["chrom"], s["start"], s["end"]) for s in b.header["segments"]]  # noqa: E731
    assert seg(env["excl"]) == seg(env["plain"])
    edges = {(c, x) for c, s, e, _ in EXCL for x in (s, e)}
    bps = {(s["chrom"], s["start"]) for s in env["plain"].header["segments"]} | \
          {(s["chrom"], s["end"]) for s in env["plain"].header["segments"]}
    # exclusion edges that are not already breakpoints do not become segment edges
    assert any(e not in bps for e in edges)


def test_wholly_excluded_segment_disappears(env):
    h = env["excl"].header
    s2 = [s for s in h["segments"] if s["chrom"] == "2" and s["start"] == 0][0]
    assert s2["excluded"] is True and s2["kept"] is False and s2["mappable_kbin"] == 0
    assert s2["excluded_bp"] == s2["end"] - s2["start"]
    assert not any(g["chrom"] == "2" and g["start"] == 0 for g in h["dropped_segments"])
    p2 = [s for s in env["plain"].header["segments"] if s["chrom"] == "2" and s["start"] == 0][0]
    assert p2["kept"] is True                         # it had bins without the table
    b = env["excl"].bins
    assert not np.any((b["chrom"] == "2") & (b["start"] < s2["end"]))
    s1 = [s for s in h["segments"] if s["chrom"] == "1" and s["start"] == 0][0]
    assert s1["excluded_bp"] == 13_000 - 8_000 and "excluded" not in s1 and s1["kept"]


def test_M_bruteforce_with_exclusions(env):
    bun = env["excl"]
    uniq = {K: {c: v.copy() for c, v in per.items()} for K, per in env["uniq"].items()}
    for c, s, e, _ in EXCL:
        for K in uniq:
            uniq[K][c][s:e] = 2
    ref = S.brute_M(env["seqs"], uniq, bun, levels=(0,))
    D = np.zeros_like(bun.M(0))
    for (s, b), v in ref[0].items():
        D[s, b] = v
    assert np.array_equal(D, bun.M(0))
    assert bun.bins["mappable"].sum() < env["plain"].bins["mappable"].sum()


def test_header_records_table_and_disable(env):
    x = env["excl"].header["exclusions"]
    assert x["enabled"] is True and x["source"] == dict(path="test", md5="0")
    assert x["n_rows"] == len(EXCL)
    assert ["1", 8_000, 13_000] in x["intervals"] and ["1", 40_000, 47_000] in x["intervals"]
    assert x["bp_total"] == 5_000 + 7_000 + 41_337 // 3 + 2_000
    assert x["bp_by_class"]["acro_p"] == 2_000 + 41_337 // 3
    json.dumps(x)
    o = env["off"].header["exclusions"]
    assert o["enabled"] is False and "intervals" not in o
    # disabled: same content as a build without a table
    for k in ("start", "end", "mappable"):
        assert np.array_equal(env["off"].bins[k], env["plain"].bins[k])
    assert np.array_equal(env["off"].M(0), env["plain"].M(0))
    for c in env["plain"].chroms:
        for K in env["plain"].ks:
            assert np.array_equal(env["off"].mask_bits(c, K), env["plain"].mask_bits(c, K))
    assert env["off"].fingerprint != env["plain"].fingerprint != env["excl"].fingerprint


def test_build_table_used_by_default_and_restricted_to_chroms(env, tmp_path):
    class B(S.StubBuild):
        exclusions = EXCL
        exclusions_source = dict(path="stub", md5="1")
    b = prepare.build_bundle(env["fa"], env["tracks"], B(), BREAKS, str(tmp_path / "b"),
                             chroms=["2"], **KW)
    x = b.header["exclusions"]
    assert x["source"]["path"] == "stub" and x["intervals"] == [["2", 0, 41_337 // 3]]
    b = prepare.build_bundle(env["fa"], env["tracks"], B(), BREAKS, str(tmp_path / "y"),
                             chroms=["Y"], **KW)
    assert "exclusions" not in b.header             # no rows on the chromosomes built


def test_cli_exclusion_args(tmp_path):
    import argparse
    sys.path.insert(0, CODE)
    import marthe
    b = genome.load_build("CHM13")
    ns = argparse.Namespace(no_exclude=False, exclude_table=None)
    assert marthe.exclusion_args(ns, b) == {}
    ns.no_exclude = True
    assert marthe.exclusion_args(ns, b) == dict(exclude=False)
    p = tmp_path / "t.tsv"
    p.write_text("1\t0\t100\tx\n")
    ns.exclude_table = str(p)
    with pytest.raises(marthe.UserError):
        marthe.exclusion_args(ns, b)
    ns.no_exclude = False
    kw = marthe.exclusion_args(ns, b)
    assert kw["exclusions"] == [("1", 0, 100, "x")] and kw["exclusions_source"]["md5"]
    p.write_text("1\t0\t999999999\tx\n")
    with pytest.raises(marthe.UserError):
        marthe.exclusion_args(ns, b)
    args = marthe.build_parser().parse_args(["prepare", "--ref", "r.fa", "--no-exclude"])
    assert args.no_exclude is True and args.exclude_table is None
