"""Tests for marthelib.genome: build detection, cytobands, arms, masks, region expressions.

Optional reference FASTA files (each with its .fai next to it); the tests that need one are
skipped when its variable is unset or the file is missing:
  $MARTHE_REF_GRCH37   hs37d5.fa (GRCh37 with decoys, 1000 Genomes phase 2)
  $MARTHE_REF_GRCH38   GRCh38 without ALT contigs, UCSC names (chr1 ...)
  $MARTHE_REF_CHM13    T2T-CHM13 v2.0 with GenBank names (CP068277.2 ...)
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from marthelib import genome as g  # noqa: E402

CANON = g.CANON
# build -> FASTA (empty when the variable is unset)
FASTA = {b: os.environ.get("MARTHE_REF_" + b.upper(), "") for b in ("GRCh37", "GRCh38", "CHM13")}
REFS = {b: (fa + ".fai" if fa else "") for b, fa in FASTA.items()}   # build -> .fai
T2T_NAMES = dict(zip(CANON, ["CP0682%02d.2" % (78 - i) for i in range(1, 23)] + ["CP068255.2", "CP086569.2"]))


def _sq(build, namer, extra=None):
    b = g.load_build(build)
    d = {namer(c): b.lengths[c] for c in CANON}
    d.update(extra or {})
    return d


def _check_map(build, name_map, namer):
    assert name_map == {namer(c): c for c in CANON}


# ---------------------------------------------------------------------------
# shipped tables
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", g.BUILD_NAMES)
def test_lengths_unique_and_complete(name):
    b = g.load_build(name)
    assert sorted(b.lengths) == sorted(CANON)
    assert len(set(b.lengths.values())) == 24


def test_chr1_lengths():
    assert g.load_build("GRCh37").lengths["1"] == 249250621
    assert g.load_build("GRCh38").lengths["1"] == 248956422
    assert g.load_build("CHM13").lengths["1"] == 248387328


def test_build_name_aliases():
    for alias, canon in [("hg19", "GRCh37"), ("hs37d5", "GRCh37"), ("hg38", "GRCh38"), ("t2t", "CHM13"),
                         ("hs1", "CHM13"), ("GRCh38", "GRCh38")]:
        assert g.load_build(alias).name == canon
    with pytest.raises(g.GenomeError):
        g.load_build("mm10")


@pytest.mark.parametrize("name", g.BUILD_NAMES)
def test_shipped_lengths_match_fai(name):
    if not REFS[name] or not os.path.exists(REFS[name]):
        pytest.skip("fai not available ($MARTHE_REF_%s)" % name.upper())
    fai = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(REFS[name])}
    b = g.load_build(name)
    for c in CANON:
        assert fai[b.fasta_names[c]] == b.lengths[c]


@pytest.mark.parametrize("name", g.BUILD_NAMES)
def test_cytobands_tile_chromosomes(name):
    b = g.load_build(name)
    for c in CANON:
        rows = b.bands(c)
        assert rows[0][1] == 0
        assert rows[-1][2] == b.lengths[c]
        for r0, r1 in zip(rows, rows[1:]):
            assert r0[2] == r1[1]
        assert all(r[1] < r[2] for r in rows)
        assert sum(1 for r in rows if r[4] == "acen") >= 2


# ---------------------------------------------------------------------------
# arms / centromeres
# ---------------------------------------------------------------------------
# centromere (acen union) must fall into these windows (Mb); values from UCSC cytoBand
CEN_RANGES = {
    "GRCh37": {"1": (121.0, 129.5), "9": (46.5, 51.0), "13": (16.0, 20.0), "21": (10.5, 15.0),
               "X": (57.5, 63.5), "Y": (11.0, 14.0)},
    "GRCh38": {"1": (121.0, 126.0), "9": (41.5, 46.0), "13": (16.0, 19.5), "21": (10.5, 13.5),
               "X": (57.5, 64.0), "Y": (10.0, 11.0)},
    "CHM13": {"1": (121.0, 127.0), "9": (44.0, 48.0), "13": (15.0, 18.5), "21": (10.5, 12.0),
              "X": (57.0, 61.5), "Y": (10.0, 11.5)},
}


@pytest.mark.parametrize("name", g.BUILD_NAMES)
def test_centromere_positions(name):
    b = g.load_build(name)
    for c, (lo, hi) in CEN_RANGES[name].items():
        s, e = b.centromere(c)
        assert lo * 1e6 <= s < e <= hi * 1e6, (name, c, s, e)


@pytest.mark.parametrize("name", g.BUILD_NAMES)
def test_arms_partition(name):
    b = g.load_build(name)
    for c in CANON:
        ps, pe = b.arms[c]["p"]
        qs, qe = b.arms[c]["q"]
        cs, ce = b.centromere(c)
        assert (ps, pe) == (0, cs) and (qs, qe) == (ce, b.lengths[c])
        assert 0 < pe < qs < qe
        assert b.arm_of(c, pe - 1) == "p" and b.arm_of(c, cs) == "cen" and b.arm_of(c, qs) == "q"
    # metacentric vs acrocentric
    assert b.arms["1"]["p"][1] > 100e6
    for c in ("13", "14", "15", "21", "22"):
        assert b.arms[c]["p"][1] < 20e6


# ---------------------------------------------------------------------------
# sex chromosome masks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", g.BUILD_NAMES)
def test_masks_structure(name):
    b = g.load_build(name)
    labels = set(l for _, _, _, l in b.masks)
    assert labels == {"PAR1", "PAR2", "XTR"}
    for c, s, e, l in b.masks:
        assert c in ("X", "Y") and 0 <= s < e <= b.lengths[c]
    for c in ("X", "Y"):
        par1 = b.mask_intervals(c, ["PAR1"])
        par2 = b.mask_intervals(c, ["PAR2"])
        assert len(par1) == 1 and par1[0][0] == 0
        assert len(par2) == 1 and par2[0][1] == b.lengths[c]
        assert par1[0][1] < par2[0][0]
        assert b.mask_intervals(c, ["XTR"])
        assert all(s > par1[0][1] and e < par2[0][0] for s, e, _ in b.mask_intervals(c, ["XTR"]))


def test_known_par_coordinates():
    b37, b38, t2t = g.load_build("GRCh37"), g.load_build("GRCh38"), g.load_build("CHM13")
    assert b37.mask_intervals("X", ["PAR1"])[0][:2] == (0, 2699520)
    assert b37.mask_intervals("X", ["PAR2"])[0][:2] == (154931043, 155270560)
    assert b37.mask_intervals("Y", ["PAR1"])[0][:2] == (0, 2649520)
    assert b37.mask_intervals("Y", ["PAR2"])[0][:2] == (59034049, 59373566)
    assert b38.mask_intervals("X", ["PAR1"])[0][1] == 2781479
    assert b38.mask_intervals("Y", ["PAR2"])[0][0] == 56887902
    assert t2t.mask_intervals("X", ["PAR1"])[0][1] == 2394410
    assert t2t.mask_intervals("Y", ["PAR2"])[0][:2] == (62122809, 62460029)


def test_hs37d5_y_par_is_n_masked():
    fa = FASTA["GRCh37"]
    if not fa or not os.path.exists(fa):
        pytest.skip("hs37d5 not available ($MARTHE_REF_GRCH37)")
    pysam = pytest.importorskip("pysam")
    f = pysam.FastaFile(fa)
    b = g.load_build("GRCh37")
    for s, e, _ in b.mask_intervals("Y", ["PAR1", "PAR2"]):
        assert set(f.fetch("Y", s, e).upper()) == {"N"}
    # X PAR is not masked
    s, e, _ = b.mask_intervals("X", ["PAR1"])[0]
    assert f.fetch("X", 1000000, 1000100).upper() != "N" * 100


def test_hg38_par_x_y_identical():
    fa = FASTA["GRCh38"]
    if not fa or not os.path.exists(fa):
        pytest.skip("hg38 not available")
    pysam = pytest.importorskip("pysam")
    f = pysam.FastaFile(fa)
    assert f.fetch("chrX", 1000000, 1005000) == f.fetch("chrY", 1000000, 1005000)
    assert f.fetch("chrX", 155800000, 155805000) == f.fetch("chrY", 155800000 - 98813480, 155805000 - 98813480)


# ---------------------------------------------------------------------------
# detect_build
# ---------------------------------------------------------------------------
def test_detect_hs37d5_names():
    sq = _sq("GRCh37", lambda c: c, {"MT": 16569, "GL000207.1": 4262, "GL000226.1": 15008, "hs37d5": 35477943})
    b, nm = g.detect_build(sq)
    assert b.name == "GRCh37"
    _check_map("GRCh37", nm, lambda c: c)


def test_detect_hg19_chr_prefixed():
    sq = _sq("GRCh37", lambda c: "chr" + c, {"chrM": 16571, "chr6_apd_hap1": 4622290, "chrUn_gl000211": 166566})
    b, nm = g.detect_build(sq)
    assert b.name == "GRCh37"
    _check_map("GRCh37", nm, lambda c: "chr" + c)


def test_detect_hg38_chr_prefixed():
    b, nm = g.detect_build(_sq("GRCh38", lambda c: "chr" + c, {"chrM": 16569}))
    assert b.name == "GRCh38"
    _check_map("GRCh38", nm, lambda c: "chr" + c)


def test_detect_hg38_with_alts():
    extra = {"chr1_KI270762v1_alt": 354444, "chr1_KI270706v1_random": 175055, "chrUn_KI270302v1": 2274,
             "chrEBV": 171823, "chrM": 16569, "HLA-A*01:01:01:01": 3503, "chr19_KI270938v1_alt": 1066800}
    b, nm = g.detect_build(_sq("GRCh38", lambda c: "chr" + c, extra))
    assert b.name == "GRCh38"
    _check_map("GRCh38", nm, lambda c: "chr" + c)
    assert len(nm) == 24


def test_detect_chm13_genbank_names():
    b, nm = g.detect_build(_sq("CHM13", lambda c: T2T_NAMES[c], {"CP068254.1": 16569}))
    assert b.name == "CHM13"
    _check_map("CHM13", nm, lambda c: T2T_NAMES[c])
    assert nm["CP068277.2"] == "1" and nm["CP068255.2"] == "X" and nm["CP086569.2"] == "Y"


def test_detect_chm13_ucsc_names():
    b, nm = g.detect_build(_sq("CHM13", lambda c: "chr" + c))
    assert b.name == "CHM13"


def test_detect_unusual_names_by_length_only():
    b, nm = g.detect_build(_sq("GRCh38", lambda c: "contig_%s_x" % c))
    assert b.name == "GRCh38" and nm["contig_7_x"] == "7"


def test_detect_order_independent():
    sq = _sq("GRCh37", lambda c: c)
    rev = dict(reversed(list(sq.items())))
    assert g.detect_build(rev)[1] == g.detect_build(sq)[1]


def test_detect_mismatching_header_error():
    sq = _sq("GRCh37", lambda c: c)
    sq["7"] += 1
    with pytest.raises(g.GenomeError) as ei:
        g.detect_build(sq)
    msg = str(ei.value)
    assert "GRCh37" in msg and "7" in msg and "none of the supported builds" in msg


def test_detect_old_build_error():
    ncbi36 = {"1": 247249719, "2": 242951149, "3": 199501827, "X": 154913754, "Y": 57772954}
    with pytest.raises(g.GenomeError):
        g.detect_build(ncbi36)
    with pytest.raises(g.GenomeError):
        g.detect_build({})


def test_detect_chm13_v1_without_y():
    sq = _sq("CHM13", lambda c: "chr" + c)
    del sq["chrY"]
    with pytest.raises(g.GenomeError) as ei:
        g.detect_build(sq)
    assert "v1" in str(ei.value) or "no chrY" in str(ei.value)


def test_detect_name_length_contradiction():
    sq = _sq("GRCh38", lambda c: "chr" + c)
    sq["chr1"], sq["chr2"] = sq["chr2"], sq["chr1"]
    with pytest.raises(g.GenomeError):
        g.detect_build(sq)


def test_detect_ambiguous_duplicate_length():
    sq = _sq("GRCh38", lambda c: "contigA_" + c)
    sq["contigB_21"] = sq["contigA_21"]
    with pytest.raises(g.GenomeError):
        g.detect_build(sq)


def test_detect_duplicate_length_resolved_by_name():
    sq = _sq("GRCh38", lambda c: "chr" + c)
    sq["decoy_same_length_as_chr21"] = sq["chr21"]
    b, nm = g.detect_build(sq)
    assert nm["chr21"] == "21" and "decoy_same_length_as_chr21" not in nm


@pytest.mark.parametrize("name", g.BUILD_NAMES)
def test_detect_real_fai(name):
    if not REFS[name] or not os.path.exists(REFS[name]):
        pytest.skip("fai not available ($MARTHE_REF_%s)" % name.upper())
    sq = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(REFS[name])}
    b, nm = g.detect_build(sq)
    assert b.name == name and len(nm) == 24


# ---------------------------------------------------------------------------
# resolve_region
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def b37():
    return g.load_build("GRCh37")


def test_resolve_whole_chromosome(b37):
    assert g.resolve_region(b37, "21") == ("21", 0, 48129895)
    assert g.resolve_region(b37, "chrX") == ("X", 0, 155270560)
    assert g.resolve_region(b37, "y") == ("Y", 0, 59373566)


def test_resolve_arms(b37):
    assert g.resolve_region(b37, "5p") == ("5", 0, 46100000)
    assert g.resolve_region(b37, "22q") == ("22", 17900000, 51304566)
    assert g.resolve_region(b37, "Xp") == ("X", 0, 58100000)
    assert g.resolve_region(b37, "5:p") == g.resolve_region(b37, "5p")
    assert g.resolve_region(b37, "5:q") == g.resolve_region(b37, "5q")


def test_resolve_bands(b37):
    assert g.resolve_region(b37, "7q11.23") == ("7", 72200000, 77500000)
    assert g.resolve_region(b37, "17p13.3") == ("17", 0, 3300000)
    assert g.resolve_region(b37, "1q21.1") == ("1", 142600000, 147000000)
    assert g.resolve_region(b37, "4p16.3") == ("4", 0, 4500000)
    assert g.resolve_region(b37, "5:p15.2") == ("5", 9800000, 15000000)


def test_resolve_band_covers_subbands(b37):
    # 22q11.2 = q11.21 + q11.22 + q11.23 ; 5p15 = p15.1 .. p15.33
    assert g.resolve_region(b37, "22q11.2") == ("22", 17900000, 25900000)
    parts = [g.resolve_region(b37, "22q11.2%d" % i) for i in (1, 2, 3)]
    assert (parts[0][1], parts[-1][2]) == (17900000, 25900000)
    assert g.resolve_region(b37, "5p15") == ("5", 0, 18400000)
    # q11 on chr7 covers q11.1 .. q11.23 but not q21
    assert g.resolve_region(b37, "7q11") == ("7", 59900000, 77500000)
    # a coarse band is the union of the entries beneath it, for every band of every build
    for name in g.BUILD_NAMES:
        b = g.load_build(name)
        c = "12"
        for band in {r[3].split(".")[0] for r in b.bands(c)}:
            sub = [r for r in b.bands(c) if r[3].startswith(band)]
            assert g.resolve_region(b, c + band) == (c, min(r[1] for r in sub), max(r[2] for r in sub))


def test_resolve_ranges(b37):
    assert g.resolve_region(b37, "5:pter-p15.2") == ("5", 0, 15000000)
    assert g.resolve_region(b37, "5:p15.2-pter") == ("5", 0, 15000000)
    assert g.resolve_region(b37, "15:q11-q13") == ("15", 19000000, 33600000)
    assert g.resolve_region(b37, "15q11-q13") == ("15", 19000000, 33600000)
    assert g.resolve_region(b37, "18:q11.2-qter") == ("18", 19000000, 78077248)
    assert g.resolve_region(b37, "3:pter-qter") == ("3", 0, 198022430)
    assert g.resolve_region(b37, "1:p-q") == ("1", 0, 249250621)
    s, e = b37.centromere("3")
    assert g.resolve_region(b37, "3:cen") == ("3", s, e)
    assert g.resolve_region(b37, "3:p11-q11") [1] <= s


def test_resolve_explicit_coordinates(b37):
    assert g.resolve_region(b37, "1:142600001-147000000") == ("1", 142600000, 147000000)
    assert g.resolve_region(b37, "chr22:1-15062592") == ("22", 0, 15062592)
    assert g.resolve_region(b37, "X:1,000-2,000") == ("X", 999, 2000)
    assert g.resolve_region(b37, "7:5-5") == ("7", 4, 5)


@pytest.mark.parametrize("expr", ["", "foo", "23", "0", "5r", "5q99", "5:pter", "5:q11-", "5:xx-q11",
                                  "1:200-100", "1:0-10", "1:1-300000000", "Zp", "5:p-q-p"])
def test_resolve_errors(b37, expr):
    with pytest.raises(g.GenomeError):
        g.resolve_region(b37, expr)


def test_resolve_accepts_build_name():
    assert g.resolve_region("hg19", "7q11.23") == ("7", 72200000, 77500000)


def test_resolve_other_builds():
    b38 = g.load_build("GRCh38")
    c, s, e = g.resolve_region(b38, "7q11.23")
    assert c == "7" and 72e6 < s < 75e6 and 76e6 < e < 78e6
    t2t = g.load_build("CHM13")
    c, s, e = g.resolve_region(t2t, "22q")
    assert e == t2t.lengths["22"]
    assert g.resolve_region(t2t, "1:1-100") == ("1", 0, 100)
    with pytest.raises(g.GenomeError):
        g.resolve_region(t2t, "1:1-300000000")


def test_arm_plus_cen_plus_arm_is_chromosome():
    for name in g.BUILD_NAMES:
        b = g.load_build(name)
        for c in ("1", "9", "17", "21", "X", "Y"):
            p = g.resolve_region(b, c + "p")
            q = g.resolve_region(b, c + "q")
            cs, ce = b.centromere(c)
            assert (p[1], p[2], q[1], q[2]) == (0, cs, ce, b.lengths[c])


def test_split_dosage_suffix():
    assert g.split_dosage_suffix("22qD") == ("22q", 1)
    assert g.split_dosage_suffix("5pd") == ("5p", -1)
    assert g.split_dosage_suffix("XDD") == ("X", 2)
    assert g.split_dosage_suffix("1:142600001-147000000d") == ("1:142600001-147000000", -1)
    assert g.split_dosage_suffix("5:pter-p15.2d") == ("5:pter-p15.2", -1)
    assert g.split_dosage_suffix("21") == ("21", 0)
    assert g.split_dosage_suffix("Y") == ("Y", 0)
