"""Tests for marthelib.config (uses a stub Build and resolver, not genome.py).

Optional input: $MARTHE_KARYOKAN_CFG, the homosapiens_hg19.cfg of the original karyokan code
(test_old_hg19_config_parses is skipped when it is unset or missing).
"""

import os
import sys
import textwrap

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from marthelib import config as cfg  # noqa: E402
from marthelib.config import ConfigError  # noqa: E402

GRCH37 = {"1": 249250621, "2": 243199373, "3": 198022430, "4": 191154276, "5": 180915260,
          "6": 171115067, "7": 159138663, "8": 146364022, "9": 141213431, "10": 135534747,
          "11": 135006516, "12": 133851895, "13": 115169878, "14": 107349540,
          "15": 102531392, "16": 90354753, "17": 81195210, "18": 78077248, "19": 59128983,
          "20": 63025520, "21": 48129895, "22": 51304566, "X": 155270560, "Y": 59373566}
ACRO_CEN = {"13": 17900000, "14": 17600000, "15": 19000000, "21": 13200000, "22": 14700000}
BANDS = {  # band expression -> (canon, start, end), 0-based half-open
    "5:pter-p15.2": ("5", 0, 15000000),
    "7q11.23": ("7", 72200000, 77500000),
    "17p13.3": ("17", 0, 3300000),
}


class StubBuild:
    """Minimal Build with the attributes config.py relies on."""

    def __init__(self, name="GRCh37"):
        self.name = name
        self.lengths = dict(GRCH37)
        self.arms = {}
        for c, n in self.lengths.items():
            cen = ACRO_CEN.get(c, int(n * 0.4))
            self.arms[c] = {"p": (0, cen), "q": (cen, n)}
        self.masks = [("X", 60000, 2699520, "PAR1"), ("Y", 10000, 2649520, "PAR1"),
                      ("X", 154931043, 155260560, "PAR2"), ("Y", 59034049, 59363566, "PAR2"),
                      ("X", 88400000, 92000000, "XTR"), ("Y", 2900000, 6600000, "XTR")]
        self.cytobands = []


def stub_resolve(build, expr):
    """Resolver following the genome.resolve_region contract on a few forms."""
    if expr in BANDS:
        return BANDS[expr]
    if ":" in expr:
        chrom, rng = expr.split(":")
        s, e = rng.replace(",", "").split("-")
        return chrom, int(s) - 1, int(e)
    if expr in build.lengths:
        return expr, 0, build.lengths[expr]
    if expr[:-1] in build.lengths and expr[-1] in "pq":
        s, e = build.arms[expr[:-1]][expr[-1]]
        return expr[:-1], s, e
    raise ValueError("cannot resolve %r" % expr)


@pytest.fixture
def build():
    return StubBuild()


def write(tmp_path, text, name="k.cfg"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text))
    return str(p)


def parse(path, build):
    return cfg.parse_config(path, build, resolver=stub_resolve)


BASIC = """\
# leading comment (the old parser looped forever here)
autosomes: 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22   # comment
sex: X Y
unaffectedfemale: X X 0.5   # female
unaffectedmale: X Y 0.5

# trisomies
Down: a 21D 0.001          # 1/1000
Cri-du-chat: a 5:pter-p15.2d 2e-5
Williams: a 7q11.23d 6.6e-5
klinefelter: M XD 0.00153846153
Turner: F Xd 0.0004
XXX: F XD 0.001
XXYY: M XD YD 3.3e-5
XXXY: M XDD 2e-5
Jacobs:M YD 0.001
"""


def by_name(conds):
    return {c.name: c for c in conds}


def test_basic_parse_names_sex_split_and_order(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    names = [c.name for c in conds]
    assert names[:2] == ["unaffectedfemale", "unaffectedmale"]
    assert names[2:8] == ["Down_m", "Down_f", "Cri_du_chat_m", "Cri_du_chat_f",
                          "Williams_m", "Williams_f"]
    assert len(conds) == 2 + 2 * 3 + 6
    d = by_name(conds)
    assert d["Down_m"].sex == "M" and d["Down_f"].sex == "F"
    assert d["Down_m"].changes == [("21", 0, GRCH37["21"], 1)]
    assert d["Cri_du_chat_f"].changes == [("5", 0, 15000000, -1)]
    assert d["Williams_m"].changes == [("7", 72200000, 77500000, -1)]
    assert d["XXXY"].changes == [("X", 0, GRCH37["X"], 2)]
    assert d["Jacobs"].sex == "M" and d["Jacobs"].changes == [("Y", 0, GRCH37["Y"], 1)]
    assert all(c.kind == "config" for c in conds)
    assert [c.is_unaffected for c in conds].count(True) == 2


def test_priors_incidence_times_sex_fraction(tmp_path, build):
    """Autosomal conditions at incidence x P(sex) per sex; M/F conditions at incidence x P(their
    sex) too (incidence per birth of that sex; the old code, and marthe until 2026-12-15, gave
    them the incidence itself); the unaffected karyotype of each sex keeps the rest."""
    conds = parse(write(tmp_path, BASIC), build)
    d = by_name(conds)
    assert sum(c.prior for c in conds) == pytest.approx(1.0, abs=1e-14)
    assert d["Down_m"].prior == pytest.approx(0.0005, rel=1e-14)
    assert d["Down_f"].prior == pytest.approx(0.0005, rel=1e-14)
    assert d["klinefelter"].prior == 0.00153846153 * 0.5
    assert d["Turner"].prior == 0.0004 * 0.5 and d["Jacobs"].prior == 0.001 * 0.5
    male_conds = 0.5 * (0.001 + 2e-5 + 6.6e-5) + 0.5 * (0.00153846153 + 3.3e-5 + 2e-5 + 0.001)
    female_conds = 0.5 * (0.001 + 2e-5 + 6.6e-5) + 0.5 * (0.0004 + 0.001)
    assert d["unaffectedmale"].prior == pytest.approx(0.5 - male_conds, rel=1e-12)
    assert d["unaffectedfemale"].prior == pytest.approx(0.5 - female_conds, rel=1e-12)
    for sex in "FM":
        assert sum(c.prior for c in conds if c.sex == sex) == pytest.approx(0.5, rel=1e-12)


def test_unaffected_priors_rescaled(tmp_path, build):
    text = BASIC.replace("X X 0.5", "X X 0.3").replace("X Y 0.5", "X Y 0.1")
    conds = parse(write(tmp_path, text), build)
    assert sum(c.prior for c in conds) == pytest.approx(1.0, abs=1e-14)
    assert by_name(conds)["Down_f"].prior == pytest.approx(0.001 * 0.75)
    assert sum(c.prior for c in conds if c.sex == "F") == pytest.approx(0.75)
    # M/F conditions are scaled by the (rescaled) fraction of their own sex
    assert by_name(conds)["Turner"].prior == pytest.approx(0.0004 * 0.75, rel=1e-15)
    assert by_name(conds)["klinefelter"].prior == pytest.approx(0.00153846153 * 0.25, rel=1e-15)


def test_header_optional_and_any_order(tmp_path, build):
    text = """\
    Down: a 21D 0.001
    unaffectedmale: X Y 0.5
    # comment between lines
    unaffectedfemale: X X 0.5
    """
    conds = parse(write(tmp_path, text), build)
    assert [c.name for c in conds] == ["unaffectedfemale", "unaffectedmale", "Down_m", "Down_f"]


def test_comment_handling(tmp_path, build):
    text = """\
    #only comments up here
    #    and here
    Down: a 21D 0.001#no space before comment
       # indented comment

    22q13_deletion:a 22:37600001-51304566d 0.0000012     # no space after colon
    build: hg19
    """
    conds = parse(write(tmp_path, text), build)
    d = by_name(conds)
    assert d["Down_f"].prior == pytest.approx(0.0005)
    assert d["22q13_deletion_m"].changes == [("22", 37600000, 51304566, -1)]


def test_dosage_values(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    bins = {"chrom": np.array(["21", "1", "X", "Y", "7", "7"]),
            "start": np.array([20000000, 0, 10000000, 10000000, 72200000, 77500000]),
            "end": np.array([30000000, 1000000, 20000000, 20000000, 77500000, 80000000])}
    D = cfg.dosage_matrix(conds, bins)
    d = {c.name: D[i] for i, c in enumerate(conds)}
    np.testing.assert_array_equal(d["unaffectedfemale"], [1, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(d["unaffectedmale"], [1, 1, 0.5, 0.5, 1, 1])
    np.testing.assert_array_equal(d["Down_f"], [1.5, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(d["Down_m"], [1.5, 1, 0.5, 0.5, 1, 1])
    np.testing.assert_array_equal(d["klinefelter"], [1, 1, 1, 0.5, 1, 1])
    np.testing.assert_array_equal(d["Turner"], [1, 1, 0.5, 0, 1, 1])
    np.testing.assert_array_equal(d["XXX"], [1, 1, 1.5, 0, 1, 1])
    np.testing.assert_array_equal(d["XXYY"], [1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(d["XXXY"], [1, 1, 1.5, 0.5, 1, 1])
    np.testing.assert_array_equal(d["Jacobs"], [1, 1, 0.5, 1, 1, 1])
    np.testing.assert_array_equal(d["Williams_f"], [1, 1, 1, 0, 0.5, 1])


def test_dosage_matrix_rejects_straddling_bins(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    bins = {"chrom": np.array(["7"]), "start": np.array([70000000]), "end": np.array([75000000])}
    with pytest.raises(AssertionError):
        cfg.dosage_matrix(conds, bins)


def test_breakpoints(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    bp = cfg.breakpoints(conds, build)
    assert set(bp) == set(GRCH37)
    assert bp["7"] == sorted({0, build.arms["7"]["p"][1], 72200000, 77500000, GRCH37["7"]})
    assert {60000, 2699520, 88400000, 92000000, 154931043, 155260560} <= set(bp["X"])
    assert bp["5"][0] == 0 and 15000000 in bp["5"] and bp["5"][-1] == GRCH37["5"]
    assert all(b == sorted(set(b)) for b in bp.values())


def test_explicit_coordinates_need_matching_build(tmp_path, build):
    body = "Distal18q: a 18:19000001-78077248d 0.000025\n"
    with pytest.raises(ConfigError, match="build"):
        parse(write(tmp_path, body), build)
    with pytest.raises(ConfigError, match="GRCh38"):
        parse(write(tmp_path, "build: GRCh38\n" + body), build)
    for alias in ("GRCh37", "hg19", "hs37d5", "b37"):
        conds = parse(write(tmp_path, "build: %s\n" % alias + body), build)
        assert by_name(conds)["Distal18q_f"].changes == [("18", 19000000, 78077248, -1)]


@pytest.mark.parametrize("line,msg", [
    ("Bad: a XD 0.001", "not an autosome"),
    ("Bad: M 21D 0.001", "not a sex chromosome"),
    ("Bad: a 21 0.001", "must end with d"),
    ("Bad: a 21dD 0.001", "must end with d"),
    ("Bad: a 21D 1.5", "not in"),
    ("Bad: a 21D abc", "not a probability"),
    ("Bad: z 21D 0.001", "class must be"),
    ("Bad: a 0.001", "class"),
    ("Bad a 21D 0.001", "colon"),
    ("Bad: F Yd 0.001", "copies"),
    ("Bad: a 21D 1.0", "no prior"),
    ("Bad: a 21D 0.001\nBad: a 18D 0.001", "duplicate"),
    ("Bad: a 25D 0.001", "resolve"),
])
def test_parse_errors(tmp_path, build, line, msg):
    with pytest.raises(ConfigError, match=msg):
        parse(write(tmp_path, line + "\n"), build)


def test_old_hg19_config_parses(tmp_path, build):
    # $MARTHE_KARYOKAN_CFG: karyokan/config/homosapiens_hg19.cfg of the original karyokan code
    old = os.environ.get("MARTHE_KARYOKAN_CFG", "")
    if not old or not os.path.exists(old):
        pytest.skip("old config not available ($MARTHE_KARYOKAN_CFG)")
    with open(old) as fh:
        text = "build: hg19\n" + fh.read()
    conds = parse(write(tmp_path, text), build)
    assert len(conds) == 47
    assert sum(c.prior for c in conds) == pytest.approx(1.0, abs=1e-14)
    names = {c.name for c in conds}
    assert {"Wolf_Hirschhorn_m", "Angelman_Prader_Willi_f", "klinefelter", "Jacobs"} <= names


def test_add_arm_conditions(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    arm_map = {(c, a): 30_000_000 for c in cfg.AUTOSOMES for a in "pq"}
    for c in ("13", "14", "15", "21", "22"):
        arm_map[(c, "p")] = 0
    arm_map[("1", "q")] = 4_999_999
    out = cfg.add_arm_conditions(conds, build, 1e-5, arm_map)
    assert len(conds) == 14                                  # input untouched
    arms = [c for c in out if c.kind == "arm"]
    # 22 autosomes x 2 arms - 5 acrocentric p - 1q = 38 arms, x gain/loss x sex,
    # minus 21q gain (= Down) for each sex
    assert len(arms) == 38 * 4 - 2
    d = by_name(out)
    assert "arm_21q_gain_m" not in d and "arm_21q_loss_m" in d
    assert d["arm_5p_loss_f"].changes == [("5", 0, build.arms["5"]["p"][1], -1)]
    assert d["arm_5p_loss_f"].prior == pytest.approx(0.5e-5)
    assert d["arm_5p_loss_f"].sex == "F"
    assert sum(c.prior for c in out) == pytest.approx(1.0, abs=1e-14)
    for sex in "FM":
        assert sum(c.prior for c in out if c.sex == sex) == pytest.approx(0.5, rel=1e-12)
    assert d["unaffectedfemale"].prior == pytest.approx(
        by_name(conds)["unaffectedfemale"].prior - 0.5e-5 * (38 * 2 - 1), rel=1e-12)


def test_reference_indices_and_log_priors(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    ref = cfg.reference_indices(conds)
    d = {c.name: i for i, c in enumerate(conds)}
    assert ref[d["unaffectedfemale"]] == d["unaffectedmale"]
    assert ref[d["unaffectedmale"]] == d["unaffectedfemale"]
    assert ref[d["klinefelter"]] == d["unaffectedmale"]
    assert ref[d["Down_f"]] == d["unaffectedfemale"]
    assert cfg.unaffected_indices(conds) == (0, 1)
    lp = cfg.log_priors(conds)
    assert np.exp(lp).sum() == pytest.approx(1.0)
