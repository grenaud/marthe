"""pytest for chasm_threshold.py: the 4-significant-digit autoP / scaP flags of benchmark tables
up to marthe 2.0.1 and the full-precision ones written since are both bounded correctly.
Run:  nice -n 19 /home/ctools/bin/python3 -m pytest -q test_chasm_threshold.py"""
import doctest
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chasm_threshold as CT  # noqa: E402

COLS = ["method", "truth", "call", "correct", "confident", "posterior_of_call", "flags"]


def test_doctests():
    assert doctest.testmod(CT).failed == 0


def _table(tmp_path, rows):
    p = tmp_path / "bench.tsv"
    p.write_text("\n".join("\t".join(r) for r in [COLS] + rows) + "\n")
    return str(p)


def _row(pa, ps, poc, confident="1"):
    return ["ChASM", "XY", "XY", "1", confident, poc, "autoP=%s;scaP=%s" % (pa, ps)]


def test_legacy_and_full_precision_flags(tmp_path):
    d = CT.load(_table(tmp_path, [
        _row("0.99", "1", "0.99"),                      # %.4g: 0.98995 .. 0.99005, undecided
        _row("0.9976", "1", "0.9976"),                  # %.4g: confident at 0.99
        _row("0.98996", "1.0", "0.98996"),              # repr: below 0.99
        _row("0.9900400000000001", "1.0", "0.99004"),   # repr: at least 0.99
        _row("1.0", "0.9899999999999999", "0.99"),      # repr: just below 0.99
        _row("0.9", "0.94996", "0.854964", "0"),        # repr: not confident at 0.95 either
    ]), "t")
    conf, und = CT.confident(d, 0.99)
    assert list(conf) == [False, True, False, True, False, False]
    assert list(und) == [True, False, False, False, False, False]
    # full-precision values: intervals of (practically) zero width
    assert (d["pa_hi"] - d["pa_lo"]).iloc[2] < 1e-5
    assert (d["ps_hi"] - d["ps_lo"]).iloc[4] < 1e-15
    t = CT.summarize(d)
    r = t[t["truth"] == "all"].iloc[0]
    assert r["confident_0.99"] == 2 and r["undecided_0.99"] == 1 and r["confident_0.95"] == 5


def test_missing_flags_are_not_confident(tmp_path):
    d = CT.load(_table(tmp_path, [["ChASM", "XY", "XY", "1", "0", "NA", "unusual"]]), "t")
    conf, und = CT.confident(d, 0.99)
    assert not conf.iloc[0] and not und.iloc[0]
