"""Smoke tests of the robustness-set generators (bench/robustness/make_tb5.py, make_tb6.py) on
synthetic count arrays: trisomy injection ratios, artefact factors, never the tested
chromosome, sub-segment artefacts strictly inside their segment."""
import os
import sys

import numpy as np

BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BENCH, "robustness"))

import make_tb5  # noqa: E402
import make_tb6  # noqa: E402

CHROMS = [str(i) for i in range(1, 23)] + ["X", "Y"]


def _layout(per_seg=10, segs_per_chrom=2):
    chrom, seg, start = [], [], []
    s = 0
    for c in CHROMS:
        pos = 0
        for _ in range(segs_per_chrom):
            for j in range(per_seg):
                chrom.append(c)
                seg.append(s)
                start.append(pos)
                pos += 1000
            s += 1
    chrom = np.array(chrom)
    return chrom, np.array(seg), np.array(start), np.array(start) + 1000


def test_tb5_sample_trisomy_and_artefacts():
    chrom, seg, _, _ = _layout()
    n = np.full((3, chrom.size), 3000)
    aut = ~np.isin(chrom, ["X", "Y"])
    cand = sorted(set(seg[aut].tolist()))
    rng = np.random.RandomState(0)
    nn, regs, fs = make_tb5.tb5_sample(n, chrom, seg, cand, "T21", 3, None, rng)
    assert len(regs) == 3 and len(fs) == 3 and all(f in make_tb5.FACT for f in fs)
    assert all(chrom[seg == r][0] != "21" for r in regs)
    tot = nn.sum(axis=0).astype(float)
    clean = aut & ~np.isin(seg, regs)
    ratio = tot[chrom == "21"].mean() / tot[clean & (chrom != "21")].mean()
    assert abs(ratio - 1.5) < 0.03
    for r, f in zip(regs, fs):
        x = tot[seg == r].mean() / tot[clean & (chrom != "21")].mean()
        assert abs(x / f - 1) < 0.1
    nn2, _, _ = make_tb5.tb5_sample(n, chrom, seg, cand, "euploid", 0, 1e5,
                                    np.random.RandomState(1))
    assert abs(nn2.sum() - 1e5) < 2000


def test_tb6_sample_sub_segment():
    chrom, seg, start, end = _layout(per_seg=12)
    cen = np.zeros(chrom.size, bool)
    G = make_tb6.geometry(chrom, seg, start, end, cen)
    assert G["big"].size > 0 and not np.isin(chrom[np.isin(seg, G["big"])], ["13", "18", "21"]).any()
    n = np.full((2, chrom.size), 5000)
    nn, desc = make_tb6.tb6_sample(n, G, "T13", 2, 1, None, np.random.RandomState(3))
    assert len(desc) == 3
    tot = nn.sum(axis=0).astype(float)
    assert abs(tot[chrom == "13"].mean() / np.median(tot[G["aut"]]) - 1.5) < 0.05
    subs = [d for d in desc if d.startswith("sub:")]
    for d in subs:
        c, rng_ = d.split(":")[1], d.split(":")[2].split("*")[0]
        a, b = map(int, rng_.split("-"))
        cols = np.flatnonzero((chrom == c) & (start >= a) & (end <= b))
        assert 1 <= cols.size <= 3
        s = seg[cols[0]]
        idx = np.flatnonzero(seg == s)
        assert cols[0] > idx[0] and cols[-1] < idx[-1]       # interior
