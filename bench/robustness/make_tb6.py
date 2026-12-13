#!/usr/bin/env python3
"""TB6 robustness set: SUB-SEGMENT artefacts (design 7c; robust/SPEC.md section 0.3).

Artefacts cover 1-3 contiguous non-acen bins in the interior of large autosomal segments (>= 8
model bins, not on 13/18/21), factors {0.02, 0.3, 2.5, 5}; optionally plus whole-segment
artefacts {0.02, 0.3, 2.5}.  Sources: simM01 (0.1x simulation) and HGDP00868 thinned to 1e6;
euploid, T21, T13 (trisomy injected by thinning, as review_tmp/make_inj.py); (sub, whole)
artefact counts (0, 0), (2, 0), (4, 0), (2, 2).  Same seed as robust/judge/gen_tb6.py.

    make_tb6.py --bundle BUNDLE --counts DIR --out OUT
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

FSUB = [0.02, 0.3, 2.5, 5.0]
FWH = [0.02, 0.3, 2.5]
SOURCES = {"simM01": ("nonAffectedMale_0_1", "M", None),
           "HGDP00868": ("HGDP00868.hg19.flt.sort.rmdup.realign.md", "F", 1e6)}
DESIGN = (("euploid", "T21", "T13"), ((0, 0), (2, 0), (4, 0), (2, 2)))
SEED = 8122026


def tri_mult(chrom, aut, scen):
    m = np.ones(len(chrom))
    if scen != "euploid":
        m[aut] = 2 / 3
        m[chrom == scen[1:]] = 1
        m[chrom == "X"] = 2 / 3
        m[chrom == "Y"] = 2 / 3
    return m


def apply_factor(nn, cols, f, rng):
    """Multiply the counts of columns ``cols`` by f in place (binomial thinning / Poisson)."""
    x = nn[:, cols]
    nn[:, cols] = rng.binomial(x, f) if f < 1 else x + rng.poisson((f - 1) * x)


def tb6_sample(n, G, scen, ksub, kwh, depth, rng):
    """(counts, descriptions) of one TB6 sample; G: dict of bundle arrays (see geometry)."""
    chrom, seg, ok, st, en = G["chrom"], G["seg"], G["ok"], G["start"], G["end"]
    m = tri_mult(chrom, G["aut"], scen)
    if depth is not None:
        m = m * min(1.0, depth / (n * m[None, :]).sum())
    nn = rng.binomial(n, np.clip(m, 0, 1)[None, :]) if np.any(m < 1) else n.copy()
    desc = []
    ss = rng.choice(G["big"], size=ksub, replace=False) if ksub else []
    for s in ss:
        idx = np.flatnonzero((seg == s) & ok)
        L = int(rng.randint(1, 4))
        a = int(rng.randint(1, idx.size - L))          # interior: never the whole segment
        cols = idx[a:a + L]
        f = float(rng.choice(FSUB))
        apply_factor(nn, cols, f, rng)
        desc.append("sub:%s:%d-%d*%g" % (chrom[cols[0]], st[cols[0]], en[cols[-1]], f))
    rest = np.setdiff1d(G["whole"], ss)
    for s in (rng.choice(rest, size=kwh, replace=False) if kwh else []):
        cols = np.flatnonzero(seg == s)
        f = float(rng.choice(FWH))
        apply_factor(nn, cols, f, rng)
        desc.append("seg:%s:%d-%d*%g" % (chrom[cols[0]], st[cols].min(), en[cols].max(), f))
    return nn, desc


def geometry(chrom, seg, start, end, cen):
    chrom = np.asarray(chrom).astype(str)
    seg = np.asarray(seg)
    aut = ~np.isin(chrom, ["X", "Y"])
    ok = aut & ~cen & ~np.isin(chrom, ["13", "18", "21"])
    segs, cnt = np.unique(seg[ok], return_counts=True)
    return dict(chrom=chrom, seg=seg, aut=aut, ok=ok, start=np.asarray(start),
                end=np.asarray(end), big=segs[cnt >= 8], whole=np.unique(seg[ok]))


def make_tb6(bundle_path, counts_dir, out, sources=SOURCES):
    from marthelib import genome, prepare
    os.makedirs(out, exist_ok=True)
    b = prepare.load_bundle(bundle_path)
    B = b.bins
    cen = genome.centromere_bins(genome.load_build(b.build), B["chrom"], B["start"], B["end"])
    G = geometry(B["chrom"], B["segment"], B["start"], B["end"], cen)
    rng = np.random.RandomState(SEED)
    rows = []
    for src, (name, sex, depth) in sources.items():
        z = np.load(os.path.join(counts_dir, "%s.counts.npz" % name))
        for scen in DESIGN[0]:
            for ksub, kwh in DESIGN[1]:
                nn, desc = tb6_sample(z["n_sb"], G, scen, ksub, kwh, depth, rng)
                tag = "%s_%s_s%d_w%d" % (src, scen, ksub, kwh)
                meta = json.loads(str(z["meta"]))
                meta["sample"] = tag
                np.savez_compressed(os.path.join(out, tag + ".counts.npz"), strata=z["strata"],
                                    n_sb=nn.astype(np.int64), meta=np.array(json.dumps(meta)),
                                    stats=z["stats"])
                rows.append("\t".join([tag, src, sex, scen, str(ksub), str(kwh),
                                       str(int(nn.sum())), ";".join(desc) or "-"]))
    with open(os.path.join(out, "manifest.tsv"), "w") as fh:
        fh.write("sample\tsrc\tsex\tscen\tksub\tkwh\tN\tartefacts\n" + "\n".join(rows) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--counts", required=True, help="directory of the source *.counts.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    make_tb6(a.bundle, a.counts, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
