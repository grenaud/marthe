#!/usr/bin/env python3
"""TB5 / TB5b robustness sets from saved counts (design 7c; robust/SPEC.md section 3.5).

TB5: euploid / T21 / T18 / T13 (trisomy injected by thinning every other chromosome to 2/3,
as review_tmp/make_inj.py) plus 0-4 artefact regions: random autosomal segments (not the tested
chromosome, not acen-only segments) multiplied by a factor from {0.02, 0.3, 0.7, 1.3, 2.5}
(binomial thinning for f < 1, extra Poisson(n (f - 1)) per (stratum, bin) cell for f > 1).
Real libraries are thinned to 1e6 fragments.  TB5b (--set tb5b): trisomy 18 with an artefact on
chr18 itself (18p x0.3 / x0.02, 18q x0.3).

Writes OUT/<sample>.counts.npz (loadable by 'marthe.py call --from-counts') and
OUT/manifest.tsv.  Same seeds as robust/dosage_screen/make_tb5.py (identical output).

    make_tb5.py --bundle BUNDLE --counts DIR --out OUT [--set tb5|tb5b]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

FACT = [0.02, 0.3, 0.7, 1.3, 2.5]
SCENARIOS = ["euploid", "T21", "T18", "T13"]
SOURCES = {  # tag: (counts name, sex, depth or None = full)
    "simF01": ("nonAffectedFemale_0_1", "F", None), "simM01": ("nonAffectedMale_0_1", "M", None),
    "simF1": ("nonAffectedFemale_1", "F", None), "simM1": ("nonAffectedMale_1", "M", None),
    "HGDP00868": ("HGDP00868.hg19.flt.sort.rmdup.realign.md", "F", 1e6),
    "BC25": ("BC25.flt.sort.rmdup.realign.L30.md", "F", 1e6),
    "HGDP01224": ("HGDP01224.flt.sort.rmdup.realign.md", "M", 1e6),
    "HGDP00545": ("HGDP00545.flt.sort.rmdup.realign.md", "M", 1e6)}
SOURCES_B = {"simM01": ("nonAffectedMale_0_1", None), "simF1": ("nonAffectedFemale_1", None),
             "HGDP00868": ("HGDP00868.hg19.flt.sort.rmdup.realign.md", 1e6),
             "HGDP01224": ("HGDP01224.flt.sort.rmdup.realign.md", 1e6)}
SCEN_B = {"T18art0to15x0.3": ("18", [(("18", 0, 15.1e6), 0.3)]),
          "T18art0to15x0.02": ("18", [(("18", 0, 15.1e6), 0.02)]),
          "T18art19to78x0.3": ("18", [(("18", 19.0e6, 79e6), 0.3)])}


def trisomy_multiplier(chrom, scen):
    """(B,) thinning multiplier: 2/3 everywhere except the trisomic chromosome (1)."""
    m = np.ones(len(chrom))
    if scen != "euploid":
        m[:] = 2 / 3
        m[np.asarray(chrom) == scen[1:]] = 1
    return m


def tb5_sample(n, chrom, seg, cand, scen, na, depth, rng):
    """(counts (S, B), artefact segments, factors) of one TB5 sample from counts n (S, B)."""
    m = trisomy_multiplier(chrom, scen)
    tested = scen[1:] if scen != "euploid" else None
    pool = [s for s in cand if chrom[seg == s][0] != tested]
    regs = list(rng.choice(pool, size=na, replace=False)) if na else []
    fs = [FACT[i] for i in rng.randint(0, len(FACT), size=na)]
    art = np.ones(len(chrom))
    for r, f in zip(regs, fs):
        art[seg == r] = f
    thin = m * np.minimum(art, 1.0)
    s = 1.0 if depth is None else min(1.0, depth / float((n * m[None, :]).sum()))
    nn = rng.binomial(n, np.clip(thin * s, 0, 1)[None, :])
    up = art > 1
    if up.any():
        nn[:, up] += rng.poisson(nn[:, up] * (art[up] - 1)[None, :])
    return nn, regs, fs


def _save(path, z, nn, name):
    meta = json.loads(str(z["meta"]))
    meta["sample"] = name
    np.savez_compressed(path, strata=z["strata"], n_sb=nn.astype(np.int64),
                        meta=np.array(json.dumps(meta)), stats=z["stats"])


def bundle_arrays(bundle_path):
    from marthelib import genome, prepare
    b = prepare.load_bundle(bundle_path)
    B = b.bins
    chrom = np.asarray(B["chrom"]).astype(str)
    cen = genome.centromere_bins(genome.load_build(b.build), B["chrom"], B["start"], B["end"])
    return B, chrom, np.asarray(B["segment"]), cen


def make_tb5(bundle_path, counts_dir, out, sources=SOURCES):
    os.makedirs(out, exist_ok=True)
    B, chrom, seg, cen = bundle_arrays(bundle_path)
    aut = ~np.isin(chrom, ["X", "Y"])
    cand = sorted(set(seg[aut & ~cen].tolist()))
    with open(os.path.join(out, "manifest.tsv"), "w") as man:
        man.write("sample\tsource\tsex\tscen\tn_art\tregions\tfactors\tN\n")
        for si, (tag, (name, sex, depth)) in enumerate(sorted(sources.items())):
            z = np.load(os.path.join(counts_dir, "%s.counts.npz" % name))
            n = z["n_sb"]
            for scen in SCENARIOS:
                for na in range(5):
                    rng = np.random.RandomState(1000 * si + 10 * SCENARIOS.index(scen) + na)
                    nn, regs, fs = tb5_sample(n, chrom, seg, cand, scen, na, depth, rng)
                    st = "%s_%s_a%d" % (tag, scen, na)
                    _save(os.path.join(out, st + ".counts.npz"), z, nn, st)
                    rn = ["%s:%d-%d" % (chrom[seg == r][0], B["start"][seg == r].min(),
                                        B["end"][seg == r].max()) for r in regs]
                    man.write("%s\t%s\t%s\t%s\t%d\t%s\t%s\t%d\n" % (
                        st, tag, sex, scen, na, ",".join(rn) or "-", ",".join(map(str, fs)) or "-",
                        int(nn.sum())))


def make_tb5b(bundle_path, counts_dir, out, sources=SOURCES_B):
    os.makedirs(out, exist_ok=True)
    B, chrom, seg, cen = bundle_arrays(bundle_path)
    st_, en_ = np.asarray(B["start"]), np.asarray(B["end"])
    with open(os.path.join(out, "manifest.tsv"), "w") as man:
        for si, (tag, (name, depth)) in enumerate(sorted(sources.items())):
            z = np.load(os.path.join(counts_dir, "%s.counts.npz" % name))
            n = z["n_sb"]
            for ci, (scen, (tc, arts)) in enumerate(sorted(SCEN_B.items())):
                rng = np.random.RandomState(777 + 10 * si + ci)
                m = np.full(len(chrom), 2 / 3)
                m[chrom == tc] = 1
                art = np.ones(len(chrom))
                for (c, a, e), f in arts:
                    art[(chrom == str(c)) & (st_ >= a) & (en_ <= e)] = f
                s = 1.0 if depth is None else min(1.0, depth / float((n * m[None, :]).sum()))
                nn = rng.binomial(n, np.clip(m * art * s, 0, 1)[None, :])
                tg = "%s_%s" % (tag, scen)
                _save(os.path.join(out, tg + ".counts.npz"), z, nn, tg)
                man.write("%s\t%d\t%d\n" % (tg, int((art != 1).sum()), int(nn.sum())))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--counts", required=True, help="directory of the source *.counts.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=("tb5", "tb5b"), default="tb5")
    a = ap.parse_args(argv)
    (make_tb5 if a.set == "tb5" else make_tb5b)(a.bundle, a.counts, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
