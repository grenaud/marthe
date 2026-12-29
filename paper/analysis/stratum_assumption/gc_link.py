"""Are the departures linked to the GC content of the bin (a GC-by-region effect that fragment GC
does not capture)?  Bin GC = mean GC% of the mappable 50-bp windows of the bin (from M at
level 0, length 50).  Correlations over autosomal model bins with:
* log beta of the shipped BWA and brewery baselines;
* per library (13 libraries with >= 4M fragments, BWA counts), the GC contrast d_b (high- minus
  low-GC tertile, LOO baseline; from separability.py's sep_bwa.d.npz) and the length contrast;
and at chromosome level, the across-library mean contrast vs chromosome GC.

    python3 gc_link.py [--inputs DIR] [--bundle PATH] [--out DIR]
    (reads <out>/sep_bwa.{d.npz,libs.tsv} written by separability.py bwa; writes
    <out>/gc_link.json and prints it)
"""
import json
import os

import numpy as np

import common


def main(prefix, inputs, bundle_path, sepdir):
    from marthelib import genome, prepare
    bundle = prepare.load_bundle(bundle_path)
    build = genome.load_build(bundle.build)
    chrom_all = np.asarray(bundle.bins["chrom"]).astype(str)
    cen = genome.centromere_bins(build, bundle.bins["chrom"], bundle.bins["start"],
                                 bundle.bins["end"])
    mb = np.flatnonzero(~cen)
    auto_pos = np.flatnonzero(~np.isin(chrom_all[mb], ["X", "Y"]))
    auto = mb[auto_pos]
    li = int(np.flatnonzero(bundle.lgrid == 50)[0])
    M = bundle.M(0)[li * 101:(li + 1) * 101][:, auto].astype(float)      # (101 GC, B)
    gcb = (np.arange(101)[:, None] * M).sum(0) / M.sum(0)
    out = {"bin_gc_quantiles": [round(float(np.quantile(gcb, q)), 1) for q in (0, .1, .5, .9, 1)]}
    for name, f in (("bwa", "hs37d5_E1.baseline.npz"), ("brewery", "hs37d5_E1.brewery.baseline.npz")):
        z = np.load(os.path.join(inputs, "baselines", f))
        lb = z["log_b"][auto_pos]
        keep = np.abs(lb) < 0.1                                   # leave out 1q21.1
        out["corr_logb_bingc_" + name] = float(np.corrcoef(lb[keep], gcb[keep])[0, 1])
        out["slope_logb_per_10pct_gc_" + name] = float(np.polyfit(gcb[keep], lb[keep], 1)[0] * 10)
    d = np.load(os.path.join(sepdir, "sep_bwa.d.npz"))
    rows = [l for l in open(os.path.join(sepdir, "sep_bwa.libs.tsv")).read().splitlines()[1:]]
    N = {r.split("\t")[0]: int(r.split("\t")[4]) for r in rows}
    libs = [l for l in N if N[l] >= 4e6]
    for g in ("GC3", "LEN3"):
        cs = []
        for l in libs:
            x = d["loo|%s|%s" % (g, l)]
            ok = np.isfinite(x)
            cs.append(float(np.corrcoef(x[ok], gcb[ok])[0, 1]))
        out["corr_d_bingc_%s_per_lib" % g] = dict(zip(libs, [round(c, 3) for c in cs]))
        out["corr_d_bingc_%s_median" % g] = float(np.median(cs))
        D = np.array([d["loo|%s|%s" % (g, l)] for l in libs])
        ok = np.isfinite(D).all(0)
        md = D[:, ok].mean(0)
        out["corr_mean_d_bingc_%s" % g] = float(np.corrcoef(md, gcb[ok])[0, 1])
        out["slope_mean_d_per_10pct_gc_%s" % g] = float(np.polyfit(gcb[ok], md, 1)[0] * 10)
        # chromosome level
        ch = np.unique(chrom_all[auto])
        gcc = np.array([(np.arange(101)[:, None] * M[:, chrom_all[auto] == c]).sum()
                        / M[:, chrom_all[auto] == c].sum() for c in ch])
        Dc = np.array([d["loo|%s|%s|chrom" % (g, l)] for l in libs])
        out["corr_chrom_mean_d_chromgc_%s" % g] = float(np.corrcoef(Dc.mean(0), gcc)[0, 1])
        out["chrom_gc"] = dict(zip(ch.tolist(), [round(float(x), 1) for x in gcc]))
    # 2p11.2 / pericentromeric bins: which are in the model set and their log beta (only when
    # the optional earlier baseline with the centromere bins is in the input folder)
    if os.path.exists(common.with_acen(inputs)):
        zb = np.load(common.shipped(inputs, "bwa"))
        zw = np.load(common.with_acen(inputs))
        s = np.asarray(bundle.bins["start"])
        e = np.asarray(bundle.bins["end"])
        lst = []
        for j in np.argsort(-np.abs(zw["log_b"]))[:12]:
            inm = j in set(mb.tolist())
            lst.append("%s:%.1f-%.1f acen=%s with_acen_logb=%+.3f shipped_logb=%s" % (
                chrom_all[j], s[j] / 1e6, e[j] / 1e6, bool(cen[j]), zw["log_b"][j],
                ("%+.3f" % zb["log_b"][np.searchsorted(mb, j)]) if inm else "excluded"))
        out["top_bins_with_acen_baseline"] = lst
    with open(prefix + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = common.parse(common.parser(__doc__.splitlines()[0]))
    main(os.path.join(a.out, "gc_link"), a.inputs, a.bundle, a.out)
