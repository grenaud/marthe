"""Empirical check of the stratum-only bias assumption of marthe (main.tex, 'Conditioning on strata').

Assumption: P(fragment of stratum s starts at mappable position p) ∝ d(b) beta_b w(s), with
w(s) depending only on the stratum (length x GC), i.e. the bin effect beta_b is the same for
every stratum (no stratum-by-bin interaction).  Test on euploid training libraries:

* autosomal model bins only (centromere/acen bins excluded, as in 'call'), complete-fragment
  strata only (truncated-read strata are left out: their GC is coded differently); the model's
  stratum conditioning is per stratum, so any subset of strata is a valid test set.  On euploid
  autosomes d(b) = 1 and the strays (eps, proportional to M) and the mixture c (euploid
  partner) do not change the expectation, so
      E_sb = N_s^auto * beta_b M_sb / sum_{b' auto} beta_b' M_sb'.
* strata are split into groups (GC tertiles, length tertiles, both 3x3, weighted by the
  library's own fragments); per group g and bin b: O_gb, E_gb (sums over the group's strata),
  y_gb = log((O_gb + 1/2)/(E_gb + 1/2)), Poisson sampling variance v_gb = 1/(E_gb + 1/2).
* under the assumption y_gb = u_b + noise (u_b a bin effect shared by all strata; anything
  shared is what beta can absorb).  Interaction = departures of y_gb from u_b.

Usage: python3 separability.py ALIGNER [--inputs DIR] [--bundle PATH] [--out DIR]
       (ALIGNER = bwa | brewery; writes <out>/sep_<ALIGNER>.{libs.tsv,regions.tsv,summary.json,d.npz}
       and prints the summary JSON; see common.py for the input layout)
"""
import json
import os
import sys

import numpy as np

import common

LIBS = common.LIBS
MIN_N = 4e6           # libraries with fewer fragments: per-library rows only, not in summaries
MIN_E = 50.0          # cells (group x bin) with fewer expected fragments are not used


def mad_var(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float((1.4826 * np.median(np.abs(x - np.median(x)))) ** 2)


def wquantile_groups(key, w, ngroups):
    """Group index 0..ngroups-1 per stratum: cut the fragment-weighted distribution of the
    integer key (GC bin or length index) at the 1/n quantiles (whole key values stay
    together)."""
    vals = np.unique(key)
    tot = np.array([w[key == v].sum() for v in vals], float)
    cdf = np.cumsum(tot) / tot.sum()
    mid = cdf - tot / tot.sum() / 2           # mid-point of each key value
    gv = np.minimum((mid * ngroups).astype(int), ngroups - 1)
    g = gv[np.searchsorted(vals, key)]
    return np.unique(g, return_inverse=True)[1]          # consecutive labels (no empty group)


def interaction(O, E, use):
    """O, E: (G, B).  Statistics of the stratum-group x bin interaction over bins ``use``.

    Returns dict:
      chi2_ratio   : sum_b sum_g (y_gb - ybar_b)^2 / v_gb  divided by its df B(G-1) under the
                     assumption + Poisson counting (ybar_b the inverse-variance mean over g)
      sd_int       : method-of-moments SD of the interaction (log scale, per group x bin
                     cell): DerSimonian-Laird pooled over bins
      sd_int_ext   : robust SD of the interaction from the contrast of the two extreme groups,
                     d_b = y_last - y_first: sqrt((MADvar(d) - median(v_first + v_last)) / 2)
      sd_noise_ext : sqrt(median(v_first + v_last) / 2) (Poisson noise per cell, same units)
      sd_shared    : robust SD of the shared bin effect u_b (pooled residual over all strata
                     of the test, noise removed): sqrt(MADvar(y_b) - median(1/(E_b+1/2)))
      r_raw        : correlation over bins of y_first and y_last
      r_true       : the same corrected for Poisson noise (disattenuated)
      frac_shared  : sd_shared^2 / (sd_shared^2 + sd_int^2)
    """
    O, E = O[:, use], E[:, use]
    ok = (E >= MIN_E).all(axis=0)
    O, E = O[:, ok], E[:, ok]
    y = np.log((O + 0.5) / (E + 0.5))
    v = 1.0 / (E + 0.5)
    w = 1.0 / v
    G, B = y.shape
    yb = (w * y).sum(0) / w.sum(0)
    Q = (w * (y - yb) ** 2).sum(0)                   # per bin, df G-1
    den = (w.sum(0) - (w ** 2).sum(0) / w.sum(0)).sum()
    t2 = max(0.0, (Q.sum() - B * (G - 1)) / den)
    d = y[-1] - y[0]
    s2 = v[-1] + v[0]
    t2e = max(0.0, (mad_var(d) - float(np.median(s2))) / 2)
    Ob, Eb = O.sum(0), E.sum(0)
    yb_all = np.log((Ob + 0.5) / (Eb + 0.5))
    sh2 = max(0.0, mad_var(yb_all) - float(np.median(1.0 / (Eb + 0.5))))
    c = np.cov(y[0], y[-1])
    vt0, vt1 = c[0, 0] - v[0].mean(), c[1, 1] - v[-1].mean()
    r_true = c[0, 1] / np.sqrt(vt0 * vt1) if vt0 > 0 and vt1 > 0 else np.nan
    return dict(n_bins=int(B), chi2_ratio=float(Q.sum() / (B * (G - 1))), sd_int=float(np.sqrt(t2)),
                sd_int_ext=float(np.sqrt(t2e)), sd_noise_ext=float(np.sqrt(np.median(s2) / 2)),
                sd_shared=float(np.sqrt(sh2)), r_raw=float(np.corrcoef(y[0], y[-1])[0, 1]),
                r_true=float(r_true), frac_shared=float(sh2 / (sh2 + t2)) if sh2 + t2 > 0 else np.nan,
                d=d, ok=ok)


def main(aligner, prefix, inputs, bundle_path):
    from marthelib import fragments, genome, prepare
    bundle = prepare.load_bundle(bundle_path)
    build = genome.load_build(bundle.build)
    bins = bundle.bins
    chrom = np.asarray(bins["chrom"]).astype(str)
    cen = genome.centromere_bins(build, bins["chrom"], bins["start"], bins["end"])
    model_bins = np.flatnonzero(~cen)                        # 758 bins of 'call'
    auto_pos = np.flatnonzero(~np.isin(chrom[model_bins], ["X", "Y"]))   # positions in model
    auto = model_bins[auto_pos]                              # bundle indices
    seg = np.asarray(bins["segment"])[auto]
    nc = bundle.n_complete
    lgrid = bundle.lgrid
    rows, dmat, keys = [], {}, None
    per_region = []
    Nlib = {}
    for name in LIBS:
        path = common.counts(inputs, aligner, name)
        if not os.path.exists(path):
            print("missing", path, file=sys.stderr)
            continue
        sc, meta = fragments.load_counts(path, bundle)
        comp = sc.strata < nc
        strata = sc.strata[comp]
        n = sc.n_sb[comp][:, auto].astype(float)
        M = bundle.M(sc.level)[strata][:, auto].astype(float)
        ok = (M.sum(1) > 0) & (n.sum(1) > 0)
        strata, n, M = strata[ok], n[ok], M[ok]
        Ns = n.sum(1)
        gc = strata % 101
        L = lgrid[strata // 101]
        z = np.load(common.loo(inputs, aligner, name))
        assert json.loads(str(z["meta"]))["held_out"] == name
        logb = z["log_b"][auto_pos]
        groupings = {"GC3": wquantile_groups(gc, Ns, 3), "LEN3": wquantile_groups(L, Ns, 3)}
        groupings["GC3xLEN3"] = np.unique(groupings["GC3"] * 3 + groupings["LEN3"],
                                          return_inverse=True)[1]
        gstat = {"n_len_groups": int(groupings["LEN3"].max()) + 1}
        for g in range(3):
            sel = groupings["GC3"] == g
            gstat["gc_range_%d" % g] = "%d-%d" % (gc[sel].min(), gc[sel].max())
            if g > groupings["LEN3"].max():
                gstat["len_range_%d" % g] = "-"
                continue
            sel = groupings["LEN3"] == g
            gstat["len_range_%d" % g] = "%d-%d" % (L[sel].min(), L[sel].max())
        for bname, lb in (("nobl", np.zeros_like(logb)), ("loo", logb)):
            Mb = M * np.exp(lb)[None, :]
            E = Ns[:, None] * Mb / Mb.sum(1, keepdims=True)
            for gname, grp in groupings.items():
                G = int(grp.max()) + 1
                O = np.array([n[grp == g].sum(0) for g in range(G)])
                Eg = np.array([E[grp == g].sum(0) for g in range(G)])
                st = interaction(O, Eg, np.ones(auto.size, bool))
                d, okb = st.pop("d"), st.pop("ok")
                if gname in ("GC3", "LEN3"):
                    full = np.full(auto.size, np.nan)
                    full[okb] = d
                    dmat[(bname, gname, name)] = full
                    # region (segment) level: the same contrast on region totals
                    labs = np.unique(seg)
                    Or = np.array([[O[g, seg == r].sum() for r in labs] for g in range(G)])
                    Er = np.array([[Eg[g, seg == r].sum() for r in labs] for g in range(G)])
                    big = Er.min(0) >= 200
                    yr = np.log((Or + 0.5) / (Er + 0.5))
                    dr = yr[-1] - yr[0]
                    vr = 1 / (Er[-1] + 0.5) + 1 / (Er[0] + 0.5)
                    # chromosome-level (autosome) contrast
                    ch = chrom[auto]
                    chs = [c for c in np.unique(ch)]
                    Oc = np.array([[O[g, ch == c].sum() for c in chs] for g in range(G)])
                    Ec = np.array([[Eg[g, ch == c].sum() for c in chs] for g in range(G)])
                    dc = np.log((Oc[-1] + .5) / (Ec[-1] + .5)) - np.log((Oc[0] + .5) / (Ec[0] + .5))
                    vc = 1 / (Ec[-1] + .5) + 1 / (Ec[0] + .5)
                    dmat[(bname, gname, name, "region")] = np.where(big, dr, np.nan)
                    dmat[(bname, gname, name, "chrom")] = dc
                    dmat[(bname, gname, name, "chrom_v")] = vc
                    per_region.append(dict(lib=name, N=int(Ns.sum()), baseline=bname, grouping=gname,
                                           n_regions=int(big.sum()),
                                           sd_d_region=float(np.std(dr[big])),
                                           sd_noise_region=float(np.sqrt(np.mean(vr[big]))),
                                           max_abs_d_region=float(np.abs(dr[big]).max()),
                                           sd_d_chrom=float(np.std(dc)),
                                           max_abs_d_chrom=float(np.abs(dc).max()),
                                           argmax_chrom=chs[int(np.argmax(np.abs(dc)))],
                                           sd_noise_chrom=float(np.sqrt(np.mean(vc))),
                                           # pooled over all strata (what the model sees):
                                           # SD over autosomes of log(O_c/E_c), and Poisson part
                                           sd_pooled_chrom=float(np.std(np.log(Oc.sum(0) / Ec.sum(0)))),
                                           sd_noise_pooled_chrom=float(np.sqrt(np.mean(1 / Ec.sum(0)))),
                                           max_abs_pooled_chrom=float(np.abs(np.log(Oc.sum(0) / Ec.sum(0))).max())))
                row = dict(lib=name, aligner=aligner, baseline=bname, grouping=gname, N=int(Ns.sum()),
                           level=int(sc.level), **st)
                row.update(gstat)
                rows.append(row)
        Nlib[name] = int(Ns.sum())
        print(name, int(Ns.sum()), gstat, file=sys.stderr)
    keys = list(rows[0].keys())
    with open(prefix + ".libs.tsv", "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join(("%.4g" % r[k]) if isinstance(r[k], float) else str(r[k])
                               for k in keys) + "\n")
    rk = list(per_region[0].keys())
    with open(prefix + ".regions.tsv", "w") as fh:
        fh.write("\t".join(rk) + "\n")
        for r in per_region:
            fh.write("\t".join(("%.4g" % r[k]) if isinstance(r[k], float) else str(r[k])
                               for k in rk) + "\n")
    # reproducibility of the interaction pattern across libraries (systematic GC x bin effects)
    summ = {}
    for bname in ("nobl", "loo"):
        for gname in ("GC3", "LEN3"):
            libs = [k[2] for k in dmat if k[0] == bname and k[1] == gname and len(k) == 3
                    and Nlib[k[2]] >= MIN_N]
            D = np.array([dmat[(bname, gname, l)] for l in libs])
            okc = np.isfinite(D).all(0)
            C = np.corrcoef(D[:, okc])
            iu = np.triu_indices(len(libs), 1)
            md = D[:, okc].mean(0)
            summ["%s_%s" % (bname, gname)] = dict(
                n_libs=len(libs), n_bins=int(okc.sum()),
                median_pairwise_corr_d=float(np.median(C[iu])),
                mean_pairwise_corr_d=float(np.mean(C[iu])),
                sd_mean_d_over_libs=float(md.std()))
            # chromosome level: mean contrast over libraries, its z, per chromosome
            ch = [c for c in np.unique(chrom[auto])]
            Dc = np.array([dmat[(bname, gname, l, "chrom")] for l in libs])
            Vc = np.array([dmat[(bname, gname, l, "chrom_v")] for l in libs])
            m = Dc.mean(0)
            se = Dc.std(0, ddof=1) / np.sqrt(len(libs))
            Cc = np.corrcoef(Dc)
            summ["%s_%s" % (bname, gname)]["chrom_mean_d"] = {c: round(float(a), 4) for c, a in zip(ch, m)}
            summ["%s_%s" % (bname, gname)]["chrom_mean_d_z"] = {c: round(float(a), 1) for c, a in zip(ch, m / se)}
            summ["%s_%s" % (bname, gname)]["chrom_median_pairwise_corr_d"] = float(np.median(Cc[iu]))
    sel = lambda b, g: [r for r in rows if r["baseline"] == b and r["grouping"] == g  # noqa: E731
                        and r["N"] >= MIN_N]
    for b in ("nobl", "loo"):
        for g in ("GC3", "LEN3", "GC3xLEN3"):
            rr = sel(b, g)
            for k in ("chi2_ratio", "sd_int", "sd_int_ext", "sd_noise_ext", "sd_shared", "r_raw",
                      "r_true", "frac_shared"):
                summ.setdefault("%s_%s" % (b, g), {})[k + "_median"] = float(
                    np.nanmedian([r[k] for r in rr]))
                summ["%s_%s" % (b, g)][k + "_range"] = [float(np.nanmin([r[k] for r in rr])),
                                                       float(np.nanmax([r[k] for r in rr]))]
            pr = [r for r in per_region if r["baseline"] == b and r["grouping"] == g
                  and r["N"] >= MIN_N]
            for k in ("sd_d_region", "sd_noise_region", "max_abs_d_region", "sd_d_chrom",
                      "max_abs_d_chrom", "sd_noise_chrom", "sd_pooled_chrom",
                      "sd_noise_pooled_chrom", "max_abs_pooled_chrom"):
                if pr:
                    summ["%s_%s" % (b, g)][k + "_median"] = float(np.median([r[k] for r in pr]))
                    summ["%s_%s" % (b, g)][k + "_max"] = float(np.max([r[k] for r in pr]))
    with open(prefix + ".summary.json", "w") as fh:
        json.dump(summ, fh, indent=1)
    np.savez_compressed(prefix + ".d.npz", **{"|".join(k): v for k, v in dmat.items()})
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    p = common.parser(__doc__.splitlines()[0])
    p.add_argument("aligner", choices=common.ALIGNERS)
    a = common.parse(p)
    main(a.aligner, os.path.join(a.out, "sep_" + a.aligner), a.inputs, a.bundle)
