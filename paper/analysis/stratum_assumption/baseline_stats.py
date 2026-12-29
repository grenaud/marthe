"""Distribution of the per-bin baseline factors beta_b in the shipped hs37d5 baselines
(BWA-trained: <inputs>/baselines/hs37d5_E1.baseline.npz; brewery-trained:
<inputs>/baselines/hs37d5_E1.brewery.baseline.npz; both on Zenodo, doi:10.5281/zenodo.25254250).

Reported over autosomal model bins (acen bins are not in the files; X, Y left out):
* quantiles of |log beta|, share below 0.01 / 0.05 / 0.1, number above 0.1 / 0.2 and where;
* shrinkage: bins whose posterior was shrunk to the null (log beta equal to the centring
  constant within 1e-3);
* shared vs library-specific bin effects: SD of the raw per-bin random-effects means m_b
  (noise removed: var(m) - mean(se2)) vs median between-library SD sqrt(tau2_b)
  (DerSimonian-Laird, after each library's own sampling variance incl. DM inflation);
* reproducibility across aligners and read sets: correlation of log beta (BWA vs brewery) and
  of the raw means m_b;
* per-library excess variance kappa_l, region-level sigma_l and omega_r (region variance).

    python3 baseline_stats.py [--inputs DIR] [--bundle PATH] [--out DIR]
    (writes <out>/baseline_stats.json and prints it)
"""
import json
import os

import numpy as np

import common


def band_of(build, c, s, e):
    rows = [r for r in build.bands(c) if r[2] > s and r[1] < e]
    if not rows:
        return "?"
    return c + rows[0][3] + ("-" + rows[-1][3] if len(rows) > 1 else "")


def main(prefix, inputs, bundle_path):
    from marthelib import genome, prepare
    FILES = {a: common.shipped(inputs, a) for a in common.ALIGNERS}
    bundle = prepare.load_bundle(bundle_path)
    build = genome.load_build(bundle.build)
    out, lb_all, m_all = {}, {}, {}
    lines = []
    for name, path in FILES.items():
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        mb = z["model_bins"]
        chrom = np.asarray(bundle.bins["chrom"]).astype(str)[mb]
        start = np.asarray(bundle.bins["start"])[mb]
        end = np.asarray(bundle.bins["end"])[mb]
        auto = ~np.isin(chrom, ["X", "Y"])
        lb, m, se2, tau2 = z["log_b"], z["raw_mean"], z["se2"], z["tau2"]
        lb_all[name], m_all[name] = lb, m
        a = np.abs(lb[auto])
        # centring constant: log_b of bins whose posterior is ~0 (the mode of log_b)
        vals, cnt = np.unique(np.round(lb[auto], 4), return_counts=True)
        cconst = float(vals[np.argmax(cnt)])
        shr = np.abs(lb[auto] - cconst) < 1e-3
        var_shared = float(np.var(m[auto]) - np.mean(se2[auto]))
        o = dict(n_libraries=len(meta["libraries"]), n_model_bins=int(mb.size),
                 n_auto=int(auto.sum()),
                 abs_logb_quantiles={q: round(float(np.quantile(a, q / 100)), 4)
                                     for q in (50, 75, 90, 95, 99)},
                 share_lt_0p01=float((a < 0.01).mean()), share_lt_0p05=float((a < 0.05).mean()),
                 share_lt_0p1=float((a < 0.1).mean()), n_gt_0p1=int((a > 0.1).sum()),
                 n_gt_0p2=int((a > 0.2).sum()), n_at_clip=int((a >= 0.999).sum()),
                 centring_const=cconst, n_shrunk_to_null=int(shr.sum()),
                 share_shrunk_to_null=float(shr.mean()),
                 sd_logb=float(np.std(lb[auto])),
                 sd_logb_without_top10=float(np.std(np.sort(lb[auto])[5:-5])),
                 sd_shared_raw_mean_noise_corrected=float(np.sqrt(max(var_shared, 0))),
                 median_sd_between_libraries=float(np.median(np.sqrt(tau2[auto]))),
                 share_tau2_zero=float((tau2[auto] == 0).mean()),
                 q90_sd_between_libraries=float(np.quantile(np.sqrt(tau2[auto]), 0.9)),
                 lib_kappa_sd=[round(float(x), 4) for x in np.sqrt(z["lib_kappa"])],
                 lib_sigma=[round(float(x), 4) for x in np.sqrt(z["lib_sigma2"])],
                 lib_f=[round(float(x), 2) for x in z["lib_f"]],
                 libraries=meta["libraries"],
                 omega_quantiles={q: round(float(np.quantile(np.sqrt(z["omega2"]), q / 100)), 4)
                                  for q in (50, 75, 90, 100)},
                 prior_weights=[round(float(x), 4) for x in z["prior_weights"]])
        top = np.argsort(-np.abs(lb) * auto)[:15]
        o["top_bins"] = ["%s:%.1f-%.1fMb %s logb=%+.3f m=%+.3f se=%.3f sd_between=%.3f" % (
            chrom[i], start[i] / 1e6, end[i] / 1e6, band_of(build, chrom[i], start[i], end[i]),
            lb[i], m[i], np.sqrt(se2[i]), np.sqrt(tau2[i])) for i in top]
        big = np.flatnonzero(auto & (np.abs(lb) > 0.1))
        o["bins_gt_0p1"] = ["%s:%.1f-%.1fMb %s %+.3f" % (
            chrom[i], start[i] / 1e6, end[i] / 1e6, band_of(build, chrom[i], start[i], end[i]),
            lb[i]) for i in big]
        # adjacency to the excluded centromere bins / chromosome ends
        allb = np.asarray(bundle.bins["chrom"]).astype(str)
        cen = genome.centromere_bins(build, bundle.bins["chrom"], bundle.bins["start"],
                                     bundle.bins["end"])
        near = []
        for i in big:
            j = mb[i]
            nb = [k for k in (j - 1, j + 1) if 0 <= k < allb.size and allb[k] == allb[j]]
            near.append(any(cen[k] for k in nb) or len(nb) < 2)
        o["n_gt_0p1_next_to_centromere_or_chrom_end"] = int(np.sum(near))
        out[name] = o
    a = ~np.isin(np.asarray(bundle.bins["chrom"]).astype(str)[np.load(FILES["bwa"])["model_bins"]],
                 ["X", "Y"])
    out["corr_logb_bwa_brewery"] = float(np.corrcoef(lb_all["bwa"][a], lb_all["brewery"][a])[0, 1])
    out["corr_rawmean_bwa_brewery"] = float(np.corrcoef(m_all["bwa"][a], m_all["brewery"][a])[0, 1])
    sel = a & ((np.abs(lb_all["bwa"]) > 0.05) | (np.abs(lb_all["brewery"]) > 0.05))
    out["corr_logb_bwa_brewery_bins_gt_0p05"] = float(np.corrcoef(lb_all["bwa"][sel],
                                                                  lb_all["brewery"][sel])[0, 1])
    out["n_bins_gt_0p05_either"] = int(sel.sum())
    with open(prefix + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = common.parse(common.parser(__doc__.splitlines()[0]))
    main(os.path.join(a.out, "baseline_stats"), a.inputs, a.bundle)
