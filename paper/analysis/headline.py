#!/usr/bin/env python3
"""Headline numbers -> <tables>/headline_*.tsv (new default prior), then the results summary
(<out>/results_summary.md, rendered by summary.py from the tables only).  Run after analysis.py.
Every input root and the output directory are options (python3 headline.py --help)."""
import os
import pandas as pd
import lib


def main():
    lib.parse(__doc__)
    T = lib.P.tables
    d = lib.read_draws("new")
    d["section"] = d["group"]
    d["band"] = pd.cut(d["N"], [0, 300, 3000, 30000, 1e7], labels=["10-300", "1e3-3e3", "1e4-3e4", "1e5-1e6"])
    d["truth_class"] = d["euploid_truth"].map({True: "euploid", False: "aneuploid"})
    # euploid truths of the known-karyotype libraries, split by hard / soft truth (extra rows)
    ek = d[(d["section"] == "emp_known") & d["euploid_truth"]].copy()
    ek["truth_class"] = ek["soft_truth"].map({False: "euploid, hard truth", True: "euploid, soft truth"})
    out = []
    for (sec, b, tc), g in pd.concat([d, ek]).groupby(["section", "band", "truth_class"], observed=True):
        out.append(dict(section=sec, band=b, truth_class=tc, n=len(g),
                        correct=g["correct"].mean(),
                        euploid_of_sex=(g["cat"] == "euploid of true sex").mean(),
                        wrong_sex=(g["cat"] == "wrong sex").mean(),
                        other_aneuploidy=(g["cat"] == "other aneuploidy").mean(),
                        no_call=(g["cat"] == "no call").mean(),
                        any_wrong_aneuploid_call=g["wrong_aneuploid"].mean(),
                        n_wrong_aneuploid_call=int(g["wrong_aneuploid"].sum()),
                        confident=g["confident"].mean(),
                        confident_wrong=(g["confident"] & ~g["correct"]).mean(),
                        n_confident_wrong=int((g["confident"] & ~g["correct"]).sum()),
                        n_confident_wrong_aneuploid=int((g["confident"] & g["wrong_aneuploid"]).sum()),
                        median_tv=g["tv"].median(), median_kl=g["kl"].median(),
                        mean_ratio_post_to_prior=(g["posterior_truth"] / g["prior_truth"]).mean()))
    o = pd.DataFrame(out)
    o["_s"] = o["section"].map({k: i for i, k in enumerate(lib.GROUP_ORDER)})
    o = o.sort_values(["_s", "band", "truth_class"]).drop(columns="_s")
    o.to_csv(os.path.join(T, "headline_by_section_band.tsv"), sep="\t", index=False, float_format="%.4g")
    # all wrong-aneuploid calls of marthe (new prior), listed
    w = d[d["wrong_aneuploid"]][["dataset", "library", "truth", "N", "rep", "call", "confident", "posterior_of_call",
                                 "soft_truth"]]
    w.to_csv(os.path.join(T, "headline_wrong_aneuploid_calls.tsv"), sep="\t", index=False)
    # posterior / prior at N=10 per truth
    r = d[d["N"] == 10].groupby(["truth"]).apply(lambda g: pd.Series(dict(
        n=len(g), prior=g["prior_truth"].iloc[0], mean_post=g["posterior_truth"].mean(),
        ratio=(g["posterior_truth"].mean() / g["prior_truth"].iloc[0]),
        median_tv=g["tv"].median(), mean_p_true_sex=g["p_true_sex"].mean()))).reset_index()
    r.to_csv(os.path.join(T, "headline_N10_by_truth.tsv"), sep="\t", index=False, float_format="%.4g")
    # pooled per N (all 5 datasets)
    p = d.groupby("N").agg(median_tv=("tv", "median"), median_kl=("kl", "median"), mean_kl=("kl", "mean"),
                           mean_kl_sex=("kl_sex", "mean"), mean_post_call=("posterior_of_call", "mean"),
                           median_log_bf=("log_bf", "median")).reset_index()
    p["share_kl_sex"] = p["mean_kl_sex"] / p["mean_kl"]
    p.to_csv(os.path.join(T, "headline_pooled_by_N.tsv"), sep="\t", index=False, float_format="%.4g")
    # results summary
    import summary
    summary.render()
    print("headline + summary done")


if __name__ == "__main__":
    main()
