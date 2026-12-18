#!/usr/bin/env python3
"""Cross-aligner concordance (brewery = main text vs bwa = supplement), baseline sensitivity of the
brewery known-karyotype run, and headline numbers (brewery, with bwa alongside).

Reads (read only):
  <bwa-tables>/draws_all_{new,legacy}.tsv, methods_draws.tsv, t2_evidence_rate.tsv, t1d_*, t3_*
      (analysis.py on the bwa inputs: the supplement run)
  <out>/tables/... (the same tables of the brewery run, written by analysis.py on the brewery inputs)
  <inputs>/realds_blbwa (brewery reads, bwa-trained baselines; loaded with lib.load_realds)
  seeds: bwa lowN/draws_new.tsv, realds/bench/bench.tsv, full_v1/bench.tsv (--bwa-* options) and the
      brewery equivalents <inputs>/lowN/draws_new.tsv, <inputs>/realds/bench/bench.tsv, <inputs>/full/bench.tsv
Writes <out>/tables/concordance_*.{tsv,md}, sensitivity_baseline_*.{tsv,md}, headline_brewery_*.{tsv,md}
and <out>/figures/FS4_aligner_concordance.{pdf,png}.

Pairing: a draw is the same (dataset, library/source, case, truth, N, rep) in both runs; the draw seeds are
checked to be identical (the reads differ: each run draws from its own aligned pool).

    concordance.py --out BREW_OUT --bwa-tables BWA_OUT/tables --bwa-lowN-draws BWA_LOWN/draws_new.tsv \
        --bwa-realds-bench BWA_REALDS/bench/bench.tsv --bwa-full-bench BWA_FULL_V1/bench.tsv [--inputs DIR]

The plot (FS4, manuscript Fig. S6) is plot_concordance(), which needs only the two tables
concordance_marthe_by_section_N.tsv and concordance_methods_by_section_N.tsv (paper/figures/make_all.py).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

O = TB = TR = FIG = INP = None          # set by setup()
SEED_BWA = dict(lowN=None, realds=None, full=None)
KW = lib.KW
GL = {"sim": "Simulations", "emp_insilico": "Empirical, in-silico karyotype",
      "emp_known": "Empirical, known karyotype"}
METHODS = ["marthe", "marthe (legacy prior)", "ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"]


def fmt(x, nd=3):
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            return ""
        return ("%." + str(nd) + "g") % x
    return str(x)


def write(df, name, md_cols=None, nd=3):
    df.to_csv(os.path.join(TR, name + ".tsv"), sep="\t", index=False, float_format="%.6g")
    m = df if md_cols is None else df[md_cols]
    lines = ["| " + " | ".join(m.columns) + " |", "|" + "---|" * len(m.columns)]
    for r in m.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v, nd) for v in r) + " |")
    with open(os.path.join(TR, name + ".md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", name, len(df))


def read_draws(tables, pol):
    lib.P.tables = tables
    d = lib.read_draws(pol)
    lib.P.tables = TR
    return d


# ---------------------------------------------------------------- seed check
def seed_check():
    rows = []
    kd = ["dataset", "case", "N", "rep"]
    a = pd.read_csv(SEED_BWA["lowN"], **KW)[kd + ["seed"]]
    b = pd.read_csv(os.path.join(INP, "lowN/draws_new.tsv"), **KW)[kd + ["seed"]]
    m = a.merge(b, on=kd, suffixes=("_bwa", "_brew"))
    rows.append(dict(table="marthe draws, sim + in-silico (N = 10-1e6)", n_bwa=len(a), n_brewery=len(b),
                     n_paired=len(m), n_same_seed=int((m.seed_bwa == m.seed_brew).sum())))
    kb = ["dataset", "source", "truth", "N", "rep", "method"]
    for lab, pa, pb, meth in (
            ("known-karyotype bench (marthe_evid + competitors)", SEED_BWA["realds"],
             os.path.join(INP, "realds/bench/bench.tsv"), None),
            ("full benchmark (competitors, N >= 1e3)",
             SEED_BWA["full"], os.path.join(INP, "full/bench.tsv"),
             ["ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"])):
        a = pd.read_csv(pa, **KW)
        b = pd.read_csv(pb, **KW)
        if meth:
            a = a[a.method.isin(meth)]
            b = b[b.method.isin(meth)]
        m = a[kb + ["seed"]].merge(b[kb + ["seed"]], on=kb, suffixes=("_bwa", "_brew"))
        rows.append(dict(table=lab, n_bwa=len(a), n_brewery=len(b), n_paired=len(m),
                         n_same_seed=int((m.seed_bwa == m.seed_brew).sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- marthe per-draw concordance
KEY = ["dataset", "library", "case", "truth", "N", "rep"]


def pair_marthe(pol):
    a = read_draws(TB, pol)
    b = read_draws(TR, pol)
    m = a.merge(b, on=KEY, suffixes=("_bwa", "_brew"), validate="one_to_one")
    assert len(m) == len(a) == len(b), (len(m), len(a), len(b))
    m["group"] = m["group_bwa"]
    m["policy"] = lib.POLICY[pol]
    m["d_post"] = m["posterior_truth_brew"] - m["posterior_truth_bwa"]
    # null for the agreement: two independent draws of the same cell in the same run (rep r vs the next rep)
    cell = ["dataset", "library", "case", "N"]
    m = m.sort_values(cell + ["rep"]).reset_index(drop=True)
    for s in ("_bwa", "_brew"):
        nxt = m.groupby(cell)["call" + s].transform(lambda c: np.roll(c.values, -1))
        m["rep_agree" + s] = (m["call" + s] == nxt).where(m.groupby(cell)["rep"].transform("size") > 1)
    return m


def conc_stats(g, sfx=("_bwa", "_brew")):
    a, b = sfx
    n = len(g)
    agree = (g["call" + a] == g["call" + b])
    ca, cb = g["correct" + a].astype(bool), g["correct" + b].astype(bool)
    only_b, only_a = int((cb & ~ca).sum()), int((ca & ~cb).sum())
    p = binomtest(only_b, only_a + only_b).pvalue if only_a + only_b else 1.0
    e = g[g["euploid_truth" + a].astype(bool)]
    r = dict(n=n, agree=agree.mean(), n_disagree=int((~agree).sum()),
             acc_bwa=ca.mean(), acc_brewery=cb.mean(), d_acc=cb.mean() - ca.mean(),
             n_only_brewery_correct=only_b, n_only_bwa_correct=only_a, mcnemar_p=p)
    if "rep_agree_bwa" in g:
        r.update(agree_between_reps_bwa=g["rep_agree_bwa"].mean(), agree_between_reps_brewery=g["rep_agree_brew"].mean())
    if "d_post" in g:
        d = g["d_post"]
        r.update(mean_post_truth_bwa=g["posterior_truth" + a].mean(),
                 mean_post_truth_brewery=g["posterior_truth" + b].mean(),
                 mean_d_post=d.mean(), median_d_post=d.median(), q05_d_post=d.quantile(0.05),
                 q25_d_post=d.quantile(0.25), q75_d_post=d.quantile(0.75), q95_d_post=d.quantile(0.95),
                 median_abs_d_post=d.abs().median(), frac_abs_d_post_gt_0_5=(d.abs() > 0.5).mean(),
                 agree_confident=(g["confident" + a].astype(bool) == g["confident" + b].astype(bool)).mean())
    r.update(n_euploid=len(e),
             fpr_euploid_bwa=e["aneuploid_call" + a].astype(bool).mean() if len(e) else np.nan,
             fpr_euploid_brewery=e["aneuploid_call" + b].astype(bool).mean() if len(e) else np.nan,
             n_wrong_aneuploid_bwa=int((g["aneuploid_call" + a].astype(bool) & ~ca).sum()),
             n_wrong_aneuploid_brewery=int((g["aneuploid_call" + b].astype(bool) & ~cb).sum()))
    return r


def table_by(m, keys, sfx=("_bwa", "_brew")):
    rows = []
    for k, g in m.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        r = dict(zip(keys, k))
        r.update(conc_stats(g, sfx))
        rows.append(r)
    return pd.DataFrame(rows)


def order(df, cols):
    go = {g: i for i, g in enumerate(lib.GROUP_ORDER)}
    do = {g: i for i, g in enumerate(lib.DATASET_ORDER)}
    mo = {g: i for i, g in enumerate(METHODS)}
    s = df.copy()
    sk = []
    for c in cols:
        if c == "group":
            s["_g"] = s[c].map(go); sk.append("_g")
        elif c == "dataset":
            s["_d"] = s[c].map(do); sk.append("_d")
        elif c == "method":
            s["_m"] = s[c].map(mo); sk.append("_m")
        else:
            sk.append(c)
    return s.sort_values(sk).drop(columns=[c for c in ("_g", "_d", "_m") if c in s])


MDC = ["policy", "group", "N", "n", "agree", "agree_between_reps_bwa", "agree_between_reps_brewery", "acc_bwa", "acc_brewery", "d_acc", "n_only_brewery_correct",
       "n_only_bwa_correct", "mean_d_post", "median_d_post", "q25_d_post", "q75_d_post", "median_abs_d_post"]


# ---------------------------------------------------------------- competitors
def pair_methods():
    lib.P.tables = TB
    a = pd.read_csv(os.path.join(TB, "methods_draws.tsv"), **KW)
    b = pd.read_csv(os.path.join(TR, "methods_draws.tsv"), **KW)
    for d in (a, b):
        for c in ("confident", "error", "euploid_truth", "correct", "aneuploid_call", "supported", "soft_truth"):
            d[c] = d[c].astype(str).isin(["True", "1"])
        d["call"] = d["call"].fillna("NA")
    k = ["dataset", "source", "truth", "N", "rep", "method"]
    assert not a.duplicated(k).any() and not b.duplicated(k).any()
    m = a.merge(b, on=k, suffixes=("_bwa", "_brew"), how="outer", indicator=True)
    return m


def comp_stats(g):
    both = g[g["_merge"] == "both"]
    r = dict(n_bwa=int(g["_merge"].isin(["both", "left_only"]).sum()),
             n_brewery=int(g["_merge"].isin(["both", "right_only"]).sum()), n_paired=len(both))
    for s, lab in (("_bwa", "bwa"), ("_brew", "brewery")):
        x = g[g["call" + s].notna() & g["_merge"].isin(["both", "left_only" if s == "_bwa" else "right_only"])]
        sup = x[x["supported" + s] & ~x["error" + s]]
        e = x[x["euploid_truth" + s]]
        eh = e[~e["soft_truth" + s]]
        r["acc_all_" + lab] = x["correct" + s].mean() if len(x) else np.nan
        r["acc_supported_" + lab] = sup["correct" + s].mean() if len(sup) else np.nan
        r["no_result_" + lab] = (x["call" + s] == "NA").mean() if len(x) else np.nan
        r["error_" + lab] = x["error" + s].mean() if len(x) else np.nan
        r["fpr_euploid_hard_" + lab] = eh["aneuploid_call" + s].mean() if len(eh) else np.nan
    r["d_acc_all"] = r["acc_all_brewery"] - r["acc_all_bwa"]
    r["d_acc_supported"] = r["acc_supported_brewery"] - r["acc_supported_bwa"]
    r["d_no_result"] = r["no_result_brewery"] - r["no_result_bwa"]
    r["d_fpr_euploid_hard"] = r["fpr_euploid_hard_brewery"] - r["fpr_euploid_hard_bwa"]
    r["agree_paired"] = (both["call_bwa"] == both["call_brew"]).mean() if len(both) else np.nan
    return r


def comp_table(m, keys):
    rows = []
    for k, g in m.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        r = dict(zip(keys, k))
        r.update(comp_stats(g))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- baseline sensitivity (known karyotype)
def ab_names(df):
    """Sensitivity tables: in each comparison "X vs Y", B = X (first named) and A = Y (second named);
    d_acc = acc_B - acc_A and d_post = posterior_truth_B - posterior_truth_A. Renames every per-run column."""
    ren = {}
    for c in df.columns:
        if c == "n_only_brewery_correct":
            ren[c] = "n_only_B_correct"
        elif c == "n_only_bwa_correct":
            ren[c] = "n_only_A_correct"
        elif c.endswith("_brewery"):
            ren[c] = c[:-len("_brewery")] + "_B"
        elif c.endswith("_bwa"):
            ren[c] = c[:-len("_bwa")] + "_A"
    return df.rename(columns=ren)


def sensitivity():
    """Three runs of the known-karyotype libraries: bwa reads + bwa-trained baselines (supplement),
    brewery reads + bwa-trained baselines, brewery reads + brewery-trained baselines (main)."""
    out = []
    for pol in ("new", "legacy"):
        lib.P.realds = os.path.join(INP, "realds_blbwa")
        x = lib.load_realds(pol)[lib.DRAW_COLS]                       # brewery reads, bwa baselines
        main = read_draws(TR, pol)
        main = main[main["group"] == "emp_known"]
        sup = read_draws(TB, pol)
        sup = sup[sup["group"] == "emp_known"]
        comps = [("baseline: brewery-trained vs bwa-trained (brewery reads)", x, main),
                 ("aligner: brewery vs bwa reads (bwa-trained baselines)", sup, x),
                 ("aligner + baseline: main vs supplement", sup, main)]
        for lab, a, b in comps:
            m = a.merge(b, on=KEY, suffixes=("_bwa", "_brew"), validate="one_to_one")
            assert len(m) == len(a) == len(b)
            m["d_post"] = m["posterior_truth_brew"] - m["posterior_truth_bwa"]
            m["policy"] = lib.POLICY[pol]
            m["comparison"] = lab
            m["class"] = np.where(m["euploid_truth_bwa"].astype(bool), "euploid", "aneuploid")
            out.append(m)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- headline numbers
def headline():
    """Brewery numbers for the abstract / Results, with the bwa value alongside."""
    rows = []
    tb = pd.read_csv(os.path.join(TB, "t3_methods_by_group_N.tsv"), **KW)
    tr = pd.read_csv(os.path.join(TR, "t3_methods_by_group_N.tsv"), **KW)

    def v(t, g, m, n, c):
        s = t[(t.group == g) & (t.method == m) & (t.N == n)][c]
        return float(s.iloc[0]) if len(s) else np.nan
    for g in lib.GROUP_ORDER:
        for n in (10, 100, 1000, 3000, 10000, 30000, 100000, 1000000):
            for c, lab in (("acc_all", "accuracy, all truths"), ("acc_euploid", "accuracy, euploid truths"),
                           ("acc_aneuploid", "accuracy, aneuploid truths"),
                           ("aneu_euploid_of_true_sex", "aneuploid truths called euploid of true sex"),
                           ("fpr_euploid_hard", "euploid (hard) truths called aneuploid")):
                rows.append(dict(item="marthe " + lab, section=GL[g], method="marthe", N=n,
                                 brewery=v(tr, g, "marthe", n, c), bwa=v(tb, g, "marthe", n, c)))
    for m in ["ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"]:
        for g in lib.GROUP_ORDER:
            for n in (10, 100, 1000, 3000, 10000, 100000, 1000000):
                b, a = v(tr, g, m, n, "frac_no_result"), v(tb, g, m, n, "frac_no_result")
                if np.isnan(b) and np.isnan(a):
                    continue
                rows.append(dict(item="no result", section=GL[g], method=m, N=n, brewery=b, bwa=a))
                rows.append(dict(item="euploid (hard) truths called aneuploid", section=GL[g], method=m, N=n,
                                 brewery=v(tr, g, m, n, "fpr_euploid_hard"), bwa=v(tb, g, m, n, "fpr_euploid_hard")))
                rows.append(dict(item="accuracy, supported truths", section=GL[g], method=m, N=n,
                                 brewery=v(tr, g, m, n, "acc_supported"), bwa=v(tb, g, m, n, "acc_supported")))
                rows.append(dict(item="accuracy, all truths", section=GL[g], method=m, N=n,
                                 brewery=v(tr, g, m, n, "acc_all"), bwa=v(tb, g, m, n, "acc_all")))
    h = pd.DataFrame(rows)
    h["diff"] = h["brewery"] - h["bwa"]

    # crossover N* and N50 per dataset x truth (default prior)
    eb = pd.read_csv(os.path.join(TB, "t2_evidence_rate.tsv"), **KW)
    er = pd.read_csv(os.path.join(TR, "t2_evidence_rate.tsv"), **KW)
    k = ["dataset", "truth", "policy", "library"]
    for e in (eb, er):
        e["library"] = e["library"].fillna("")
    cols = ["log_prior_odds", "N_star_mean", "N50_acc", "rate_per_fragment", "loglog_slope_1e3_3e4"]
    ns = er[k + cols].merge(eb[k + cols], on=k, suffixes=("_brewery", "_bwa"), how="outer")
    ns = ns[ns["policy"] == "new"].drop(columns=["policy", "log_prior_odds_bwa"])
    ns["ratio_Nstar_brewery_to_bwa"] = ns["N_star_mean_brewery"] / ns["N_star_mean_bwa"]
    ns["ratio_N50_brewery_to_bwa"] = ns["N50_acc_brewery"] / ns["N50_acc_bwa"]
    ns["event"] = ns["truth"].map(lib.event_key)
    ns = order(ns, ["dataset", "truth", "library"])

    # per event summary of N* (range over cells, pooled known-karyotype cells, not per library)
    pc = ns[ns["library"] == ""]
    ev = pc.groupby("event").agg(
        log_prior_odds=("log_prior_odds_brewery", "first"),
        n_cells=("N_star_mean_brewery", "size"),
        Nstar_min_brewery=("N_star_mean_brewery", "min"), Nstar_max_brewery=("N_star_mean_brewery", "max"),
        Nstar_median_brewery=("N_star_mean_brewery", "median"),
        Nstar_min_bwa=("N_star_mean_bwa", "min"), Nstar_max_bwa=("N_star_mean_bwa", "max"),
        Nstar_median_bwa=("N_star_mean_bwa", "median"),
        N50_median_brewery=("N50_acc_brewery", "median"), N50_median_bwa=("N50_acc_bwa", "median"),
        ratio_Nstar_median=("ratio_Nstar_brewery_to_bwa", "median")).reset_index()
    ev = ev.sort_values("log_prior_odds")

    # known-karyotype libraries: N50 and N* per library
    lb = pd.read_csv(os.path.join(TB, "t1d_emp_known_library_summary.tsv"), **KW)
    lr = pd.read_csv(os.path.join(TR, "t1d_emp_known_library_summary.tsv"), **KW)
    c = ["library", "truth", "soft_truth", "prior", "post1e3", "post1e4", "conf_wrong_300_1e4", "N50", "Nstar",
         "acc_top", "N_top"]
    kl = lr[c].merge(lb[c].drop(columns=["truth", "soft_truth", "prior"]), on="library",
                     suffixes=("_brewery", "_bwa"))
    kl["ratio_N50_brewery_to_bwa"] = kl["N50_brewery"] / kl["N50_bwa"]
    kl["ratio_Nstar_brewery_to_bwa"] = kl["Nstar_brewery"] / kl["Nstar_bwa"]
    return h, ns, ev, kl


# ---------------------------------------------------------------- figure
def plot_concordance(cs, cm, figdir, name="FS4_aligner_concordance", formats=("pdf", "png")):
    """FS4 (manuscript Fig. S6) from concordance_marthe_by_section_N (cs) and
    concordance_methods_by_section_N (cm), as written by main() or read back from those tables."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import figures as FG
    FG.F = figdir
    FG.NAMES = {}
    FG.FORMATS = tuple(formats)
    os.makedirs(figdir, exist_ok=True)
    lib.P.aligner_tag = "brewery (main text) and bwa (supplement)"
    fig, axs = plt.subplots(3, 4, figsize=(7.0, 4.6), sharex=True)
    for i, g in enumerate(lib.GROUP_ORDER):
        s = cs[(cs.group == g) & (cs.policy == lib.POLICY["new"])].sort_values("N")
        x = np.log10(s["N"].astype(float))
        # 1 agreement
        ax = axs[i, 0]
        ax.plot(x, s["agree"], color="#191919", lw=1.2, marker="o", ms=2.5, mfc="white", mew=0.7)
        sl = cs[(cs.group == g) & (cs.policy == lib.POLICY["legacy"])].sort_values("N")
        ax.plot(np.log10(sl["N"].astype(float)), sl["agree"], color="#257de0", lw=0.9, ls=(0, (3, 1.5)))
        rn = s[["agree_between_reps_bwa", "agree_between_reps_brewery"]].mean(axis=1)
        ax.plot(x, rn, color="#8c8c8c", lw=0.9, ls=(0, (1, 1.2)))
        ax.set_ylim(0, 1.02)
        # 2 accuracy
        ax = axs[i, 1]
        ax.plot(x, s["acc_brewery"], color="#191919", lw=1.2, marker="o", ms=2.5, mfc="white", mew=0.7)
        ax.plot(x, s["acc_bwa"], color="#8c8c8c", lw=1.0, ls=(0, (3, 1.5)), marker="s", ms=2.2, mfc="white",
                mew=0.6)
        ax.set_ylim(0, 1.02)
        # 3 posterior-of-truth difference
        ax = axs[i, 2]
        ax.fill_between(x, s["q05_d_post"], s["q95_d_post"], color="#191919", alpha=0.08, lw=0)
        ax.fill_between(x, s["q25_d_post"], s["q75_d_post"], color="#191919", alpha=0.2, lw=0)
        ax.plot(x, s["median_d_post"], color="#191919", lw=1.2)
        ax.plot(x, s["mean_d_post"], color="#191919", lw=0.8, ls=(0, (1, 1.2)))
        ax.axhline(0, color="#8c8c8c", lw=0.5)
        ax.set_ylim(-1, 1)
        # 4 accuracy difference per method
        ax = axs[i, 3]
        ax.axhline(0, color="#8c8c8c", lw=0.5)
        for m in ["marthe", "ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"]:
            t = cm[(cm.group == g) & (cm.method == m)].sort_values("N")
            t = t[t["d_acc_all"].notna()]
            if not len(t):
                continue
            ax.plot(np.log10(t["N"].astype(float)), t["d_acc_all"], color=FG.MCOL[m], marker=FG.MMK[m], ms=2.3,
                    mfc="white", mew=0.6, lw=1.3 if m == "marthe" else 0.8, zorder=4 if m == "marthe" else 3)
        ax.set_ylim(-0.35, 0.35)
        for j in range(4):
            FG.xaxis(axs[i, j], labels=(i == 2))
            FG.style(axs[i, j])
        axs[i, 0].set_ylabel(FG.GLAB[g], fontsize=6.5)
    tit = ["marthe call agreement\n(same draw, brewery vs bwa)", "marthe accuracy",
           "posterior of truth,\nbrewery − bwa (per draw)", "accuracy, brewery − bwa\n(all truths, per method)"]
    for j in range(4):
        axs[0, j].set_title(tit[j])
        axs[2, j].set_xlabel("reads drawn, N")
    h1 = [Line2D([0], [0], color="#191919", lw=1.2, marker="o", ms=2.5, mfc="white", label="default prior"),
          Line2D([0], [0], color="#257de0", lw=0.9, ls=(0, (3, 1.5)), label="legacy prior"),
          Line2D([0], [0], color="#8c8c8c", lw=0.9, ls=(0, (1, 1.2)), label="two replicates,\nsame aligner")]
    axs[2, 0].legend(handles=h1, loc="lower right", frameon=False, handlelength=2.2)
    h2 = [Line2D([0], [0], color="#191919", lw=1.2, marker="o", ms=2.5, mfc="white", label="brewery"),
          Line2D([0], [0], color="#8c8c8c", lw=1.0, ls=(0, (3, 1.5)), marker="s", ms=2.2, mfc="white",
                 label="bwa")]
    axs[2, 1].legend(handles=h2, loc="lower right", frameon=False, handlelength=2.2)
    from matplotlib.patches import Patch
    h3 = [Line2D([0], [0], color="#191919", lw=1.2, label="median"),
          Line2D([0], [0], color="#191919", lw=0.8, ls=(0, (1, 1.2)), label="mean"),
          Patch(color="#191919", alpha=0.2, lw=0, label="25–75 %"), Patch(color="#191919", alpha=0.08, lw=0,
                                                                         label="5–95 %")]
    axs[2, 2].legend(handles=h3, loc="lower right", frameon=False, handlelength=1.8, ncol=2, columnspacing=0.8)
    h4 = [Line2D([0], [0], color=FG.MCOL[m], marker=FG.MMK[m], ms=2.3, mfc="white", lw=1.3 if m == "marthe" else 0.8,
                 label=FG.MLAB[m]) for m in ["marthe", "ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"]]
    fig.legend(handles=h4, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=7, frameon=False, handlelength=2)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    FG.save(fig, name)
    print("wrote", name)


def figure_tables(bwa_tables, brew_tables):
    """The two tables plotted by plot_concordance(), recomputed (as in main()) from the per-draw tables
    draws_all_{new,legacy}.tsv and methods_draws.tsv of the two runs; used by paper/figures/make_all.py
    on the Zenodo results (main_brewery = brewery run, supplement_bwa = bwa run)."""
    global TB, TR
    TB, TR = os.path.abspath(bwa_tables), os.path.abspath(brew_tables)
    mm = pd.concat([pair_marthe("new"), pair_marthe("legacy")], ignore_index=True)
    cs = order(table_by(mm, ["policy", "group", "N"]), ["policy", "group", "N"])
    cs["section"] = cs["group"].map(GL)
    pm = pair_methods()
    pm["group"] = pm["group_bwa"].fillna(pm["group_brew"])
    cm = order(comp_table(pm, ["method", "group", "N"]), ["method", "group", "N"])
    return cs, cm


def setup(argv=None):
    global O, TB, TR, FIG, INP
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True,
                   help="brewery analysis root (tables/ of analysis.py; outputs go to tables/ and figures/)")
    p.add_argument("--inputs", help="brewery input layout of prepare_inputs.py (default: <out>/inputs)")
    p.add_argument("--bwa-tables", required=True, help="tables directory of the bwa analysis run")
    p.add_argument("--bwa-lowN-draws", required=True, help="bwa lowN draws_new.tsv (seed check)")
    p.add_argument("--bwa-realds-bench", required=True, help="bwa known-karyotype bench.tsv (seed check)")
    p.add_argument("--bwa-full-bench", required=True, help="bwa full_v1 bench.tsv (seed check)")
    p.add_argument("--code", default=lib.DEFAULTS["code"], help="marthe code root (default: %(default)s)")
    a = p.parse_args(argv)
    O = os.path.abspath(a.out)
    INP = os.path.abspath(a.inputs or os.path.join(O, "inputs"))
    TB = os.path.abspath(a.bwa_tables)
    TR = os.path.join(O, "tables")
    FIG = os.path.join(O, "figures")
    SEED_BWA.update(lowN=a.bwa_lowN_draws, realds=a.bwa_realds_bench, full=a.bwa_full_bench)
    lib.configure(argparse.Namespace(**dict(lib.DEFAULTS, out=O, code=a.code, aligner_tag="brewery and bwa"),
                                     tables=None, figures=None, summary=None))


def main():
    setup()
    sc = seed_check()
    write(sc, "concordance_seed_check")

    mm = pd.concat([pair_marthe("new"), pair_marthe("legacy")], ignore_index=True)
    cs = order(table_by(mm, ["policy", "group", "N"]), ["policy", "group", "N"])
    cs["section"] = cs["group"].map(GL)
    write(cs, "concordance_marthe_by_section_N", MDC)
    cd = order(table_by(mm, ["policy", "dataset", "N"]), ["policy", "dataset", "N"])
    write(cd, "concordance_marthe_by_dataset_N", ["policy", "dataset", "N", "n", "agree", "acc_bwa", "acc_brewery",
                                                   "d_acc", "mean_d_post", "median_abs_d_post"])
    mm["class"] = np.where(mm["euploid_truth_bwa"].astype(bool), "euploid", "aneuploid")
    cc = order(table_by(mm, ["policy", "group", "class", "N"]), ["policy", "group", "class", "N"])
    write(cc, "concordance_marthe_by_section_class_N",
          ["policy", "group", "class", "N", "n", "agree", "acc_bwa", "acc_brewery", "d_acc", "mean_d_post",
           "fpr_euploid_bwa", "fpr_euploid_brewery"])
    ct = order(table_by(mm[mm.policy == lib.POLICY["new"]], ["dataset", "truth"]), ["dataset", "truth"])
    write(ct, "concordance_marthe_by_dataset_truth",
          ["dataset", "truth", "n", "agree", "acc_bwa", "acc_brewery", "d_acc", "n_only_brewery_correct",
           "n_only_bwa_correct", "mcnemar_p", "mean_d_post"])
    # pooled over N per section (default prior) and overall
    cp = order(table_by(mm, ["policy", "group"]), ["policy", "group"])
    allr = table_by(mm.assign(group="all"), ["policy", "group"])
    cp = pd.concat([cp, allr], ignore_index=True)
    write(cp, "concordance_marthe_by_section", ["policy", "group", "n", "agree", "acc_bwa", "acc_brewery", "d_acc",
                                                "n_only_brewery_correct", "n_only_bwa_correct", "mcnemar_p",
                                                "mean_d_post", "median_abs_d_post", "frac_abs_d_post_gt_0_5",
                                                "fpr_euploid_bwa", "fpr_euploid_brewery", "n_wrong_aneuploid_bwa",
                                                "n_wrong_aneuploid_brewery"])
    # discordant draws (default prior): the per-draw list
    dis = mm[(mm.policy == lib.POLICY["new"]) & (mm.call_bwa != mm.call_brew)]
    dis = dis[KEY + ["group", "call_bwa", "call_brew", "posterior_truth_bwa", "posterior_truth_brew",
                     "posterior_of_call_bwa", "posterior_of_call_brew", "correct_bwa", "correct_brew",
                     "n_used_bwa", "n_used_brew"]]
    dis.to_csv(os.path.join(TR, "concordance_marthe_discordant_draws.tsv"), sep="\t", index=False,
               float_format="%.6g")

    pm = pair_methods()
    pm["group"] = pm["group_bwa"].fillna(pm["group_brew"])
    cm = order(comp_table(pm, ["method", "group", "N"]), ["method", "group", "N"])
    write(cm, "concordance_methods_by_section_N",
          ["method", "group", "N", "n_paired", "agree_paired", "acc_all_bwa", "acc_all_brewery", "d_acc_all",
           "acc_supported_bwa", "acc_supported_brewery", "no_result_bwa", "no_result_brewery",
           "fpr_euploid_hard_bwa", "fpr_euploid_hard_brewery"])
    cmp_ = comp_table(pm[pm["N"].astype(float) >= 1000], ["method", "group"])
    cmp_ = order(cmp_, ["method", "group"])
    write(cmp_, "concordance_methods_by_section_ge1e3",
          ["method", "group", "n_paired", "agree_paired", "acc_all_bwa", "acc_all_brewery", "d_acc_all",
           "acc_supported_bwa", "acc_supported_brewery", "d_acc_supported", "no_result_bwa", "no_result_brewery",
           "error_bwa", "error_brewery", "fpr_euploid_hard_bwa", "fpr_euploid_hard_brewery"])

    sv = sensitivity()
    ss = table_by(sv, ["comparison", "policy", "N"])
    ss = ss.sort_values(["comparison", "policy", "N"])
    ss = ab_names(ss)
    write(ss, "sensitivity_baseline_by_N",
          ["comparison", "policy", "N", "n", "agree", "acc_A", "acc_B", "d_acc", "n_only_B_correct",
           "n_only_A_correct", "mean_d_post", "median_abs_d_post", "fpr_euploid_A", "fpr_euploid_B"])
    sp = table_by(sv, ["comparison", "policy"]).sort_values(["comparison", "policy"])
    sp2 = table_by(sv, ["comparison", "policy", "class"]).sort_values(["comparison", "policy", "class"])
    sp = pd.concat([sp.assign(**{"class": "all"}), sp2], ignore_index=True)
    sp = ab_names(sp)
    write(sp, "sensitivity_baseline_pooled",
          ["comparison", "policy", "class", "n", "agree", "acc_A", "acc_B", "d_acc", "n_only_B_correct",
           "n_only_A_correct", "mcnemar_p", "mean_d_post", "median_abs_d_post", "fpr_euploid_A", "fpr_euploid_B"])
    sl = table_by(sv[sv.policy == lib.POLICY["new"]], ["comparison", "library", "truth"])
    sl = ab_names(sl)
    write(sl, "sensitivity_baseline_by_library",
          ["comparison", "library", "truth", "n", "agree", "acc_A", "acc_B", "d_acc", "mean_d_post"])
    # library N50 under the three runs (default prior)
    rows = []
    for comp, side, run in (("aligner: brewery vs bwa reads (bwa-trained baselines)", "_bwa", "bwa reads, bwa BL"),
                            ("baseline: brewery-trained vs bwa-trained (brewery reads)", "_bwa",
                             "brewery reads, bwa BL"),
                            ("baseline: brewery-trained vs bwa-trained (brewery reads)", "_brew",
                             "brewery reads, brewery BL")):
        x = sv[(sv.comparison == comp) & (sv.policy == lib.POLICY["new"])]
        for (l, t), g in x.groupby(["library", "truth"]):
            acc = g.groupby("N")["correct" + side].apply(lambda s: s.astype(bool).mean())
            n50 = lib.interp_cross(acc.index.values, acc.values, 0.5) if not lib.C.is_euploid(t) else np.nan
            rows.append(dict(run=run, library=l, truth=t, N50=n50, acc_max_N=acc.iloc[-1],
                             acc_mean_ge1e4=acc[acc.index >= 1e4].mean()))
    n50 = pd.DataFrame(rows).pivot_table(index=["library", "truth"], columns="run", values="N50").reset_index()
    n50 = n50.dropna(subset=["bwa reads, bwa BL"])
    write(n50, "sensitivity_baseline_N50_by_library")

    h, ns, ev, kl = headline()
    write(h, "headline_brewery_vs_bwa", nd=3)
    write(ns, "headline_brewery_Nstar_by_dataset_truth",
          ["dataset", "truth", "library", "log_prior_odds_brewery", "N_star_mean_brewery", "N_star_mean_bwa",
           "ratio_Nstar_brewery_to_bwa", "N50_acc_brewery", "N50_acc_bwa", "ratio_N50_brewery_to_bwa"])
    write(ev, "headline_brewery_Nstar_by_event")
    write(kl, "headline_brewery_known_library_N50",
          ["library", "truth", "soft_truth", "N50_brewery", "N50_bwa", "ratio_N50_brewery_to_bwa", "Nstar_brewery",
           "Nstar_bwa", "conf_wrong_300_1e4_brewery", "conf_wrong_300_1e4_bwa", "acc_top_brewery", "N_top_brewery"])

    plot_concordance(cs, cm, FIG)


if __name__ == "__main__":
    main()
