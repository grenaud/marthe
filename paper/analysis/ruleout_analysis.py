#!/usr/bin/env python3
"""Rule-out quality metric of euploid calls (euploid_not_established flag, not_excluded,
log10_bf_vs_ruleout, n_needed_euploid) under the default prior SX10_wnoY1,1,0.3,0, both aligners.

Inputs (read only):
  <ruleout>/<aligner>_{lowN,full,realds}.tsv   bench/ruleout.py per draw (7 sidecar sets)
  <ruleout>/brewery_realds_blbwa.tsv           the same, brewery reads with bwa-trained baselines
  <ruleout>/brewery_power.tsv                  extract_power.py (format-2 sidecars, brewery only)
  harmonized draws_all_new.tsv                 --bwa-tables / --brewery-tables (analysis.py runs)
  t2_evidence_rate.tsv                         N* and N50 per dataset x truth (same two roots)
Outputs: <out>/tables/*.tsv (+ .md), <out>/figures/R*.{pdf,png}.

    ruleout_analysis.py --ruleout DIR --brewery-tables DIR --bwa-tables DIR --out DIR

The plots (R1-R3 = manuscript Fig. 6, S4, S5) are plot_ruleout(), which needs only the tables
flag_by_group_N, confident_established_by_group_N, n_needed_vs_Nstar_N50_by_dataset_truth and
established_depth_vs_n_needed_by_dataset_euploid (paper/figures/make_all.py).

Units.  The depth N of the benchmark (and N*, N50 and the observed depths derived from it) counts
the reads sampled for a draw.  n_needed_euploid and nn_truth count retained fragments, the N of the
likelihood (marthelib/model.py n_needed_vs_euploid), which is the draw's n_used: reads that fail the
filters or fall in unused bins are not counted.  Every comparison of the two is made in reads: a
draw's n_needed is converted with its own retention, n_needed * N / n_used (columns *_reads), so
that libraries with different retention (0.2 to 0.98 in the benchmark) can be pooled.  The
fragment-scale counterparts (crossing against the median n_used of each depth) are kept as checks.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

C = None
KW = lib.KW
RO = TAB = FIG = None                     # set by setup()
ROOTS = {"brewery": None, "bwa": None}
ALIGNERS = ["brewery", "bwa"]
POL = "SX10_wnoY1,1,0.3,0"
BANDS = [("10-300", 10, 300), ("1e3-3e3", 1e3, 3e3), ("1e4-3e4", 1e4, 3e4), ("1e5-1e6", 1e5, 1e6)]
GROUPS = ["sim", "emp_insilico", "emp_known", "emp_all"]
GLAB = {"sim": "Simulations", "emp_insilico": "Downsampled empirical, in-silico karyotype",
        "emp_known": "Downsampled empirical, known karyotype", "emp_all": "Downsampled empirical, all"}


def band_of(n):
    for b, lo, hi in BANDS:
        if lo <= n <= hi:
            return b
    return "NA"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def labels_of(s):
    if not isinstance(s, str) or s in ("", "-"):
        return []
    return [C.marthe_label(x) for x in s.split(",") if x]


def load(al):
    lib.P.tables = ROOTS[al]
    d = lib.read_draws("new")
    ro = pd.concat([pd.read_csv(os.path.join(RO, "%s_%s.tsv" % (al, s)), **KW)
                    for s in ("lowN", "full", "realds")], ignore_index=True)
    ro = ro[ro["policy"] == POL].copy()
    ro["dataset"] = lib.rename_dataset(ro["dataset"])
    ro = ro.rename(columns={"source": "library", "call": "ro_raw_call", "posterior": "ro_posterior"})
    keep = ["dataset", "library", "case", "N", "rep", "ro_raw_call", "ro_posterior", "log10_bf_vs_second",
            "bf_alternative", "not_excluded", "n_needed_euploid", "log10_bf_vs_ruleout", "ruleout_alternative",
            "euploid_not_established"]
    d["library"] = d["library"].astype(str)
    ro["library"] = ro["library"].astype(str)
    m = d.merge(ro[keep], on=["dataset", "library", "case", "N", "rep"], how="left", validate="one_to_one")
    has = m["ro_raw_call"].notna()
    # consistency: the policy call of ruleout.py = the call of the draws table
    bad = has & (m["ro_raw_call"] != m["raw_call"])
    assert not bad.any(), m.loc[bad, ["dataset", "case", "N", "rep", "raw_call", "ro_raw_call"]].head()
    dp = (m.loc[has, "ro_posterior"] - m.loc[has, "posterior_of_call"]).abs().max()
    print("%s: %d draws, %d with rule-out row (%d without: %s); max |posterior diff| %.2g" % (
        al, len(m), has.sum(), (~has).sum(), m.loc[~has, "status"].value_counts().to_dict(), dp))
    m["aligner"] = al
    m["has_ro"] = has
    m["band"] = m["N"].map(band_of)
    m["eupc"] = m["call"].isin(["XX", "XY"])
    m["flag"] = m["euploid_not_established"] == "yes"
    m["conf"] = m["posterior_of_call"] >= 0.9
    m["wrong_eup"] = ~m["euploid_truth"] & m["eupc"] & has
    m["wrong_eup_ts"] = m["wrong_eup"] & (m["cat"] == "euploid of true sex")
    m["corr_eup"] = m["euploid_truth"] & m["correct"] & has
    m["ne_labels"] = m["not_excluded"].map(labels_of)
    m["ro_alt_label"] = m["ruleout_alternative"].map(lambda x: C.marthe_label(x) if isinstance(x, str)
                                                     and x not in ("", "-") else None)
    m["truth_in_ne"] = [t in ls for t, ls in zip(m["truth"], m["ne_labels"])]
    m["truth_is_weakest"] = m["ro_alt_label"] == m["truth"]
    m["nn"] = pd.to_numeric(m["n_needed_euploid"].replace("-", np.nan), errors="coerce")
    m["lbf_ro"] = pd.to_numeric(m["log10_bf_vs_ruleout"].replace("-", np.nan), errors="coerce")
    add_retention(m)
    return m


def add_retention(m):
    """Retention of each draw, ret = n_used / N (retained fragments per sampled read; NaN without
    fragments), and n_needed_euploid converted to sampled reads, nn_reads = nn / ret (see Units)."""
    used = pd.to_numeric(m["n_used"], errors="coerce")
    m["ret"] = (used / m["N"]).where(used > 0)
    m["nn_reads"] = m["nn"] / m["ret"]
    return m


def ruleout_set_labels(m):
    """Rule-out karyotype labels seen in any not_excluded list (the default set)."""
    s = set()
    for ls in m["ne_labels"]:
        s.update(ls)
    return s - {"XX", "XY"}


def frac(x):
    n = int(len(x))
    k = int(np.sum(x))
    lo, hi = wilson(k, n)
    return n, k, (k / n if n else np.nan), lo, hi


def with_emp_all(m):
    e = m[m["group"].isin(["emp_insilico", "emp_known"])].copy()
    e["group"] = "emp_all"
    return pd.concat([m, e], ignore_index=True)


def flag_table(m, by):
    rows = []
    for k, g in m.groupby(by, sort=False):
        r = dict(zip(by, k if isinstance(k, tuple) else (k,)))
        for nm, sel in [("wrong_eup", g["wrong_eup"]), ("wrong_eup_ts", g["wrong_eup_ts"]),
                        ("wrong_eup_conf", g["wrong_eup"] & g["conf"]),
                        ("wrong_eup_inset", g["wrong_eup"] & g["truth_in_set"]),
                        ("wrong_eup_inset_conf", g["wrong_eup"] & g["truth_in_set"] & g["conf"]),
                        ("corr_eup", g["corr_eup"]), ("corr_eup_conf", g["corr_eup"] & g["conf"])]:
            n, kk, p, lo, hi = frac(g.loc[sel, "flag"])
            r["n_" + nm] = n
            r["flag_" + nm] = p
            if nm in ("wrong_eup", "wrong_eup_conf", "corr_eup", "corr_eup_conf"):
                r["flag_%s_lo" % nm], r["flag_%s_hi" % nm] = lo, hi
        r["median_lbf_ro_corr_eup"] = g.loc[g["corr_eup"], "lbf_ro"].median()
        r["median_lbf_ro_wrong_eup"] = g.loc[g["wrong_eup"], "lbf_ro"].median()
        rows.append(r)
    return pd.DataFrame(rows)


def truth_ne_table(m, by):
    rows = []
    s = m[m["wrong_eup_ts"] & m["truth_in_set"]]
    for k, g in s.groupby(by, sort=False):
        r = dict(zip(by, k if isinstance(k, tuple) else (k,)))
        r["n_wrong_eup_ts_inset"] = len(g)
        r["flag"] = g["flag"].mean()
        r["truth_in_not_excluded"] = g["truth_in_ne"].mean()
        r["truth_is_weakest_ruleout"] = g["truth_is_weakest"].mean()
        r["n_conf"] = int(g["conf"].sum())
        r["truth_in_not_excluded_conf"] = g.loc[g["conf"], "truth_in_ne"].mean() if g["conf"].any() else np.nan
        r["median_n_not_excluded"] = g["ne_labels"].map(len).median()
        rows.append(r)
    return pd.DataFrame(rows)


def combined_table(m, by):
    """Euploid calls: error rate (call != truth) for posterior >= 0.9 alone and with no flag; and the
    share of euploid-truth draws that get a correct confident (/ confident and established) call."""
    rows = []
    for k, g in m[m["has_ro"]].groupby(by, sort=False):
        r = dict(zip(by, k if isinstance(k, tuple) else (k,)))
        e = g[g["eupc"]]
        for nm, sel in [("conf", e["conf"]), ("conf_est", e["conf"] & ~e["flag"])]:
            x = e[sel]
            r["n_" + nm] = len(x)
            r["n_err_" + nm] = int((~x["correct"]).sum())
            r["err_" + nm] = (~x["correct"]).mean() if len(x) else np.nan
            lo, hi = wilson(int((~x["correct"]).sum()), len(x))
            r["err_%s_lo" % nm], r["err_%s_hi" % nm] = lo, hi
            r["n_err_aneu_" + nm] = int((~x["euploid_truth"]).sum())
        eu = g[g["euploid_truth"]]
        r["n_euploid_truth"] = len(eu)
        r["yield_conf"] = (eu["correct"] & eu["conf"]).mean() if len(eu) else np.nan
        r["yield_conf_est"] = (eu["correct"] & eu["conf"] & ~eu["flag"]).mean() if len(eu) else np.nan
        an = g[~g["euploid_truth"]]
        r["n_aneuploid_truth"] = len(an)
        r["aneu_called_conf_eup"] = (an["eupc"] & an["conf"]).mean() if len(an) else np.nan
        r["aneu_called_conf_est_eup"] = (an["eupc"] & an["conf"] & ~an["flag"]).mean() if len(an) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def write(df, name, md=True):
    df.to_csv(os.path.join(TAB, name + ".tsv"), sep="\t", index=False, float_format="%.4g", na_rep="NA")
    if md:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in df.itertuples(index=False):
            lines.append("| " + " | ".join(("%.3g" % v) if isinstance(v, float) else str(v) for v in r) + " |")
        open(os.path.join(TAB, name + ".md"), "w").write("\n".join(lines) + "\n")


def power_tables(m):
    """Brewery: n_needed vs N, N* and N50."""
    p = pd.read_csv(os.path.join(RO, "brewery_power.tsv"), **KW)
    p["dataset"] = lib.rename_dataset(p["dataset"])
    p["library"] = p["source"].astype(str)
    b = m[m["aligner"] == "brewery"]
    x = b.merge(p[["dataset", "library", "case", "N", "rep", "nn_euploid_XX", "nn_euploid_XY", "binding_XX",
                   "binding_XY", "nn_truth"]], on=["dataset", "library", "case", "N", "rep"], how="left",
                validate="one_to_one")
    x["nn_eup_truthsex"] = np.where(x["tsex"] == "F", x["nn_euploid_XX"], x["nn_euploid_XY"])
    x["binding_truthsex"] = np.where(x["tsex"] == "F", x["binding_XX"], x["binding_XY"])
    # the power table counts retained fragments; *_reads: converted with the draw's retention (Units)
    x["nn_truth_reads"] = x["nn_truth"] / x["ret"]
    x["nn_eup_truthsex_reads"] = x["nn_eup_truthsex"] / x["ret"]
    # (a) n_needed_euploid of euploid calls vs N (ruleout.py column), by group; and calibration of the flag
    rows = []
    for (g, n), s in with_emp_all(x).groupby(["group", "N"]):
        c = s[s["corr_eup"]]
        w = s[s["wrong_eup"]]
        r = dict(group=g, N=n, n_corr_eup=len(c))
        f = np.isfinite(c["nn"])
        r["median_nn_corr_eup"] = c.loc[f, "nn"].median()
        r["q25_nn_corr_eup"] = c.loc[f, "nn"].quantile(0.25)
        r["q75_nn_corr_eup"] = c.loc[f, "nn"].quantile(0.75)
        r["median_nn_reads_corr_eup"] = c.loc[f, "nn_reads"].median()
        r["frac_inf_nn_corr_eup"] = (~f).mean() if len(c) else np.nan
        # the draw has reached n_needed: n_used >= n_needed (fragments), i.e. N >= nn_reads
        r["frac_used_ge_nn_corr_eup"] = (c["n_used"] >= c["nn"]).mean() if len(c) else np.nan
        r["frac_established_corr_eup"] = (~c["flag"]).mean() if len(c) else np.nan
        # agreement of the expectation (n_used >= n_needed) with the observed flag
        r["agree_pred_obs_corr_eup"] = ((c["n_used"] >= c["nn"]) == ~c["flag"]).mean() if len(c) else np.nan
        r["n_wrong_eup"] = len(w)
        r["median_nn_wrong_eup"] = w["nn"].median()
        r["frac_used_ge_nn_wrong_eup"] = (w["n_used"] >= w["nn"]).mean() if len(w) else np.nan
        rows.append(r)
    t_n = pd.DataFrame(rows)
    # (b) per dataset x truth: n_needed of the truth karyotype (against the euploid of its sex) and the
    #     joint n_needed_euploid of that sex, median over draws at N >= 1e4 (stable nuisance fit), vs N*, N50;
    #     the ratios to N* and N50 are in reads (nn_truth_reads_median: median of the per-draw conversion)
    fits = pd.read_csv(os.path.join(ROOTS["brewery"], "t2_evidence_rate.tsv"), **KW)
    fits = fits[(fits["policy"] == "new") & fits["library"].isna()]
    rows = []
    hi = x[x["N"] >= 1e4]
    for (ds, t), s in hi[~hi["euploid_truth"]].groupby(["dataset", "truth"]):
        f = fits[(fits["dataset"] == ds) & (fits["truth"] == t)]
        r = dict(dataset=ds, group=lib.GROUP_OF[ds], truth=t, n_draws=len(s),
                 nn_truth_median=s["nn_truth"].median(), nn_truth_q25=s["nn_truth"].quantile(0.25),
                 nn_truth_q75=s["nn_truth"].quantile(0.75),
                 retention_median=s["ret"].median(),
                 nn_truth_reads_median=s["nn_truth_reads"].median(),
                 nn_truth_reads_q25=s["nn_truth_reads"].quantile(0.25),
                 nn_truth_reads_q75=s["nn_truth_reads"].quantile(0.75),
                 nn_euploid_sex_median=s["nn_eup_truthsex"].median(),
                 nn_euploid_sex_reads_median=s["nn_eup_truthsex_reads"].median(),
                 binding_mode=s["binding_truthsex"].mode().iloc[0] if len(s) else "NA",
                 N_star=f["N_star_mean"].iloc[0] if len(f) else np.nan,
                 N50=f["N50_acc"].iloc[0] if len(f) else np.nan)
        r["ratio_nn_truth_to_Nstar"] = r["nn_truth_reads_median"] / r["N_star"]
        r["ratio_nn_truth_to_N50"] = r["nn_truth_reads_median"] / r["N50"]
        r["ratio_nn_euploid_to_N50"] = r["nn_euploid_sex_reads_median"] / r["N50"]
        rows.append(r)
    t_k = pd.DataFrame(rows)
    # (c) n_needed_k of the truth karyotype vs N (median over aneuploid-truth draws in the set), by group
    rows = []
    for (g, n), s in with_emp_all(x[~x["euploid_truth"] & x["nn_truth"].notna()]).groupby(["group", "N"]):
        rows.append(dict(group=g, N=n, n=len(s), median_nn_truth=s["nn_truth"].median(),
                         median_nn_truth_reads=s["nn_truth_reads"].median(),
                         median_nn_euploid_truthsex=s["nn_eup_truthsex"].median()))
    t_kn = pd.DataFrame(rows)
    # (d) per dataset x sex of the euploid: joint n_needed_euploid by N (all draws of that truth sex)
    rows = []
    for (ds, sx, n), s in x.groupby(["dataset", "tsex", "N"]):
        rows.append(dict(dataset=ds, euploid="XX" if sx == "F" else "XY", N=n, n=len(s),
                         median_nn_euploid=s["nn_eup_truthsex"].median(),
                         median_nn_euploid_reads=s["nn_eup_truthsex_reads"].median(),
                         binding_mode=s["binding_truthsex"].mode().iloc[0]))
    t_dn = pd.DataFrame(rows)
    t_e = established_vs_n_needed(x, fits)
    return x, t_n, t_k, t_kn, t_dn, t_e


def established_vs_n_needed(x, fits):
    """(e) of power_tables(); x = brewery draws (load()), fits = brewery t2_evidence_rate, policy new, pooled."""
    # (e) observed depth (sampled reads) at which half of the correct euploid calls are established
    #     (no flag), per dataset x euploid, vs the median predicted depth of those calls in reads,
    #     n_needed_euploid * N / n_used (N >= 1e3: stable nuisance fit).  controls = all: every source;
    #     reference: only the sources of established karyotype (soft_truth False), for the dataset x
    #     euploid sets that contain a soft truth (the libraries with known karyotypes: Oase, prs012WGC);
    #     controls = <library>: each library of a set that pools several (pooling libraries of different
    #     retention moves both medians).  The plot uses controls = all.
    #     Fragment-scale check: crossing against the median n_used of each depth, vs the median n_needed.
    rows = []
    c = x[x["corr_eup"]]
    soft = c["soft_truth"].astype(bool) if "soft_truth" in c else pd.Series(False, index=c.index)
    for (ds, t), s0 in c.groupby(["dataset", "truth"]):
        sets = [("all", s0)]
        if soft[s0.index].any():
            sets.append(("reference", s0[~soft[s0.index]]))
        if s0["library"].nunique() > 1:
            sets += [(lb, s) for lb, s in s0.groupby("library")]
        for ctl, s in sets:
            a = s.groupby("N").agg(est=("flag", lambda v: 1 - v.mean()), used=("n_used", "median"))
            h = s[s["N"] >= 1e3]
            r = dict(dataset=ds, group=lib.GROUP_OF[ds], euploid=t, controls=ctl, n_draws=len(s),
                     N_est50_obs=lib.interp_cross(a.index.values, a["est"].values, 0.5),
                     N_est90_obs=lib.interp_cross(a.index.values, a["est"].values, 0.9),
                     nn_euploid_reads_median=h["nn_reads"].median(),
                     nn_euploid_median=h["nn"].median(),
                     retention_median=h["ret"].median(),
                     nfrag_est50_obs=lib.interp_cross(a["used"].values, a["est"].values, 0.5),
                     binding_mode=h["ruleout_alternative"].mode().iloc[0])
            r["ratio_obs50_to_nn"] = r["N_est50_obs"] / r["nn_euploid_reads_median"]
            r["ratio_frag_obs50_to_nn"] = r["nfrag_est50_obs"] / r["nn_euploid_median"]
            fs = fits[(fits["dataset"] == ds) & (fits["truth"].map(lib.truth_sex) == lib.truth_sex(t))
                      & ~fits["truth"].str.contains("del5p")]   # in the rule-out set only
            if len(fs):
                k = fs["N50_acc"].idxmax()
                r["slowest_aneuploidy"] = fs.loc[k, "truth"]
                r["slowest_N50"] = fs.loc[k, "N50_acc"]
                r["slowest_Nstar"] = fs.loc[k, "N_star_mean"]
            rows.append(r)
    return pd.DataFrame(rows)


def draws_from_table(dr):
    """The columns of load() that flag_table(), combined_table() and established_vs_n_needed() use,
    rebuilt from the per-draw table draws_ruleout.tsv written by main() (Zenodo: ruleout/); used by
    paper/figures/make_all.py.  A draw without a rule-out row (no fragments) has NA rule-out columns.
    established_vs_n_needed() also needs n_used and soft_truth: in draws_ruleout.tsv from this version
    on, else to be merged in from the draws_all_new.tsv of the same alignment (make_all.py does)."""
    m = dr.copy()
    for c in ("correct", "euploid_truth", "truth_in_set", "eupc", "conf", "flag", "truth_in_ne", "soft_truth"):
        if c in m:
            m[c] = m[c].astype(str).isin(["True", "1"])
    m["library"] = m["library"].astype(str)
    has = m["ruleout_alternative"].notna()
    m["has_ro"] = has
    m["wrong_eup"] = ~m["euploid_truth"] & m["eupc"] & has
    m["wrong_eup_ts"] = m["wrong_eup"] & (m["cat"] == "euploid of true sex")
    m["corr_eup"] = m["euploid_truth"] & m["correct"] & has
    m["nn"] = pd.to_numeric(m["n_needed_euploid"].replace("-", np.nan), errors="coerce")
    m["lbf_ro"] = pd.to_numeric(m["log10_bf_vs_ruleout"].replace("-", np.nan), errors="coerce")
    if "n_used" in m:
        add_retention(m)
    return m


# ------------------------------------------------------------------ figures
R_NAMES = ["R1_flag_rate_vs_N", "R2_confident_vs_established", "R3_n_needed_vs_Nstar"]


def plot_ruleout(fl_n, cb_n, t_k, t_e, figdir, names=None, formats=("pdf", "png")):
    """R1-R3 from flag_by_group_N (fl_n), confident_established_by_group_N (cb_n),
    n_needed_vs_Nstar_N50_by_dataset_truth (t_k) and established_depth_vs_n_needed_by_dataset_euploid
    (t_e), as computed by main() or read back from those tables.  names: {R name: output file stem}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import figures as FG   # rcParams, palette and axes helpers of the manuscript figures
    names = dict(names or {})
    FIG = figdir
    os.makedirs(FIG, exist_ok=True)
    ALS = {"brewery": dict(ls="-", marker="o", mfc=None), "bwa": dict(ls=(0, (3, 1.5)), marker="o",
                                                                       mfc="white")}
    COLW = FG.CCOL["euploid of true sex"]   # aneuploid truth called euploid (prior mode)
    COLC = FG.CCOL["correct"]               # euploid truth called euploid
    groups = ["sim", "emp_insilico", "emp_known"]
    GT = {"sim": "Simulations", "emp_insilico": "Downsampled empirical,\nin-silico karyotype",
          "emp_known": "Downsampled empirical,\nknown karyotype"}

    def line(ax, s, col, ycol, al, nmin=5):
        s = s[s["n_" + ycol.replace("flag_", "")] >= nmin] if ycol.startswith("flag_") else s
        st = ALS[al]
        x = np.log10(s["N"].values)
        y = s[ycol].values * 100
        ax.plot(x, y, color=col, lw=1.1, ls=st["ls"], zorder=3)
        ax.plot(x, y, color=col, lw=0, marker=st["marker"], ms=2.6, mfc=st["mfc"] or col, mew=0.7, zorder=4)

    def save(fig, name, note):
        r = fig.canvas.get_renderer()
        bb = fig.get_tightbbox(r)
        w, h = fig.get_size_inches()
        fig.text(bb.x1 / w, bb.y0 / h - 0.005, note, ha="right", va="top", fontsize=4.8, color="#9c9c9c")
        for ext in formats:
            fig.savefig(os.path.join(FIG, "%s.%s" % (names.get(name, name), ext)), bbox_inches="tight",
                        pad_inches=0.02,
                        metadata={"pdf": {"Subject": "aligners: brewery (main), bwa (supplement)"},
                                  "png": {"Description": "aligners: brewery (main), bwa (supplement)"}}[ext])
        plt.close(fig)

    def band(ax):
        ax.axvspan(3, np.log10(3e3), color="#f2f2f2", lw=0, zorder=0)

    # R1: flag rate vs N, wrong euploid vs correct euploid calls; row 2: confident calls only
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6), sharex=True, sharey=True)
    for j, g in enumerate(groups):
        for i, suf in enumerate(["", "_conf"]):
            ax = axes[i, j]
            band(ax)
            for al in ALIGNERS:
                s = fl_n[(fl_n["aligner"] == al) & (fl_n["group"] == g)].sort_values("N")
                line(ax, s, COLC, "flag_corr_eup" + suf, al)
                line(ax, s, COLW, "flag_wrong_eup_inset" + suf, al)
            if j == 0:
                ax.text(np.log10(14), 90, "both classes\n100 % flagged", fontsize=5, color=FG.INK2, va="top")
            FG.xaxis(ax, i == 1)
            FG.style(ax)
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 50, 100])
            if i == 0:
                ax.set_title(GT[g])
            if j == 0:
                ax.set_ylabel(["all euploid calls", "euploid calls with\nposterior ≥ 0.9"][i]
                              + "\n(% flagged not established)")
            if i == 1:
                ax.set_xlabel("reads (N)")
    axes[0, 0].text(np.log10(1.7e3), 50, "1k–3k", rotation=90, fontsize=5, color=FG.INK2, ha="center",
                    va="center")
    h = [Line2D([], [], color=COLW, lw=1.1, label="aneuploid truth called euploid (wrong)"),
         Line2D([], [], color=COLC, lw=1.1, label="euploid truth called euploid (correct)"),
         Line2D([], [], color="#4d4d4d", lw=1.1, marker="o", ms=2.6, label="brewery (main)"),
         Line2D([], [], color="#4d4d4d", lw=1.1, ls=(0, (3, 1.5)), marker="o", ms=2.6, mfc="white",
                label="bwa (supplement)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "R1_flag_rate_vs_N", "aneuploid truths in the rule-out set (del5p excluded); points with ≥ 5 calls; "
         "reads aligned with brewery (solid) and bwa (dashed)")

    # R2: confident vs confident-and-established: error rate among euploid calls, and yield on euploid truths
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6), sharex=True)
    CA, CB = "#4d4d4d", COLC
    for j, g in enumerate(groups):
        for al in ALIGNERS:
            s = cb_n[(cb_n["aligner"] == al) & (cb_n["group"] == g)].sort_values("N")
            s1 = s[s["n_conf"] >= 5]
            s2 = s[s["n_conf_est"] >= 5]
            for (ss, col, yc) in [(s1, CA, "err_conf"), (s2, CB, "err_conf_est")]:
                line(axes[0, j], ss, col, yc, al)
            line(axes[1, j], s, CA, "yield_conf", al)
            line(axes[1, j], s, CB, "yield_conf_est", al)
        for i in range(2):
            ax = axes[i, j]
            band(ax)
            FG.xaxis(ax, i == 1)
            FG.style(ax)
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 50, 100])
            if j:
                ax.set_yticklabels([])
        axes[0, j].set_title(GT[g])
        axes[1, j].set_xlabel("reads (N)")
    axes[0, 0].set_ylabel("confident euploid calls\nthat are wrong (%)")
    axes[1, 0].set_ylabel("euploid truths given a\nconfident correct call (%)")
    h = [Line2D([], [], color=CA, lw=1.1, label="posterior ≥ 0.9"),
         Line2D([], [], color=CB, lw=1.1, label="posterior ≥ 0.9 and established (no flag)"),
         Line2D([], [], color="#4d4d4d", lw=1.1, marker="o", ms=2.6, label="brewery (main)"),
         Line2D([], [], color="#4d4d4d", lw=1.1, ls=(0, (3, 1.5)), marker="o", ms=2.6, mfc="white",
                label="bwa (supplement)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "R2_confident_vs_established", "error rate: points with ≥ 5 calls; error = call ≠ truth; "
         "reads aligned with brewery (solid) and bwa (dashed)")

    # R3 (brewery): n_needed of the truth karyotype (the depth at which it, if true, would reach an
    # approximate expected log BF of ln 20 against the euploid call) vs N* and N50 (dataset markers,
    # karyotype colors).
    # Every axis is in sampled reads: n_needed (retained fragments) converted with the draws' retention.
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    t = t_k.dropna(subset=["nn_truth_reads_median"])
    for ax, col, lab in [(axes[0], "N_star", "N* (mean log BF = log prior odds)"),
                         (axes[1], "N50", "N at 50 % accuracy (N50)")]:
        lim = [2e2, 2e5]
        ax.plot(lim, lim, color=FG.GRID, lw=0.8, zorder=0)
        for r in t.itertuples():
            v = getattr(r, col)
            if not np.isfinite(v):
                continue
            st = FG.DSTY[r.dataset]
            ax.plot(v, r.nn_truth_reads_median, marker=st["marker"], ms=3.4, mfc="white", mew=0.9,
                    color=FG.kcol(r.truth), lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(lab)
        FG.style(ax, ygrid=False)
        ax.text(0.03, 0.95, "y = x", transform=ax.transAxes, color=FG.INK2, fontsize=5.5, va="top")
    axes[0].set_ylabel("reads for an expected BF of 20, truth\nvs euploid call (median, N ≥ 1e4)")
    axes[1].set_yticklabels([])
    ax = axes[2]
    lim = [2e2, 2e5]
    ax.plot(lim, lim, color=FG.GRID, lw=0.8, zorder=0)
    te = t_e[t_e["controls"] == "all"] if "controls" in t_e else t_e
    for r in te.itertuples():
        if not (np.isfinite(r.N_est50_obs) and np.isfinite(r.nn_euploid_reads_median)):
            continue
        st = FG.DSTY[r.dataset]
        ax.plot(r.nn_euploid_reads_median, r.N_est50_obs, marker=st["marker"], ms=3.4, mew=0.9,
                mfc="white" if r.euploid == "XX" else FG.KCOL["euploid"], color=FG.KCOL["euploid"], lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    FG.style(ax, ygrid=False)
    ax.set_xlabel("predicted reads, n_needed_euploid × N / n_used\n(median, correct euploid calls, N ≥ 1e3)")
    ax.set_ylabel("observed N at which 50 % of correct\neuploid calls are established")
    ax.legend(handles=[Line2D([], [], color="#4d4d4d", lw=0, marker="o", ms=3.4, mfc="white", label="XX calls"),
                       Line2D([], [], color="#4d4d4d", lw=0, marker="o", ms=3.4, label="XY calls")],
              loc="lower right", frameon=False)
    ax.text(0.03, 0.95, "y = x", transform=ax.transAxes, color=FG.INK2, fontsize=5.5, va="top")
    ev = [e for e in ["X0", "XXX", "XXY", "XYY", "T13", "T18", "T21"] if any(lib.event_key(x) == e
                                                                           for x in t["truth"])]
    h = [Line2D([], [], color=FG.KCOL[e], lw=0, marker="o", ms=3.4, label=e) for e in ev]
    h += [Line2D([], [], color="#4d4d4d", lw=0, marker=FG.DSTY[ds]["marker"], ms=3.4, mfc="white",
                 label=FG.SHORT[ds]) for ds in lib.DATASET_ORDER if ds in set(t["dataset"])]
    fig.tight_layout(w_pad=2.5)
    fig.legend(handles=h, loc="center left", frameon=False, bbox_to_anchor=(1.0, 0.5), ncol=1)
    save(fig, "R3_n_needed_vs_Nstar", "reads aligned with brewery; n_needed (retained fragments)\n"
         "converted to sampled reads with each draw's n_used / N")


def baseline_sensitivity():
    """Known-karyotype libraries: flag rates by N for brewery reads with brewery- vs bwa-trained baselines
    (and bwa reads), from the rule-out tables alone."""
    out = []
    for tag in ["brewery_realds", "brewery_realds_blbwa", "bwa_realds"]:
        r = pd.read_csv(os.path.join(RO, "%s.tsv" % tag), **KW)
        r["lab"] = r["call"].map(C.marthe_label)
        r["eup"] = r["lab"].isin(["XX", "XY"])
        r["eut"] = r["truth"].isin(["XX", "XY"])
        r["flag"] = r["euploid_not_established"] == "yes"
        for n, g in r.groupby("N"):
            c = g[g["eut"] & (g["lab"] == g["truth"])]
            w = g[~g["eut"] & g["eup"]]
            out.append(dict(run=tag, N=n, n_corr_eup=len(c), flag_corr_eup=c["flag"].mean(), n_wrong_eup=len(w),
                            flag_wrong_eup=w["flag"].mean() if len(w) else np.nan))
    write(pd.DataFrame(out), "sensitivity_realds_baselines")


def setup(argv=None):
    global C, RO, TAB, FIG
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ruleout", required=True,
                   help="directory of the bench/ruleout.py tables and brewery_power.tsv")
    p.add_argument("--brewery-tables", required=True,
                   help="tables of analysis.py on the brewery inputs (draws_all_new.tsv, t2_evidence_rate.tsv)")
    p.add_argument("--bwa-tables", required=True, help="tables of analysis.py on the bwa inputs")
    p.add_argument("--out", required=True, help="output root (tables/, figures/)")
    p.add_argument("--code", default=lib.DEFAULTS["code"], help="marthe code root (default: %(default)s)")
    a = p.parse_args(argv)
    lib.configure(argparse.Namespace(**dict(lib.DEFAULTS, code=a.code), tables=None, figures=None, summary=None))
    C = lib.C
    RO = os.path.abspath(a.ruleout)
    ROOTS.update(brewery=os.path.abspath(a.brewery_tables), bwa=os.path.abspath(a.bwa_tables))
    TAB = os.path.join(os.path.abspath(a.out), "tables")
    FIG = os.path.join(os.path.abspath(a.out), "figures")


def main():
    setup()
    os.makedirs(TAB, exist_ok=True)
    ms = [load(al) for al in ALIGNERS]
    rs = set()
    for m in ms:
        rs |= ruleout_set_labels(m)
    print("rule-out labels seen:", sorted(rs))
    m = pd.concat(ms, ignore_index=True)
    m["truth_in_set"] = m["truth"].isin(rs)
    me = with_emp_all(m)
    # per-draw table
    cols = ["aligner", "group", "dataset", "library", "case", "truth", "N", "rep", "band", "call", "posterior_of_call",
            "correct", "cat", "euploid_truth", "truth_in_set", "eupc", "conf", "flag", "not_excluded",
            "ruleout_alternative", "log10_bf_vs_ruleout", "log10_bf_vs_second", "bf_alternative",
            "n_needed_euploid", "truth_in_ne", "n_used", "soft_truth"]
    write(m[cols], "draws_ruleout", md=False)
    fl_n = flag_table(me, ["aligner", "group", "N"])
    fl_b = flag_table(me, ["aligner", "group", "band"])
    write(fl_n, "flag_by_group_N")
    write(fl_b, "flag_by_group_band")
    # (i) by truth (wrong euploid calls), 1e3-3e3 band
    fl_tb = flag_table(m, ["aligner", "group", "truth", "band"])
    write(fl_tb[fl_tb["n_wrong_eup"] > 0][["aligner", "group", "truth", "band", "n_wrong_eup", "flag_wrong_eup",
                                           "n_wrong_eup_conf", "flag_wrong_eup_conf", "n_wrong_eup_ts",
                                           "flag_wrong_eup_ts", "median_lbf_ro_wrong_eup"]],
          "flag_wrong_eup_by_truth_band")
    # (iii)
    write(truth_ne_table(me, ["aligner", "group", "band"]), "truth_in_not_excluded_by_group_band")
    write(truth_ne_table(m, ["aligner", "group", "truth", "band"]), "truth_in_not_excluded_by_truth_band")
    # (v)
    cb_n = combined_table(me, ["aligner", "group", "N"])
    cb_b = combined_table(me, ["aligner", "group", "band"])
    write(cb_n, "confident_established_by_group_N")
    write(cb_b, "confident_established_by_group_band")
    # (iv) brewery power
    x, t_n, t_k, t_kn, t_dn, t_e = power_tables(m)
    write(t_e, "established_depth_vs_n_needed_by_dataset_euploid")
    # observed N at which 50 % / 90 % of correct euploid calls are established, both aligners
    rows = []
    for (al, g), s in me[me["corr_eup"]].groupby(["aligner", "group"]):
        f = s.groupby("N")["flag"].apply(lambda v: 1 - v.mean())
        rows.append(dict(aligner=al, group=g, N_est50_obs=lib.interp_cross(f.index.values, f.values, 0.5),
                         N_est90_obs=lib.interp_cross(f.index.values, f.values, 0.9)))
    write(pd.DataFrame(rows), "established_depth_by_group")
    # binding alternative of flagged correct euploid calls
    c = me[me["corr_eup"] & me["flag"]].copy()
    c["alt"] = c["ro_alt_label"]
    write(c.groupby(["aligner", "group", "band", "truth", "alt"]).size().rename("n").reset_index(),
          "flagged_correct_euploid_alternative")
    write(c[c["N"] >= 1e4].groupby(["aligner", "group", "library", "truth"]).agg(
        n=("flag", "size"), median_log10_bf_vs_ruleout=("lbf_ro", "median")).reset_index(),
          "flagged_correct_euploid_deep_by_library")
    write(t_n, "n_needed_euploid_calls_by_group_N")
    write(t_k, "n_needed_vs_Nstar_N50_by_dataset_truth")
    write(t_kn, "n_needed_truth_by_group_N")
    write(t_dn, "n_needed_euploid_by_dataset_sex_N")
    baseline_sensitivity()
    plot_ruleout(fl_n, cb_n, t_k, t_e, FIG)
    print("done")


if __name__ == "__main__":
    main()
