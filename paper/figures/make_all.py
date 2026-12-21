#!/usr/bin/env python3
"""Regenerate the 20 figures of the manuscript and its supplement, and the numbers of its data tables,
from the published benchmark results alone (Zenodo, marthe-2.0.0-results.tar.gz, extracted).

    python3 paper/figures/make_all.py --results MARTHE_RESULTS --out DIR [--png]

MARTHE_RESULTS is the extracted directory marthe-2.0.0-results/ (subdirectories main_brewery,
supplement_bwa, ruleout, present_day_bwa).  Writes, under DIR:
  fig1_simulations.pdf ... fig6_ruleout_flag.pdf, figS1_kl_sex.pdf ... figS6_aligner_concordance.pdf,
  bwa_F1_simulations.pdf ... bwa_FS3_emp_known_euploid_hard_vs_soft.pdf   (the manuscript file names;
  --png also writes a PNG of each)
  tables/tab_prior.tsv            tab:prior (prior and lambda0 per truth label, default and legacy prior)
  tables/tab_modern.tsv           tab:modern (correct calls out of the draws per line x method x N;
                                  tab_modern_long.tsv: every method and N, with the number of draws)
  tables/tab_modern_text.tsv      the rule-out flag counts and N50 of the present-day lines quoted with it
  tables/tab_nstar.tsv, tab_known.tsv, tab_supp_concordance.tsv, tab_supp_known_bwa.tsv,
  tables/tab_supp_baseline.tsv    the columns of these tables, extracted from the result tables
The plotting code is that of paper/analysis (figures.py, concordance.py, ruleout_analysis.py), which
draws the same figures when the tables are recomputed from the benchmark outputs.  See README.md.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "analysis"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lib  # noqa: E402

# ---------------------------------------------------------------- file names of the manuscript
MAIN = {"F1_simulations": "fig1_simulations", "F2_empirical": "fig2_empirical", "F3_logBF_vs_N": "fig3_logbf",
        "F4_methods": "fig4_methods", "F5_empirical_known": "fig5_known_libraries",
        "FS1_KL_sex_decomposition": "figS1_kl_sex", "FS2_methods_composition_aneuploid": "figS2_methods_composition",
        "FS3_emp_known_euploid_hard_vs_soft": "figS3_euploid_hard_soft"}
SUPP = {k: "bwa_" + k for k in MAIN}
RULEOUT = {"R1_flag_rate_vs_N": "fig6_ruleout_flag", "R2_confident_vs_established": "figS4_confident_established",
           "R3_n_needed_vs_Nstar": "figS5_n_needed"}
CONCORDANCE = "figS6_aligner_concordance"
NEW = lib.POLICY["new"]


def read(path):
    return pd.read_csv(path, **lib.KW)


# ---------------------------------------------------------------- figures
DRAW_KEY = ["dataset", "library", "case", "N", "rep"]
ALIGNER_DIR = {"brewery": "main_brewery", "bwa": "supplement_bwa"}


def with_draw_columns(R, dr):
    """draws_ruleout.tsv with n_used and soft_truth: the 2.0.0 results lack them, so they are merged in
    from draws_all_new.tsv of the same alignment (the same draws, one row each)."""
    if "n_used" in dr and "soft_truth" in dr:
        return dr
    parts = []
    for al, sub in ALIGNER_DIR.items():
        d = read(os.path.join(R, sub, "draws_all_new.tsv"))[DRAW_KEY + ["n_used", "soft_truth"]]
        x = dr[dr["aligner"] == al].drop(columns=["n_used", "soft_truth"], errors="ignore")
        for t in (d, x):
            t["library"] = t["library"].astype(str)
        parts.append(x.merge(d, on=DRAW_KEY, how="left", validate="one_to_one"))
    out = pd.concat(parts, ignore_index=True)
    if len(out) != len(dr) or out["n_used"].isna().any():
        raise SystemExit("draws_ruleout.tsv and draws_all_new.tsv do not hold the same draws")
    return out


def nn_truth_in_reads(R, t_k):
    """Fig. S5, left and middle: the depth needed to rule out the truth karyotype in sampled reads.
    ruleout_analysis.power_tables() writes it (nn_truth_reads_median, the median of the per-draw
    conversion n_needed * N / n_used) from the read-pool power table, which is not in the results.
    The 2.0.0 results hold only the median in fragments (nn_truth_median); it is then converted with
    the median retention n_used / N of the same draws (brewery, aneuploid truth, N >= 1e4), which
    differs from the per-draw median by 3.3 % (adna_empirical 45,X), 2.6 % (adna_empirical 47,XXY)
    and at most 0.4 % for the other dataset x truth sets."""
    if "nn_truth_reads_median" in t_k:
        return t_k
    print("make_all: %s has no nn_truth_reads_median (results 2.0.0); converting nn_truth_median with the "
          "median retention of the same draws" % "n_needed_vs_Nstar_N50_by_dataset_truth.tsv")
    d = read(os.path.join(R, "main_brewery", "draws_all_new.tsv"))
    d = d[(d["N"] >= 1e4) & (d["status"] == "ok") & ~d["truth"].isin(["XX", "XY"])]
    ret = (d["n_used"] / d["N"]).groupby([d["dataset"], d["truth"]]).median().rename("retention_median")
    t_k = t_k.drop(columns=["retention_median"], errors="ignore").merge(
        ret.reset_index(), on=["dataset", "truth"], how="left", validate="one_to_one")
    t_k["nn_truth_reads_median"] = t_k["nn_truth_median"] / t_k["retention_median"]
    return t_k


def ruleout_inputs(R, stored=False):
    """The four tables plotted by ruleout_analysis.plot_ruleout().  The summary tables in ruleout/ are
    stored with 4 significant digits, so by default they are recomputed (as ruleout_analysis.main() does)
    from the per-draw table ruleout/draws_ruleout.tsv (with n_used and soft_truth of
    main_brewery/draws_all_new.tsv) and main_brewery/t2_evidence_rate.tsv, which give them at full
    precision.  Only the depth needed to rule out the truth karyotype (R3, left panels) needs the
    read-pool power table, which is not in the results; it is taken from
    n_needed_vs_Nstar_N50_by_dataset_truth.tsv (nn_truth_in_reads).
    stored=True: use the four stored tables as they are; a stored Fig. S5 table of the 2.0.0 results,
    whose right panel divides reads by fragments, is recomputed from the per-draw table instead."""
    import ruleout_analysis as RA
    ro = os.path.join(R, "ruleout")
    t_k = nn_truth_in_reads(R, read(os.path.join(ro, "n_needed_vs_Nstar_N50_by_dataset_truth.tsv")))
    fits = read(os.path.join(R, "main_brewery", "t2_evidence_rate.tsv"))
    fits = fits[(fits["policy"] == "new") & fits["library"].isna()]
    m = RA.draws_from_table(with_draw_columns(R, read(os.path.join(ro, "draws_ruleout.tsv"))))
    if stored:
        t_e = read(os.path.join(ro, "established_depth_vs_n_needed_by_dataset_euploid.tsv"))
        if "nn_euploid_reads_median" not in t_e:
            print("make_all: stored established_depth_vs_n_needed_by_dataset_euploid.tsv is in mixed units "
                  "(results 2.0.0); recomputed from draws_ruleout.tsv")
            t_e = RA.established_vs_n_needed(m[m["aligner"] == "brewery"], fits)
        return (read(os.path.join(ro, "flag_by_group_N.tsv")),
                read(os.path.join(ro, "confident_established_by_group_N.tsv")), t_k, t_e)
    me = RA.with_emp_all(m)
    fl_n = RA.flag_table(me, ["aligner", "group", "N"])
    cb_n = RA.combined_table(me, ["aligner", "group", "N"])
    t_e = RA.established_vs_n_needed(m[m["aligner"] == "brewery"], fits)
    f = fits[["dataset", "truth", "N_star_mean", "N50_acc"]].rename(columns={"N_star_mean": "N_star", "N50_acc": "N50"})
    t_k = t_k.drop(columns=["N_star", "N50"]).merge(f, on=["dataset", "truth"], how="left", validate="one_to_one")
    return fl_n, cb_n, t_k, t_e


def make_figures(R, out, formats, stored=False):
    import figures as FG
    import concordance as CO
    import ruleout_analysis as RA
    mb, sb = os.path.join(R, "main_brewery"), os.path.join(R, "supplement_bwa")
    FG.render(mb, out, "brewery", names=MAIN, formats=formats)
    FG.render(sb, out, "bwa", names=SUPP, formats=formats)
    # Fig. S6: the two concordance tables are recomputed from the per-draw tables of both alignments
    # (full precision); stored=True plots the stored tables (6 significant digits) instead
    if stored:
        cs = read(os.path.join(mb, "concordance_marthe_by_section_N.tsv"))
        cm = read(os.path.join(mb, "concordance_methods_by_section_N.tsv"))
    else:
        cs, cm = CO.figure_tables(sb, mb)
    CO.plot_concordance(cs, cm, out, name=CONCORDANCE, formats=formats)
    RA.plot_ruleout(*ruleout_inputs(R, stored), out, names=RULEOUT, formats=formats)


# ---------------------------------------------------------------- tab:prior
PRIOR_LABELS = ["XX", "XY", "XXY", "XXX", "X0", "XYY", "XY+T21", "XX+T21", "XX+T18", "XY+T13", "XY+del5p"]


def tab_prior(R):
    """Prior of each truth label and lambda0 = ln(P(euploid of the same sex) / P(label)), from the
    prior_truth and log_prior_odds columns of the per-draw tables (the same in every dataset and in both
    alignments; checked).  Same layout and rounding as paper/analysis/prior_table.py, which computes them
    from an evidence sidecar."""
    cols = {}
    for tag, pol in (("default", "new"), ("legacy", "legacy")):
        vals = None
        for sub in ("main_brewery", "supplement_bwa"):
            d = read(os.path.join(R, sub, "draws_all_%s.tsv" % pol))
            g = d.groupby("truth").agg(n_prior=("prior_truth", "nunique"), prior=("prior_truth", "first"),
                                       n_lam=("log_prior_odds", "nunique"), lam=("log_prior_odds", "first"))
            if (g["n_prior"] != 1).any() or (g["n_lam"] != 1).any():
                raise SystemExit("tab_prior: prior of a truth label differs between draws (%s, %s)" % (sub, pol))
            if vals is not None and not vals[["prior", "lam"]].equals(g[["prior", "lam"]]):
                raise SystemExit("tab_prior: priors differ between main_brewery and supplement_bwa (%s)" % pol)
            vals = g
        cols[tag] = vals
    rows = ["label\tsex\tdefault_prior\tdefault_lambda0\tlegacy_prior\tlegacy_lambda0"]
    for L in PRIOR_LABELS:
        sex = "F" if "Y" not in L else "M"
        rows.append("%s\t%s\t" % (L, sex) + "\t".join(
            "%.4g\t%.2f" % (cols[t].loc[L, "prior"], cols[t].loc[L, "lam"]) for t in ("default", "legacy")))
    return "\n".join(rows) + "\n"


# ---------------------------------------------------------------- tab:modern
MODERN_METHODS = ["marthe", "KaryoRxRy", "ChASM_ext", "Rx", "Ry"]
MODERN_ORDER = ["GM04616", "GM01359", "GM03330", "NA16595"]


def tab_modern(R):
    """Correct calls per present-day line x method x N (marthe: default prior, draws_new.tsv; competitors:
    competitors.tsv `correct`, insufficient_pool rows dropped, as present_day_summarize.py), the rule-out
    flag counts quoted with the table, and the N at 50 % accuracy (log-linear interpolation)."""
    P = os.path.join(R, "present_day_bwa")
    kw = dict(sep="\t", dtype=str, keep_default_na=False)
    d = pd.read_csv(os.path.join(P, "draws_new.tsv"), **kw)
    c = pd.read_csv(os.path.join(P, "competitors.tsv"), **kw)
    ro = pd.read_csv(os.path.join(P, "ruleout.tsv"), **kw)
    for x in (d, c, ro):
        x["N"] = x["N"].astype(int)
    d["method"] = "marthe"
    d["is_correct"] = d["call"] == d["truth"]
    c = c[c["raw_call"] != "insufficient_pool"].copy()
    c["is_correct"] = c["correct"] == "1"
    x = pd.concat([d[["source", "truth", "method", "N", "rep", "is_correct"]],
                   c[["source", "truth", "method", "N", "rep", "is_correct"]]], ignore_index=True)
    t = x.groupby(["source", "truth", "method", "N"]).agg(n_draws=("is_correct", "size"),
                                                          n_correct=("is_correct", "sum")).reset_index()
    t["n_correct"] = t["n_correct"].astype(int)
    order = {s: i for i, s in enumerate(MODERN_ORDER)}
    t["_s"] = t["source"].map(lambda s: order.get(s, len(order)))
    t["_m"] = t["method"].map({m: i for i, m in enumerate(MODERN_METHODS)})
    t = t.sort_values(["_s", "source", "_m", "N"]).drop(columns=["_s", "_m"]).rename(columns={"source": "line"})
    # rule-out flag of marthe's euploid calls (default prior): a draw's call is euploid when ruleout.py
    # names a rule-out alternative; flagged = euploid_not_established
    r = ro[ro["policy"] == NEW]
    r = r[~r["ruleout_alternative"].isin(["-", ""])]
    r = r.assign(flag=r["euploid_not_established"].str.strip().str.lower().isin(["1", "true", "yes"]))
    tri = [s for s in d["source"].unique() if "+T" in d.loc[d["source"] == s, "truth"].iloc[0]]
    rows = []

    def flag_row(what, s):
        rows.append(dict(item=what, value="%d of %d" % (int(s["flag"].sum()), len(s))))
    flag_row("euploid calls flagged not established, all lines, N <= 3e3", r[r["N"] <= 3000])
    flag_row("euploid calls flagged not established, trisomic lines (%s), all N" % ",".join(sorted(tri)),
             r[r["source"].isin(tri)])
    flag_row("euploid calls flagged not established, all lines, all N", r)
    for s in [s for s in MODERN_ORDER if s in set(d["source"])] + sorted(set(d["source"]) - set(MODERN_ORDER)):
        g = d[d["source"] == s]
        acc = g.groupby("N")["is_correct"].mean()
        rows.append(dict(item="%s (%s): N at 50 %% accuracy (marthe, log-linear interpolation)" % (
            s, g["truth"].iloc[0]), value="%.2g" % lib.interp_cross(acc.index.values, acc.values, 0.5)))
        conf = g.assign(cc=g["is_correct"] & (g["confident"] == "1")).groupby("N")["cc"].mean()
        first = [n for n in conf.index if (conf[conf.index >= n] == 1.0).all()]
        rows.append(dict(item="%s (%s): smallest N from which every draw is correct and confident" % (
            s, g["truth"].iloc[0]), value=("%d" % first[0]) if first else "none"))
    return t, pd.DataFrame(rows)


def tab_modern_wide(t, depths=(1000, 3000, 10000, 30000, 100000, 300000, 1000000)):
    """The layout of tab:modern: rows line x method (marthe, KaryoRxRy, ChASM_ext; NA16595 marthe only),
    columns N = 1e3 .. 1e6, cells = correct calls (out of n_draws)."""
    rows = []
    for (line, truth, m), g in t.groupby(["line", "truth", "method"], sort=False):
        if m not in ("marthe", "KaryoRxRy", "ChASM_ext") or ("del5p" in truth and m != "marthe"):
            continue
        g = g.set_index("N")
        r = dict(line=line, truth=truth, method=m)
        for n in depths:
            r[str(n)] = int(g.loc[n, "n_correct"]) if n in g.index else np.nan
        r["n_draws"] = ",".join(sorted({str(v) for v in g.loc[[n for n in depths if n in g.index], "n_draws"]}))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- column extracts of the other tables
def extracts(R, T):
    mb = os.path.join(R, "main_brewery")
    ev = read(os.path.join(mb, "headline_brewery_Nstar_by_event.tsv"))
    ev = ev[["event", "log_prior_odds", "n_cells", "Nstar_median_brewery", "Nstar_min_brewery",
             "Nstar_max_brewery", "N50_median_brewery"]].sort_values("Nstar_median_brewery", kind="stable")
    ev["log_prior_odds"] = ev["log_prior_odds"].map(lambda v: "%.2f" % v)     # lambda0, as tab:prior
    ev.to_csv(os.path.join(T, "tab_nstar.tsv"), sep="\t", index=False, float_format="%.2g")
    kl = read(os.path.join(mb, "headline_brewery_known_library_N50.tsv"))
    kl = kl[~kl["truth"].isin(["XX", "XY"])].sort_values("N50_brewery", kind="stable")
    k1 = kl[["library", "truth", "N50_brewery", "Nstar_brewery", "conf_wrong_300_1e4_brewery", "acc_top_brewery",
             "N_top_brewery"]]
    k1.to_csv(os.path.join(T, "tab_known.tsv"), sep="\t", index=False, float_format="%.3g")
    k2 = kl[["library", "truth", "N50_brewery", "N50_bwa", "Nstar_brewery", "Nstar_bwa"]]
    k2.to_csv(os.path.join(T, "tab_supp_known_bwa.tsv"), sep="\t", index=False, float_format="%.3g")
    cs = read(os.path.join(mb, "concordance_marthe_by_section.tsv"))
    cs = cs[cs["policy"] == NEW][["group", "n", "agree", "acc_brewery", "acc_bwa", "n_only_brewery_correct",
                                  "n_only_bwa_correct", "mcnemar_p", "median_abs_d_post"]]
    cs.to_csv(os.path.join(T, "tab_supp_concordance.tsv"), sep="\t", index=False, float_format="%.3g")
    sp = read(os.path.join(mb, "sensitivity_baseline_pooled.tsv"))
    sp = sp[sp["policy"] == NEW]
    a = sp[sp["class"] == "all"].set_index("comparison")
    an = sp[sp["class"] == "aneuploid"].set_index("comparison")
    out = pd.DataFrame({"first_vs_second": a.index, "agree": a["agree"].values, "acc_first": a["acc_B"].values,
                        "acc_second": a["acc_A"].values, "only_first_correct": a["n_only_B_correct"].values,
                        "only_second_correct": a["n_only_A_correct"].values,
                        "d_acc_aneuploid": an.loc[a.index, "d_acc"].values,
                        "mcnemar_p_aneuploid": an.loc[a.index, "mcnemar_p"].values,
                        "median_abs_d_post": a["median_abs_d_post"].values})
    out.to_csv(os.path.join(T, "tab_supp_baseline.tsv"), sep="\t", index=False, float_format="%.3g")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.environ.get("MARTHE_RESULTS"),
                    help="extracted marthe-2.0.0-results directory (default: $MARTHE_RESULTS)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--png", action="store_true", help="also write a PNG of every figure")
    ap.add_argument("--code", default=lib.DEFAULTS["code"],
                    help="marthe code root; bench/common.py is imported (default: $MARTHE_CODE, else this repository)")
    ap.add_argument("--no-figures", action="store_true", help="write the tables only")
    ap.add_argument("--stored-tables", action="store_true",
                    help="plot Fig. 6, S4, S5 and S6 from their stored summary tables (4 or 6 significant digits) "
                         "instead of recomputing those tables from the per-draw tables")
    a = ap.parse_args()
    if not a.results:
        ap.error("give --results (or set MARTHE_RESULTS)")
    R = os.path.abspath(a.results)
    for sub in ("main_brewery", "supplement_bwa", "ruleout", "present_day_bwa"):
        if not os.path.isdir(os.path.join(R, sub)):
            ap.error("%s has no %s/ (expected the extracted marthe-2.0.0-results directory)" % (R, sub))
    out = os.path.abspath(a.out)
    T = os.path.join(out, "tables")
    os.makedirs(T, exist_ok=True)
    lib.configure(argparse.Namespace(**dict(lib.DEFAULTS, code=a.code), tables=None, figures=None, summary=None))
    if not a.no_figures:
        make_figures(R, out, ("pdf", "png") if a.png else ("pdf",), stored=a.stored_tables)
    with open(os.path.join(T, "tab_prior.tsv"), "w") as fh:
        fh.write(tab_prior(R))
    t, txt = tab_modern(R)
    t.to_csv(os.path.join(T, "tab_modern_long.tsv"), sep="\t", index=False)
    tab_modern_wide(t).to_csv(os.path.join(T, "tab_modern.tsv"), sep="\t", index=False)
    txt.to_csv(os.path.join(T, "tab_modern_text.tsv"), sep="\t", index=False)
    extracts(R, T)
    print("wrote %s to %s" % ("tables" if a.no_figures else "figures and tables", out))


if __name__ == "__main__":
    main()
