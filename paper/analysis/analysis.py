#!/usr/bin/env python3
"""Tables for the regression-to-the-prior manuscript.  Writes <tables>/*.tsv and *.md and
<tables>/draws_all_{new,legacy}.tsv (harmonized per-draw tables used by headline.py and figures.py).
Every input root and the output directory are options (python3 analysis.py --help)."""
import gzip
import os
import numpy as np
import pandas as pd
import lib

T = None   # tables directory, set in main()


def fmt(x, nd=3):
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else ""
    if isinstance(x, (int, np.integer)):
        return "%d" % x
    if isinstance(x, float):
        if not np.isfinite(x):
            return "–"
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return "%.2g" % x
        return ("%." + str(nd) + "g") % x
    return str(x)


def write(df, name, md_cols=None, title=None, note=None):
    df.to_csv(os.path.join(T, name + ".tsv"), sep="\t", index=False, float_format="%.6g")
    m = df if md_cols is None else df[md_cols]
    lines = []
    if title:
        lines += ["# " + title, ""]
    if note:
        lines += [note, ""]
    lines.append("| " + " | ".join(m.columns) + " |")
    lines.append("|" + "---|" * len(m.columns))
    for r in m.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in r) + " |")
    open(os.path.join(T, name + ".md"), "w").write("\n".join(lines) + "\n")


def cell_metrics(g):
    ok = g[g["status"] == "ok"]
    eup = True if g["euploid_truth"].all() else (False if not g["euploid_truth"].any() else np.nan)
    r = dict(
        n=len(g), n_nofrag=int((g["status"] == "no_fragments").sum()),
        prior_truth=g["prior_truth"].iloc[0] if g["truth"].nunique() == 1 else np.nan,
        prior_euploid=g["prior_euploid"].iloc[0] if g["tsex"].nunique() == 1 else np.nan,
        pool_frac=g["pool_frac"].median(), median_n_used=g["n_used"].median(),
        acc=g["correct"].mean(), conf=g["confident"].astype(bool).mean(),
        conf_acc=g.loc[g["confident"].astype(bool), "correct"].mean() if g["confident"].astype(bool).any() else np.nan,
        conf_wrong=(g["confident"].astype(bool) & ~g["correct"]).mean(),
        mean_post_truth=g["posterior_truth"].mean(), median_post_truth=g["posterior_truth"].median(),
        mean_post_euploid=g["posterior_euploid"].mean(),
        frac_euploid_of_sex=(g["cat"] == "euploid of true sex").mean() if eup is False else np.nan,
        frac_other_aneuploidy=(g["cat"] == "other aneuploidy").mean(),
        frac_wrong_sex=(g["cat"] == "wrong sex").mean(),
        frac_nocall=(g["cat"] == "no call").mean(),
        frac_wrong_aneuploid=g["wrong_aneuploid"].mean(),
        frac_false_aneuploid=g["aneuploid_call"].mean() if eup is True else np.nan,
        mean_kl=g["kl"].mean(), median_kl=g["kl"].median(),
        mean_kl_sex=g["kl_sex"].mean(), mean_kl_within=g["kl_within"].mean(),
        mean_tv=g["tv"].mean(), median_tv=g["tv"].median(),
        mean_log_bf=g["log_bf"].mean(), median_log_bf=g["log_bf"].median(), sd_log_bf=g["log_bf"].std(),
        log_prior_odds=g["log_prior_odds"].iloc[0] if g["truth"].nunique() == 1 else np.nan,
        mean_p_true_sex=g["p_true_sex"].mean(), sex_marg_acc=g["sex_marg_correct"].mean(),
        call_sex_acc=g["correct_sex_call"].mean(),
        n_ok=len(ok))
    r["dependent"] = bool(np.isfinite(r["pool_frac"]) and r["pool_frac"] > lib.DEPENDENT_POOL_FRAC)
    return pd.Series(r)


def by(d, keys):
    out = d.groupby(keys, sort=False).apply(cell_metrics).reset_index()
    return out


def order_frame(df):
    if "dataset" in df:
        df["_d"] = df["dataset"].map({k: i for i, k in enumerate(lib.DATASET_ORDER)})
    if "truth" in df:
        df["_t"] = df["truth"].map({k: i for i, k in enumerate(lib.TRUTH_ORDER)})
    keys = [k for k in ("_d", "library", "_t", "N") if k in df]
    df = df.sort_values(keys).drop(columns=[k for k in ("_d", "_t") if k in df])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- idealized per-read information
def ideal_rates():
    """Idealized per-fragment KL divergence (nats) between the read-to-chromosome multinomial of the
    aneuploid truth and that of the euploid of the same sex, from ungapped hs37d5 lengths (perfect
    mappability, no bias, Y ignored).  An upper bound on the expected log BF per fragment."""
    L = {}
    p5 = 0.0
    with gzip.open(lib.P.countNs, "rt") as f:
        for line in f:
            a = line.rstrip("\n").split("\t")
            chrom, rng = a[0].split(":")
            s, e = (int(x) for x in rng.split("-"))
            ungapped = int(a[3]) - int(a[2])
            if chrom in [str(i) for i in range(1, 23)] + ["X"]:
                L[chrom] = L.get(chrom, 0) + ungapped
                if chrom == "5" and e <= 48_400_000:   # 5p (cytoband p15.33-p11, hg19 centromere ~48.4 Mb)
                    p5 += ungapped
    A = sum(v for k, v in L.items() if k != "X")
    X = L["X"]

    def kl(p, q):
        p, q = np.asarray(p, float), np.asarray(q, float)
        return float(np.sum(p * np.log(p / q)))

    def rate(base, alt):
        b = np.array(base, float) / sum(base)
        a = np.array(alt, float) / sum(alt)
        return kl(a, b)
    rows = []
    for sex, xd in (("F", 2), ("M", 1)):
        base = [2 * A, xd * X]
        for ev, c in (("T13", "13"), ("T18", "18"), ("T21", "21")):
            rows.append((("XX+" if sex == "F" else "XY+") + ev,
                         rate([2 * (A - L[c]), 2 * L[c], xd * X], [2 * (A - L[c]), 3 * L[c], xd * X])))
        rows.append((("XX" if sex == "F" else "XY") + "+del5p",
                     rate([2 * (A - p5), 2 * p5, xd * X], [2 * (A - p5), 1 * p5, xd * X])))
        _ = base
    rows += [("X0", rate([2 * A, 2 * X], [2 * A, X])), ("XXX", rate([2 * A, 2 * X], [2 * A, 3 * X])),
             ("XXY", rate([2 * A, X], [2 * A, 2 * X]))]
    return dict(rows)


# ---------------------------------------------------------------- evidence-rate fits
def evidence_fits(d, keys, pol):
    ideal = ideal_rates()
    rows, cells = [], []
    for k, g in d[~d["euploid_truth"]].groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        key = dict(zip(keys, k))
        truth = g["truth"].iloc[0]
        T_ = g["log_prior_odds"].iloc[0]
        c = g.groupby("N").agg(n=("log_bf", "size"), mean_log_bf=("log_bf", "mean"),
                               median_log_bf=("log_bf", "median"), sd_log_bf=("log_bf", "std"),
                               acc=("correct", "mean"), eup=("eup_call", "mean"),
                               pool_frac=("pool_frac", "median"),
                               used_frac=("n_used", lambda s: np.nan)).reset_index()
        uf = (g["n_used"] / g["N"]).groupby(g["N"]).median()
        c["used_frac"] = c["N"].map(uf)
        c["dependent"] = c["pool_frac"] > lib.DEPENDENT_POOL_FRAC
        c["rate_per_read"] = c["mean_log_bf"] / c["N"]
        for kk, vv in key.items():
            c[kk] = vv
        c["truth"] = truth
        c["policy"] = pol
        cells.append(c)
        ind = c[~c["dependent"]]
        # intermediate regime: independent depths 1e3 <= N <= 3e4 (contains every crossover).  The mean
        # log BF is only approximately linear there (log-log slope < 1, see loglog_slope_1e3_3e4); beyond it
        # the region-level dispersion sigma_c bounds the evidence a region can give (README, "Region
        # dispersion") and the log BF grows clearly sub-linearly.  rate_per_read is a least-squares slope
        # through the origin and ignores the intercept (rate_intercept_fit / intercept give the free fit).
        lin = ind[(ind["N"] >= 1e3) & (ind["N"] <= 3e4)]
        sat = ind[ind["N"] >= 1e5]
        r = float((lin["N"] * lin["mean_log_bf"]).sum() / (lin["N"] ** 2).sum()) if len(lin) else np.nan
        if len(lin) >= 2:
            r1, c1 = np.polyfit(lin["N"].values, lin["mean_log_bf"].values, 1)
        else:
            r1 = c1 = np.nan

        def llslope(t):
            t = t[t["mean_log_bf"] > 0]
            if len(t) < 2:
                return np.nan
            return float(np.polyfit(np.log(t["N"].values), np.log(t["mean_log_bf"].values), 1)[0])
        uf_hi = lin["used_frac"].mean() if len(lin) else np.nan
        Ns = c["N"].values
        idl = ideal.get(truth, np.nan) if lib.C.split_label(truth)[1] in ("T13", "T18", "T21") else np.nan
        row = dict(key, truth=truth, policy=pol, prior_truth=g["prior_truth"].iloc[0],
                   prior_euploid=g["prior_euploid"].iloc[0], log_prior_odds=T_,
                   rate_per_read=r, rate_intercept_fit=r1, intercept=c1, used_frac=uf_hi,
                   rate_per_fragment=r / uf_hi if uf_hi else np.nan,
                   ideal_rate_per_fragment=idl,
                   efficiency=(r / uf_hi) / idl if (uf_hi and np.isfinite(idl)) else np.nan,
                   loglog_slope_1e3_3e4=llslope(lin), loglog_slope_ge1e5=llslope(sat),
                   mean_log_bf_1e5=c.loc[c["N"] == 1e5, "mean_log_bf"].mean(),
                   mean_log_bf_1e6=c.loc[c["N"] == 1e6, "mean_log_bf"].mean(),
                   N_star_linear=T_ / r if r and r > 0 else np.nan,
                   N_star_mean=lib.interp_cross(Ns, c["mean_log_bf"], T_),
                   N_star_median=lib.interp_cross(Ns, c["median_log_bf"], T_),
                   N50_acc=lib.interp_cross(Ns, c["acc"], 0.5),
                   N_star_ideal=T_ / (idl * uf_hi) if uf_hi else np.nan,
                   max_N=int(c["N"].max()))
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(cells, ignore_index=True)


# ---------------------------------------------------------------- competitors
def label_of(raw):
    return raw


def competitor_rows():
    """Per-draw rows of every method on the shared draws: dataset, truth, N, rep, method, call,
    confident, error (method failed / sample dropped), from full_v1 (N >= 1e3), lowN bench (Rx/Ry at
    N < 1e3), the known-karyotype competitors; marthe (new default prior) from the re-scored draws."""
    kw = lib.KW
    b = pd.read_csv(os.path.join(lib.P.full, "bench.tsv"), **kw)
    b = b[b["method"] != "marthe_nobl"]
    b["method"] = b["method"].replace({"marthe": "marthe (legacy prior)"})
    lb = pd.read_csv(os.path.join(lib.P.lowN, "bench", "bench.tsv"), **kw)
    lb = lb[lb["method"].isin(["Rx", "Ry"])]
    rc = pd.read_csv(os.path.join(lib.P.realds, "competitors.tsv"), **kw)
    x = pd.concat([b, lb, rc], ignore_index=True)
    x = x[~x["flags"].fillna("").str.contains("insufficient_pool")]
    x["error"] = x["flags"].fillna("").str.contains("chasm_error")
    x = x[["dataset", "source", "truth", "N", "rep", "method", "call", "confident", "error", "n_pool"]]
    x["dataset"] = lib.rename_dataset(x["dataset"])
    m = lib.load_all("new")
    m = m[m["status"] != "insufficient_pool"]
    m = m.assign(method="marthe", error=False, source=m["library"])[
        ["dataset", "source", "truth", "N", "rep", "method", "call", "confident", "error", "n_pool"]]
    ml = lib.load_all("legacy")
    ml = ml[(ml["dataset"] == lib.KNOWN) | (ml["N"] < 1000)]   # legacy at N >= 1e3 = full_v1 'marthe'
    ml = ml.assign(method="marthe (legacy prior)", error=False, source=ml["library"])[
        ["dataset", "source", "truth", "N", "rep", "method", "call", "confident", "error", "n_pool"]]
    x = pd.concat([x, m, ml], ignore_index=True)
    x["call"] = x["call"].where(x["call"].notna(), "NA")
    x["confident"] = x["confident"].astype(float).fillna(0).astype(bool)
    x["tsex"] = x["truth"].map(lib.truth_sex)
    x["eup_label"] = x["tsex"].map(lib.euploid_label)
    x["euploid_truth"] = x["truth"].map(lib.C.is_euploid)
    x["csex"] = x["call"].map(lambda c: lib.C.label_sex(c) if c != "NA" else None)
    x["correct"] = x["call"] == x["truth"]
    x["aneuploid_call"] = x["call"].map(lambda c: c != "NA" and not lib.C.is_euploid(c))
    x["group"] = x["dataset"].map(lib.GROUP_OF)

    def cat(r):
        if r.call == "NA":
            return "no call"
        if r.call == r.truth:
            return "correct"
        if r.csex != r.tsex:
            return "wrong sex"
        if r.call == r.eup_label:
            return "euploid of true sex"
        return "other aneuploidy"
    x["cat"] = [cat(r) for r in x.itertuples()]
    import report as R
    x["supported"] = [R.supported(mm.split(" ")[0], t) for mm, t in zip(x["method"], x["truth"])]
    soft = dict(zip(lib.libraries()["source"], lib.libraries()["soft_truth"].astype(bool)))
    x["soft_truth"] = (x["dataset"] == lib.KNOWN) & x["source"].map(soft).fillna(False).astype(bool)
    return x


def method_metrics(x, keys):
    rows = []
    for k, g in x.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        e = g[g["euploid_truth"]]
        eh = e[~e["soft_truth"]]
        es = e[e["soft_truth"]]
        a = g[~g["euploid_truth"]]
        sup = g[g["supported"] & ~g["error"]]
        asup = sup[~sup["euploid_truth"]]
        r = dict(zip(keys, k))
        r.update(n=len(g), n_euploid=len(e), n_aneuploid=len(a),
                 n_libraries=g["source"].nunique(),
                 frac_no_result=(g["call"] == "NA").mean(), frac_error=g["error"].mean(),
                 acc_all=g["correct"].mean(),
                 acc_supported=sup["correct"].mean() if len(sup) else np.nan,
                 frac_supported=g["supported"].mean(),
                 acc_euploid=e["correct"].mean() if len(e) else np.nan,
                 acc_aneuploid=a["correct"].mean() if len(a) else np.nan,
                 acc_aneuploid_supported=asup["correct"].mean() if len(asup) else np.nan,
                 conf=g["confident"].mean(),
                 conf_acc=g.loc[g["confident"], "correct"].mean() if g["confident"].any() else np.nan,
                 conf_wrong=(g["confident"] & ~g["correct"]).mean(),
                 fpr_euploid=e["aneuploid_call"].mean() if len(e) else np.nan,
                 conf_fpr_euploid=(e["aneuploid_call"] & e["confident"]).mean() if len(e) else np.nan,
                 fpr_euploid_given_call=e.loc[e["call"] != "NA", "aneuploid_call"].mean()
                 if (e["call"] != "NA").any() else np.nan,
                 n_euploid_hard=len(eh), n_euploid_soft=len(es),
                 fpr_euploid_hard=eh["aneuploid_call"].mean() if len(eh) else np.nan,
                 fpr_euploid_soft=es["aneuploid_call"].mean() if len(es) else np.nan,
                 conf_fpr_euploid_hard=(eh["aneuploid_call"] & eh["confident"]).mean() if len(eh) else np.nan,
                 conf_fpr_euploid_soft=(es["aneuploid_call"] & es["confident"]).mean() if len(es) else np.nan,
                 wrong_sex_euploid=(e["cat"] == "wrong sex").mean() if len(e) else np.nan,
                 nocall_euploid=(e["call"] == "NA").mean() if len(e) else np.nan)
        for cc in lib.CATS:
            r["aneu_" + cc.replace(" ", "_")] = (a["cat"] == cc).mean() if len(a) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


METHODS = ["marthe", "marthe (legacy prior)", "ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"]
GS = {g: i for i, g in enumerate(lib.GROUP_ORDER)}


def main():
    global T
    lib.parse(__doc__)
    T = lib.P.tables
    os.makedirs(T, exist_ok=True)
    d = {p: lib.load_all(p) for p in ("new", "legacy")}
    for p in d:
        d[p].to_csv(os.path.join(T, "draws_all_%s.tsv" % p), sep="\t", index=False, float_format="%.6g")
    dn = d["new"]
    dn = dn[dn["status"] != "insufficient_pool"]

    # 1. per dataset x truth x N
    t1 = order_frame(by(dn, ["dataset", "truth", "N"]))
    cols = ["dataset", "truth", "N", "n", "acc", "conf", "mean_post_truth", "median_post_truth", "prior_truth",
            "frac_euploid_of_sex", "frac_wrong_aneuploid", "frac_wrong_sex", "frac_nocall", "mean_kl",
            "mean_tv", "mean_log_bf", "log_prior_odds", "dependent"]
    write(t1, "t1_by_dataset_truth_N", cols, "Per dataset x truth x N (new default prior SX10_wnoY1,1,0.3,0)",
          "acc = MAP label correct; conf = posterior of call >= 0.9; frac_euploid_of_sex = called as the euploid "
          "karyotype of the true sex (aneuploid truths); frac_wrong_aneuploid = aneuploid call != truth; KL/TV of "
          "posterior vs prior over 193 karyotypes (nats); log BF = log p(D|truth)/p(D|euploid same sex); "
          "dependent = median N / pool > 0.2. Full columns in the TSV.")
    t1l = order_frame(by(d["legacy"][d["legacy"]["status"] != "insufficient_pool"], ["dataset", "truth", "N"]))
    t1l.to_csv(os.path.join(T, "t1_by_dataset_truth_N_legacy.tsv"), sep="\t", index=False, float_format="%.6g")

    # 1b. empirical libraries with a known karyotype
    r = dn[dn["dataset"] == lib.KNOWN]
    t1b = order_frame(by(r, ["library", "truth", "N"]))
    write(t1b, "t1b_emp_known_by_library_N",
          ["library", "truth", "N", "n", "acc", "conf", "conf_wrong", "mean_post_truth", "prior_truth",
           "mean_post_euploid", "frac_euploid_of_sex", "frac_wrong_aneuploid", "frac_wrong_sex", "mean_kl",
           "mean_log_bf", "mean_p_true_sex", "median_n_used", "pool_frac", "dependent"],
          "Empirical samples with a known karyotype, per library x N (new default prior)")

    # 1c. pooled per group x euploid/aneuploid truth x N
    dn2 = dn.assign(truth_class=np.where(dn["euploid_truth"], "euploid", "aneuploid"))
    t1c = by(dn2, ["group", "truth_class", "N"])
    t1c = t1c.sort_values(["group", "truth_class", "N"], key=lambda s: s.map(GS) if s.name == "group" else s)
    write(t1c.reset_index(drop=True), "t1c_by_group_class_N",
          ["group", "truth_class", "N", "n", "acc", "conf", "conf_wrong", "mean_post_truth",
           "frac_euploid_of_sex", "frac_wrong_aneuploid", "frac_wrong_sex", "frac_nocall", "mean_kl",
           "median_kl", "mean_tv", "median_tv", "mean_p_true_sex", "sex_marg_acc"],
          "Pooled: section x truth class x N (new default prior)",
          "Sections: sim = simulations (sim, sim_gc_ext); emp_insilico = empirical samples with an in-silico "
          "karyotype (adna_empirical, modern_empirical); emp_known = empirical samples with a known karyotype.")

    # 2. evidence rate / crossover
    fits, cells = [], []
    for p in ("new", "legacy"):
        dd = d[p][d[p]["status"] != "insufficient_pool"]
        f1, c1 = evidence_fits(dd, ["dataset", "truth"], p)
        f2, c2 = evidence_fits(dd[dd["dataset"] == lib.KNOWN], ["library"], p)
        f2["dataset"] = lib.KNOWN + " (per library)"
        fits += [f1, f2]
        cells += [c1, c2]
    fits = pd.concat(fits, ignore_index=True)
    fits["ratio_Nstar_mean_to_N50"] = fits["N_star_mean"] / fits["N50_acc"]
    fits["ratio_Nstar_linear_to_N50"] = fits["N_star_linear"] / fits["N50_acc"]
    fits["ratio_Nstar_linear_to_Nstar_mean"] = fits["N_star_linear"] / fits["N_star_mean"]
    fits = order_frame(fits)
    fits = fits.sort_values(["policy", "dataset"], key=lambda s: s.map(
        {"new": 0, "legacy": 1}) if s.name == "policy" else s.map(
        {k: i for i, k in enumerate(lib.DATASET_ORDER + [lib.KNOWN + " (per library)"])}), kind="stable")
    write(fits, "t2_evidence_rate",
          ["policy", "dataset", "library", "truth", "log_prior_odds", "rate_per_read", "rate_per_fragment",
           "efficiency", "loglog_slope_1e3_3e4", "loglog_slope_ge1e5", "N_star_linear", "N_star_mean",
           "N_star_median", "N50_acc", "N_star_ideal"],
          "Evidence rate and crossover depth",
          "Intermediate regime = independent depths 1e3 <= N <= 3e4; the mean log BF is only approximately "
          "linear there (log-log slope below 1). rate_per_read = least-squares slope through the origin of the "
          "mean log BF on N in that regime (nats per drawn read; ignores the intercept, see rate_intercept_fit and "
          "intercept in the TSV); rate_per_fragment = rate_per_read / (n_used/N); efficiency = rate_per_fragment / "
          "ideal, ideal = KL per fragment of the read-to-chromosome multinomial for whole-chromosome trisomies "
          "(ungapped reference lengths, perfect mappability, no nuisance parameters); loglog_slope_1e3_3e4 / "
          "_ge1e5 = slope of log(mean log BF) on log N at 1e3 <= N <= 3e4 / at N >= 1e5 (1 = linear); "
          "N*_linear = log prior odds / rate; N*_mean / N*_median = interpolated depth where the mean / median "
          "log BF reaches the log prior odds; N50 = depth where accuracy reaches 50 %; N*_ideal = log prior "
          "odds / (ideal rate x n_used/N).")
    cells = pd.concat(cells, ignore_index=True)
    cells.to_csv(os.path.join(T, "t2_logbf_by_N.tsv"), sep="\t", index=False, float_format="%.6g")

    # 1d. per known-karyotype library summary (prior, posterior trajectory, N50, N*)
    fk = fits[(fits["policy"] == "new") & (fits["dataset"] == lib.KNOWN + " (per library)")].set_index("library")
    rows = []
    for L, g in t1b.groupby("library", sort=False):
        g = g.set_index("N")
        mid = r[(r["library"] == L) & r["N"].between(300, 1e4)]
        top = g.index.max()
        row = dict(library=L, truth=g["truth"].iloc[0], soft_truth=bool(r.loc[r["library"] == L, "soft_truth"].iloc[0]),
                   prior=g["prior_truth"].iloc[0])
        for n_, lab in ((10, "post10"), (100, "post100"), (1e3, "post1e3"), (1e4, "post1e4"), (3e4, "post3e4")):
            row[lab] = g["mean_post_truth"].get(n_, np.nan)
        row["conf_wrong_300_1e4"] = (mid["confident"].astype(bool) & ~mid["correct"]).mean()
        row["N50"] = fk["N50_acc"].get(L, np.nan)
        row["Nstar"] = fk["N_star_mean"].get(L, np.nan)
        row["acc_top"] = g.loc[top, "acc"]
        row["N_top"] = int(top)
        rows.append(row)
    write(pd.DataFrame(rows), "t1d_emp_known_library_summary", None,
          "Empirical samples with a known karyotype: per-library summary (new default prior)",
          "post* = mean posterior of the truth at N; conf_wrong_300_1e4 = share of draws at 300 <= N <= 1e4 "
          "that are confident (>= 0.9) and wrong; N50 / Nstar = depth where accuracy reaches 50 % / where the "
          "mean log BF reaches the log prior odds; acc_top = accuracy at the largest depth run (N_top).")

    # 2b. KL decomposition and sex vs aneuploidy detectability, per dataset x N (all truths pooled)
    kl = by(dn2, ["dataset", "N"])
    kl = order_frame(kl)
    an = by(dn2[~dn2["euploid_truth"]], ["dataset", "N"])[["dataset", "N", "acc", "frac_euploid_of_sex"]]
    an = an.rename(columns={"acc": "acc_aneuploid_truths", "frac_euploid_of_sex": "frac_euploid_of_sex_aneuploid"})
    kl = kl.merge(an, on=["dataset", "N"], how="left")
    # sex detectability on truths with a normal sex-chromosome complement (XX / XY, with or without an
    # autosomal event), where the phenotypic sex equals the sex-chromosome dosage class
    nsx = dn2[dn2["truth"].map(lambda t: lib.C.split_label(t)[0] in ("XX", "XY"))]
    sx = by(nsx, ["dataset", "N"])[["dataset", "N", "sex_marg_acc", "mean_p_true_sex", "call_sex_acc"]]
    sx = sx.rename(columns={"sex_marg_acc": "sex_marg_acc_normal_sexchrom",
                            "mean_p_true_sex": "mean_p_true_sex_normal_sexchrom",
                            "call_sex_acc": "call_sex_acc_normal_sexchrom"})
    kl = kl.merge(sx, on=["dataset", "N"], how="left")
    write(kl, "t2b_kl_sex_by_dataset_N",
          ["dataset", "N", "n", "median_kl", "mean_kl", "mean_kl_sex", "mean_kl_within", "median_tv", "mean_tv",
           "mean_p_true_sex", "sex_marg_acc", "sex_marg_acc_normal_sexchrom", "acc", "acc_aneuploid_truths",
           "frac_euploid_of_sex_aneuploid"],
          "KL(posterior || prior) decomposition and sex detectability (all truths pooled; new default prior)",
          "mean_kl = mean_kl_sex + mean_kl_within exactly (chain rule; prior P(female) = 0.5): mean_kl_sex = KL "
          "of the sex marginal, mean_kl_within = expected KL of the karyotype given sex. sex_marg_acc = "
          "P(true sex) > 0.5 (all truths); sex_marg_acc_normal_sexchrom = the same on truths with an XX / XY "
          "sex-chromosome complement (X0, XXX, XXY, XYY excluded).")
    rows = []
    for ds, g in kl.groupby("dataset", sort=False):
        g = g.sort_values("N")
        rows.append(dict(dataset=ds, N_sex_marg_acc90=lib.interp_cross(g["N"], g["sex_marg_acc_normal_sexchrom"], 0.9),
                         N_sex_marg_acc95=lib.interp_cross(g["N"], g["sex_marg_acc_normal_sexchrom"], 0.95),
                         N_aneuploid_acc50=lib.interp_cross(g["N"], g["acc_aneuploid_truths"], 0.5),
                         N_aneuploid_acc90=lib.interp_cross(g["N"], g["acc_aneuploid_truths"], 0.9)))
    write(pd.DataFrame(rows), "t2c_sex_vs_aneuploidy_depth", None,
          "Depth at which the sex marginal / the aneuploidy call become reliable (new default prior)",
          "N_sex_marg_acc90/95: interpolated depth where P(true sex) > 0.5 in 90 / 95 % of the draws whose truth has "
          "a normal sex-chromosome complement (XX or XY, with or without an autosomal event); "
          "N_aneuploid_acc50/90: depth where the accuracy of the MAP call on all aneuploid truths reaches 50 / 90 %.")

    # 2d. new vs legacy prior per dataset x truth x N, for the truths whose prior changed
    keyc = ["dataset", "truth", "N"]
    cmp_ = t1[keyc + ["acc", "conf", "mean_post_truth", "frac_euploid_of_sex", "prior_truth"]].merge(
        t1l[keyc + ["acc", "conf", "mean_post_truth", "frac_euploid_of_sex", "prior_truth"]], on=keyc,
        suffixes=("_new", "_legacy"))
    cmp_ = cmp_[cmp_["truth"].isin(["X0", "XXX", "XXY", "XX", "XY"])]
    write(order_frame(cmp_), "t2d_new_vs_legacy_sexchrom", None,
          "New default (SX10_wnoY1,1,0.3,0) vs legacy (S1_weq) prior: sex-chromosome truths")
    # flips between policies, known-karyotype libraries
    a = d["new"][d["new"]["dataset"] == lib.KNOWN].set_index(["library", "N", "rep"])
    b = d["legacy"][d["legacy"]["dataset"] == lib.KNOWN].set_index(["library", "N", "rep"])
    flip = a.join(b[["call"]], rsuffix="_legacy")
    flip = flip[flip["call"] != flip["call_legacy"]].reset_index()
    flip[["library", "truth", "N", "rep", "call", "call_legacy"]].to_csv(
        os.path.join(T, "t2e_emp_known_policy_flips.tsv"), sep="\t", index=False)

    # 3. method comparison
    x = competitor_rows()
    x.to_csv(os.path.join(T, "methods_draws.tsv"), sep="\t", index=False)
    mg = method_metrics(x, ["group", "method", "N"])
    mg["_m"] = mg["method"].map({k: i for i, k in enumerate(METHODS)})
    mg["_g"] = mg["group"].map(GS)
    mg = mg.sort_values(["_g", "_m", "N"]).drop(columns=["_m", "_g"])
    write(mg, "t3_methods_by_group_N",
          ["group", "method", "N", "n", "n_libraries", "acc_supported", "frac_supported", "acc_all",
           "acc_aneuploid_supported", "acc_aneuploid", "acc_euploid", "frac_no_result", "frac_error",
           "fpr_euploid", "fpr_euploid_hard", "fpr_euploid_soft", "conf_fpr_euploid", "wrong_sex_euploid",
           "aneu_correct", "aneu_euploid_of_true_sex", "aneu_other_aneuploidy", "aneu_wrong_sex", "aneu_no_call"],
          "Method comparison per section x method x N",
          "acc_supported: draws whose truth the method can express, method failures excluded (report.py "
          "convention); frac_supported: share of all draws whose truth the method can express (KaryoRxRy: "
          "euploid, sex-chromosome aneuploidies and T21; ChASM: the same plus T13 and T18; Rx / Ry: XX and XY "
          "only; marthe: all); acc_all: all draws, unsupported truths and no result count as wrong; "
          "acc_aneuploid_supported: supported aneuploid truths, failures excluded; frac_no_result: NA call "
          "(incl. ChASM failures, frac_error); fpr_euploid: euploid truths called aneuploid (any call other than "
          "XX/XY); fpr_euploid_hard / _soft: the same on hard / soft truths (soft: Oase and prs012WGC, "
          "emp_known only); n_libraries: libraries (sources) contributing at this N; aneu_*: composition of "
          "the calls on aneuploid truths. Sections: sim = sim + sim_gc_ext; emp_insilico = adna_empirical + "
          "modern_empirical (ChASM / KaryoRxRy run at N >= 1e3 only; marthe, Rx, Ry at N >= 10); emp_known = "
          "empirical samples with a known karyotype (all methods at N >= 10). marthe = new default prior "
          "(re-scored draws).")
    md = method_metrics(x, ["dataset", "method", "N"])
    md.to_csv(os.path.join(T, "t3_methods_by_dataset_N.tsv"), sep="\t", index=False, float_format="%.6g")
    mt = method_metrics(x, ["dataset", "method", "truth", "N"])
    mt.to_csv(os.path.join(T, "t3_methods_by_dataset_truth_N.tsv"), sep="\t", index=False, float_format="%.6g")
    # 3b. euploid false-aneuploid rate on the known-karyotype libraries, hard vs soft truths
    ek = x[(x["group"] == "emp_known") & x["euploid_truth"]]
    rows = []
    for (m_, s_), g in ek.groupby(["method", "soft_truth"], sort=False):
        rr = dict(method=m_, soft=bool(s_), libraries=",".join(sorted(g["source"].unique())))
        for n_, gg in g.groupby("N"):
            rr[str(int(n_))] = gg["aneuploid_call"].mean()
        rows.append(rr)
    t3b = pd.DataFrame(rows)
    t3b["_m"] = t3b["method"].map({k: i for i, k in enumerate(METHODS)})
    t3b = t3b.sort_values(["_m", "soft"]).drop(columns="_m").reset_index(drop=True)
    t3b.to_csv(os.path.join(T, "t3b_emp_known_euploid_fpr_soft_vs_hard.tsv"), sep="\t", index=False,
               float_format="%.6g")
    print("done")


if __name__ == "__main__":
    main()
