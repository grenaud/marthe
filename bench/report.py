#!/home/ctools/bin/python3
"""Metrics, plots and a markdown summary from run_bench.py output.

    report.py OUT/bench.tsv [more.tsv ...] [-o REPORT_DIR]

Per method x dataset x truth x N (draws with an insufficient thinned pool and draws where the
method could not be run -- a failed runChASM cohort, flag ``chasm_error`` -- are excluded and
counted separately, n_insufficient / n_error):

* acc        accuracy of the MAP / raw call (call label == truth label, see common.py);
* acc_sex    the phenotypic sex (Y present or not) of the call is right;
* nocall     fraction without any call (NA);
* conf       fraction of confident calls (marthe: posterior of the called label >= 0.9; ChASM:
             both maxP >= 0.95; KaryoRxRy / Ry / Rx: a definitive assignment) and conf_acc, their
             accuracy;
* fpr        for euploid truths: fraction of draws called aneuploid (any call other than XX/XY
             without event), and conf_fpr (confident aneuploid calls);
* p_truth    mean posterior of the truth (marthe, ChASM).
* supported  whether the method can express the truth at all (Ry/Rx: XX/XY only; KaryoRxRy:
             sex karyotypes + T21; ChASM: sex karyotypes + T13/T18/T21; marthe: all).
* pool_frac  median N / thinned pool size of the cell's draws; ``dependent`` = pool_frac > 0.2
             (replicates drawn from one finite pool overlap: variance too small, accuracy and
             calibration too optimistic; marked ``~`` in summary.md).

Also: calibration (posterior of the call in bins vs empirical accuracy) for marthe and ChASM,
on the truths the method can express only, without failed runs, per dataset and depth band
(N < 6e4 = below ChASM's validity range, N >= 6e4) and pooled; and the minimal N from which
accuracy stays >= 95 %.  Writes metrics.tsv, calibration.tsv,
min_n.tsv, summary.md and PNG figures into REPORT_DIR (default: next to the first TSV).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

METHOD_ORDER = ["marthe", "marthe_nobl", "marthe_noscreen", "marthe_evid", "ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Ry", "Rx"]
# reference categorical palette (dataviz skill), fixed slot per method
COLORS = {"marthe": "#257de0", "marthe_nobl": "#7fb3ee", "marthe_noscreen": "#1b4f8a", "ChASM": "#f47230", "ChASM_ext": "#00b894",
          "KaryoRxRy": "#f2a600", "KaryoRxRy_cal": "#8c564b", "Ry": "#ee7fac", "Rx": "#008a17"}
MARKERS = {"marthe": "o", "marthe_nobl": "o", "marthe_noscreen": "o", "ChASM": "s", "ChASM_ext": "D", "KaryoRxRy": "^", "KaryoRxRy_cal": "<",
           "Ry": "v", "Rx": "P"}
CAL_BINS = [0.0, 0.5, 0.7, 0.9, 0.95, 0.99, 0.999, 1.0000001]
PROB_METHODS = ("marthe", "marthe_nobl", "marthe_noscreen", "marthe_evid", "ChASM", "ChASM_ext")
CHASM_VALID_N = 60000          # ChASM's minimum reads (summary_calls minTotal)
DEPENDENT_POOL_FRAC = 0.2      # N / thinned pool above which replicates are flagged dependent


def supported(method, truth):
    s, e = C.split_label(truth)
    six = ("XX", "XY", "XXY", "XYY", "XXX", "X0")
    if method in ("marthe", "marthe_nobl", "marthe_noscreen", "marthe_evid") or \
            method.startswith("marthe@"):          # marthe@<policy>: rows of rescore.py
        return True
    if method in ("Ry", "Rx"):
        return s in C.EUPLOID and e is None
    if method.startswith("KaryoRxRy"):
        return s in six and e in (None, "T21")
    if method.startswith("ChASM"):
        return s in six and e in (None, "T21", "T18", "T13")
    return True


def load(paths):
    import pandas as pd
    d = pd.concat([pd.read_csv(p, sep="\t", keep_default_na=False, na_values=["NA"],
                               dtype={"call": str, "truth": str, "raw_call": str, "flags": str})
                   for p in paths], ignore_index=True)
    return derive(d)


def derive(d):
    """The derived columns of load() on a frame of bench rows (also used by rescore.py)."""
    d["flags"] = d["flags"].fillna("")
    d["call"] = d["call"].fillna("NA")
    d["insufficient"] = d["flags"].str.contains("insufficient_pool")
    for c in ("correct", "correct_sex", "confident"):
        d[c] = d[c].astype(int).astype(bool)
    d["euploid_truth"] = d["truth"].map(C.is_euploid)
    d["aneuploid_call"] = d["call"].map(lambda x: x != "NA" and not C.is_euploid(x))
    d["nocall"] = d["call"] == "NA"
    d["error"] = d["flags"].str.contains("chasm_error")
    if "n_pool" not in d:
        d["n_pool"] = np.nan
    d["pool_frac"] = d["N"] / d["n_pool"].astype(float)
    d["supported"] = [supported(m, t) for m, t in zip(d["method"], d["truth"])]
    return d


def metrics(d):
    import pandas as pd
    rows = []
    for (m, ds, t, N), g in d.groupby(["method", "dataset", "truth", "N"], sort=True):
        ok = g[~g["insufficient"] & ~g["error"]]
        n = len(ok)
        pf = ok["pool_frac"].median() if n else np.nan
        conf = ok[ok["confident"]]
        eup = C.is_euploid(t)
        rows.append(dict(
            method=m, dataset=ds, truth=t, N=int(N), n=n, n_insufficient=int(g["insufficient"].sum()),
            n_error=int((g["error"] & ~g["insufficient"]).sum()), supported=supported(m, t),
            pool_frac=pf, dependent=bool(np.isfinite(pf) and pf > DEPENDENT_POOL_FRAC),
            acc=ok["correct"].mean() if n else np.nan,
            acc_sex=ok["correct_sex"].mean() if n else np.nan,
            nocall=ok["nocall"].mean() if n else np.nan,
            conf=ok["confident"].mean() if n else np.nan,
            conf_acc=conf["correct"].mean() if len(conf) else np.nan,
            fpr=ok["aneuploid_call"].mean() if (n and eup) else np.nan,
            conf_fpr=(ok["aneuploid_call"] & ok["confident"]).mean() if (n and eup) else np.nan,
            p_truth=ok["posterior_truth"].mean() if (n and m in PROB_METHODS) else np.nan,
            n_used=ok["n_used"].median() if n else np.nan))
    return pd.DataFrame(rows)


def depth_band(N):
    return np.where(np.asarray(N) < CHASM_VALID_N, "N<6e4", "N>=6e4")


def _cal_rows(g, **key):
    rows = []
    b = np.digitize(g["posterior_of_call"].values, CAL_BINS) - 1
    for i in range(len(CAL_BINS) - 1):
        s = g[b == i]
        if len(s):
            rows.append(dict(key, bin_lo=CAL_BINS[i], bin_hi=min(1.0, CAL_BINS[i + 1]), n=len(s),
                             mean_posterior=s["posterior_of_call"].mean(), accuracy=s["correct"].mean()))
    return rows


CAL_COLS = ["method", "dataset", "depth", "bin_lo", "bin_hi", "n", "mean_posterior", "accuracy"]


def calibration(d):
    """Posterior of the call vs accuracy, only on truths the method can express, without failed
    runs or insufficient pools; per (method, dataset, depth band) and pooled over datasets
    (dataset 'all') per depth band and overall (depth 'all')."""
    import pandas as pd
    x = d[(~d["insufficient"]) & (~d["error"]) & d["supported"] & d["method"].isin(PROB_METHODS)
          & d["posterior_of_call"].notna()].copy()
    x["depth"] = depth_band(x["N"].values)
    rows = []
    for (m, ds, db), g in x.groupby(["method", "dataset", "depth"]):
        rows += _cal_rows(g, method=m, dataset=ds, depth=db)
    for (m, db), g in x.groupby(["method", "depth"]):
        rows += _cal_rows(g, method=m, dataset="all", depth=db)
    for m, g in x.groupby("method"):
        rows += _cal_rows(g, method=m, dataset="all", depth="all")
    return pd.DataFrame(rows, columns=CAL_COLS)


def min_n(mt, level=0.95):
    """Smallest N from which accuracy stays >= level (NaN if never)."""
    import pandas as pd
    rows = []
    for (m, ds, t), g in mt.groupby(["method", "dataset", "truth"]):
        g = g.sort_values("N")
        acc, Ns = g["acc"].values, g["N"].values
        good = np.isfinite(acc) & (acc >= level)
        val = np.nan
        for i in range(len(Ns)):
            if good[i:].all():
                val = Ns[i]
                break
        rows.append(dict(method=m, dataset=ds, truth=t, supported=bool(g["supported"].iloc[0]),
                         min_N_acc95=val))
    return pd.DataFrame(rows)


def _order(methods):
    return [m for m in METHOD_ORDER if m in set(methods)] + sorted(set(methods) - set(METHOD_ORDER))


# ---------------------------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------------------------

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def _kfmt(n):
    n = float(n)
    if n >= 1e6:
        return "%gM" % (n / 1e6)
    if n >= 1e3:
        return "%gk" % (n / 1e3)
    return "%g" % n


def _depth_ticks(ax, Ns):
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator(Ns))
    ax.xaxis.set_major_formatter(FixedFormatter([_kfmt(n) for n in Ns]))
    ax.xaxis.set_minor_locator(NullLocator())
    if len(Ns) == 1:
        ax.set_xlim(Ns[0] / 2, Ns[0] * 2)


def plot_metric(mt, ds, col, ylabel, path, ylim=(-0.02, 1.02)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = mt[mt["dataset"] == ds]
    truths = sorted(g["truth"].unique(), key=lambda t: (not C.is_euploid(t), t))
    if not truths:
        return None
    nc = min(4, len(truths))
    nr = int(np.ceil(len(truths) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False, sharex=True, sharey=True)
    methods = _order(g["method"].unique())
    for i, t in enumerate(truths):
        ax = axes[i // nc][i % nc]
        _style(ax)
        for m in methods:
            s = g[(g["truth"] == t) & (g["method"] == m)].sort_values("N")
            if not len(s) or s[col].isna().all():
                continue
            sup = bool(s["supported"].iloc[0])
            ax.plot(s["N"], s[col], color=COLORS.get(m, "#666666"), marker=MARKERS.get(m, "o"),
                    markersize=5, linewidth=2, linestyle="-" if sup else ":", label=m)
        ax.set_xscale("log")
        _depth_ticks(ax, sorted(g["N"].unique()))
        ax.set_ylim(*ylim)
        ax.set_title(t, fontsize=9, color="#191919")
        if i % nc == 0:
            ax.set_ylabel(ylabel, fontsize=8, color="#666666")
        if i + nc >= len(truths):            # lowest panel of its column
            ax.set_xlabel("reads drawn (N)", fontsize=8, color="#666666")
            ax.xaxis.set_tick_params(labelbottom=True)
    for j in range(len(truths), nr * nc):
        axes[j // nc][j % nc].set_visible(False)
    handles = [plt.Line2D([], [], color=COLORS.get(m, "#666666"), marker=MARKERS.get(m, "o"),
                          linewidth=2, label=m) for m in methods]
    handles.append(plt.Line2D([], [], color="#999999", linestyle=":", linewidth=2,
                              label="truth not expressible by the method"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 7), fontsize=8, frameon=False)
    fig.suptitle("%s: %s" % (ds, ylabel), fontsize=10, color="#191919")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_calibration(cal, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cal = cal[(cal["dataset"] == "all") & (cal["depth"] != "all")] if not cal.empty else cal
    if cal.empty:
        return None
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    _style(ax)
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--", label="perfect calibration")
    for m in _order(cal["method"].unique()):
        for db, ls in (("N>=6e4", "-"), ("N<6e4", ":")):
            s = cal[(cal["method"] == m) & (cal["depth"] == db)]
            if len(s):
                ax.plot(s["mean_posterior"], s["accuracy"], color=COLORS.get(m, "#666666"),
                        marker=MARKERS.get(m, "o"), markersize=6, linewidth=2, linestyle=ls,
                        label="%s, %s" % (m, db))
    ax.set_xlabel("posterior of the call (bin mean)", fontsize=8, color="#666666")
    ax.set_ylabel("empirical accuracy", fontsize=8, color="#666666")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("Calibration (expressible truths, all datasets)", fontsize=10, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------------------------

def _pct(x):
    return "-" if x is None or not np.isfinite(x) else "%.0f" % (100 * x)


def summary_md(d, mt, cal, mn, figs):
    out = ["# Benchmark summary", ""]
    out.append("Draws: %d rows, %d methods, datasets %s, depths %s, replicates per cell %s; "
               "%d rows skipped (thinned pool smaller than N); %d rows where the method could not "
               "be run (failed runChASM cohort: excluded from every metric, `err k` in the cells)."
               % (len(d), d["method"].nunique(), ", ".join(sorted(d["dataset"].unique())),
                  ", ".join(str(int(n)) for n in sorted(d["N"].unique())),
                  "/".join(str(int(x)) for x in sorted(mt["n"].unique())), int(d["insufficient"].sum()),
                  int((d["error"] & ~d["insufficient"]).sum())))
    out.append("")
    out.append("Cells: `acc%% (conf%% / conf-acc%%)` = accuracy of the MAP call (confident-call "
               "fraction / accuracy of the confident calls). `*` = truth not expressible by the "
               "method. `~` = dependent replicates (median N / thinned pool > %g: the draws of the "
               "cell overlap, accuracy too optimistic). ChASM_ext = ChASM with the external "
               "ChASM_empirical.tsv shotgun panel; KaryoRxRy_cal = KaryoRxRy with windows rescaled "
               "to the dataset's euploid panel sources." % DEPENDENT_POOL_FRAC)
    sip = d[(d["method"] == "ChASM") & d["flags"].str.contains("single_individual_panel")]
    if len(sip):
        out += ["", "Note: ChASM cohort panels of dataset(s) %s are draws of a single individual "
                "per sex (no between-individual variance: ChASM's Dirichlet concentration is "
                "overestimated, posteriors overconfident); use ChASM_ext for false-positive rates "
                "and calibration there." % ", ".join(sorted(sip["dataset"].unique()))]
    few = d[(d["method"] == "ChASM") & d["flags"].str.contains("panel_individuals_below_30")
            & ~d["flags"].str.contains("single_individual_panel")]
    if len(few):
        out += ["", "Note: ChASM cohort panels of dataset(s) %s hold fewer than the 30 individuals "
                "per protocol ChASM's authors require (flag panel_sources)."
                % ", ".join(sorted(few["dataset"].unique()))]
    for ds in sorted(mt["dataset"].unique()):
        g = mt[mt["dataset"] == ds]
        Ns = sorted(g["N"].unique())
        out += ["", "## Dataset `%s`" % ds, "",
                "| truth | method | " + " | ".join("N=%d" % n for n in Ns) + " |",
                "|---|---|" + "---|" * len(Ns)]
        for t in sorted(g["truth"].unique(), key=lambda t: (not C.is_euploid(t), t)):
            for m in _order(g["method"].unique()):
                s = g[(g["truth"] == t) & (g["method"] == m)].set_index("N")
                if s.empty:
                    continue
                cells = []
                for n in Ns:
                    if n not in s.index:
                        cells.append("n/a")
                        continue
                    r = s.loc[n]
                    err = " err %d" % r["n_error"] if r["n_error"] else ""
                    if r["n"] == 0:
                        cells.append("n/a" + err)
                        continue
                    cells.append("%s%s (%s/%s)%s" % ("~" if r["dependent"] else "", _pct(r["acc"]),
                                                     _pct(r["conf"]), _pct(r["conf_acc"]), err))
                star = "" if bool(s["supported"].iloc[0]) else "*"
                out.append("| %s | %s%s | %s |" % (t, m, star, " | ".join(cells)))
        e = g[g["truth"].map(C.is_euploid)]
        if len(e):
            out += ["", "Euploid false-positive rate (any aneuploid call; confident aneuploid call), %:", "",
                    "| truth | method | " + " | ".join("N=%d" % n for n in Ns) + " |",
                    "|---|---|" + "---|" * len(Ns)]
            for t in sorted(e["truth"].unique()):
                for m in _order(e["method"].unique()):
                    s = e[(e["truth"] == t) & (e["method"] == m)].set_index("N")
                    cells = ["%s; %s" % (_pct(s.loc[n, "fpr"]), _pct(s.loc[n, "conf_fpr"]))
                             if n in s.index else "n/a" for n in Ns]
                    out.append("| %s | %s | %s |" % (t, m, " | ".join(cells)))
    out += ["", "## Minimal N with accuracy >= 95 % (at that N and every larger N tested)", "",
            "| dataset | truth | " + " | ".join(_order(mn["method"].unique())) + " |",
            "|---|---|" + "---|" * mn["method"].nunique()]
    for (ds, t), g in mn.groupby(["dataset", "truth"]):
        cells = []
        for m in _order(mn["method"].unique()):
            s = g[g["method"] == m]
            if s.empty:
                cells.append("")
            elif not bool(s["supported"].iloc[0]):
                cells.append("n/s")
            else:
                v = s["min_N_acc95"].iloc[0]
                cells.append("%d" % v if np.isfinite(v) else "> max")
        out.append("| %s | %s | %s |" % (ds, t, " | ".join(cells)))
    pooled = cal[cal["dataset"] == "all"] if not cal.empty else cal
    if not pooled.empty:
        out += ["", "## Calibration (posterior of the call vs accuracy; truths the method can "
                "express, no failed runs; all datasets pooled, per depth band; per dataset in "
                "calibration.tsv)", "",
                "| method | depth | bin | n | mean posterior | accuracy |", "|---|---|---|---|---|---|"]
        for _, r in pooled.iterrows():
            close = "]" if r["bin_hi"] >= 1.0 else ")"
            out.append("| %s | %s | [%.3g, %.4g%s | %d | %.3f | %.3f |" % (
                r["method"], r["depth"], r["bin_lo"], r["bin_hi"], close, r["n"], r["mean_posterior"],
                r["accuracy"]))
    err = d[d["error"]]
    if len(err):
        out += ["", "ChASM could not be run on %d draw(s) (excluded from the metrics, `err` in the cells): %s" %
                (len(err), "; ".join(sorted(set(f.split("chasm_error=")[1].split(";")[0][:80]
                                                for f in err["flags"])))[:600])]
    if figs:
        out += ["", "## Figures", ""] + ["- `%s`" % os.path.basename(f) for f in figs if f]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv", nargs="+")
    ap.add_argument("-o", "--out", help="report directory (default: <dir of first TSV>/report)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.tsv[0])), "report")
    os.makedirs(out, exist_ok=True)
    d = load(a.tsv)
    mt = metrics(d)
    cal = calibration(d)
    mn = min_n(mt)
    mt.to_csv(os.path.join(out, "metrics.tsv"), sep="\t", index=False, float_format="%.4g")
    cal.to_csv(os.path.join(out, "calibration.tsv"), sep="\t", index=False, float_format="%.4g")
    mn.to_csv(os.path.join(out, "min_n.tsv"), sep="\t", index=False)
    figs = []
    if not a.no_plots:
        for ds in sorted(mt["dataset"].unique()):
            figs.append(plot_metric(mt, ds, "acc", "accuracy (MAP call)", os.path.join(out, "acc_%s.png" % ds)))
            figs.append(plot_metric(mt, ds, "conf", "confident-call fraction", os.path.join(out, "conf_%s.png" % ds)))
            figs.append(plot_metric(mt, ds, "conf_acc", "accuracy of confident calls",
                                    os.path.join(out, "confacc_%s.png" % ds)))
        figs.append(plot_calibration(cal, os.path.join(out, "calibration.png")))
    md = summary_md(d, mt, cal, mn, figs)
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
