#!/usr/bin/env python3
"""Figures F1-F5 (+ FS1-FS3) for the regression-to-the-prior manuscript (PDF + PNG in <figures>).
Run after analysis.py (reads <tables>).  Every input root and the output directory are options
(python3 figures.py --help; only --out, or --tables and --figures, are needed).

Plotting is separate from table computation: every fig_* function takes data frames, and render()
reads the tables of one analysis run (analysis.py output, or the Zenodo results tables, which are
the same files) and draws every figure.  paper/figures/make_all.py calls render() directly."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import lib  # noqa: E402

T = F = None   # tables / figures directories, set in main() / render()
NAMES = {}     # output file name per figure name (default: the figure name itself)
FORMATS = ("pdf", "png")

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5,
    "xtick.labelsize": 5.8, "ytick.labelsize": 5.8, "legend.fontsize": 6, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.minor.size": 1, "ytick.minor.size": 1,
    "axes.edgecolor": "#8c8c8c", "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d",
    "axes.labelcolor": "#191919", "text.color": "#191919", "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "lines.solid_capstyle": "round", "lines.dash_capstyle": "round"})
GRID = "#e6e6e6"
INK2 = "#666666"

# karyotype colors (validated categorical palette, fixed slot per aberration; euploid = neutral ink)
KCOL = {"euploid": "#4d4d4d", "X0": "#257de0", "XXX": "#f47230", "XXY": "#00b894", "XYY": "#f2a600",
        "T13": "#ee7fac", "T18": "#008a17", "T21": "#6a4ce2", "del5p": "#ec4647"}
# call composition (validated in stack order)
CCOL = {"correct": "#257de0", "euploid of true sex": "#f2a600", "other aneuploidy": "#ec4647",
        "wrong sex": "#6a4ce2", "no call": "#d9d9d9"}
CLAB = {"correct": "correct", "euploid of true sex": "euploid of true sex (prior mode)",
        "other aneuploidy": "other aneuploidy", "wrong sex": "wrong sex", "no call": "no call"}
# datasets: ink + line style + marker (never color, which is reserved for karyotypes)
DSTY = {"sim": dict(ls="-", marker="o", mfc="white"), "sim_gc_ext": dict(ls=(0, (3, 1.5)), marker="s", mfc="white"),
        "adna_empirical": dict(ls=(0, (5, 1.2, 1, 1.2)), marker="D", mfc="white"),
        "modern_empirical": dict(ls=(0, (7, 1.5)), marker="v", mfc="white"),
        lib.KNOWN: dict(ls=(0, (1, 1.2)), marker="^", mfc="white")}
# methods (report.py slots; KaryoRxRy_cal moved to violet so the set passes the validator)
MCOL = {"marthe": "#191919", "ChASM": "#f47230", "ChASM_ext": "#00b894", "KaryoRxRy": "#f2a600",
        "KaryoRxRy_cal": "#6a4ce2", "Ry": "#ee7fac", "Rx": "#008a17", "marthe (legacy prior)": "#257de0"}
MMK = {"marthe": "o", "ChASM": "s", "ChASM_ext": "D", "KaryoRxRy": "^", "KaryoRxRy_cal": "<", "Ry": "v", "Rx": "P",
       "marthe (legacy prior)": "o"}
MLAB = {"marthe": "marthe", "ChASM": "ChASM (cohort panel)", "ChASM_ext": "ChASM (external panel)",
        "KaryoRxRy": "KaryoRxRy", "KaryoRxRy_cal": "KaryoRxRy (calibrated)", "Ry": "Ry", "Rx": "Rx",
        "marthe (legacy prior)": "marthe (legacy prior)"}

SHORT = {"sim": "Simulated", "sim_gc_ext": "Sim. + GC bias", "adna_empirical": "aDNA, in-silico",
         "modern_empirical": "Modern, in-silico", lib.KNOWN: "Known karyotype"}
GLAB = {"sim": "Simulations", "emp_insilico": "Empirical,\nin-silico karyotype",
        "emp_known": "Empirical,\nknown karyotype"}
DEPTHS = [10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]
LX = np.log10(DEPTHS)
EPS = 1e-5


def kcol(t):
    return KCOL[lib.event_key(t)]


def xaxis(ax, labels=True):
    ax.set_xlim(0.75, 6.25)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_xticks(np.log10([30, 300, 3e3, 3e4, 3e5]), minor=True)
    ax.set_xticklabels(["10", "", "1k", "", "100k", ""] if labels else [])


def style(ax, ygrid=True):
    ax.grid(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def logit_axis(ax, labels=True):
    ax.set_yscale("logit")
    ax.set_ylim(EPS * 0.6, 1 - EPS * 0.6)
    ticks = [1e-4, 1e-2, 0.5, 0.99, 0.9999]
    ax.set_yticks(ticks)
    ax.set_yticks([], minor=True)
    ax.set_yticklabels(["10⁻⁴", "0.01", "0.5", "0.99", "0.9999"] if labels else [])


def save(fig, name):
    """Save PDF + PNG; a small aligner footer goes below everything else (bottom right)."""
    if lib.P.aligner_tag:
        r = fig.canvas.get_renderer()
        bb = fig.get_tightbbox(r)
        w, h = fig.get_size_inches()
        fig.text(bb.x1 / w, bb.y0 / h - 0.005, "reads aligned with %s" % lib.P.aligner_tag, ha="right", va="top",
                 fontsize=4.8, color="#9c9c9c")
    meta = {"pdf": {"Subject": "aligner: %s" % lib.P.aligner_tag}, "png": {"Description": "aligner: %s" %
                                                                           lib.P.aligner_tag}}
    for ext in FORMATS:
        fig.savefig(os.path.join(F, "%s.%s" % (NAMES.get(name, name), ext)), bbox_inches="tight",
                    pad_inches=0.02, metadata=meta[ext])
    plt.close(fig)


def post_panel(ax, d, truth, datasets, ylabels=True, band=True):
    g0 = d[d["truth"] == truth]
    c = kcol(truth)
    if not len(g0):
        ax.text(0.5, 0.5, "not tested", transform=ax.transAxes, ha="center", va="center", color=INK2)
        return
    prior = g0["prior_truth"].iloc[0]
    ax.axhline(prior, color=c, lw=0.8, ls=(0, (1, 1.5)), alpha=0.9, zorder=1)
    for ds in datasets:
        g = g0[g0["dataset"] == ds]
        if not len(g):
            continue
        s = g.groupby("N")["posterior_truth"]
        med = s.median().clip(EPS, 1 - EPS)
        x = np.log10(med.index.values)
        if band:
            q1 = s.quantile(0.25).clip(EPS, 1 - EPS)
            q3 = s.quantile(0.75).clip(EPS, 1 - EPS)
            ax.fill_between(x, q1.values, q3.values, color=c, alpha=0.10, lw=0)
        st = DSTY[ds]
        ax.plot(x, med.values, color=c, lw=1.1, ls=st["ls"], zorder=3)
        ax.plot(x, med.values, color=c, lw=0, marker=st["marker"], ms=2.6, mfc=st["mfc"], mew=0.7, zorder=4)
    logit_axis(ax, ylabels)


def comp_panel(ax, d, truth, ds, ylabels=True, xlabels=True):
    g = d[(d["truth"] == truth) & (d["dataset"] == ds)]
    xaxis(ax, xlabels)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "50", "100"] if ylabels else [])
    if not len(g):
        ax.text(0.5, 0.5, "not tested", transform=ax.transAxes, ha="center", va="center", color=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_xticks([], minor=True)
        ax.set_yticks([])
        return
    tab = pd.crosstab(g["N"], g["cat"], normalize="index").reindex(columns=lib.CATS, fill_value=0)
    x = np.log10(tab.index.values)
    bottom = np.zeros(len(x))
    for cat in lib.CATS:
        v = tab[cat].values
        ax.bar(x, v, bottom=bottom, width=0.40, color=CCOL[cat], edgecolor="white", linewidth=0.5, zorder=2)
        bottom += v


def dataset_handles(datasets, color="#4d4d4d"):
    return [Line2D([0], [0], color=color, lw=1.1, ls=DSTY[ds]["ls"], marker=DSTY[ds]["marker"], ms=3,
                   mfc="white", mew=0.7, label=lib.DATASET_LABEL[ds]) for ds in datasets]


def comp_handles():
    return [Patch(facecolor=CCOL[c], edgecolor="white", label=CLAB[c]) for c in lib.CATS]


def prior_handle():
    return [Line2D([0], [0], color="#4d4d4d", lw=0.8, ls=(0, (1, 1.5)), label="prior of the truth")]


# ---------------------------------------------------------------- F1, F2
def fig_post_comp(d, truths_blocks, datasets, name, height):
    ncol = max(len(b) for b in truths_blocks)
    nrow_block = 1 + len(datasets)
    nb = len(truths_blocks)
    nrows = nrow_block * nb + (nb - 1)
    fig = plt.figure(figsize=(7.2, height))
    hr = []
    for bi in range(nb):
        hr += [1.25] + [0.62] * len(datasets)
        if bi < nb - 1:
            hr += [0.32]          # spacer between blocks
    gs = fig.add_gridspec(nrows, ncol, height_ratios=hr, hspace=0.32, wspace=0.12)
    for bi, block in enumerate(truths_blocks):
        r0 = bi * (nrow_block + 1)
        for j, t in enumerate(block):
            ax = fig.add_subplot(gs[r0, j])
            style(ax)
            post_panel(ax, d, t, datasets, ylabels=(j == 0))
            xaxis(ax, labels=False)
            ax.set_title(t, color="#191919", fontweight="bold", pad=5)
            ax.add_patch(plt.Rectangle((0.0, 1.01), 1.0, 0.03, transform=ax.transAxes, color=kcol(t),
                                       clip_on=False, lw=0))
            if j == 0:
                ax.set_ylabel("posterior of truth\n(median, IQR)")
            for k, ds in enumerate(datasets):
                axc = fig.add_subplot(gs[r0 + 1 + k, j])
                last = (k == len(datasets) - 1)
                comp_panel(axc, d, t, ds, ylabels=(j == 0), xlabels=last)
                if j == 0:
                    axc.set_ylabel("%s\n(%% calls)" % SHORT[ds], fontsize=5.8)
    h = dataset_handles(datasets) + prior_handle() + comp_handles()
    bot = 0.15 if height < 6 else 0.085
    fig.subplots_adjust(bottom=bot, top=0.95 if height < 6 else 0.97, left=0.09, right=0.99)
    fig.text(0.54, bot - (0.058 if height < 6 else 0.03), "reads drawn (N, log scale)", ha="center", va="center")
    fig.legend(handles=h, loc="lower center", ncol=4 if len(datasets) < 3 else 5, frameon=False,
               bbox_to_anchor=(0.54, 0.0), handlelength=2.6, columnspacing=1.2)
    save(fig, name)


# ---------------------------------------------------------------- F3
def fig_logbf(cells, fits, d):
    truths = ["X0", "XXX", "XX+T18", "XX+T21", "XX+del5p", "XXY", "XYY", "XY+T13", "XY+T21", "XY+del5p"]
    dss = lib.DATASET_ORDER
    fig = plt.figure(figsize=(7.2, 5.3))
    gs = fig.add_gridspec(3, 4, hspace=0.45, wspace=0.28)
    cn = cells[(cells["policy"] == "new") & cells["library"].isna()]
    cl = cells[(cells["policy"] == "legacy") & cells["library"].isna()]
    fn = fits[(fits["policy"] == "new") & fits["library"].isna()]
    fl = fits[(fits["policy"] == "legacy") & fits["library"].isna()]
    for i, t in enumerate(truths):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        style(ax)
        c = kcol(t)
        th = fn[fn["truth"] == t]["log_prior_odds"]
        thl = fl[fl["truth"] == t]["log_prior_odds"]
        if len(th):
            ax.axhline(th.iloc[0], color=c, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
        if len(thl) and abs(thl.iloc[0] - th.iloc[0]) > 0.5:
            ax.axhline(thl.iloc[0], color="#9c9c9c", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
            ax.text(1.0, thl.iloc[0], "legacy", fontsize=5, color=INK2, va="bottom", ha="left")
        for ds in dss:
            g = cn[(cn["truth"] == t) & (cn["dataset"] == ds)].sort_values("N")
            if not len(g):
                continue
            st = DSTY[ds]
            x = np.log10(g["N"].values)
            ax.plot(x, g["mean_log_bf"].values, color=c, lw=1.0, ls=st["ls"], zorder=3)
            ax.plot(x, g["mean_log_bf"].values, color=c, lw=0, marker=st["marker"], ms=2.4, mfc="white",
                    mew=0.6, zorder=4)
            f = fn[(fn["truth"] == t) & (fn["dataset"] == ds)]
            if len(f) and np.isfinite(f["N_star_mean"].iloc[0]):
                ax.plot(np.log10(f["N_star_mean"].iloc[0]), f["log_prior_odds"].iloc[0], marker=st["marker"],
                        ms=4.2, mfc=c, mec="white", mew=0.6, zorder=5)
        ax.set_yscale("symlog", linthresh=1, linscale=0.6)
        ax.set_ylim(-1.5, 300)
        ax.set_yticks([-1, 0, 1, 10, 100])
        ax.set_yticklabels(["−1", "0", "1", "10", "100"])
        xaxis(ax, labels=True)
        ax.set_title(t, fontweight="bold", pad=5)
        ax.add_patch(plt.Rectangle((0.0, 1.01), 1.0, 0.03, transform=ax.transAxes, color=c, clip_on=False, lw=0))
        if i % 4 == 0:
            ax.set_ylabel("mean log BF\n(truth vs euploid, nats)")
    # N* vs N50 scatter
    ax = fig.add_subplot(gs[2, 2:])
    style(ax)
    lim = (300, 7e4)
    ax.plot(lim, lim, color="#9c9c9c", lw=0.6, zorder=1)
    for r in fn.itertuples():
        if not (np.isfinite(r.N_star_mean) and np.isfinite(r.N50_acc)):
            continue
        st = DSTY[r.dataset]
        ax.plot(r.N_star_mean, r.N50_acc, marker=st["marker"], ms=4, mfc=kcol(r.truth), mec="white", mew=0.5,
                ls="", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("N* (mean log BF = log prior odds)")
    ax.set_ylabel("N at 50 % accuracy")
    ax.text(0.03, 0.95, "y = x", transform=ax.transAxes, color=INK2, fontsize=5.5, va="top")
    ax.set_aspect("equal", adjustable="box")
    h = dataset_handles(dss) + [Line2D([0], [0], color="#4d4d4d", lw=0.8, ls=(0, (1, 1.5)),
                                       label="log prior odds (new default)"),
                                Line2D([0], [0], color="#9c9c9c", lw=0.6, ls=(0, (1, 1.5)),
                                       label="log prior odds (legacy prior)"),
                                Line2D([0], [0], color="#4d4d4d", lw=0, marker="o", ms=4, mfc="#4d4d4d",
                                       mec="white", label="N* (filled marker)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handlelength=2.6)
    fig.subplots_adjust(bottom=0.12)
    save(fig, "F3_logBF_vs_N")


# ---------------------------------------------------------------- F4
F4_METHODS = ["marthe", "ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"]


def method_lines(ax, s, col, m, open_mask=None):
    x = np.log10(s["N"].values)
    y = 100 * s[col].values
    ok = np.isfinite(y)
    if not ok.any():
        return
    lw = 1.4 if m == "marthe" else 0.9
    z = 4 if m == "marthe" else 3
    ax.plot(x[ok], y[ok], color=MCOL[m], lw=lw, zorder=z)
    op = np.zeros(len(x), bool) if open_mask is None else np.asarray(open_mask, bool)
    ax.plot(x[ok & ~op], y[ok & ~op], color=MCOL[m], lw=0, marker=MMK[m], ms=2.8, mec="white", mew=0.4,
            zorder=z + 1)
    ax.plot(x[ok & op], y[ok & op], color=MCOL[m], lw=0, marker=MMK[m], ms=2.8, mfc="white", mec=MCOL[m], mew=0.6,
            zorder=z + 1)


def fig_methods(mg):
    """Rows: sections; columns: accuracy on supported truths (lead), accuracy on all truths, accuracy on
    supported aneuploid truths, euploid called aneuploid (hard truths), no result.  On the known-karyotype
    row, open markers flag depths where fewer libraries contribute (pools cap N); the library counts are
    printed in the euploid panel of that row."""
    cols = [("acc_supported", "accuracy (%),\nsupported truths"),
            ("acc_all", "accuracy (%), all truths\n(unsupported = wrong)"),
            ("acc_aneuploid_supported", "accuracy (%), supported\naneuploid truths"),
            ("fpr_euploid_hard", "euploid called aneuploid\n(%), hard truths"),
            ("frac_no_result", "no result (%)\n")]
    fig, axes = plt.subplots(3, len(cols), figsize=(7.2, 5.0), sharex=True)
    for i, g in enumerate(lib.GROUP_ORDER):
        nmax = mg.loc[mg["group"] == g, "n_libraries"].max()
        for j, (col, cl) in enumerate(cols):
            ax = axes[i, j]
            style(ax)
            for m in F4_METHODS:
                s = mg[(mg["group"] == g) & (mg["method"] == m)].sort_values("N")
                if not len(s):
                    continue
                om = (s["n_libraries"] < nmax).values if g == "emp_known" else None
                method_lines(ax, s, col, m, om)
            if g == "emp_known" and col == "fpr_euploid_hard":
                s = mg[(mg["group"] == g) & (mg["method"] == "marthe")].sort_values("N")
                few = s[s["n_libraries"] < nmax]
                if len(few):
                    def e_(n):
                        return ("%.0e" % n).replace("e+0", "e")
                    lab = ", ".join("%d at %s" % (r.n_libraries, e_(r.N)) for r in few.itertuples())
                    ax.text(0.98, 0.97, "libraries: %d up to %s;\n%s" % (
                        nmax, e_(s.loc[s["n_libraries"] == nmax, "N"].max()), lab),
                        transform=ax.transAxes, ha="right", va="top", fontsize=4.8, color=INK2)
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 50, 100])
            xaxis(ax, labels=(i == 2))
            if i == 0:
                ax.set_title(cl, pad=3)
            if j == 0:
                ax.set_ylabel(GLAB[g])
            if i == 2:
                ax.set_xlabel("reads (N)")
    h = [Line2D([0], [0], color=MCOL[m], lw=1.4 if m == "marthe" else 0.9, marker=MMK[m], ms=3, mec="white",
                mew=0.4, label=MLAB[m]) for m in F4_METHODS]
    h.append(Line2D([0], [0], color="#4d4d4d", lw=0, marker="o", ms=3, mfc="white", mec="#4d4d4d", mew=0.6,
                    label="fewer libraries at this depth (counts in bottom row)"))
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.045),
               columnspacing=1.2, handlelength=2.0)
    fig.subplots_adjust(bottom=0.12, hspace=0.18, wspace=0.32)
    save(fig, "F4_methods")


# ---------------------------------------------------------------- F5
LIB_ORDER = ["CRU001", "ERE004", "HKI002", "PN07", "CRU024", "LAZ019", "YUN039", "CRU013", "22994",
             "cth842", "HGDP00868", "Ajv58", "SS6004475", "Oase", "prs012WGC"]


def soft_truth_of(d):
    """library -> soft truth (bool), from the soft_truth column of the harmonized draws (the column
    analysis.py takes from <realds>/libraries.tsv)."""
    r = d[d["dataset"] == lib.KNOWN]
    return {L: bool(g.any()) for L, g in r.groupby("library")["soft_truth"]}


def fig_known_libraries(d, soft=None):
    r = d[d["dataset"] == lib.KNOWN].copy()
    present = list(r["library"].unique())
    order = [L for L in LIB_ORDER if L in present] + sorted(L for L in present if L not in LIB_ORDER)
    if soft is None:
        soft = soft_truth_of(d)
    ncol = 5
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.53 * nrow), squeeze=False)
    rng = np.random.default_rng(1)
    for i, L in enumerate(order):
        ax = axes[i // ncol, i % ncol]
        style(ax)
        g = r[r["library"] == L]
        t = g["truth"].iloc[0]
        c = kcol(t)
        ax.axhline(g["prior_truth"].iloc[0], color=c, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
        x = np.log10(g["N"].values) + rng.uniform(-0.07, 0.07, len(g))
        ax.scatter(x, g["posterior_truth"].clip(EPS, 1 - EPS), s=3, color=c, alpha=0.35, lw=0, zorder=2)
        s = g.groupby("N")
        med = s["posterior_truth"].median().clip(EPS, 1 - EPS)
        pf = s["pool_frac"].median()
        xx = np.log10(med.index.values)
        if not g["euploid_truth"].iloc[0]:
            me = s["posterior_euploid"].median().clip(EPS, 1 - EPS)
            ax.plot(xx, me.values, color="#9c9c9c", lw=0.9, zorder=3)
        ps = s["p_true_sex"].median().clip(EPS, 1 - EPS)
        ax.plot(xx, ps.values, color="#191919", lw=0.7, ls=(0, (3, 1.5)), zorder=3)
        ax.plot(xx, med.values, color=c, lw=1.3, zorder=4)
        dep = (pf > lib.DEPENDENT_POOL_FRAC).values
        ax.plot(xx[~dep], med.values[~dep], ls="", marker="o", ms=2.8, color=c, mec="white", mew=0.4, zorder=5)
        ax.plot(xx[dep], med.values[dep], ls="", marker="o", ms=2.8, mfc="white", mec=c, mew=0.7, zorder=5)
        logit_axis(ax, labels=(i % ncol == 0))
        xaxis(ax, labels=(i // ncol == nrow - 1))
        ttl = "%s  %s%s" % (L, t, "*" if soft.get(L, 0) else "")
        ax.set_title(ttl, fontsize=6.2, pad=5, fontweight="bold")
        ax.add_patch(plt.Rectangle((0.0, 1.01), 1.0, 0.03, transform=ax.transAxes, color=c, clip_on=False, lw=0))
        if i % ncol == 0:
            ax.set_ylabel("posterior")
        if i // ncol == nrow - 1:
            ax.set_xlabel("reads (N)")
    for k in range(len(order), nrow * ncol):
        axes[k // ncol, k % ncol].set_visible(False)
    h = [Line2D([0], [0], color="#4d4d4d", lw=1.3, marker="o", ms=3, mec="#4d4d4d", label="posterior of truth (median)"),
         Line2D([0], [0], color="#4d4d4d", lw=0, marker="o", ms=3, mfc="white", mec="#4d4d4d",
                label="dependent replicates (N/pool > 0.2)"),
         Line2D([0], [0], color="#4d4d4d", lw=0, marker="o", ms=2.5, alpha=0.4, label="single draws"),
         Line2D([0], [0], color="#9c9c9c", lw=0.9, label="posterior of euploid of true sex"),
         Line2D([0], [0], color="#191919", lw=0.7, ls=(0, (3, 1.5)), label="P(true sex)"),
         Line2D([0], [0], color="#4d4d4d", lw=0.8, ls=(0, (1, 1.5)), label="prior of truth")]
    if any(soft.get(L, 0) for L in order):
        h.append(Line2D([0], [0], lw=0, marker=None, color="none",
                        label="* after karyotype: soft truth (assumed XY)"))
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.16, hspace=0.30, wspace=0.10)
    save(fig, "F5_empirical_known")


# ---------------------------------------------------------------- FS3: euploid false-aneuploid rate, hard vs soft
def fig_known_euploid_fpr(x):
    """Known-karyotype euploid libraries: share of draws called aneuploid per method; hard truths pooled,
    each soft-truth library in its own panel."""
    e = x[(x["group"] == "emp_known") & x["euploid_truth"]]
    hard = sorted(e.loc[~e["soft_truth"], "source"].unique())
    softl = [L for L in LIB_ORDER if L in set(e.loc[e["soft_truth"], "source"])] + \
        sorted(set(e.loc[e["soft_truth"], "source"]) - set(LIB_ORDER))
    panels = [("hard truths (%d libraries pooled)\n%s" % (len(hard), ", ".join(hard)), e[~e["soft_truth"]])] + \
        [("soft truth: %s (assumed XY)" % L, e[e["source"] == L]) for L in softl]
    methods = ["marthe", "marthe (legacy prior)", "ChASM_ext", "KaryoRxRy", "Rx", "Ry"]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 1.9), sharey=True, squeeze=False)
    for j, (ttl, g) in enumerate(panels):
        ax = axes[0, j]
        style(ax)
        for m in methods:
            s = g[g["method"] == m].groupby("N")["aneuploid_call"].mean().reset_index().rename(
                columns={"aneuploid_call": "fpr"})
            if len(s):
                method_lines(ax, s, "fpr", m)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
        xaxis(ax)
        ax.set_xlabel("reads (N)")
        ax.set_title(ttl, pad=3)
        if j == 0:
            ax.set_ylabel("euploid called aneuploid (%)")
    h = [Line2D([0], [0], color=MCOL[m], lw=1.4 if m == "marthe" else 0.9, marker=MMK[m], ms=3, mec="white",
                mew=0.4, label=MLAB[m]) for m in methods]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.subplots_adjust(bottom=0.30, wspace=0.12)
    save(fig, "FS3_emp_known_euploid_hard_vs_soft")


# ---------------------------------------------------------------- FS1: KL decomposition / sex vs aneuploidy
def fig_kl(kl):
    dss = lib.DATASET_ORDER
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
    specs = [("mean_kl_within", "mean KL within sex (nats)", True),
             ("mean_kl_sex", "mean KL of sex marginal (nats)", True),
             ("sex_marg_acc_normal_sexchrom", "P(true sex) > 0.5 (% of draws)", False),
             ("acc_aneuploid_truths", "aneuploid truths correct (%)", False)]
    for j, (col, lab, logy) in enumerate(specs):
        ax = axes[j]
        style(ax)
        for ds in dss:
            g = kl[kl["dataset"] == ds].sort_values("N")
            st = DSTY[ds]
            y = g[col].values * (1 if logy else 100)
            ax.plot(np.log10(g["N"].values), y, color="#4d4d4d", lw=0.9, ls=st["ls"], marker=st["marker"], ms=2.4,
                    mfc="white", mew=0.6)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(5e-4, 20)
            if col == "mean_kl_sex":
                ax.axhline(np.log(2), color="#9c9c9c", lw=0.6, ls=(0, (1, 1.5)))
                ax.text(1.0, np.log(2) * 1.15, "log 2", fontsize=5, color=INK2)
        else:
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 50, 100])
        xaxis(ax)
        ax.set_xlabel("reads (N)")
        ax.set_title(lab, pad=3)
    fig.legend(handles=dataset_handles(dss), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.subplots_adjust(bottom=0.30, wspace=0.35)
    save(fig, "FS1_KL_sex_decomposition")


# ---------------------------------------------------------------- FS2: competitor call composition on aneuploid truths
def fig_methods_comp(mg):
    groups = [(g, GLAB[g]) for g in lib.GROUP_ORDER]
    methods = ["marthe", "ChASM_ext", "KaryoRxRy", "Ry"]
    cats = ["correct", "euploid_of_true_sex", "other_aneuploidy", "wrong_sex", "no_call"]
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 3.6), sharex=True, sharey=True)
    for i, (g, gl) in enumerate(groups):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            s = mg[(mg["group"] == g) & (mg["method"] == m)].sort_values("N")
            xaxis(ax, labels=(i == 2))
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
            ax.set_yticklabels(["0", "50", "100"])
            if not len(s):
                continue
            x = np.log10(s["N"].values)
            b = np.zeros(len(x))
            for c, cc in zip(cats, lib.CATS):
                v = s["aneu_" + c].fillna(0).values
                ax.bar(x, v, bottom=b, width=0.40, color=CCOL[cc], edgecolor="white", linewidth=0.5)
                b += v
            if i == 0:
                ax.set_title(MLAB[m], pad=3)
            if j == 0:
                ax.set_ylabel("%s\ncalls (%%)" % gl)
            if i == 2:
                ax.set_xlabel("reads (N)")
    fig.legend(handles=comp_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.15, hspace=0.2, wspace=0.08)
    save(fig, "FS2_methods_composition_aneuploid")


# figure name -> tables it reads (all in one tables directory)
TABLES = {"F1_simulations": ["draws_all_new.tsv"], "F2_empirical": ["draws_all_new.tsv"],
          "F3_logBF_vs_N": ["draws_all_new.tsv", "t2_logbf_by_N.tsv", "t2_evidence_rate.tsv"],
          "F4_methods": ["t3_methods_by_group_N.tsv"], "F5_empirical_known": ["draws_all_new.tsv"],
          "FS1_KL_sex_decomposition": ["t2b_kl_sex_by_dataset_N.tsv"],
          "FS2_methods_composition_aneuploid": ["t3_methods_by_group_N.tsv"],
          "FS3_emp_known_euploid_hard_vs_soft": ["methods_draws.tsv"]}
ALL = list(TABLES)


def render(tables, figures, aligner_tag, which=None, names=None, formats=("pdf", "png")):
    """Draw the figures `which` (default: all, see TABLES) from the tables in `tables` into `figures`.
    names: optional {figure name: output file stem}; formats: file types written."""
    global T, F, NAMES, FORMATS
    T, F = tables, figures
    NAMES = dict(names or {})
    FORMATS = tuple(formats)
    lib.P.aligner_tag = aligner_tag
    os.makedirs(F, exist_ok=True)
    which = list(which or ALL)
    kw = lib.KW
    d = lib.read_draws("new", tables=T) if any("draws_all_new.tsv" in TABLES[w] for w in which) else None
    if "F1_simulations" in which:
        fig_post_comp(d, [["XX", "X0", "XY", "XXY", "XYY", "XY+T21", "XY+del5p"]], ["sim", "sim_gc_ext"],
                      "F1_simulations", 4.3)
    if "F2_empirical" in which:     # downsampled empirical
        fig_post_comp(d, [["XX", "X0", "XXX", "XX+T18", "XX+T21", "XX+del5p"],
                          ["XY", "XXY", "XYY", "XY+T13", "XY+T21", "XY+del5p"]],
                      ["adna_empirical", "modern_empirical", lib.KNOWN], "F2_empirical", 8.6)
    if "F3_logBF_vs_N" in which:
        cells = pd.read_csv(os.path.join(T, "t2_logbf_by_N.tsv"), **kw)
        fits = pd.read_csv(os.path.join(T, "t2_evidence_rate.tsv"), **kw)
        fig_logbf(cells, fits, d)
    mg = None
    if "F4_methods" in which or "FS2_methods_composition_aneuploid" in which:
        mg = pd.read_csv(os.path.join(T, "t3_methods_by_group_N.tsv"), **kw)
    if "F4_methods" in which:
        fig_methods(mg)
    if "F5_empirical_known" in which:
        fig_known_libraries(d)
    if "FS1_KL_sex_decomposition" in which:
        kl = pd.read_csv(os.path.join(T, "t2b_kl_sex_by_dataset_N.tsv"), **kw)
        fig_kl(kl)
    if "FS2_methods_composition_aneuploid" in which:
        fig_methods_comp(mg)
    if "FS3_emp_known_euploid_hard_vs_soft" in which:
        x = pd.read_csv(os.path.join(T, "methods_draws.tsv"), **kw)
        for c in ("euploid_truth", "aneuploid_call", "soft_truth"):
            x[c] = x[c].astype(str).isin(["True", "1"])
        fig_known_euploid_fpr(x)


def main():
    lib.parse(__doc__, need=())
    if lib.P.tables is None or lib.P.figures is None:
        raise SystemExit("figures.py: give --out, or --tables and --figures")
    render(lib.P.tables, lib.P.figures, lib.P.aligner_tag)
    print("figures done")


if __name__ == "__main__":
    main()
