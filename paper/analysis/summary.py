#!/usr/bin/env python3
"""Render the results summary (<out>/results_summary.md) from the tables written by analysis.py and
headline.py.  Every number in the summary is computed here from <tables> (and, for the input counts and
library metadata, from the input roots); nothing is typed in.  Called at the end of headline.py; can also
be run alone with the same options (python3 summary.py --help)."""
import os
import numpy as np
import pandas as pd
import lib

EN = "–"


# ---------------------------------------------------------------- formatting
def nlab(N):
    N = float(N)
    if N < 1000:
        return "%d" % N
    m, e = ("%.1e" % N).split("e")
    m = m.rstrip("0").rstrip(".")
    return "%se%d" % (m, int(e))


def sci(x, nd=2):
    if not np.isfinite(x):
        return "n/a"
    m, e = ("%.*e" % (nd - 1, x)).split("e")
    return "%se%d" % (m, int(e))


def depth(x):
    """A depth: 2 significant digits; plain below 1e3 (e.g. 490), scientific above (e.g. 7.4e3)."""
    if not np.isfinite(x):
        return "n/a"
    if x < 1000:
        return "%d" % float("%.2g" % x)
    return sci(x, 2)


def g2(x):
    """2 significant digits, no exponent for 1e-2 <= |x| < 1e4."""
    if not np.isfinite(x):
        return "n/a"
    if x == 0:
        return "0"
    if 1e-2 <= abs(x) < 1e4:
        s = ("%#.2g" % x).rstrip(".")
        return s.replace("-", "−") if "e" not in s else "%d" % float(s)
    return sci(x, 2).replace("-", "−", 1) if x < 0 else sci(x, 2)


def g3(x):
    if not np.isfinite(x):
        return "n/a"
    if 1e-2 <= abs(x) < 1e4:
        s = ("%#.3g" % x).rstrip(".")
        return s.replace("-", "−") if "e" not in s else "%d" % float(s)
    return sci(x, 3)


def pct(x, nd=None):
    if x is None or not np.isfinite(x):
        return "n/a"
    v = 100 * x
    if v == 0:
        return "0"
    if v == 100:
        return "100 %"
    auto = nd is None
    if auto:
        nd = 0 if 10 <= v < 95 else 1
    out = ("%." + str(nd) + "f") % v
    if auto and nd == 1 and 10 <= float(out) < 95:   # e.g. 9.97 -> "10", not "10.0"
        out = "%.0f" % v
    if float(out) == 100:
        return "100 %"
    if float(out) == 0:
        return "<%s %%" % ("1" if nd == 0 else "0." + "0" * (nd - 1) + "1")
    return out + " %"


def rng(vals, f=g2):
    v = [x for x in np.asarray(vals, float) if np.isfinite(x)]
    if not v:
        return "n/a"
    a, b = f(min(v)), f(max(v))
    if a == b:
        return a
    return "%s to %s" % (a, b) if min(v) < 0 else "%s%s%s" % (a, EN, b)


def rng_pct(vals, nd=None):
    v = [x for x in np.asarray(vals, float) if np.isfinite(x)]
    if not v:
        return "n/a"
    a, b = pct(min(v), nd), pct(max(v), nd)
    if a == b:
        return a
    return "%s%s%s" % (a.replace(" %", ""), EN, b)


def nrange(Ns):
    Ns = sorted(set(float(n) for n in Ns))
    if not Ns:
        return "none"
    return nlab(Ns[0]) if len(Ns) == 1 else "%s%s%s" % (nlab(Ns[0]), EN, nlab(Ns[-1]))


def by_n_str(s, f=lambda v: pct(v, 1), zero="0"):
    """Compact 'value at N' list of the nonzero entries of a Series indexed by N; consecutive depths with the
    same formatted value are merged."""
    s = s.dropna().sort_index()
    if not len(s):
        return "not run"
    nz = [(n, f(v)) for n, v in s.items() if v > 0]
    if not nz:
        return "%s at every N run (%s)" % (zero, nrange(s.index))
    parts, cur = [], [nz[0]]
    allN = list(s.index)
    for n, v in nz[1:]:
        prev = cur[-1][0]
        if v == cur[-1][1] and allN.index(n) == allN.index(prev) + 1:
            cur.append((n, v))
        else:
            parts.append(cur)
            cur = [(n, v)]
    parts.append(cur)
    out = []
    for p in parts:
        out.append("%s at %s" % (p[0][1], nlab(p[0][0]) if len(p) == 1 else nrange([q[0] for q in p])))
    zN = [n for n, v in s.items() if v == 0]
    return "; ".join(out) + ("; 0 elsewhere (N run %s)" % nrange(s.index) if zN else "")


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# ---------------------------------------------------------------- data
class Tabs:
    def __init__(self):
        T = lib.P.tables
        kw = lib.KW

        def rd(name):
            return pd.read_csv(os.path.join(T, name), **kw)
        self.d = lib.read_draws("new")
        self.dl = lib.read_draws("legacy")
        self.t1 = rd("t1_by_dataset_truth_N.tsv")
        self.t1l = rd("t1_by_dataset_truth_N_legacy.tsv")
        self.t1b = rd("t1b_emp_known_by_library_N.tsv")
        self.t1d = rd("t1d_emp_known_library_summary.tsv")
        self.fits = rd("t2_evidence_rate.tsv")
        self.cells = rd("t2_logbf_by_N.tsv")
        self.kl = rd("t2b_kl_sex_by_dataset_N.tsv")
        self.t2c = rd("t2c_sex_vs_aneuploidy_depth.tsv")
        self.flips = rd("t2e_emp_known_policy_flips.tsv")
        self.mg = rd("t3_methods_by_group_N.tsv")
        self.mx = rd("methods_draws.tsv")
        for c in ("euploid_truth", "aneuploid_call", "soft_truth", "correct", "confident", "supported", "error"):
            self.mx[c] = self.mx[c].astype(str).isin(["True", "1"])
        self.mx["call"] = self.mx["call"].fillna("NA")
        self.hb = rd("headline_by_section_band.tsv")
        self.h10 = rd("headline_N10_by_truth.tsv")
        self.hp = rd("headline_pooled_by_N.tsv")
        self.hw = rd("headline_wrong_aneuploid_calls.tsv")
        self.libs = lib.libraries()
        self.raw_lowN = pd.read_csv(os.path.join(lib.P.lowN, "draws_new.tsv"), **kw)
        self.fn = self.fits[(self.fits["policy"] == "new") & self.fits["library"].isna()].copy()
        self.fl = self.fits[(self.fits["policy"] == "legacy") & self.fits["library"].isna()].copy()
        self.fk = self.fits[(self.fits["policy"] == "new") & self.fits["library"].notna()].copy()
        for f in (self.fn, self.fl, self.fk):
            f["event"] = f["truth"].map(lib.event_key)

    def m(self, group, method, N, col):
        s = self.mg[(self.mg["group"] == group) & (self.mg["method"] == method) & (self.mg["N"] == N)]
        return s[col].iloc[0] if len(s) else np.nan

    def mser(self, group, method, col):
        s = self.mg[(self.mg["group"] == group) & (self.mg["method"] == method)]
        return s.set_index("N")[col]

    def band(self, section, tc="aneuploid"):
        return self.hb[(self.hb["section"] == section) & (self.hb["truth_class"] == tc)].set_index("band")


AUTO = ("T13", "T18", "T21", "del5p")
BANDS = ["10-300", "1e3-3e3", "1e4-3e4", "1e5-1e6"]


def comp_table(t, section):
    b = t.band(section)
    rows = []
    for k in BANDS:
        if k not in b.index:
            continue
        r = b.loc[k]
        rows.append([k.replace("-", EN), "%d" % r["n"], pct(r["euploid_of_sex"], 1), pct(r["wrong_sex"], 1),
                     pct(r["other_aneuploidy"], 1), pct(r["no_call"], 1), pct(r["correct"], 1)])
    return md_table(["N band", "Draws (aneuploid truths)", "Euploid of true sex", "Wrong sex", "Other aneuploidy",
                     "No call", "Correct"], rows)


def acc_row(t, group, Ns, col="acc_all", method="marthe"):
    return [pct(t.m(group, method, N, col)) for N in Ns]


# ---------------------------------------------------------------- render
def render():
    t = Tabs()
    G = lib.GROUP_LABEL
    d = t.d
    L = []
    w = L.append

    # ------------------------------------------------ header
    nf_low = int(((d["status"] == "no_fragments") & (d["group"] != "emp_known")).sum())
    nf_known = int(((d["status"] == "no_fragments") & (d["group"] == "emp_known")).sum())
    nf_all = nf_low + nf_known
    n_insuff = int((t.raw_lowN["status"] == "insufficient_pool").sum())
    low = d[d["group"] != "emp_known"]
    kn = d[d["group"] == "emp_known"]
    reps_low = int(low["rep"].max() + 1)
    reps_kn = int(kn["rep"].max() + 1)
    n_libs = kn["library"].nunique()
    w("# Results summary: regression to the prior under downsampling")
    w("")
    w("Generated by `summary.py` from the tables in `%s` (aligner tag: **%s**). Every number below is "
      "computed from those tables; edit `summary.py`, not this file." % (lib.P.tables, lib.P.aligner_tag))
    w("")
    w("All numbers use marthe's new default prior policy `%s` (re-scored draws) unless marked \"legacy\" "
      "(policy `%s`, the old default). Depth N is the number of reads drawn from the library; marthe uses the "
      "subset of fragments that pass its filters (`n_used`)." % (lib.POLICY["new"], lib.POLICY["legacy"]))
    w("")
    w("`T/` stands for the tables directory, `F/` for the figures directory. Most tables have a `.tsv` version "
      "(full columns) and a `.md` version (selected columns).")
    w("")
    w("Sections (groups) of the data:")
    w("- **%s**: datasets sim and sim_gc_ext (simulated reads)." % G["sim"])
    w("- **%s**: datasets adna_empirical and modern_empirical, i.e., empirical samples whose karyotype was "
      "changed in silico (karyotype transforms by read thinning)." % G["emp_insilico"])
    w("- **%s**: dataset known_karyotype, i.e., %d empirical libraries with a published karyotype, no "
      "transform." % (G["emp_known"], n_libs))
    w("")
    w("## Inputs")
    w("")
    ds_low = ", ".join(x for x in lib.DATASET_ORDER if x in set(low["dataset"]))
    L += md_table(["Input", "What it holds", "Draws"], [
        ["`%s/draws_new.tsv`" % lib.P.lowN, "%s; N = %s; %d reps" % (ds_low, nrange(low["N"]), reps_low),
         "%s usable draws (%d with an insufficient pool removed; %d with no passing fragment, kept with "
         "posterior = prior)" % (format(len(low), ","), n_insuff, nf_low)],
        ["`%s/draws_new.tsv`" % lib.P.realds, "%d empirical libraries with a known karyotype; N = %s, capped at "
         "the pool size; %d reps" % (n_libs, nrange(kn["N"]), reps_kn),
         "%s draws (%d with no passing fragment)" % (format(len(kn), ","), nf_known)]])
    w("")
    w("Competitors come from:")
    w("- `%s/bench.tsv` (N >= 1e3)" % lib.P.full)
    w("- `%s/bench/bench.tsv` (Rx and Ry at N < 1e3)" % lib.P.lowN)
    w("- `%s/competitors.tsv`" % lib.P.realds)
    w("")
    w("The harmonized per-draw tables are `T/draws_all_{new,legacy}.tsv` and `T/methods_draws.tsv`.")
    w("")
    w("Scripts (run in this order; see `paper/analysis/README.md` for the options):")
    w("1. `analysis.py` writes the tables.")
    w("2. `headline.py` writes `T/headline_*` and this summary (via `summary.py`).")
    w("3. `figures.py` writes the figures.")
    w("")
    w("Definitions:")
    w("- **Truth sex** is the phenotypic sex (Y present). X0 counts as female and XXY as male.")
    w("- **Euploid of true sex** means XX for female truths and XY for male truths. It is the prior mode given sex.")
    w("- **Call composition** puts each draw into one class, checked in this order:")
    w("  1. correct;")
    w("  2. wrong sex (the call's phenotypic sex differs from the truth's);")
    w("  3. euploid of true sex;")
    w("  4. other aneuploidy (same sex);")
    w("  5. no call.")
    w("- **Wrong aneuploidy** is any aneuploid call that differs from the truth, of either sex.")
    w("- **Confident** means the posterior of the called label is at least 0.9.")
    w("- **KL and TV** are measured between posterior and prior over the 193 karyotypes. KL is in nats.")
    w("- **log BF** is log p(D | truth label) − log p(D | euploid of true sex).")
    w("- **Log prior odds** is log[prior(euploid of true sex) / prior(truth)].")
    w("- **Hard / soft truth**: a soft truth is a karyotype assumed rather than established "
      "(%s; `soft_truth` in `libraries.tsv`)." % ", ".join(t.libs.loc[t.libs["soft_truth"] == 1, "source"]))
    w("")
    w("---")
    w("")

    # ------------------------------------------------ 1. simulations
    w("## 1. %s (datasets sim, sim_gc_ext; Fig. 1)" % G["sim"])
    w("")
    w("Source tables: `T/t1_by_dataset_truth_N`, `T/t1c_by_group_class_N`, `T/headline_by_section_band.tsv`.")
    w("")
    h = t.h10.copy()
    exc = h[(h["ratio"] < 0.95) | (h["ratio"] > 1.10)]
    rest = h[~h.index.isin(exc.index)]
    w("- **At the lowest depths the posterior equals the prior.** At N = 10 the mean posterior of the truth "
      "divided by its prior (pooled over all five datasets, `T/headline_N10_by_truth.tsv`) is %s for %d of "
      "the %d truths. The exceptions are %s. These ratios are means over few draws (%s per truth), so they "
      "carry sampling noise; the median TV distance between posterior and prior at N = 10 is %s per truth."
      % (rng(rest["ratio"], lambda x: "%.2f" % x), len(rest), len(h),
         ", ".join("%s %.3g (n = %d)" % (r.truth, r.ratio, r.n) for r in exc.sort_values("ratio").itertuples())
         if len(exc) else "none", rng(h["n"], lambda x: "%d" % x), rng(h["median_tv"])))
    w("")
    kls = t.kl[t.kl["dataset"].isin(["sim", "sim_gc_ext"])]
    rows = []
    for lab, sel in (("10", kls["N"] == 10), ("100", kls["N"] == 100), ("1e3", kls["N"] == 1000),
                     ("≥ 1e5", kls["N"] >= 1e5)):
        rows.append([lab, rng(kls.loc[sel, "median_tv"]), rng(kls.loc[sel, "median_kl"])])
    w("  Ranges over sim and sim_gc_ext (`T/t2b_kl_sex_by_dataset_N`):")
    w("")
    L += ["  " + x for x in md_table(["N", "median TV(post, prior)", "median KL (nats)"], rows)]
    w("")
    w("  At N ≥ 1e5, KL approaches −log prior(truth), its value when the posterior is certain of the truth.")
    w("")
    sb = t.band("sim")
    w("- **Aneuploid truths at low N regress to the prior; %s.** Pooled sim and sim_gc_ext draws "
      "(`T/headline_by_section_band.tsv`):" % (
          "no draw is called as a wrong aneuploidy" if sb["n_wrong_aneuploid_call"].sum() == 0 else
          "%d draws are called as a wrong aneuploidy" % sb["n_wrong_aneuploid_call"].sum()))
    w("")
    L += ["  " + x for x in comp_table(t, "sim")]
    w("")
    w("  - \"Wrong sex\" at low N is also regression to the prior. With no evidence the sex is a 50:50 coin flip "
      "(prior P(female) = 0.5).")
    sims = d[d["group"] == "sim"]
    x0 = sims[(sims["truth"] == "X0") & (sims["cat"] == "wrong sex")]
    xxy = sims[(sims["truth"] == "XXY") & (sims["cat"] == "wrong sex")]
    alls = (x0["call"] == "XY").all() and (xxy["call"] == "XX").all()
    w("  - For X0 and XXY the wrong-sex call is %s the euploid with the same X dosage: %d of %d wrong-sex "
      "calls of X0 are XY, %d of %d wrong-sex calls of XXY are XX. That karyotype stays the prior mode until "
      "enough Y-chromosome evidence has accumulated (Fig. 1 composition rows)."
      % ("always" if alls else "mostly", (x0["call"] == "XY").sum(), len(x0), (xxy["call"] == "XX").sum(), len(xxy)))
    w("")
    se = t.band("sim", "euploid")
    acc_e = t.mser("sim", "marthe", "acc_euploid")
    full_from = next((n for n in acc_e.index if (acc_e.loc[n:] == 1).all()), np.nan)
    w("- **Euploid truths %s** in the simulations: %d of %d draws at any N (`T/headline_by_section_band.tsv`). "
      "Euploid accuracy is %s at N = 10, %s at N = 100 and 100 %% from N = %s (`T/t3_methods_by_group_N`, "
      "marthe). The remaining errors are sex coin flips." % (
          "never receive an aneuploid call" if se["n_wrong_aneuploid_call"].sum() == 0 else
          "rarely receive an aneuploid call", se["n_wrong_aneuploid_call"].sum(), se["n"].sum(),
          pct(acc_e.get(10)), pct(acc_e.get(100)), nlab(full_from)))
    w("")
    Ns = [10, 1e3, 3e3, 1e4, 3e4, 1e5, 1e6]
    w("- **Accuracy over all truths** (sim and sim_gc_ext, `T/t3_methods_by_group_N`, marthe):")
    w("")
    L += ["  " + x for x in md_table(["N"] + [nlab(n) for n in Ns], [["Accuracy"] + acc_row(t, "sim", Ns)])]
    w("")
    a = t.fn[t.fn["dataset"] == "sim"].set_index("truth")
    b = t.fn[t.fn["dataset"] == "sim_gc_ext"].set_index("truth")
    common = [x for x in a.index if x in b.index]
    ratio = pd.Series({x: max(a.loc[x, "N50_acc"], b.loc[x, "N50_acc"]) / min(a.loc[x, "N50_acc"], b.loc[x, "N50_acc"])
                       for x in common})
    tmax = ratio.idxmax()
    t1 = t.t1
    hi = t1[t1["dataset"].isin(["sim", "sim_gc_ext"]) & (t1["N"] >= 3e4)]
    pv = hi.pivot_table(index=["truth", "N"], columns="dataset", values="acc")
    deficit = (pv["sim"] - pv["sim_gc_ext"]).groupby("truth").max()
    exc_txt = []
    for tr in deficit[deficit > 0.1].index:
        g = hi[(hi["truth"] == tr) & (hi["dataset"] == "sim_gc_ext")].set_index("N")
        dd = pv.loc[tr]
        dd = dd[(dd["sim"] - dd["sim_gc_ext"]) > 0.1]
        wrong = (1 - g["acc"]).sum()
        share = g["frac_euploid_of_sex"].sum() / wrong if wrong > 0 else np.nan
        exc_txt.append("%s (accuracy sim_gc_ext vs sim: %s; %s of the wrong sim_gc_ext calls at N ≥ 3e4 are the "
                       "euploid of the true sex)" % (tr, ", ".join("%s vs %s at %s" % (
                           pct(r_["sim_gc_ext"]), pct(r_["sim"]), nlab(n_)) for n_, r_ in dd.iterrows()), pct(share)))
    w("- **GC-bias misspecification (sim_gc_ext) changes little.** N50 differs between sim and sim_gc_ext by at "
      "most %.1f× (%s: %s for sim, %s for sim_gc_ext).%s" % (
          ratio.max(), tmax, depth(a.loc[tmax, "N50_acc"]), depth(b.loc[tmax, "N50_acc"]),
          (" The exception%s: %s (`T/t1`)." % (" is" if len(exc_txt) == 1 else "s are", "; ".join(exc_txt)))
          if exc_txt else ""))
    w("")

    # ------------------------------------------------ 2. empirical
    w("## 2. Downsampled empirical samples (Figs. 2, 5)")
    w("")
    w("### 2a. %s (adna_empirical, modern_empirical)" % G["emp_insilico"])
    w("")
    w("These are empirical aDNA or modern libraries with karyotype transforms applied in silico (`T/t1`, "
      "`T/headline_by_section_band.tsv`).")
    w("")
    w("- **Aneuploid truths, by N band:**")
    w("")
    L += ["  " + x for x in comp_table(t, "emp_insilico")]
    w("")
    hw = t.hw.copy()
    hw["group"] = hw["dataset"].map(lib.GROUP_OF)
    hw["euploid_truth"] = hw["truth"].isin(["XX", "XY"])
    hw["confident"] = hw["confident"].astype(str).isin(["True", "1"])

    def wlist(x):
        return "; ".join("%s call for an %s truth (%s, N = %s, posterior %.2f%s)" % (
            r.call, r.truth, r.library, nlab(r.N), r.posterior_of_call, ", confident" if r.confident else "")
            for r in x.itertuples())
    wi = hw[(hw["group"] == "emp_insilico") & ~hw["euploid_truth"]]
    w("  Wrong aneuploid calls on aneuploid truths: %d in %s draws%s" % (
        len(wi), format(int(t.band("emp_insilico")["n"].sum()), ","), (": " + wlist(wi) + ".") if len(wi) else "."))
    w("")
    we = hw[(hw["group"] == "emp_insilico") & hw["euploid_truth"]]
    w("- **Euploid truths:** %d aneuploid call%s in %d draws%s" % (
        len(we), "" if len(we) == 1 else "s", t.band("emp_insilico", "euploid")["n"].sum(),
        (": " + wlist(we) + "." + ("" if we["confident"].any() else " None is confident.")) if len(we) else "."))
    w("")
    Ns2 = [10, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]
    w("- **Accuracy over all truths** (marthe):")
    w("")
    L += ["  " + x for x in md_table(["N"] + [nlab(n) for n in Ns2], [["Accuracy"] + acc_row(t, "emp_insilico", Ns2)])]
    w("")

    # 2b known karyotype
    w("### 2b. %s (`T/t1b_emp_known_by_library_N`, `T/t1d_emp_known_library_summary.tsv`)" % G["emp_known"])
    w("")
    s1 = t.t1d.copy()
    s1["soft_truth"] = s1["soft_truth"].astype(str).isin(["True", "1"])
    s1["event"] = s1["truth"].map(lib.event_key)
    EV = ["T21", "T18", "T13", "del5p", "X0", "XXX", "XXY", "XYY", "euploid"]
    s1["_e"] = s1["event"].map({k: i for i, k in enumerate(EV)})
    s1 = s1.sort_values(["_e", "soft_truth", "truth", "library"]).drop(columns="_e")
    items = []
    for ev, g in s1.groupby("event", sort=False):
        if ev == "euploid":
            for soft, gg in g.groupby("soft_truth"):
                items.append("%d %s-truth euploid%s (%s)" % (len(gg), "soft" if soft else "hard",
                                                          "" if len(gg) == 1 else "s",
                                                          ", ".join("%s %s" % (r.library, r.truth) for r in gg.itertuples())))
        else:
            items.append("%d %s (%s)" % (len(g), ev, ", ".join("%s %s" % (r.library, r.truth) for r in g.itertuples())))
    w("The %d libraries are:" % len(s1))
    for i_, it in enumerate(items):
        w("- %s%s" % (it, "." if i_ == len(items) - 1 else ";"))
    w("")
    rows = []
    for ev, g in s1.groupby("event", sort=False):
        rows.append(["%s libraries (%d)" % (ev, len(g)), rng(g["prior"], g3), rng(g["post10"], g3)])
    w("- **Posterior at N = 10 equals the prior** for every library (mean posterior of the truth):")
    w("")
    L += ["  " + x for x in md_table(["Libraries", "Prior", "Mean posterior at N = 10"], rows)]
    w("")
    an = s1[s1["event"] != "euploid"]
    t21 = s1[s1["event"] == "T21"]
    t18 = s1[s1["event"] == "T18"]
    w("- **The posterior of the truth leaves the prior between N ≈ 300 and 3e3.** At N = 1e4 the mean posterior "
      "is %s for the T21 libraries and %s for T18. At N = 3e4 it is %s over the aneuploid libraries."
      % (rng(t21["post1e4"]), rng(t18["post1e4"], g3), rng(an["post3e4"], g3)))
    w("")
    rows = [[r.library, r.truth, depth(r.N50), depth(r.Nstar)] for r in an.sort_values("N50").itertuples()]
    L += ["  " + x for x in md_table(["Library", "Truth", "Accuracy reaches 50 % at N50", "N*"], rows)]
    w("")
    nt = s1[s1["acc_top"] < 1]
    w("  At the largest depth run, accuracy is 100 %% for every library%s." % (
        "" if not len(nt) else " except " + ", ".join("%s (%s at %s)" % (r.library, pct(r.acc_top), nlab(r.N_top))
                                                     for r in nt.itertuples())))
    w("")
    kb = t.band("emp_known")
    w("- **Call composition, aneuploid truths** (`T/headline_by_section_band.tsv`, section emp_known):")
    w("")
    L += ["  " + x for x in comp_table(t, "emp_known")]
    w("")
    w("  %s" % ("No aneuploid library was ever called as another aneuploidy, at any depth." if
                kb["n_wrong_aneuploid_call"].sum() == 0 else "%d aneuploid-library draws were called as another "
                "aneuploidy." % kb["n_wrong_aneuploid_call"].sum()))
    w("")
    eh = t.band("emp_known", "euploid, hard truth")
    es = t.band("emp_known", "euploid, soft truth")
    wk = hw[(hw["group"] == "emp_known") & hw["euploid_truth"]]
    hard_libs = t.libs.loc[(t.libs["soft_truth"] == 0) & t.libs["truth"].isin(["XX", "XY"]), "source"].tolist()
    soft_libs = t.libs.loc[t.libs["soft_truth"] == 1]
    wks = wk[wk["soft_truth"].astype(str).isin(["True", "1"])]
    w("- **Euploid truths, hard vs soft** (`T/headline_by_section_band.tsv`, `T/t3b_emp_known_euploid_fpr_soft_vs_hard.tsv`, "
      "Fig. S3):")
    w("  - Hard truths (%s): %d aneuploid calls in %d draws." % (", ".join(hard_libs), eh["n_wrong_aneuploid_call"].sum(),
                                                                eh["n"].sum()))
    soft_desc, soft_short = [], []
    for r in soft_libs.itertuples():
        x = wks[wks["library"] == r.source]
        nlib = int(((d["library"] == r.source) & (d["dataset"] == lib.KNOWN)).sum())
        soft_desc.append("%s: %d of %d draws called aneuploid%s; full-depth posterior of %s = %.3g" % (
            r.source, len(x), nlib,
            (" (%s at N = %s, posterior %s, %s)" % ("/".join(sorted(x["call"].unique())), nrange(x["N"]),
                                                    rng(x["posterior_of_call"]),
                                                    "none confident" if not x["confident"].any() else
                                                    "%d confident" % x["confident"].sum())) if len(x) else "",
            r.full_depth_label, r.full_depth_posterior))
        soft_short.append("%s %d of %d draws%s" % (
            r.source, len(x), nlib, (", %s at N = %s, posterior %s, %s" % (
                "/".join(sorted(x["call"].unique())), nrange(x["N"]), rng(x["posterior_of_call"]),
                "none confident" if not x["confident"].any() else
                                                             "%d confident" % x["confident"].sum())) if len(x) else ""))
    w("  - Soft truths (%d aneuploid calls in %d draws): %s." % (
        es["n_wrong_aneuploid_call"].sum(), es["n"].sum(), "; ".join(
            "%s (full-depth posterior of %s %.3g)" % (ss_, r.full_depth_label, r.full_depth_posterior)
            for ss_, r in zip(soft_short, soft_libs.itertuples()))))
    w("  - Every nonzero marthe value in the pooled euploid false-positive rate of this section comes from the "
      "soft truths." if eh["n_wrong_aneuploid_call"].sum() == 0 and len(wks) else
      "  - Hard-truth false aneuploid calls are listed in `T/headline_wrong_aneuploid_calls.tsv`.")
    w("")
    Ns3 = [10, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]
    w("- **Accuracy over all known-karyotype draws** (marthe). The pools cap N, so fewer libraries contribute at "
      "the largest depths and the composition of the pooled accuracy changes there:")
    w("")
    nl_ = kn.groupby(["N", "euploid_truth"])["library"].nunique().unstack(fill_value=0)
    L += ["  " + x for x in md_table(["N"] + [nlab(n) for n in Ns3], [
        ["Accuracy"] + acc_row(t, "emp_known", Ns3),
        ["Libraries (aneuploid + euploid)"] + ["%d (%d + %d)" % (t.m("emp_known", "marthe", n, "n_libraries"),
                                                                nl_.loc[n, False], nl_.loc[n, True]) for n in Ns3],
        ["Draws"] + ["%d" % t.m("emp_known", "marthe", n, "n") for n in Ns3]])]
    w("")

    # 2c confident prior mode
    w("### 2c. Confident calls of the prior mode at intermediate depth (important for the text)")
    w("")
    w("**What happens.** Between N = 300 and 1e4 many aneuploid samples are called as the euploid of their sex "
      "with label posterior ≥ 0.9.")
    w("")
    rows, cw = [], []
    for g in lib.GROUP_ORDER:
        r = t.band(g).loc["1e3-3e3"]
        cw.append(r["confident_wrong"])
        rows.append([G[g], "%d of %d (%s)" % (r["n_confident_wrong"], r["n"], pct(r["confident_wrong"])),
                     "%d" % r["n_confident_wrong_aneuploid"]])
    L += md_table(["Section", "Aneuploid-truth draws at N = 1e3–3e3 that are confident and wrong",
                   "Aneuploid calls among them"], rows)
    w("")
    tri = s1[s1["event"].isin(AUTO)]
    sx = s1[s1["event"].isin(["X0", "XXX", "XXY", "XYY"])]
    ncwa = int(t.hb.loc[t.hb["truth_class"].isin(["aneuploid", "euploid"]), "n_confident_wrong_aneuploid"].sum())
    w("Per known-karyotype library, the confident-wrong fraction over N = 300–1e4 is %s for the autosomal-trisomy "
      "libraries and %s for %s (`T/t1d`). %s" % (
          rng_pct(tri["conf_wrong_300_1e4"]), rng_pct(sx["conf_wrong_300_1e4"]), ", ".join(sx["library"]),
          "Every confident wrong call across all datasets and depths is a euploid or wrong-sex call, never an "
          "aneuploidy (n_confident_wrong_aneuploid = 0 in `T/headline_by_section_band.tsv`)." if ncwa == 0 else
          "%d confident wrong calls are aneuploid." % ncwa))
    w("")
    pxx = t.h10.set_index("truth")["prior"]
    w("**Why.** The prior of the euploid given sex is P(XX | female) = %.4g/0.5 = %.2f and P(XY | male) = "
      "%.4g/0.5 = %.2f. So once the sex is resolved (N ≈ 300–1e3, §3d), \"XX\" or \"XY\" reaches 0.9 without "
      "any evidence against aneuploidy." % (pxx["XX"], pxx["XX"] / 0.5, pxx["XY"], pxx["XY"] / 0.5))
    w("")
    w("**Implication for the text.** At these depths a high posterior for a euploid call reflects the prior, not "
      "evidence of euploidy. The evidence (log BF) and the crossover depth N* (§3) tell the reader whether the "
      "sample is deep enough to detect a given aneuploidy. marthe's `expected_log10_bf` / `callable` output "
      "columns serve this purpose.")
    w("")
    w("### 2d. Pooled view of the regression (all five datasets; `T/headline_pooled_by_N.tsv`)")
    w("")
    hp = t.hp.set_index("N")
    Np = [n for n in [10, 30, 100, 300, 1e3, 1e4, 1e5, 1e6] if n in hp.index]
    L += md_table(["N"] + [nlab(n) for n in Np], [
        ["median TV"] + [g2(hp.loc[n, "median_tv"]) for n in Np],
        ["median KL (nats)"] + [g2(hp.loc[n, "median_kl"]) for n in Np],
        ["share of mean KL from sex marginal"] + [pct(hp.loc[n, "share_kl_sex"]) for n in Np],
        ["mean posterior of call"] + ["%.2f" % hp.loc[n, "mean_post_call"] for n in Np],
        ["median log BF (nats)"] + [("%.2f" % v if abs(v) < 0.1 else g2(v)) for v in hp.loc[Np, "median_log_bf"]]])
    w("")

    # ------------------------------------------------ 3. quantifying
    w("## 3. Quantifying the regression (Fig. 3, Fig. S1)")
    w("")
    w("Source tables: `T/t2_evidence_rate`, `T/t2_logbf_by_N.tsv`.")
    w("")
    fn = t.fn
    sl = fn["loglog_slope_1e3_3e4"]
    tri_c = fn[fn["event"].isin(("T13", "T18", "T21"))]
    ss = fn["loglog_slope_ge1e5"]
    ex = t.cells[(t.cells["policy"] == "new") & t.cells["library"].isna() & (t.cells["dataset"] == "sim") &
                 (t.cells["truth"] == "XY+T21")].set_index("N")["mean_log_bf"]
    w("### 3a. The log BF grows roughly in proportion to N between 1e3 and 3e4 reads (log-log slope below 1), "
      "then clearly sub-linearly")
    w("")
    w("Mean log BF (truth vs euploid of true sex) is ≈ 0 for N ≤ 100–300 in every dataset and truth. Over the "
      "independent depths 1e3 ≤ N ≤ 3e4 (the intermediate regime, which contains every crossover) the growth is "
      "only approximately linear:")
    w("- The log-log slope of the mean log BF on N has a median of %.2f over all %d (dataset, truth) cells "
      "(range %s), i.e., sub-linear on average." % (sl.median(), sl.notna().sum(), rng(sl)))
    w("- For whole-chromosome trisomies the slope is %s; %d of the %d cells are at or above 0.75."
      % (rng(tri_c["loglog_slope_1e3_3e4"]), (tri_c["loglog_slope_1e3_3e4"] >= 0.75).sum(), len(tri_c)))
    w("- The evidence rate of §3b is a least-squares slope through the origin and therefore ignores the "
      "intercept: a free linear fit over the same depths gives intercepts of %s nats (median %.2f), largest "
      "for X0 and XXY." % (rng(fn["intercept"]), fn["intercept"].median()))
    w("")
    w("At N ≥ 1e5 the log-log slope falls to a median of %.2f (range %s). For example, sim XY+T21 has a mean log "
      "BF of %s at 3e4, %s at 1e5, %s at 3e5 and %s at 1e6. This saturation is expected from marthe's "
      "region-level dispersion σ_c (README, \"Region dispersion\"), which limits the evidence one region can "
      "give. It does not affect the crossover, which always lies in the intermediate regime."
      % (ss.median(), rng(ss, lambda x: "%.2g" % x), g2(ex.get(3e4)), g2(ex.get(1e5)), g2(ex.get(3e5)),
         g2(ex.get(1e6))))
    w("")
    w("### 3b. Per-fragment evidence rate")
    w("")
    w("The rate is the least-squares slope through the origin of the mean log BF over 1e3–3e4 reads, divided by "
      "n_used/N. Pooled cells are dataset × truth (the known-karyotype libraries pooled per truth); per-library "
      "values are the known-karyotype libraries fitted one by one.")
    w("")
    rows = []
    fk = t.fk
    for ev in ["T21", "T18", "T13", "del5p", "X0", "XXX", "XXY", "XYY"]:
        c = fn[fn["event"] == ev]
        if not len(c):
            continue
        k = fk[fk["event"] == ev]
        ideal = c["ideal_rate_per_fragment"]
        rows.append([ev, "%s (%d)" % (rng(c["rate_per_fragment"], sci), len(c)),
                     rng(ideal, sci) if ideal.notna().any() else "not computed",
                     rng_pct(c["efficiency"], 0) if c["efficiency"].notna().any() else "—",
                     ("%s (%d)" % (rng(k["rate_per_fragment"], sci), len(k))) if len(k) else "—",
                     rng_pct(k["efficiency"], 1) if k["efficiency"].notna().any() else "—"])
    L += md_table(["Event", "Rate, pooled cells (nats per fragment; n cells)", "Idealized rate",
                   "Efficiency, pooled cells", "Rate, per library (n)", "Efficiency, per library"], rows)
    w("")
    w("- **Idealized rate:** the KL divergence of the read-to-chromosome multinomial from the euploid one, "
      "computed from ungapped reference lengths assuming perfect mappability and no nuisance parameters.")
    w("- **Efficiency** is the observed rate divided by the idealized rate. Ranges over pooled cells and over "
      "single libraries differ (e.g., the T21 per-library maximum is %s, %s)." % (
          pct(fk.loc[fk["event"] == "T21", "efficiency"].max(), 1),
          fk.loc[fk.loc[fk["event"] == "T21", "efficiency"].idxmax(), "library"] if (fk["event"] == "T21").any() else ""))
    xyy = fn[fn["event"] == "XYY"]
    w("- **XYY** has the slowest rate, so it is the last event to be called (N50 = %s)." % rng(xyy["N50_acc"], depth))
    w("")
    w("### 3c. Crossover depth N*")
    w("")
    w("N* is the depth where the expected (mean) log BF equals the log prior odds:")
    w("")
    lpo = fn.groupby("event")["log_prior_odds"].agg(["min", "max"]).sort_values("min")
    L += md_table(["Event", "Log prior odds (nats)"], [[ev, rng([r["min"], r["max"]], g3)] for ev, r in lpo.iterrows()])
    w("")
    w("N* was interpolated on the observed mean log BF curve (`N_star_mean`). We compared it with the depth at "
      "which accuracy reaches 50 % (N50).")
    w("")
    au = fn[fn["event"].isin(AUTO)]
    r_ = au["ratio_Nstar_mean_to_N50"]
    exs = [("sim", "XY+T21"), ("adna_empirical", "XX+T18"), (lib.KNOWN, "XY+T21"), (lib.KNOWN, "XX+T18"),
           ("sim", "XY+del5p")]
    ext = []
    for ds, tr in exs:
        x = fn[(fn["dataset"] == ds) & (fn["truth"] == tr)]
        if len(x):
            ext.append("%s %s %s vs %s" % (lib.DATASET_SHORT[ds], tr, depth(x["N_star_mean"].iloc[0]),
                                           depth(x["N50_acc"].iloc[0])))
    w("- **Autosomal events** (T13, T18, T21, del5p; %d cells):" % len(au))
    w("  - N*/N50 has a median of %.2f (range %s)." % (r_.median(), rng(r_)))
    w("  - Examples (N* vs N50): %s." % "; ".join(ext))
    w("  - The prior therefore sets where the call flips: the crossover occurs where the evidence pays off the "
      "log prior odds.")
    li = au["ratio_Nstar_linear_to_Nstar_mean"]
    sxc = fn[fn["event"].isin(["X0", "XXY"])]
    li2 = sxc["ratio_Nstar_linear_to_Nstar_mean"]
    w("- **Linear extrapolation** (N*_linear = log prior odds / through-origin rate) overestimates the crossover "
      "for autosomal events by %s× (median %.2f×; ratio N*_linear / N*_mean) and for X0 and XXY by %s× (median "
      "%.1f×). The log BF grows sub-linearly over 1e3–3e4 (§3a) and the through-origin fit is dominated by the "
      "largest depths, so it overstates the depth needed; the nonzero intercepts are ignored."
      % (rng(li, lambda x: "%.2g" % x), li.median(), rng(li2, lambda x: "%.2g" % x), li2.median()))
    x0c = fn[fn["event"] == "X0"]["ratio_Nstar_mean_to_N50"]
    xxyc = fn[fn["event"] == "XXY"]["ratio_Nstar_mean_to_N50"]
    oth = fn[fn["event"].isin(["XXX", "XYY"])]["ratio_Nstar_mean_to_N50"]
    ins = d[(d["group"] == "emp_insilico") & (d["truth"] == "X0") & d["N"].between(1e3, 1e4)]
    w("- **Sex-chromosome aneuploidies:** N*/N50 is %s for X0 and %s for XXY. The euploid of the same phenotypic "
      "sex is not the binding competitor here. The euploid with the same X dosage is: XY for X0 (%d of %d "
      "in-silico X0 draws at 1e3–1e4 are called XY), XX for XXY. A further log BF against that karyotype must "
      "accumulate after N*. XXX and XYY behave like the autosomal events (ratio %s)."
      % (rng(x0c), rng(xxyc), (ins["call"] == "XY").sum(), len(ins), rng(oth)))
    w("")
    w("### 3d. KL → 0 at low N, except for the sex signal (`T/t2b_kl_sex_by_dataset_N`, "
      "`T/t2c_sex_vs_aneuploidy_depth`, Fig. S1)")
    w("")
    w("**Exact decomposition.** KL(post‖prior) = KL of the sex marginal + E_sex[KL within sex]. This is exact "
      "because each karyotype has one sex and the prior P(female) is 0.5.")
    w("")
    k10 = t.kl[t.kl["N"] == 10]
    w("**At N = 10:**")
    w("- Mean KL is %s nats per dataset; median KL is %s." % (rng(k10["mean_kl"]), rng(k10["median_kl"])))
    w("- KL within sex is only %s nats." % rng(k10["mean_kl_within"]))
    w("- The sex marginal carries %s of the total KL (%s pooled)." % (
        rng_pct(k10["mean_kl_sex"] / k10["mean_kl"], 0), pct(hp.loc[10, "share_kl_sex"])))
    w("")
    c2 = t.t2c.set_index("dataset")
    fac = c2["N_aneuploid_acc50"] / c2["N_sex_marg_acc90"]
    w("**Sex is resolved %s× earlier than the aneuploidies** (ratio of the 50 %% aneuploid-accuracy depth to the "
      "90 %% sex depth). The sex column uses truths with a normal XX or XY sex-chromosome complement." %
      rng(fac, lambda x: "%.0f" % x))
    w("")
    L += md_table(["Dataset", "P(true sex) > 0.5 in 90 % of draws", "Aneuploid accuracy 50 %",
                   "Aneuploid accuracy 90 %"],
                  [[lib.DATASET_SHORT[ds], depth(r.N_sex_marg_acc90), depth(r.N_aneuploid_acc50),
                    depth(r.N_aneuploid_acc90)] for ds, r in c2.iterrows()])
    w("")
    ksat = hp.index[hp["mean_kl_sex"] >= 0.99 * np.log(2)]
    w("The pooled mean KL of the sex marginal reaches log 2 = 0.693 (within 1 %%) at N ≥ %s. That is the maximum "
      "it can reach: the sex is certain." % (nlab(ksat.min()) if len(ksat) else "n/a"))
    w("")
    # 3e
    w("### 3e. New default vs legacy prior (`T/t2d_new_vs_legacy_sexchrom`, `T/t2_evidence_rate` policy column, "
      "`T/t2e_emp_known_policy_flips.tsv`)")
    w("")
    pn = t.t1.groupby("truth")["prior_truth"].first()
    pl = t.t1l.groupby("truth")["prior_truth"].first()
    xs = [x for x in ["X0", "XXX", "XXY"] if x in pn.index]
    mult = [pn[x] / pl[x] for x in xs]
    w("The new policy multiplies the prior of the X aneuploidies by %s (%s). This lowers their log prior odds by "
      "about log %s = %.1f nats. The crossover depths move as the regression-to-prior picture predicts:" % (
          rng(mult, lambda x: "%.0f" % x), ", ".join("%s %s → %s" % (x, g2(pl[x]), g2(pn[x])) for x in xs),
          "%.0f" % np.median(mult), np.log(np.median(mult))))
    w("")
    fl = t.fl.set_index(["dataset", "truth"])
    rows, fall, unchanged = [], [], []
    for r in fn[fn["truth"].isin(xs)].itertuples():
        k = (r.dataset, r.truth)
        if k not in fl.index:
            continue
        o = fl.loc[k]
        rows.append([r.truth, lib.DATASET_SHORT[r.dataset], depth(o["N50_acc"]), depth(r.N50_acc)])
        fall.append(o["N_star_mean"] / r.N_star_mean)
        if np.isfinite(r.N50_acc) and np.isfinite(o["N50_acc"]) and o["N50_acc"] / r.N50_acc < 1.2:
            unchanged.append("%s %s (%s)" % (lib.DATASET_SHORT[r.dataset], r.truth, depth(r.N50_acc)))
    L += md_table(["Truth", "Dataset", "N50, legacy", "N50, new"], rows)
    w("")
    w("N*_mean falls by %s×.%s" % (rng(fall, lambda x: "%.2g" % x), (
        " N50 does not change (ratio < 1.2) for %s, because it is limited by the competitor with the same X "
        "dosage (§3c)." % ", ".join(unchanged)) if unchanged else ""))
    w("")
    eu = d[d["euploid_truth"]]
    w("- **Cost of the higher prior:** %d of %s euploid draws were called X0, XXX or XXY under the new policy." % (
        eu["call"].isin(xs).sum(), format(len(eu), ",")))
    fc = t.flips["library"].value_counts()
    w("- **Known-karyotype libraries:** %d draws change call between policies (%s)." % (
        len(t.flips), ", ".join("%s %d" % (k, v) for k, v in fc.items())))
    for lname in fc.index[:1]:
        x = t.flips[t.flips["library"] == lname]
        w("  For %s, %d of %d flips are at N = %s; %s." % (
            lname, x["N"].between(1e3, 3e4).sum(), len(x), "1e3–3e4",
            ", ".join("new %s / legacy %s: %d" % (a_, b_, n_) for (a_, b_), n_ in
                      x.groupby(["call", "call_legacy"]).size().sort_values(ascending=False).items())))
    nl = t.mg[(t.mg["N"] < 300) & t.mg["method"].isin(["marthe", "marthe (legacy prior)"])]
    pv = nl.pivot_table(index=["group", "N"], columns="method", values="acc_all")
    dmax = (pv["marthe"] - pv["marthe (legacy prior)"]).abs().max()
    w("- **Below N = 300** the largest accuracy difference between the two policies over all sections is %s "
      "(`T/t3_methods_by_group_N`)." % pct(dmax, 1))
    w("")

    # ------------------------------------------------ 4. methods
    w("## 4. Method comparison (Fig. 4, Figs. S2, S3; `T/t3_methods_by_group_N`, `T/t3_methods_by_dataset_N.tsv`, "
      "`T/t3b_emp_known_euploid_fpr_soft_vs_hard.tsv`)")
    w("")
    mg = t.mg
    w("Methods:")
    w("- marthe (new default)")
    w("- ChASM with a cohort panel (ChASM)")
    w("- ChASM_ext (external shotgun panel)")
    w("- KaryoRxRy, KaryoRxRy_cal (calibrated)")
    w("- Rx and Ry (sex only)")
    w("")
    w("Depths run per method and section (`T/t3_methods_by_group_N`):")
    w("")
    rows = []
    for m in ["marthe", "ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"]:
        rows.append([m] + [nrange(mg.loc[(mg["group"] == g) & (mg["method"] == m), "N"]).replace("none", "not run")
                           for g in lib.GROUP_ORDER])
    L += md_table(["Method"] + [G[g] for g in lib.GROUP_ORDER], rows)
    w("")
    w("### What the competitors do at low N")
    w("")
    w("They do not regress to a prior. They abstain or fail, and some make spurious aneuploid calls once they "
      "start calling.")
    w("")

    def lown(m):
        out = []
        for g in lib.GROUP_ORDER:
            s = t.mser(g, m, "frac_no_result")
            if not len(s):
                continue
            full = [n for n, v in s.items() if v >= 0.9995]
            out.append("%s: run at N = %s; no result for 100 %% of draws at %s" % (
                G[g], nrange(s.index), ("N = " + nrange(full)) if full else "no depth"))
        return out
    for m, extra in (("ChASM", "ChASM drops shallow samples (`chasm_error=missing`); in the simulations and the "
                      "in-silico sets the cohort run also fails (EnvStats `rosnerTest`)."),
                     ("ChASM_ext", ""),
                     ("KaryoRxRy", "Below its coverage threshold it returns Not_Assigned_low_coverage (it needs "
                      "> 100 chr1 reads).")):
        w("- **%s:**" % m)
        for x in lown(m):
            w("  - %s." % x)
        if extra:
            w("  - %s" % extra)
        s3 = [(G[g], t.m(g, m, 3e3, "frac_no_result")) for g in lib.GROUP_ORDER]
        w("  - Share of draws with no result at N = 3e3: %s." % "; ".join("%s %s" % (g, pct(v)) for g, v in s3
                                                                          if np.isfinite(v)))
    w("  - So on the simulations and the in-silico sets, \"no result\" for these competitors below 1e3 reads "
      "means *not run*; only the known-karyotype libraries show their behavior at 10–300 reads.")
    rx = pd.concat([t.mser(g, "Rx", "frac_no_result") for g in lib.GROUP_ORDER], axis=1)
    ry = pd.concat([t.mser(g, "Ry", "frac_no_result") for g in lib.GROUP_ORDER], axis=1)
    mx = t.mx
    rye = mx[(mx["method"] == "Ry") & mx["euploid_truth"] & mx["N"].between(30, 300)]
    ryc = rye[rye["call"] != "NA"]
    ryw = ryc.groupby(["group", "N"]).apply(lambda z: (z["call"] != z["truth"]).mean())
    rywa = rye.groupby(["group", "N"]).apply(lambda z: ((z["call"] != "NA") & (z["call"] != z["truth"])).mean())
    ryxx = ryc[(ryc["call"] != ryc["truth"])]
    w("- **Rx:** no result for %s of draws at N = 10–30 and %s at N = 100 (range over sections)." % (
        rng_pct(rx.loc[[10, 30]].values.ravel()), rng_pct(rx.loc[100].values)))
    w("- **Ry:** no result for %s of draws at N = 10. When it does call a euploid draw at N = 30–300, the sex is "
      "wrong in %s of the calls (%s of all euploid draws; range over sections and depths; %d of %d wrong calls "
      "are XY called XX)." % (rng_pct(ry.loc[10].values), rng_pct(ryw.values), rng_pct(rywa.values),
                             ((ryxx["truth"] == "XY") & (ryxx["call"] == "XX")).sum(), len(ryxx)))
    w("- **marthe** always returns a call. The only exceptions are the %d draws without a single passing "
      "fragment, all at N = %s." % (nf_all, nrange(d.loc[d["status"] == "no_fragments", "N"])))
    w("")
    w("### False aneuploid calls on euploid truths")
    w("")
    w("Hard and soft truths are reported separately; only the known-karyotype section has soft truths "
      "(%s)." % ", ".join(soft_libs["source"]))
    w("")
    rows = []
    for m in ["marthe", "KaryoRxRy", "KaryoRxRy_cal", "ChASM_ext", "ChASM"]:
        for g in lib.GROUP_ORDER:
            s = t.mser(g, m, "fpr_euploid_hard")
            if not len(s):
                continue
            rows.append([m, G[g] + (", hard truths" if g == "emp_known" else ""), by_n_str(s)])
            if g == "emp_known":
                rows.append([m, G[g] + ", soft truths", by_n_str(t.mser(g, m, "fpr_euploid_soft"))])
    L += md_table(["Method", "Section", "Draws of euploid truths called aneuploid"], rows)
    w("")
    fp = mx[mx["euploid_truth"] & mx["aneuploid_call"]]
    kr = fp[fp["method"] == "KaryoRxRy"]
    ce = fp[(fp["method"] == "ChASM_ext") & (fp["group"] == "emp_known")]
    w("Of all KaryoRxRy false aneuploid calls on euploid truths, %s are XYY (%d of %d). The ChASM_ext false calls "
      "on the known-karyotype libraries are %s." % (
          pct((kr["call"] == "XYY").mean()), (kr["call"] == "XYY").sum(), len(kr),
          "; ".join("%d %s on %s%s" % (n_, c_, s_, " (soft truth)" if s_ in set(soft_libs["source"]) else "")
                    for (s_, c_), n_ in ce.groupby(["source", "call"]).size().sort_values(ascending=False).items())))
    w("")
    krm = mg[(mg["method"] == "KaryoRxRy")]
    same = np.allclose(krm["conf_fpr_euploid"].fillna(0), krm["fpr_euploid"].fillna(0))
    cek = mg[(mg["method"] == "ChASM_ext") & (mg["group"] == "emp_known") & (mg["N"] >= 1e4)]
    w("In confident terms, %s ChASM_ext's confident false-positive rate on known-karyotype euploids at "
      "1e4–1e6 is %s on hard truths and %s on soft truths." % (
          "KaryoRxRy's false calls are all \"definitive assignments\": its confident false-positive rate equals "
          "its false-positive rate." if same else "KaryoRxRy's confident false-positive rate is below its "
          "false-positive rate.", rng_pct(cek["conf_fpr_euploid_hard"]), rng_pct(cek["conf_fpr_euploid_soft"])))
    w("")
    w("### Accuracy")
    w("")
    w("Competitors cannot express every truth tested: KaryoRxRy calls only the euploids, the sex-chromosome "
      "aneuploidies and T21 (no T13, T18 or del5p); ChASM and ChASM_ext add T13 and T18 (no del5p); Rx and Ry "
      "assign only XX/XY. We therefore lead with the accuracy on the truths a method supports "
      "(`acc_supported`: unsupported truths and method failures excluded, report.py convention) and give the "
      "accuracy over all truths (`acc_all`: unsupported truths and no result count as wrong) alongside. The "
      "support gap is the share of draws at N ≥ 1e3 whose truth the method cannot express (pooled over depths, "
      "weighted by the number of draws at each depth):")
    w("")
    _g = mg[mg["N"] >= 1e3].assign(_ns=lambda d: d["n"] * d["frac_supported"])
    _g = _g.groupby(["group", "method"])[["_ns", "n"]].sum()
    gap = (_g["_ns"] / _g["n"]).unstack("group")
    meths = ["marthe", "ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"]
    rows = []
    for m in meths:
        if m not in gap.index:
            continue
        rows.append([m] + [("%s" % pct(1 - gap.loc[m, g], 0)) if np.isfinite(gap.loc[m].get(g, np.nan)) else "not run"
                           for g in lib.GROUP_ORDER])
    L += md_table(["Method"] + ["Support gap, " + G[g] for g in lib.GROUP_ORDER], rows)
    w("")
    w("Each cell below is `acc_supported` (`acc_all`):")
    w("")
    NsA = [3e3, 1e4, 3e4, 1e5, 1e6]
    rows = []
    for g in lib.GROUP_ORDER:
        for m in ["marthe", "ChASM_ext", "KaryoRxRy"]:
            rows.append([G[g], m] + ["%s (%s)" % (pct(t.m(g, m, n, "acc_supported")), pct(t.m(g, m, n, "acc_all")))
                                     for n in NsA])
        rows.append([G[g], "libraries at this N (marthe)" if g == "emp_known" else "", ] +
                    (["%d" % t.m(g, "marthe", n, "n_libraries") for n in NsA] if g == "emp_known" else [""] * len(NsA)))
    rows = [r for r in rows if any(c for c in r[1:])]
    L += md_table(["Section", "Method"] + ["N = " + nlab(n) for n in NsA], rows)
    w("")
    w("For marthe `acc_supported` = `acc_all` (it supports every truth and never fails). On the known-karyotype "
      "libraries the pools cap N, so at N ≥ 3e5 fewer libraries contribute (row \"libraries\"; open markers in "
      "Fig. 4) and accuracy changes partly through composition.")
    w("")
    w("At N = 3e3–1e4, on the aneuploid truths they support, KaryoRxRy and ChASM_ext reach accuracy similar to "
      "or higher than marthe (`acc_aneuploid_supported`; all aneuploid truths, `acc_aneuploid`, in brackets):")
    w("")
    rows = []
    for g, n in (("sim", 3e3), ("emp_insilico", 1e4), ("emp_known", 3e3)):
        rows.append(["%s, %s" % (G[g], nlab(n))] + ["%s (%s)" % (pct(t.m(g, m, n, "acc_aneuploid_supported")),
                                                               pct(t.m(g, m, n, "acc_aneuploid")))
                                                    for m in ["marthe", "ChASM_ext", "KaryoRxRy"]])
    L += md_table(["Section, N", "marthe", "ChASM_ext", "KaryoRxRy"], rows)
    w("")
    w("KaryoRxRy pays for this with the euploid false positives above. marthe's prior holds aneuploid calls back "
      "until the evidence exceeds the log prior odds.")
    w("")
    w("---")
    w("")

    # ------------------------------------------------ captions
    kr_h = pd.concat([t.mser(g, "KaryoRxRy", "fpr_euploid_hard") for g in lib.GROUP_ORDER])
    kr_h = kr_h[kr_h.index >= 3e3]
    w("## Figure captions (draft)")
    w("")
    w("**Figure 1. Regression to the prior in simulated data.**")
    w("- **Layout:** each column is one true karyotype (colored strip; colors are fixed per aberration across all "
      "figures).")
    w("- **Top row:** median posterior probability of the true karyotype label (logit scale; shading, "
      "interquartile range over %d replicate draws) against the number of reads drawn, N." % reps_low)
    w("  - Solid lines and circles: simulated reads without GC bias (sim).")
    w("  - Dashed lines and squares: simulated reads with a GC bias that marthe does not model (sim_gc_ext).")
    w("  - Dotted horizontal line: prior probability of the truth under marthe's default prior.")
    w("- **Bottom rows:** call composition (MAP label) per depth for each dataset.")
    w("  - Correct: blue.")
    w("  - Euploid karyotype of the true sex, i.e., the prior mode: yellow.")
    w("  - Another aneuploidy of the true sex: red.")
    w("  - Wrong phenotypic sex: violet.")
    w("  - No call (no passing fragment): gray.")
    w("- **Reading:** as N decreases, the posterior returns to the prior. Aneuploid samples are called as the "
      "euploid of their sex, or as the euploid with the same X dosage for X0 and XXY, rather than as another "
      "aneuploidy. At the lowest depths the sex itself reverts to its 50:50 prior.")
    w("")
    w("**Figure 2. Regression to the prior in downsampled empirical samples.**")
    w("- **Layout:** as in Fig. 1. Female-phenotype truths are on top; male-phenotype truths are below.")
    w("- **Posterior panels**, line style by data type:")
    w("  - aDNA, in-silico karyotype (dash-dot lines, diamonds): an ancient library with karyotype transforms "
      "applied by read thinning.")
    w("  - Modern, in-silico karyotype (long dashes, downward triangles).")
    w("  - Known karyotype (dotted lines, upward triangles): %d empirical libraries with a published karyotype, "
      "%d replicate draws per depth, pooled per karyotype." % (n_libs, reps_kn))
    w("- **Composition rows:** one per data type. \"Not tested\" marks karyotypes absent from a data type.")
    w("- **Reading:** red segments (another aneuploidy) are rare. All %d wrong aneuploid calls are: %s.%s" % (
        len(hw), wlist(hw), "" if hw["confident"].any() else " None of them is confident."))
    w("")
    w("**Figure 3. Evidence against the euploid karyotype grows with depth and pays off the prior odds at the "
      "crossover depth N\\*.**")
    w("- **Panels:** mean log Bayes factor (natural log; symmetric-log axis) of the true label against the euploid "
      "karyotype of the same sex, as a function of N. Line style and marker identify the dataset.")
    w("- **Threshold lines:**")
    w("  - Colored dotted line: log prior odds log[P(euploid of true sex)/P(truth)] under the default prior.")
    w("  - Gray dotted line: the same under the legacy prior. It is shown where it differs by more than 0.5 nats, "
      "i.e., for the X aneuploidies, whose prior was raised.")
    w("- **Filled markers:** the crossover depth N\\* where the mean log BF reaches the log prior odds.")
    w("- **Shape of the curves:** the log BF is ≈ 0 up to ~300 reads. Between 1e3 and 3e4 reads it grows "
      "approximately in proportion to N on log-log axes, but sub-linearly (median log-log slope %.2f; %s for "
      "trisomies). Above that it grows more slowly still (median slope %.2f), because marthe's chromosome-scale "
      "dispersion term bounds the evidence of a single region." % (
          sl.median(), rng(tri_c["loglog_slope_1e3_3e4"]), ss.median()))
    w("- **Bottom-right panel:** N\\* against the depth at which 50 % of draws are called correctly (N50).")
    w("  - Autosomal events lie close to the identity line (median N\\*/N50 = %.2f)." % r_.median())
    w("  - X0 and XXY lie above it because their binding competitor is the euploid with the same X dosage (XY "
      "and XX, respectively), not the euploid of the same phenotypic sex.")
    w("")
    w("**Figure 4. marthe compared with ChASM, KaryoRxRy, Rx and Ry across depths.**")
    w("- **Rows:** %s (sim and sim_gc_ext); %s; %s." % (G["sim"], G["emp_insilico"], G["emp_known"]))
    w("- **Columns:**")
    w("  1. Accuracy on the truths each method can express (method failures excluded). marthe expresses every "
      "truth; Rx and Ry only XX/XY.")
    w("  2. Accuracy over all truths, with unsupported truths and no result counted as wrong. Support gap at "
      "N ≥ 1e3: %s." % "; ".join("%s %s" % (m, rng_pct(1 - gap.loc[m].dropna(), 0)) for m in
                                  ["ChASM", "ChASM_ext", "KaryoRxRy", "KaryoRxRy_cal", "Rx", "Ry"] if m in gap.index))
    w("  3. Accuracy on the aneuploid truths each method can express (none for Rx and Ry).")
    w("  4. Fraction of euploid samples called aneuploid, hard truths only (the soft-truth libraries %s are shown "
      "in Fig. S3). This is the only panel restricted to hard truths: columns 1–3 and 5 pool all "
      "known-karyotype libraries, including the soft-truth ones." % " and ".join(soft_libs["source"]))
    w("  5. Fraction of draws with no result.")
    w("- **Coverage:** ChASM (cohort panel), ChASM_ext (external panel), KaryoRxRy and KaryoRxRy_cal were run "
      "only at N ≥ 1e3 on the simulations and the in-silico sets. On the known-karyotype libraries, ChASM_ext and "
      "KaryoRxRy were run at all depths, and the cohort-panel ChASM and KaryoRxRy_cal were not run. On the bottom row, open markers mark depths where fewer libraries "
      "contribute because the read pools cap N (%s libraries at %s; counts printed in the fourth panel)." % (
          ", ".join("%d" % t.m("emp_known", "marthe", n, "n_libraries") for n in [3e5, 1e6]), "3e5 and 1e6"))
    w("- **Reading:** below ~1e3 reads the competitors return no result (or were not run), or for Rx and Ry a "
      "sex call only. marthe always returns its posterior, which regresses to the prior, and %s. Once the "
      "competitors start calling (3e3–1e4 reads), KaryoRxRy calls up to %s of hard-truth euploid samples "
      "aneuploid, mostly XYY." % (
          "never calls a hard-truth euploid sample aneuploid below 1e6 reads" if
          pd.concat([t.mser(g, "marthe", "fpr_euploid_hard") for g in lib.GROUP_ORDER]).loc[lambda s: s.index < 1e6].max() == 0
          else "rarely calls a hard-truth euploid sample aneuploid", pct(kr_h.max(), 1)))
    w("")
    w("**Figure 5. Posterior trajectories of individual empirical libraries with a known karyotype.**")
    w("- **Layout:** each panel is one library (title: library, true karyotype; \\* = soft truth).")
    w("- **Lines and points:**")
    w("  - Colored line and points: median and single-draw posterior of the true label.")
    w("  - Colored dotted line: its prior.")
    w("  - Gray line: median posterior of the euploid karyotype of the true sex.")
    w("  - Black dashed line: median posterior probability of the true sex.")
    w("  - Open markers: depths where draws overlap because N exceeds 20 % of the library's read pool.")
    w("- **Reading:** at 10–100 reads every library sits at its prior. The sex is resolved first, at a few hundred "
      "reads. The euploid of the true sex then absorbs the posterior, often above 0.9, until the aneuploidy "
      "signal pays off the prior odds at %s reads for the autosomal trisomies and %s reads for %s." % (
          rng(tri["N50"], depth), rng(sx["N50"], depth), ", ".join(sx["truth"].unique())))
    w("")
    w("**Figure S1. Decomposition of KL(posterior ‖ prior) and sex vs aneuploidy detectability.**")
    w("- **Panels, left to right:**")
    w("  1. Mean KL divergence within the true sex.")
    w("  2. Mean KL divergence of the sex marginal (the upper bound log 2 is marked).")
    w("  3. Fraction of draws with P(true sex) > 0.5, among truths with an XX or XY sex-chromosome complement.")
    w("  4. Accuracy on aneuploid truths (share of aneuploid-truth draws whose call is the true karyotype).")
    w("- At 10 reads the sex marginal carries %s of the (small) divergence from the prior. The sex is resolved "
      "%s× earlier than the aneuploidies." % (rng_pct(k10["mean_kl_sex"] / k10["mean_kl"], 0),
                                               rng(fac, lambda x: "%.0f" % x)))
    w("")
    w("**Figure S2. Call composition on aneuploid truths per method.** Columns: marthe, ChASM (external panel), "
      "KaryoRxRy and Ry. The cohort-panel ChASM, KaryoRxRy_cal and Rx are not shown (they are in Fig. 4). "
      "Colors as in Fig. 1. Empty columns at "
      "N < 1e3 for ChASM_ext and KaryoRxRy on the simulations and the in-silico sets mean the method was not run "
      "there. On the known-karyotype libraries it was run and returned no result.")
    w("")
    w("**Figure S3. Euploid known-karyotype libraries called aneuploid, hard vs soft truths.** Left: the %d "
      "hard-truth euploid libraries pooled (%s). Other panels: each soft-truth library (assumed XY; %s). Lines: "
      "share of draws called aneuploid per method and depth, for marthe (default prior), marthe under the legacy "
      "prior (blue), ChASM (external panel), KaryoRxRy, Rx and Ry. Rx and Ry assign only XX/XY, so they never call "
      "a sample aneuploid." % (
          len(hard_libs), ", ".join(hard_libs), "; ".join("%s full-depth posterior of XY %.3g" % (
              r.source, r.full_depth_posterior) for r in soft_libs.itertuples())))
    w("")
    w("---")
    w("")

    # ------------------------------------------------ caveats
    w("## Caveats")
    w("")
    small = t.libs[t.libs["n_pool_reads"] < 1e6].sort_values("n_pool_reads")
    t1b = t.t1b
    dep_from = {Lb: t1b[(t1b["library"] == Lb) & t1b["dependent"].astype(str).isin(["True", "1"])]["N"].min()
                for Lb in small["source"]}
    depc = t.t1[t.t1["dependent"].astype(str).isin(["True", "1"]) & (t.t1["dataset"] != lib.KNOWN)]
    w("1. **Dependent replicates.** Replicate draws come from one finite read pool per library. Draws with N above "
      "20 % of the pool are flagged (`dependent` column; open markers in Fig. 5); their spread is too small and "
      "their accuracy too optimistic.")
    w("   - Among the known-karyotype libraries the small pools are %s. They are dependent from %s reads on, and "
      "depths above the pool were not run." % (
          ", ".join("%s (%s reads)" % (r.source, g2(r.n_pool_reads)) for r in small.itertuples()),
          rng([v for v in dep_from.values()], nlab)))
    w("   - In the simulations and in-silico sets, %d cells are dependent, at N = %s: %s. Evidence-rate fits "
      "exclude dependent cells." % (len(depc), nrange(depc["N"]), "; ".join(
          "%s (%s)" % (ds, ", ".join(g["truth"])) for ds, g in depc.groupby("dataset", sort=False))))
    se8 = np.sqrt(0.25 / reps_kn)
    w("2. **Few independent individuals.**")
    w("   - The in-silico sets are transforms of one female and one male library per protocol (aDNA, modern), plus "
      "22994.")
    w("   - The simulations are one simulated individual per karyotype.")
    w("   - So replicate variance is technical (sampling) only; between-individual variance is not represented.")
    kc = s1.groupby("truth").size()
    art = "an" if str(reps_kn)[0] == "8" or reps_kn in (11, 18) else "a"
    w("   - The known-karyotype section has %s libraries per karyotype and %d replicates per depth. The binomial "
      "standard error of %s %d-draw accuracy is up to ±%.2f." % (rng(kc, lambda x: "%d" % x), reps_kn, art, reps_kn,
                                                                se8))
    w("3. **Overlap between sections.** Library 22994 is in both adna_empirical (kline_22994) and the "
      "known-karyotype libraries (different seeds). The two are not independent evidence for XXY.")
    w("4. **Soft truths.** %s are assumed XY (full-depth posterior of XY: %s). Their aneuploid calls by marthe "
      "(%s), ChASM_ext and KaryoRxRy may reflect the sample rather than a method error. Hard- and soft-truth "
      "false-positive rates are reported separately (`T/t3b`, Fig. S3). In Fig. 4 only the false-positive panel "
      "(fourth column) is restricted to hard truths; the accuracy and no-result panels pool all known-karyotype "
      "libraries, including the soft-truth ones." % (
          " and ".join(soft_libs["source"]),
          ", ".join("%s %.3g" % (r.source, r.full_depth_posterior) for r in soft_libs.itertuples()),
          "; ".join(soft_short)))
    sub = t.libs[t.libs["pool"].str.contains("subsample", na=False)]
    w("5. **Subsampled pools.** %s pools are uniform `samtools -s` subsamples (%s), not whole libraries. A uniform "
      "draw from them is still a uniform draw from the library." % (
          ", ".join(sub["source"]), ", ".join(sub["pool"].str.extract(r"(frac=[0-9.]+)")[0])))
    w("6. **Competitor failures and coverage.** ChASM (cohort panel), ChASM_ext (external panel), KaryoRxRy and "
      "KaryoRxRy_cal were not run below 1e3 reads on the simulations and the in-silico sets (KaryoRxRy crashed "
      "at N = 10 and returns no call at those depths anyway). On the known-karyotype libraries, ChASM_ext and "
      "KaryoRxRy were run at every depth and return no result at N ≤ 1e3; the cohort-panel ChASM and "
      "KaryoRxRy_cal were not run there. `acc_supported` excludes method failures and unsupported truths (report.py convention); "
      "`acc_all` counts both as wrong. The cohort-panel ChASM in simulations and modern data uses one individual "
      "per sex, which makes it overconfident (`full_v1/summary.md`). Rx and Ry are sex-only methods.")
    w("7. **Confident is not the same as evidenced.** At 1e3–3e3 reads, %s of aneuploid samples receive a "
      "confident (≥ 0.9) wrong call, nearly all of them the euploid of the true sex (§2c). The posterior of a "
      "euploid label given the sex is %.2f a priori. Use the log BF, N\\* (`T/t2`) or marthe's `callable` / "
      "`expected_log10_bf` to judge whether a sample was deep enough." % (rng_pct(cw), pxx["XX"] / 0.5))
    w("8. **Evidence is not linear.** Over 1e3–3e4 reads the log BF grows sub-linearly (median log-log slope "
      "%.2f), and above ~3e4 reads more slowly still (median slope %.2f) because of the region-level dispersion "
      "σ_c. N\\* should be read from the observed curve (`N_star_mean`); the linear extrapolation `N_star_linear` "
      "overestimates it by %s× for autosomal events (median %.2f×) and by %s× for X0 and XXY." % (
          sl.median(), ss.median(), rng(li, lambda x: "%.2g" % x), li.median(), rng(li2, lambda x: "%.2g" % x)))
    inv = 1 / sxc["ratio_Nstar_mean_to_N50"]
    w("9. **Choice of comparator.** N\\* is defined against the euploid of the same phenotypic sex. For X0 and "
      "XXY the binding competitor is the euploid with the same X dosage, so N50 exceeds N\\* by %s× (median "
      "%.1f×, %d cells)." % (rng(inv, lambda x: "%.2g" % x), inv.median(), len(inv)))
    w("10. **Idealized rate.** It uses ungapped reference lengths, perfect mappability and no nuisance parameters; "
      "it is an upper bound and computed for whole-chromosome trisomies only. The simulated cri-du-chat deletion "
      "(sim_cdc) is a partial 5p deletion, so its per-read rate is not comparable to the whole-arm del5p "
      "transform.")
    nfk = d[(d["status"] == "no_fragments") & (d["group"] == "emp_known")]
    w("11. **Draws without fragments.** %d draws at N = %s had no fragment passing marthe's filters (%d in the "
      "simulations and in-silico sets, %d among the known-karyotype libraries%s). They are kept with posterior = "
      "prior (KL = TV = log BF = 0) and count as no call." % (
          nf_all, nrange(d.loc[d["status"] == "no_fragments", "N"]), nf_low, nf_known,
          (": " + ", ".join("%s rep %d" % (r.library, r.rep) for r in nfk.itertuples())) if len(nfk) else ""))
    w("12. **Possible selection effects.** The σ_c grid, the baseline settings and, possibly, the new prior policy "
      "were chosen while looking at benchmark samples that overlap these data (README states this for σ_c and the "
      "baseline). The new-vs-legacy comparison and the calibration are therefore not fully out-of-sample.")
    uf = d[d["N"] >= 1e3].assign(uf=lambda z: z["n_used"] / z["N"]).groupby(["dataset", "library"])["uf"].median()
    w("13. **Depth vs fragments.** N counts reads drawn. marthe's used fraction n_used/N (median at N ≥ 1e3) "
      "differs a lot:")
    w("    - %s for the simulated data;" % rng(uf.loc[["sim", "sim_gc_ext"]]))
    w("    - %s for the modern in-silico sources (%s; paired libraries, one fragment per pair);" % (
        rng(uf.loc["modern_empirical"]), ", ".join(uf.loc["modern_empirical"].index)))
    w("    - %s for the aDNA in-silico sources;" % ", ".join("%.2f for %s" % (v, k) for k, v in
                                                          uf.loc["adna_empirical"].items()))
    w("    - %s for the known-karyotype libraries (%s)." % (
        rng(uf.loc[lib.KNOWN]), ", ".join("%s %.2f" % (k, v) for k, v in uf.loc[lib.KNOWN].sort_values().items())))
    w("")
    w("    Per-fragment rates in `T/t2` correct for this; crossover depths in reads do not.")
    w("")

    # ------------------------------------------------ file index
    w("## File index")
    w("")
    L += md_table(["Path", "Content"], [
        ["`analysis.py`, `headline.py`, `summary.py`, `figures.py`, `lib.py`", "analysis code (read-only inputs; "
         "writes only under the output root); options in `paper/analysis/README.md`"],
        ["`tools/validate_palette.mjs`", "dataviz palette validator (karyotype, composition and method palettes)"],
        ["`tools/compare_prev.py`", "table-by-table comparison of a regenerated run with a previous one"],
        ["`T/t1_by_dataset_truth_N.{tsv,md}`", "per dataset × truth × N metrics; `_legacy.tsv` for the legacy prior"],
        ["`T/t1b_emp_known_by_library_N.{tsv,md}`", "known-karyotype libraries, per library × N"],
        ["`T/t1c_by_group_class_N.{tsv,md}`", "per section × euploid/aneuploid × N"],
        ["`T/t1d_emp_known_library_summary.{tsv,md}`", "per-library prior, posterior at 10 / 100 / 1e3 / 1e4 / 3e4, "
         "N50, N\\*"],
        ["`T/t2_evidence_rate.{tsv,md}`", "evidence rate, log-log slopes, N\\*, N50 (both policies; per dataset × "
         "truth and per known-karyotype library)"],
        ["`T/t2_logbf_by_N.tsv`", "mean / median / sd log BF, accuracy, per-depth rate per cell"],
        ["`T/t2b_kl_sex_by_dataset_N.{tsv,md}`", "KL decomposition, TV, sex detectability"],
        ["`T/t2c_sex_vs_aneuploidy_depth.{tsv,md}`", "depth thresholds for sex vs aneuploidy"],
        ["`T/t2d_new_vs_legacy_sexchrom.{tsv,md}`, `T/t2e_emp_known_policy_flips.tsv`", "new vs legacy prior"],
        ["`T/t3_methods_by_group_N.{tsv,md}`, `T/t3_methods_by_dataset_N.tsv`, `T/t3_methods_by_dataset_truth_N.tsv`",
         "method comparison (incl. acc_supported, frac_supported, hard / soft false-positive rates, libraries per N)"],
        ["`T/t3b_emp_known_euploid_fpr_soft_vs_hard.tsv`", "known-karyotype euploid false-positive rate, soft vs hard "
         "truths"],
        ["`T/headline_*.tsv`", "numbers quoted above"],
        ["`F/F1_simulations`, `F/F2_empirical`, `F/F3_logBF_vs_N`, `F/F4_methods`, `F/F5_empirical_known`, "
         "`F/FS1_KL_sex_decomposition`, `F/FS2_methods_composition_aneuploid`, "
         "`F/FS3_emp_known_euploid_hard_vs_soft` (`.pdf` + `.png`)", "figures"]])
    w("")
    os.makedirs(os.path.dirname(lib.P.summary), exist_ok=True)
    open(lib.P.summary, "w").write("\n".join(L))
    print("wrote", lib.P.summary)


if __name__ == "__main__":
    lib.parse(__doc__)
    render()
