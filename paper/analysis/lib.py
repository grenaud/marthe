"""Shared loaders, labels and path configuration for the manuscript analysis (regression to the prior).

Per-draw sources (read only; every root is a command-line option, see add_args / README.md):
  <lowN>/draws_{new,legacy}.tsv    sim, sim_gc_ext, adna_empirical, modern_empirical; N = 10 .. 1e6
  <lowN>/bench/bench.tsv           Rx / Ry at N < 1e3
  <realds>/draws_{new,legacy}.tsv  empirical libraries with a known karyotype (input key real_karyotypes)
  <realds>/bench/bench.tsv         n_used / n_pool of the realds marthe_evid draws
  <realds>/competitors.tsv         competitors on the known-karyotype libraries
  <realds>/libraries.tsv           library metadata (soft_truth, kind, full-depth call)
  <full>/bench.tsv                 full_v1 benchmark (N >= 1e3; competitors and legacy marthe)

Paths: nothing is hard-coded.  The marthe code root (bench/common.py, bench/report.py are imported)
defaults to $MARTHE_CODE, else to the repository this file belongs to (paper/analysis/../..).  The
reference N-count table defaults to $MARTHE_COUNTNS, else to data/hs37d5.countNs.gz next to this file.
The input roots and the output root have no default and are given on the command line.
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# ---------------------------------------------------------------- defaults (no server paths)
DEFAULTS = dict(
    lowN=None,
    realds=None,
    full=None,
    code=os.environ.get("MARTHE_CODE") or REPO,
    countNs=os.environ.get("MARTHE_COUNTNS") or os.path.join(HERE, "data", "hs37d5.countNs.gz"),
    out=None,
    aligner_tag="bwa",
)


class _Paths:
    """Resolved paths (set by configure())."""
    lowN = realds = full = code = countNs = out = tables = figures = summary = None
    aligner_tag = "bwa"


P = _Paths()
C = None   # bench/common.py of the marthe code (label_sex, is_euploid, split_label); set by configure()


def add_args(p):
    g = p.add_argument_group("inputs (read only)")
    g.add_argument("--lowN", default=DEFAULTS["lowN"],
                   help="lowN root: draws_{new,legacy}.tsv, bench/bench.tsv")
    g.add_argument("--realds", default=DEFAULTS["realds"],
                   help="known-karyotype root: draws_{new,legacy}.tsv, bench/bench.tsv, competitors.tsv, "
                        "libraries.tsv")
    g.add_argument("--full", default=DEFAULTS["full"],
                   help="full_v1 benchmark directory holding bench.tsv")
    g.add_argument("--code", default=DEFAULTS["code"],
                   help="marthe code root; bench/common.py and bench/report.py are imported "
                        "(default: $MARTHE_CODE, else this repository)")
    g.add_argument("--countNs", default=DEFAULTS["countNs"],
                   help="reference countNs.gz for the idealized per-read rate "
                        "(default: $MARTHE_COUNTNS, else paper/analysis/data/hs37d5.countNs.gz)")
    g = p.add_argument_group("outputs")
    g.add_argument("--out", default=DEFAULTS["out"],
                   help="output root; tables/, figures/ and results_summary.md go here")
    g.add_argument("--tables", default=None, help="tables directory (default: <out>/tables)")
    g.add_argument("--figures", default=None, help="figures directory (default: <out>/figures)")
    g.add_argument("--summary", default=None, help="results summary markdown (default: <out>/results_summary.md)")
    g.add_argument("--aligner-tag", dest="aligner_tag", default=DEFAULTS["aligner_tag"],
                   help="aligner of the input draws; printed in the summary header and figure footers "
                        "(default: %(default)s)")
    return p


def parse(description, argv=None, need=("lowN", "realds", "full", "out")):
    """Parse the common options; `need` lists the roots this script cannot run without."""
    p = argparse.ArgumentParser(description=description)
    add_args(p)
    a = p.parse_args(argv)
    miss = [k for k in need if getattr(a, k) is None]
    if miss:
        p.error("missing required option(s): " + ", ".join("--" + k for k in miss))
    configure(a)
    return a


def _abs(x):
    return None if x is None else os.path.abspath(x)


def configure(a=None):
    """Set lib.P and import the marthe bench helpers.  a = argparse namespace (None: defaults)."""
    global C
    if a is None:
        a = argparse.Namespace(**DEFAULTS, tables=None, figures=None, summary=None)
    for k in ("lowN", "realds", "full", "code", "countNs", "out"):
        setattr(P, k, _abs(getattr(a, k)))
    P.tables = _abs(a.tables or (os.path.join(P.out, "tables") if P.out else None))
    P.figures = _abs(a.figures or (os.path.join(P.out, "figures") if P.out else None))
    P.summary = _abs(a.summary or (os.path.join(P.out, "results_summary.md") if P.out else None))
    P.aligner_tag = a.aligner_tag
    bench = os.path.join(P.code, "bench")
    if bench not in sys.path:
        sys.path.insert(0, bench)
    import common  # noqa: E402
    C = common
    return P


POLICY = {"new": "SX10_wnoY1,1,0.3,0", "legacy": "S1_weq"}
DEPENDENT_POOL_FRAC = 0.2

# karyotype order: female-phenotype truths, then male-phenotype truths
TRUTH_ORDER = ["XX", "X0", "XXX", "XX+T18", "XX+T21", "XX+del5p",
               "XY", "XXY", "XYY", "XY+T13", "XY+T21", "XY+del5p"]

# dataset keys.  The known-karyotype libraries are read under the input key REALDS_INPUT_KEY and renamed
# to KNOWN at load time, so no output carries the input key.
REALDS_INPUT_KEY = "real_karyotypes"
KNOWN = "known_karyotype"
DATASET_ORDER = ["sim", "sim_gc_ext", "adna_empirical", "modern_empirical", KNOWN]
DATASET_LABEL = {"sim": "Simulated", "sim_gc_ext": "Simulated + GC bias",
                 "adna_empirical": "aDNA empirical, in-silico karyotype",
                 "modern_empirical": "Modern empirical, in-silico karyotype",
                 KNOWN: "Empirical, known karyotype"}
DATASET_SHORT = {"sim": "sim", "sim_gc_ext": "sim_gc_ext", "adna_empirical": "aDNA in-silico",
                 "modern_empirical": "modern in-silico", KNOWN: "known karyotype"}

# sections (groups)
GROUP_ORDER = ["sim", "emp_insilico", "emp_known"]
GROUP_OF = {"sim": "sim", "sim_gc_ext": "sim", "adna_empirical": "emp_insilico",
            "modern_empirical": "emp_insilico", KNOWN: "emp_known"}
GROUP_LABEL = {"sim": "Simulations", "emp_insilico": "Empirical, in-silico karyotype",
               "emp_known": "Empirical, known karyotype"}
CATS = ["correct", "euploid of true sex", "other aneuploidy", "wrong sex", "no call"]


def truth_sex(t):
    return C.label_sex(t)


def euploid_label(sex):
    return "XX" if sex == "F" else "XY"


def event_key(t):
    """Color key of a truth label: the aberration, regardless of sex ('euploid' for XX/XY)."""
    s, e = C.split_label(t)
    if e:
        return e
    if s in ("XX", "XY"):
        return "euploid"
    return s


def binkl(p, q=0.5):
    p = np.clip(np.asarray(p, float), 1e-300, 1 - 1e-16)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def rename_dataset(s):
    return s.replace({REALDS_INPUT_KEY: KNOWN})


def derive(d):
    """Common derived columns on a frame with call, truth, p_female, kl, ..."""
    d["call"] = d["call"].where(d["call"].notna(), "NA")
    d["tsex"] = d["truth"].map(truth_sex)
    d["eup_label"] = d["tsex"].map(euploid_label)
    d["euploid_truth"] = d["truth"].map(C.is_euploid)
    d["csex"] = d["call"].map(lambda c: C.label_sex(c) if c != "NA" else None)
    d["nocall"] = d["call"] == "NA"
    d["correct"] = d["call"] == d["truth"]
    d["aneuploid_call"] = d["call"].map(lambda c: c != "NA" and not C.is_euploid(c))
    d["wrong_aneuploid"] = d["aneuploid_call"] & ~d["correct"]
    d["eup_call"] = d["call"] == d["eup_label"]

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
    d["cat"] = [cat(r) for r in d.itertuples()]
    d["correct_sex_call"] = d["csex"] == d["tsex"]
    d["p_true_sex"] = np.where(d["tsex"] == "F", d["p_female"], 1 - d["p_female"])
    d["sex_marg_correct"] = d["p_true_sex"] > 0.5
    d["kl_sex"] = binkl(d["p_female"].values, 0.5)
    d["kl_within"] = d["kl"] - d["kl_sex"]
    d["log_prior_odds"] = np.log(d["prior_euploid"] / d["prior_truth"])
    d["pool_frac"] = d["N"] / d["n_pool"]
    d["dataset"] = rename_dataset(d["dataset"])
    d["group"] = d["dataset"].map(GROUP_OF)
    return d


KW = dict(sep="\t", keep_default_na=False, na_values=["NA", ""])


def load_lowN(pol="new"):
    d = pd.read_csv(os.path.join(P.lowN, "draws_%s.tsv" % pol), **KW)
    d = d[d["status"] != "insufficient_pool"].copy()
    d = d.rename(columns={"kl_post_prior": "kl", "tv_post_prior": "tv",
                          "log_bf_truth_vs_euploid": "log_bf"})
    d["library"] = d["source"]
    d["soft_truth"] = False
    # no_fragments draws: posterior = prior (draws.py convention); KL = TV = log BF = 0 already
    return derive(d)


def libraries():
    return pd.read_csv(os.path.join(P.realds, "libraries.tsv"), sep="\t")


def load_realds(pol="new"):
    d = pd.read_csv(os.path.join(P.realds, "draws_%s.tsv" % pol), **KW)
    d = d.rename(columns={"kl_post_prior": "kl", "tv_post_prior": "tv",
                          "log_bf_truth_vs_euploid": "log_bf", "post_euploid_same_sex": "posterior_euploid",
                          "prior_euploid_same_sex": "prior_euploid"})
    b = pd.read_csv(os.path.join(P.realds, "bench", "bench.tsv"), **KW)
    b = b[b["method"] == "marthe_evid"][["source", "N", "rep", "n_used", "n_pool"]]
    d = d.merge(b, on=["source", "N", "rep"], how="left", validate="one_to_one")
    d["status"] = np.where(d["raw_call"] == "no_fragments", "no_fragments", "ok")
    nf = d["status"] == "no_fragments"
    # same convention as lowN/draws.py: a draw without fragments keeps the prior
    d.loc[nf, "posterior_truth"] = d.loc[nf, "prior_truth"]
    d.loc[nf, "posterior_euploid"] = d.loc[nf, "prior_euploid"]
    d.loc[nf, "p_female"] = 0.5
    for c in ("kl", "tv", "log_bf"):
        d.loc[nf, c] = 0.0
    d["library"] = d["source"]
    d["policy"] = POLICY[pol]
    lib = libraries()
    d = d.merge(lib[["source", "soft_truth", "kind"]], on="source", how="left")
    d["soft_truth"] = d["soft_truth"].fillna(0).astype(int).astype(bool)
    return derive(d)


DRAW_COLS = ["dataset", "library", "case", "truth", "N", "rep", "status", "n_used", "n_pool", "call", "raw_call",
             "posterior_of_call", "posterior_truth", "confident", "p_female", "posterior_euploid", "prior_truth",
             "prior_euploid", "kl", "tv", "log_bf", "tsex", "eup_label", "euploid_truth", "csex", "nocall",
             "correct", "aneuploid_call", "wrong_aneuploid", "eup_call", "cat", "correct_sex_call", "p_true_sex",
             "sex_marg_correct", "kl_sex", "kl_within", "log_prior_odds", "pool_frac", "group", "soft_truth"]


def load_all(pol="new"):
    a = load_lowN(pol)
    b = load_realds(pol)
    return pd.concat([a[DRAW_COLS], b[DRAW_COLS]], ignore_index=True)


def read_draws(pol="new", tables=None):
    """The harmonized per-draw table written by analysis.py (draws_all_<pol>.tsv in `tables`, default
    lib.P.tables), with boolean columns restored."""
    d = pd.read_csv(os.path.join(tables or P.tables, "draws_all_%s.tsv" % pol), **KW)
    d = d[d["status"] != "insufficient_pool"].copy()
    for c in ("correct", "euploid_truth", "aneuploid_call", "wrong_aneuploid", "eup_call", "soft_truth",
              "nocall", "correct_sex_call", "sex_marg_correct"):
        if c in d:
            d[c] = d[c].astype(str).isin(["True", "1"])
    d["confident"] = d["confident"].astype(float).astype(bool)
    return d


def interp_cross(Ns, ys, level):
    """First N (log-linear interpolation) at which ys crosses `level` upwards; NaN if never;
    '<min' handled by returning Ns[0] when already above at the first depth."""
    Ns = np.asarray(Ns, float)
    ys = np.asarray(ys, float)
    ok = np.isfinite(ys)
    Ns, ys = Ns[ok], ys[ok]
    if not len(Ns):
        return np.nan
    if ys[0] >= level:
        return Ns[0]
    for i in range(1, len(Ns)):
        if ys[i] >= level > ys[i - 1]:
            x0, x1 = np.log10(Ns[i - 1]), np.log10(Ns[i])
            f = (level - ys[i - 1]) / (ys[i] - ys[i - 1])
            return 10 ** (x0 + f * (x1 - x0))
    return np.nan
