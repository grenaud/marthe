#!/usr/bin/env python3
"""ChASM confidence threshold: 0.95 (summary_calls' default) against 0.99.

Recounts the confident calls of ChASM (cohort design) and ChASM_ext (external panel) when a call
is confident only if both its autosomal and its sex-chromosome maximum posterior reach the
threshold.  The posteriors are read from the ``autoP=`` and ``scaP=`` entries of the ``flags``
column of the benchmark tables (bench/methods.py, chasm_row), which are rounded to 4 significant
digits, and from ``posterior_of_call``, their product to 6 significant digits.  Each maximum
posterior is bounded by the interval its rounded value allows, narrowed by the product, and a call
counts as confident only if both lower bounds reach the threshold; calls that the bounds cannot
decide are counted as not confident and reported in ``undecided_<t>`` (on the manuscript's inputs,
one correct call at 0.99).  At 0.95 the ``confident`` column, which the benchmark computed from the
unrounded values, is used, and the bounds are checked against it.
The MAP calls, and therefore every accuracy, false-positive and composition metric of the
manuscript, do not depend on the threshold.

Failed ChASM runs (flag ``chasm_error``) and draws without a call are left out.  Gives the numbers
of the Methods paragraph on ChASM ("Raising this threshold to 0.99 ...").

    python3 chasm_threshold.py --bench brewery_full=BENCH.tsv --bench brewery_realds=BENCH.tsv [-o OUT.tsv]

Inputs used for the manuscript (brewery-aligned draws):
    ${MARTHE_WORK}/manuscript/brewery/full/bench_blbrew/bench.tsv     (simulations and empirical
                                                                     samples with in-silico karyotypes)
    ${MARTHE_WORK}/manuscript/brewery/realds/bench_blbrew/bench.tsv   (libraries with known karyotypes)
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

THRESHOLDS = (0.95, 0.99)


def _flag(flags, key):
    m = re.search(key + r"=([0-9.eE+-]+|nan)", flags or "")
    return float(m.group(1)) if m else float("nan")


def _interval(x, digits):
    """Interval of the values that %.<digits>g prints as x (positive x)."""
    if not np.isfinite(x) or x <= 0:
        return [0.0, 0.0]
    e = np.floor(np.log10(x))
    up = 0.5 * 10.0 ** (e - digits + 1)
    # below a power of ten the printed precision is one digit finer (0.9999 vs 1)
    down = 0.5 * 10.0 ** (e - digits) if np.isclose(x, 10.0 ** e) else up
    return [x - down, x + up]


def bounds(pa, ps, poc):
    """Intervals for the two maximum posteriors given their 4-digit roundings and the 6-digit
    rounding of their product."""
    a = _interval(pa, 4)
    b = _interval(ps, 4)
    a, b = [a[0], min(1.0, a[1])], [b[0], min(1.0, b[1])]
    if np.isfinite(poc) and poc > 0:
        lo, hi = _interval(poc, 6)
        for _ in range(3):
            a = [max(a[0], lo / b[1]), min(a[1], hi / b[0]) if b[0] > 0 else a[1]]
            b = [max(b[0], lo / a[1]), min(b[1], hi / a[0]) if a[0] > 0 else b[1]]
    return a, b


def load(path, label):
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    d = d[d["method"].str.startswith("ChASM")].copy()
    d = d[~d["flags"].str.contains("chasm_error") & (d["call"] != "NA")]
    d["set"] = label
    d["pa"] = [_flag(f, "autoP") for f in d["flags"]]
    d["ps"] = [_flag(f, "scaP") for f in d["flags"]]
    d["poc"] = pd.to_numeric(d["posterior_of_call"], errors="coerce")
    bb = [bounds(a, b, c) for a, b, c in zip(d["pa"], d["ps"], d["poc"])]
    d["pa_lo"], d["pa_hi"] = [x[0][0] for x in bb], [x[0][1] for x in bb]
    d["ps_lo"], d["ps_hi"] = [x[1][0] for x in bb], [x[1][1] for x in bb]
    d["correct"] = d["correct"].astype(int)
    d["confident_stored"] = d["confident"].astype(int)
    return d


def confident(g, th):
    """(confident, undecided) masks at threshold th.  At the benchmark's own threshold (0.95) the
    stored ``confident`` column, computed from the unrounded posteriors, is used."""
    if np.isclose(th, 0.95):
        return g["confident_stored"] == 1, pd.Series(False, index=g.index)
    yes = (g["pa_lo"] >= th) & (g["ps_lo"] >= th)
    no = (g["pa_hi"] < th) | (g["ps_hi"] < th)
    return yes, ~yes & ~no


def summarize(d):
    rows = []
    for (s, m, t), g in [((s, m, "all"), g) for (s, m), g in d.groupby(["set", "method"])] + \
                        [((s, m, t), g) for (s, m, t), g in d.groupby(["set", "method", "truth"])]:
        r = dict(set=s, method=m, truth=t, n=len(g))
        for th in THRESHOLDS:
            conf, und = confident(g, th)
            k = "%g" % th
            r["undecided_" + k] = int(und.sum())
            r["confident_" + k] = int(conf.sum())
            r["confident_wrong_" + k] = int((conf & (g["correct"] == 0)).sum())
            r["frac_confident_correct_" + k] = float((conf & (g["correct"] == 1)).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", action="append", required=True, metavar="LABEL=BENCH.tsv",
                    help="benchmark table (bench/run_bench.py output); repeatable")
    ap.add_argument("-o", "--out", help="output TSV (default: stdout)")
    a = ap.parse_args(argv)
    parts = []
    for item in a.bench:
        label, _, path = item.partition("=")
        if not path:
            ap.error("--bench needs LABEL=PATH")
        parts.append(load(path, label))
    d = pd.concat(parts)
    yes = (d["pa_lo"] >= 0.95) & (d["ps_lo"] >= 0.95)
    no = (d["pa_hi"] < 0.95) | (d["ps_hi"] < 0.95)
    bad = int(((yes & (d["confident_stored"] == 0)) | (no & (d["confident_stored"] == 1))).sum())
    if bad:
        print("warning: %d calls differ from the stored confident column at 0.95" % bad, file=sys.stderr)
    t = summarize(d)
    t.to_csv(a.out or sys.stdout, sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
