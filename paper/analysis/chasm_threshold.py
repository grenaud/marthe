#!/usr/bin/env python3
"""ChASM confidence threshold: 0.95 (summary_calls' default) against 0.99.

Recounts the confident calls of ChASM (cohort design) and ChASM_ext (external panel) when a call
is confident only if both its autosomal and its sex-chromosome maximum posterior reach the
threshold.  The posteriors are read from the ``autoP=`` and ``scaP=`` entries of the ``flags``
column of the benchmark tables (bench/methods.py, chasm_row).  The MAP calls, and therefore every
accuracy, false-positive and composition metric of the manuscript, do not depend on the threshold.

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


def load(path, label):
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    d = d[d["method"].str.startswith("ChASM")].copy()
    d = d[~d["flags"].str.contains("chasm_error") & (d["call"] != "NA")]
    d["set"] = label
    d["pa"] = [_flag(f, "autoP") for f in d["flags"]]
    d["ps"] = [_flag(f, "scaP") for f in d["flags"]]
    d["correct"] = d["correct"].astype(int)
    return d


def summarize(d):
    rows = []
    for (s, m, t), g in [((s, m, "all"), g) for (s, m), g in d.groupby(["set", "method"])] + \
                        [((s, m, t), g) for (s, m, t), g in d.groupby(["set", "method", "truth"])]:
        r = dict(set=s, method=m, truth=t, n=len(g))
        for th in THRESHOLDS:
            conf = (g["pa"] >= th) & (g["ps"] >= th)
            k = "%g" % th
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
    t = summarize(pd.concat(parts))
    t.to_csv(a.out or sys.stdout, sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
