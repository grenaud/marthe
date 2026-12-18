#!/usr/bin/env python3
"""Values of the manuscript's tab:prior (main.tex, "Default prior of the karyotypes used as truths")
under the corrected priors: per benchmark truth label its prior (summed over the karyotypes of that
harness label, normalized over all karyotypes incl. the arm scan) and
lambda0 = ln(P(euploid of the same sex) / P(label)), under the default SX10_wnoY1,1,0.3,0 and the
legacy S1_weq; also the same under the PRE-FIX construction (M/F conditions at their incidence,
the sidecar's stored incidences: what the table shows now), as a check of the typed values.

    prior_table.py SIDECAR [-o OUT.tsv]      (an hs37d5 sidecar with the arm scan, e.g. full_v1_evid/sim/...)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ.get("MARTHE_CODE") or
                                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "bench"))
import rescore as RS      # noqa: E402
import run_bench as RB    # noqa: E402

LABELS = ["XX", "XY", "XXY", "XXX", "X0", "XYY", "XY+T21", "XX+T21", "XX+T18", "XY+T13", "XY+del5p"]


def label_priors(ev, lp):
    p = np.exp(lp - np.logaddexp.reduce(lp))
    lab = np.asarray(ev["cond_label"]).astype(str)
    return {L: float(p[lab == L].sum()) for L in LABELS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sidecar")
    ap.add_argument("-o")
    a = ap.parse_args()
    ev = RB.read_evidence(a.sidecar)
    cols = {}
    for tag, name in (("default", RS.CLI_DEFAULT_NAME), ("legacy", RS.LEGACY_NAME)):
        pol = RS.Policy(name)
        cols[tag] = label_priors(ev, RS.policy_log_prior(ev, pol))
        stored = np.asarray(ev["cond_incidence"], dtype=float)
        cols[tag + "_prefix"] = label_priors(ev, RS._log_prior(
            ev, pol.prior, pol.scale, getattr(pol, "x_scale", 1.0), tuple(stored), per_sex=False))
    lines = ["label\tsex\t" + "\t".join("%s_prior\t%s_lambda0" % (t, t) for t in cols)]
    for L in LABELS:
        sex = "F" if "Y" not in L else "M"
        e = "XX" if sex == "F" else "XY"
        lines.append("%s\t%s\t" % (L, sex) + "\t".join(
            "%.4g\t%.2f" % (c[L], np.log(c[e] / c[L])) for c in cols.values()))
    out = "\n".join(lines) + "\n"
    print(out, end="")
    if a.o:
        open(a.o, "w").write(out)


if __name__ == "__main__":
    main()
