#!/usr/bin/env python3
"""Per-draw power columns of format-2 (brewery) evidence sidecars, for both euploids, independent of
the call: n_needed_euploid of XX and XY (the N needed to rule out every rule-out karyotype of that sex,
expected at that euploid's fitted nuisance values), the binding (largest) karyotype of each, and
n_needed_k of the draw's truth karyotype against the euploid of the truth's sex (NA if the truth is
euploid or not in the rule-out set, e.g. del5p).  These are the sidecar's stored values (policy D
nuisance fit); ruleout.py reports n_needed_euploid only for the call's sex of euploid calls.

    extract_power.py -o power.tsv DIR [DIR ...]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.environ.get("MARTHE_CODE") or
                                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "bench"))
import common as C  # noqa: E402
import rescore as RS  # noqa: E402
import run_bench as RB  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in RS.find_sidecars(a.dirs):
        ev = RB.read_evidence(p)
        if "n_needed_k" not in ev:
            continue
        lab = ev["cond_label"]
        for i in range(len(ev["N"])):
            r = dict(dataset=str(ev["dataset"][i]), source=str(ev["source"][i]), case=str(ev["case"][i]),
                     truth=str(ev["truth"][i]), N=int(ev["N"][i]), rep=int(ev["rep"][i]),
                     status=str(ev["status"][i]))
            rs = ev["ruleout_set"][i]
            for j, sx in enumerate(("XX", "XY")):
                r["nn_euploid_" + sx] = float(ev["n_needed_euploid"][i, j])
                nk = ev["n_needed_k"][i, j]
                ok = rs & np.isfinite(nk) if np.isfinite(nk).any() else None
                if ok is not None and ok.any():
                    k = int(np.flatnonzero(ok)[np.argmax(nk[ok])])
                    r["binding_" + sx] = C.marthe_label(str(ev["cond_name"][k]))
                else:
                    r["binding_" + sx] = "NA"
                    if np.isinf(nk[rs]).any():
                        r["binding_" + sx] = "inf"
            t = r["truth"]
            r["nn_truth"] = np.nan
            if not C.is_euploid(t):
                j = 0 if C.label_sex(t) == "F" else 1
                # truth karyotype: its label, in the rule-out set, sex of the euploid j
                idx = np.flatnonzero((lab == t) & rs)
                if len(idx):
                    r["nn_truth"] = float(np.nanmax(ev["n_needed_k"][i, j, idx]))
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(a.out, sep="\t", index=False, float_format="%.6g", na_rep="NA")
    print("%d draws -> %s" % (len(d), a.out))


if __name__ == "__main__":
    main()
